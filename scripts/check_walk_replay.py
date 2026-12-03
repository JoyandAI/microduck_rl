"""Check a Walk checkpoint and its ONNX export in two native MuJoCo viewers on Linux."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import signal
import subprocess
import sys
import time



TASK = "Mjlab-Velocity-Flat-Backlash-OpenMD-V2"
ROOT = Path(__file__).resolve().parents[1]


def stop_check(signum, _frame):
    raise SystemExit(128 + signum)


def verify_checkpoint_digest(checkpoint, metadata):
    expected = metadata.get("source_checkpoint_sha256")
    if not expected:
        raise ValueError("Missing source_checkpoint_sha256. Re-export with scripts/export.py --checkpoint-file.")
    with checkpoint.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: PT {actual}, ONNX expects {expected}")


def wait_for_command_reports(log, offset, target, alive, timeout=120):
    """A second control-period report gives the viewer time to display the first."""
    deadline = time.monotonic() + timeout
    pattern = re.compile(r"^\[vel 1s avg\] achieved/cmd\s+fwd=\S+/([+-]\d+\.\d+)\s")
    matches = []
    last_report = "no new complete velocity report"
    with log.open("rb") as source:
        source.seek(offset)
        while True:
            alive()
            pos = source.tell()
            line = source.readline()
            if line.endswith(b"\n"):
                text = line.decode("utf-8", errors="replace").strip()
                report = pattern.match(text)
                if report:
                    last_report = text
                    if float(report[1]) == target:
                        matches.append(text)
                        if len(matches) == 2:
                            return matches
                    else:
                        matches.clear()
                continue
            source.seek(pos)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Waiting for two consecutive 1 s reports at vx={target:+.2f} "
                                   f"timed out after {timeout}s. Last: {last_report}. See {log}")
            time.sleep(.15)


def check_csv(path):
    import numpy as np

    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        obs = [f"obs_{i}" for i in range(61)]
        actions = [f"action_{i}" for i in range(14)]
        if set(reader.fieldnames or []) != set(["time", "step"] + obs + actions):
            raise ValueError("Expected 61 observations and 14 actions in the CSV")
        rows = [[float(row[col]) for col in obs + actions] for row in reader]
    values = np.asarray(rows)
    if len(rows) < 8 or not np.isfinite(values).all():
        raise ValueError("Too few samples or non-finite policy inputs/outputs")
    vx = values[:, 48]
    transitions = [(i, round(float(v), 4)) for i, v in enumerate(vx)
                   if i == 0 or v != vx[i - 1]]
    if [v for _, v in transitions] != [0, .05, .1, 0]:
        raise ValueError(f"Unexpected forward velocity sequence: {transitions}")
    return {"samples": len(rows), "observation_size": 61, "action_size": 14,
            "forward_command_changes": transitions}


def run_viewer(args, mode):
    import numpy as np
    from PIL import ImageGrab, features
    if not features.check("xcb"):
        raise RuntimeError("Linux Pillow must support XCB for real-window capture")
    folder = args.out / mode
    model_file = args.pt if mode == "pt" else args.onnx
    env = {**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1", "MUJOCO_GL": "glfw",
           "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"}
    log = folder / "viewer.log"
    trace = folder / "control.csv"
    if mode == "pt":
        cmd = [str(Path(sys.executable).parent / "play"), TASK, "--checkpoint-file",
               str(model_file), "--num-envs", "1", "--device", args.device, "--viewer", "native"]
    else:
        cmd = [sys.executable, "-u", "scripts/infer_policy.py", "--task", TASK,
               "--walking", str(model_file), "--action-scale", "1.0", "--lin-vel-x", "0",
               "--save-csv", str(trace)]
    print(f"Run: {shlex.join(cmd)}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    with log.open("w", encoding="utf-8") as file, subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=file, stderr=subprocess.STDOUT
    ) as app:
        def alive():
            if app.poll() is not None:
                raise RuntimeError(f"Viewer exited with {app.returncode}. See {log}")

        def xdo(*argv, check=True):
            return subprocess.run(["xdotool", *argv], text=True, capture_output=True,
                                  check=check, timeout=5).stdout.strip()

        def frame():
            values = dict(row.split("=", 1) for row in
                          xdo("getwindowgeometry", "--shell", window).splitlines())
            x, y, w, h = (int(values[k]) for k in ("X", "Y", "WIDTH", "HEIGHT"))
            screen = ImageGrab.grab(xdisplay=os.environ["DISPLAY"]).convert("RGB")
            shot = screen.crop((max(0, x), max(0, y), min(screen.width, x+w),
                                min(screen.height, y+h)))
            if shot.width < 200 or shot.height < 150:
                raise RuntimeError(f"Viewer is outside the virtual screen: {values}")
            return shot

        def capture(name):
            for _ in range(60):
                alive()
                shot = frame()
                w, h = shot.size
                region = shot.crop((w//4, h//4, 3*w//4, 3*h//4))
                pixels = np.asarray(region.resize((160, 120)), dtype=float)
                if pixels.std(axis=(0, 1)).max() > 6 and np.ptp(pixels) > 35:
                    shot.save(folder / (name + ".png"))
                    return pixels
                time.sleep(.25)
            raise RuntimeError("Viewer mapped, but the central scene stayed blank")

        try:
            deadline = time.monotonic() + args.timeout - 20
            while time.monotonic() < deadline:
                alive()
                ids = xdo("search", "--onlyvisible", "--name", "MuJoCo", check=False)
                if ids:
                    window = ids.splitlines()[-1]
                    break
                time.sleep(.5)
            else:
                raise TimeoutError(f"No native MuJoCo window appeared. See {log}")
            name = xdo("getwindowname", window)
            xdo("windowfocus", "--sync", window)
            start = capture("01-start")
            report = dict(viewer=mode, window=name, task=TASK, model=str(model_file),
                          started_utc=started, command=cmd, output_directory=str(folder),
                          display=os.environ["DISPLAY"], opengl=env["MUJOCO_GL"])
            if mode == "pt":
                if f"Loading checkpoint: {model_file.name}" not in log.read_text(errors="replace"):
                    raise RuntimeError("PT loader did not report the requested checkpoint")
                for _ in range(10):
                    time.sleep(.7)
                    running = capture("02-playing")
                    delta = float(np.abs(running-start).mean())
                    if delta > .15:
                        break
                else:
                    raise RuntimeError("PT viewer central scene did not change across two captures")
                report["central_frame_mean_change_8bit"] = delta
                alive()
                app.send_signal(signal.SIGINT)
            else:
                time.sleep(1.0)
                for value in (.05, .10):
                    offset = log.stat().st_size
                    xdo("key", "w")
                    marker = f"Vel cmd: [{value:.2f}, 0.00, 0.00]"
                    for _ in range(50):
                        alive()
                        if marker in log.read_text(errors="replace"):
                            break
                        time.sleep(.15)
                    else:
                        raise RuntimeError(f"Key did not reach the ONNX viewer: {marker}")
                    time.sleep(.45)
                report["forward_control_reports"] = wait_for_command_reports(
                    log, offset, .10, alive)
                capture("02-forward")
                offset = log.stat().st_size
                xdo("key", "space")
                report["zero_control_reports"] = wait_for_command_reports(
                    log, offset, 0., alive)
                capture("03-zero")
                xdo("key", "q")
            rc = app.wait(timeout=20)
            report["exit"] = rc
            if mode == "onnx":
                if rc or "Quit requested" not in log.read_text(errors="replace"):
                    raise RuntimeError(f"ONNX viewer did not quit normally, exit {rc}")
                report.update(check_csv(trace))
            elif rc not in (0, 130, -signal.SIGINT):
                raise RuntimeError(f"Unexpected PT process exit {rc}, see {log}")
            with model_file.open("rb") as source:
                report["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
            report["screenshots"] = sorted(p.name for p in folder.glob("*.png"))
            (folder / "result.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
        finally:
            if app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait(timeout=3)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt", type=Path, required=True, help="Walk model_*.pt checkpoint")
    parser.add_argument("--onnx", type=Path, required=True, help="ONNX exported from --pt")
    parser.add_argument("--out", type=Path, required=True, help="New directory for PNGs, logs and CSV")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device for PT replay")
    parser.add_argument("--timeout", type=int, default=480, help="Wall-clock limit in seconds")
    parser.add_argument("--worker", choices=("pt", "onnx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("This check uses Linux Xvfb. For Windows, follow the native viewer tutorial.")
    args.pt = args.pt.resolve(strict=True)
    args.onnx = args.onnx.resolve(strict=True)
    args.out = args.out.resolve()
    if args.worker:
        run_viewer(args, args.worker)
        return
    if args.timeout < 30:
        parser.error("--timeout must be at least 30 seconds")
    for tool in ("xvfb-run", "Xvfb", "xauth", "xdotool", "xkbcomp"):
        if not shutil.which(tool):
            parser.error(f"Missing {tool}. Install the display packages in docs/01-windows.md")
    if args.out.exists():
        parser.error(f"Choose a new output directory: {args.out}")
    from onnxruntime import InferenceSession, SessionOptions

    options = SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    policy = InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    obs, = policy.get_inputs()
    action, = policy.get_outputs()
    meta = policy.get_modelmeta().custom_metadata_map
    if (obs.shape[-1], action.shape[-1]) != (61, 14) or meta.get("task_id") != TASK:
        parser.error(f"Expected a 61D/14D {TASK} export from scripts/export.py")
    try:
        verify_checkpoint_digest(args.pt, meta)
    except ValueError as exc:
        parser.error(str(exc))
    del policy

    args.out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, stop_check)
    print(f"Writing replay evidence to {args.out}", flush=True)
    deadline = time.monotonic() + args.timeout
    reports = {}
    for mode in ("pt", "onnx"):
        folder = args.out / mode
        folder.mkdir()
        cmd = ["xvfb-run", "-a", "-e", str(folder / "xvfb.log"),
               "-s", "-screen 0 1440x1000x24 -nolisten tcp +extension GLX",
               sys.executable, "-u", str(Path(__file__).resolve()), "--worker", mode,
               "--pt", str(args.pt), "--onnx", str(args.onnx), "--out", str(args.out),
               "--device", args.device, "--timeout", str(args.timeout)]
        with subprocess.Popen(cmd, start_new_session=True) as session:
            try:
                rc = session.wait(timeout=max(.1, deadline - time.monotonic()))
                if rc:
                    raise RuntimeError(f"{mode} viewer failed ({rc}). Inspect {args.out/mode}")
            finally:
                try:
                    os.killpg(session.pid, signal.SIGTERM)
                    time.sleep(.5)
                    os.killpg(session.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        reports[mode] = json.loads((args.out / mode / "result.json").read_text())
    (args.out / "result.json").write_text(json.dumps(reports, indent=2))
    print(f"Walk PT and ONNX checks passed. Evidence: {args.out}")


if __name__ == "__main__":
    main()
