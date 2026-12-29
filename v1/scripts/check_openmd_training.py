"""Check the installed OpenMD training assets or smoke-test one exported actor."""

import argparse
import hashlib
from collections.abc import Iterable
from importlib.metadata import entry_points
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
M6_SHA256_LF = "aaa3cd7403914d88b23c0e215b9eadcd3d2781117f877ce5861d7532799af322"
TASK_SPECS = {
    "Mjlab-StandUp-Flat-OpenMD": "get_openmd_stand_spec",
    "Mjlab-Velocity-Flat-OpenMD": "get_openmd_walk_spec",
    "Mjlab-Velocity-Flat-Backlash-OpenMD": "get_openmd_walk_backlash_spec",
    "Mjlab-VelStand-Flat-OpenMD": "get_openmd_allcollisions_spec",
    "Mjlab-VelStand-Rough-OpenMD": "get_openmd_allcollisions_spec",
    "Mjlab-VelStand-Flat-Backlash-OpenMD": "get_openmd_allcollisions_backlash_spec",
    "Mjlab-VelStand-Rough-Backlash-OpenMD": "get_openmd_allcollisions_backlash_spec",
    "Mjlab-GroundPick-Flat-OpenMD": "get_openmd_ground_pick_spec",
    "Mjlab-GroundPick-Rough-OpenMD": "get_openmd_ground_pick_spec",
    "Mjlab-BallKick-Flat-OpenMD-Right": "get_openmd_stand_spec",
    "Mjlab-BallKick-Flat-OpenMD-Left": "get_openmd_stand_spec",
    "Mjlab-SitStand-Flat-OpenMD": "get_openmd_stand_spec",
    "Mjlab-SitStand-Rough-OpenMD": "get_openmd_stand_spec",
    "Mjlab-Roulade-Flat-OpenMD": "get_openmd_stand_spec",
}


def check_registry(tasks: Iterable[str]) -> None:
    plugins = entry_points(group="mjlab.tasks", name="mjlab_microduck")
    if not plugins:
        raise RuntimeError(
            "Missing mjlab_microduck task entry point. Install this project in the "
            "active environment (uv pip install --no-deps -e .)."
        )
    # Loading our entry point first preserves its traceback; mjlab's discovery catches it.
    for plugin in plugins:
        plugin.load()
    from mjlab.tasks.registry import list_tasks

    missing = set(tasks) - set(list_tasks())
    if missing:
        raise ValueError(f"Missing registered tasks: {', '.join(sorted(missing))}")


def check_training():
    check_registry(TASK_SPECS)
    import bam
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.robot import microduck_constants

    for module, directory in ((bam, ROOT / "vendor/bam"), (microduck_constants, ROOT / "src")):
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(directory):
            raise ValueError(f"{module.__name__} loaded from {origin}, expected {directory}")

    params = microduck_constants._BAM_ACTUATOR_KWARGS
    if (params["motor_name"], params["model"], params["kp_fw"]) != ("hd1910", "m6", 5):
        raise ValueError("Expected HD-1910 m6, kp_fw=5")
    path = Path(bam.__file__).parent / "params/hd1910/m6.json"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != M6_SHA256_LF:
        raise ValueError(f"Unexpected m6 calibration: {path} ({digest})")
    print("HD-1910 m6 OK", path)

    compiled = set()
    for task, spec_name in TASK_SPECS.items():
        for play in (False, True):
            entities = load_env_cfg(task, play=play).scene.entities
            factory = entities["robot"].spec_fn
            if factory.__name__ != spec_name:
                raise ValueError(f"{task} ({play=}): expected {spec_name}, got {factory.__name__}")
            if task.startswith("Mjlab-BallKick-") and "ball" not in entities:
                raise ValueError(f"{task} ({play=}): missing ball")
            for name, entity in entities.items():
                if entity.spec_fn in compiled:
                    continue
                model = entity.spec_fn().compile()
                if name == "robot" and model.nu != 14:
                    raise ValueError(f"{task}: expected 14 actuators, got {model.nu}")
                compiled.add(entity.spec_fn)
        print(task, spec_name)


def check_onnx(path):
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 61]:
        raise ValueError("Expected one [1, 61] observation input")
    if len(outputs) != 1 or outputs[0].shape != [1, 14]:
        raise ValueError("Expected one [1, 14] action output")
    rng = np.random.default_rng(42)
    for obs in (np.zeros((1, 61), dtype=np.float32), rng.normal(0, 0.1, (1, 61)).astype(np.float32)):
        actions = session.run(None, {inputs[0].name: obs})[0]
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite policy output")
    print(f"ONNX [1,61] -> [1,14] OK   SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--onnx", type=Path, help="Check a single exported ONNX on CPU")
    mode.add_argument("--registered-task", help="Check that the task plugin registers this task ID")
    args = parser.parse_args()
    if args.onnx is not None:
        check_onnx(args.onnx)
    elif args.registered_task is not None:
        check_registry([args.registered_task])
        print(f"task registered OK: {args.registered_task}")
    else:
        check_training()
