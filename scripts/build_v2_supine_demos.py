"""Generate raw VelStand observations paired with actions from a verified StandUp teacher."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


STAND = "Mjlab-StandUp-Flat-OpenMD-V2"


def recovery_prefix(obs, actions, fallen):
    end = next((i for i, down in enumerate(fallen) if not down), len(fallen))
    if end == 0:
        raise ValueError("Expected a supine initial state")
    return np.asarray(obs[:end], dtype=np.float32), np.asarray(actions[:end], dtype=np.float32)


def build(stand_pt, output):
    import torch
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab_microduck.tasks.distill import fallen_mask_from_obs
    from mjlab_microduck.tasks.velstand_contact_recovery import CONTACT_ROLL_DEG
    from mjlab_microduck.export import ExportConfig, run_export
    from mjlab_microduck.robot.contact_signature import robot_contact_sha256
    from evaluate_v2_behavior import Actor, Evaluator, VELSTAND

    if output.suffix != ".npz":
        raise ValueError("--output must be a .npz path")
    pt_sha = hashlib.sha256(stand_pt.read_bytes()).hexdigest()
    with TemporaryDirectory() as tmp:
        export = run_export(STAND, ExportConfig(
            checkpoint_file=str(stand_pt), device="cpu", num_envs=1,
            onnx_file=str(Path(tmp) / "stand.onnx")))
        actor = Actor(export.onnx_path, STAND)
    from types import SimpleNamespace
    env = Evaluator(SimpleNamespace(task=VELSTAND))
    sim = env.sim
    xml_sha = hashlib.sha256(sim.scene_path.with_name("robot_allcollisions_backlash.xml").read_bytes()).hexdigest()
    if sim.slack_pos is None:
        raise ValueError("Incorrect VelStand student scene or encoder")
    bc = load_rl_cfg(VELSTAND).algorithm.bc_cfg
    angles = (0, *sorted(angle for angle in CONTACT_ROLL_DEG if angle))
    report = dict(teacher_onnx_sha256=actor.sha256, teacher_pt_sha256=pt_sha, mjcf_sha256=xml_sha,
                  robot_contact_sha256=robot_contact_sha256(sim.model),
                  source_task=actor.task, student_task=VELSTAND, angle_deg=list(angles), dt=env.dt,
                  gate_tilt_deg=bc["gate_tilt_deg"], action_scale=sim.action_scale, trials={})
    observations, labels = [], []
    for angle in angles:
        sim.reset(*sim.initial_state("supine", roll_deg=angle))
        obs, actions, fallen = [], [], []
        frames = [env.frame()]
        for _ in range(300):
            observation = sim.observation(np.zeros(13))[None]
            action, = actor.session.run(None, {actor.input.name:observation})
            obs.append(observation[0].copy())
            actions.append(action[0].copy())
            fallen.append(fallen_mask_from_obs(torch.from_numpy(observation), bc["gravity_slice"], bc["gate_tilt_deg"]).item())
            sim.step(action[0])
            frames.append(env.frame())
        score = env.support(frames)
        both_loaded = min(np.mean([f[k] for f in frames[-25:]]) for k in ("left_n","right_n")) > .5
        if not score["stable_at_end"] or not both_loaded:
            raise ValueError(f"Teacher did not recover from {angle} degrees")
        selected, targets = recovery_prefix(obs, actions, fallen)
        report["trials"][angle] = dict(samples=len(selected), final_tilt_deg=score["final_tilt_deg"],
                                       stable_tail_seconds=score["final_continuous_stable_s"])
        observations.append(selected)
        labels.append(targets)
    inputs, targets = np.concatenate(observations), np.concatenate(labels)
    if inputs.shape != (len(targets),61) or targets.shape[1:] != (14,) or not all(np.isfinite(x).all() for x in (inputs, targets)):
        raise ValueError("Invalid imitation pairs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, obs=inputs, actions=targets)
    output.with_suffix(".tmp").replace(output)
    report["samples"] = len(inputs)
    report["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(report, indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stand", type=Path, required=True, help="StandUp teacher PT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.stand, args.output)
