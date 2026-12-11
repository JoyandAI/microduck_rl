"""Nominal CPU MuJoCo evaluation of exported V2 recovery and ground-pick policies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.robot.contact_signature import robot_contact_sha256
from mjlab_microduck.standup_replay import NativeStandup

from compare_v2_standup_replay import geoms_on_assembly, outcome


VELSTAND = "Mjlab-VelStand-Flat-Backlash-OpenMD-V2"
PICK = "Mjlab-GroundPick-Flat-OpenMD-V2"
WALK = "Mjlab-Velocity-Flat-Backlash-OpenMD-V2"


class Actor:
    def __init__(self, path, task):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.task = self.session.get_modelmeta().custom_metadata_map.get("task_id")
        if self.task != task:
            raise ValueError(f"Expected {task} in {path}, got {self.task}")
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.input, = self.session.get_inputs()
        output, = self.session.get_outputs()
        if (self.input.shape[-1], output.shape[-1]) != (61, 14):
            raise ValueError(f"Expected 61 observations and 14 actions in {path}")

    def step(self, sim, cmd):
        action, = self.session.run(None, {self.input.name: sim.observation(cmd)[None]})
        if not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite policy output")
        sim.step(action[0])


class Evaluator:
    def __init__(self, actor):
        self.actor = actor
        self.sim = NativeStandup(actor.task)
        model = self.sim.model
        self.dt = model.opt.timestep * self.sim.decimation
        if not np.isclose(self.dt, .02):
            raise ValueError("Benchmark assumes 50 Hz policy updates")
        self.names = [model.geom(g).name for g in self.sim._floor_geoms]
        self.feet = geoms_on_assembly(model, self.names, ("foot_left_link", "foot_right_link"))
        self.head = geoms_on_assembly(model, self.names, ("bottom_head_shell", "jaw_link"))
        self.home_z = float(model.key("STAND").qpos[2])

    def frame(self):
        d = self.sim.data
        rotation = d.xmat[self.sim._root].reshape(3, 3)
        forces = self.sim.ground_forces()
        return dict(q=d.qpos.copy(), forces=[forces.get(n, 0.) for n in self.names],
                    height_m=float(d.qpos[2]), tilt_deg=float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))),
                    vx=float(rotation[:, 0] @ d.qvel[:3]), head_n=sum(forces.get(n, 0.) for n in self.head),
                    left_n=forces.get("left_foot_collision", 0.), right_n=forces.get("right_foot_collision", 0.))

    def support(self, rows):
        return outcome(np.stack([r["q"] for r in rows]), np.stack([r["forces"] for r in rows]),
                       self.names, self.home_z, self.dt, self.head, self.feet)

    def recovery(self):
        sim = self.sim
        cmd = np.zeros(13)
        results = {}
        for pose in ("supine", "prone"):
            for angle in (0, -20, -10, -5, -1, 1, 5, 10, 20):
                sim.reset(*sim.initial_state(pose, roll_deg=angle))
                frames = [self.frame()]
                for _ in range(300):
                    self.actor.step(sim, cmd)
                    frames.append(self.frame())
                results[f"{pose}_{angle}"] = self.support(frames)
        sim.reset(*sim.initial_state("stand"))
        frames = []
        for i in range(850):
            cmd[0] = .2 if 50 <= i < 250 or i >= 650 else 0.
            sim.data.xfrc_applied[sim._root, 0] = 12. if 350 <= i < 358 else 0.
            self.actor.step(sim, cmd)
            frames.append(self.frame())
        walking = dict(before_mps=float(np.mean([r["vx"] for r in frames[200:250]])),
                       released_mps=float(np.mean([r["vx"] for r in frames[300:350]])),
                       after_mps=float(np.mean([r["vx"] for r in frames[800:850]])),
                       peak_push_tilt_deg=max(r["tilt_deg"] for r in frames[350:650]),
                       released=self.support(frames[300:350]), recovered=self.support(frames[350:650]))
        return dict(seconds_per_pose=6, stable_poses=sum(r["stable_at_end"] for r in results.values()),
                    poses=results, walk_release_push_walk=walking)

    def ground_pick(self, walk):
        sim = self.sim
        period = load_env_cfg(PICK, play=True).commands["twist"].period
        tip = sim.model.site("mouth_tip").id
        results = {}
        for cutoff in (1., .7):
            sim.reset(*sim.initial_state("stand"))
            phases = {"pick": [], "hold": [], "walk": []}
            for phase, cmd in ground_pick_program(period, cutoff, self.dt):
                (self.actor if phase == "pick" else walk).step(sim, cmd)
                row = self.frame()
                row["mouth_mm"] = float(sim.data.site_xpos[tip, 2] * 1000)
                row["down_error_deg"] = float(np.degrees(np.arccos(np.clip(-sim.data.site_xmat[tip, 6], -1, 1))))
                phases[phase].append(row)
            low = min(phases["pick"], key=lambda r: r["mouth_mm"])
            end = phases["pick"][-1]
            head_peak = max(r["head_n"] for r in phases["pick"])
            results[str(cutoff)] = dict(lowest={k:low[k] for k in ("mouth_mm","down_error_deg","left_n","right_n")},
                                        handoff={k:end[k] for k in ("height_m","tilt_deg","left_n","right_n")},
                                        head_peak_n=head_peak, approach_and_return_pass=pick_verdict(low,end,self.home_z,head_peak))
            if phases["hold"]:
                results[str(cutoff)].update(zero_command_walk=self.support(phases["hold"]),
                    commanded_walk_mean_mps=float(np.mean([r["vx"] for r in phases["walk"][-50:]])),
                    commanded_walk_final_tilt_deg=phases["walk"][-1]["tilt_deg"])
        return dict(period_s=period, walk_sha256=walk.sha256, cycles=results)


def ground_pick_program(period, cutoff, dt):
    for i in range(round(period * cutoff / dt)):
        cmd = np.zeros(13)
        phase = 2 * np.pi * i * dt / period
        cmd[:2] = np.cos(phase), np.sin(phase)
        yield "pick", cmd
    if cutoff < 1.:
        for phase, seconds, vx in (("hold", 1., 0.), ("walk", 2., .2)):
            cmd = np.zeros(13)
            cmd[0] = vx
            for _ in range(round(seconds / dt)):
                yield phase, cmd


def pick_verdict(low, end, home_z, head_peak):
    return (0. <= low["mouth_mm"] <= 20. and low["down_error_deg"] <= 20.
            and min(low["left_n"], low["right_n"], end["left_n"], end["right_n"]) > .5
            and abs(end["height_m"] - home_z) <= .015 and end["tilt_deg"] <= 10. and head_peak <= .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=("velstand", "ground-pick"))
    parser.add_argument("policy", type=Path)
    parser.add_argument("--walk", type=Path, help="V2 Walk ONNX used for the 0.7-phase handoff")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.skill == "ground-pick") != bool(args.walk):
        parser.error("--walk is required for ground-pick only")
    actor = Actor(args.policy, PICK if args.walk else VELSTAND)
    evaluation = Evaluator(actor)
    result = evaluation.ground_pick(Actor(args.walk, WALK)) if args.walk else evaluation.recovery()
    result.update(task=actor.task, sha256=actor.sha256, scene=str(evaluation.sim.scene_path),
                  robot_contact_sha256=robot_contact_sha256(evaluation.sim.model),
                  action_scale=evaluation.sim.action_scale, dt=evaluation.dt)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
