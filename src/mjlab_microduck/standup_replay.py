"""Deterministic V2 StandUp evaluation in native CPU MuJoCo with the BAM controller."""

import argparse
from collections import deque
import json
from pathlib import Path
from time import monotonic, sleep

import mujoco
import numpy as np
import onnxruntime as ort

from bam.model import load_model
from bam.mujoco import MujocoController
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.actuator.friction_dr_bam import BacklashEncoderBamActuatorCfg
from mjlab_microduck.robot.openmd_v2_constants import ASSET_DIR
from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS
from mjlab_microduck.robot.ground_contact_pose import POSES, compile_replay_scene, floor_contacts, ground_contact_pose


TASK_ID = "Mjlab-StandUp-Flat-OpenMD-V2"



class NativeStandup:
    def __init__(self, task_id=TASK_ID, *, backlash_encoder=None):
        task = next(task for task in TASKS if task.task_id == task_id)
        cfg = load_env_cfg(task_id, play=True)
        robot = cfg.scene.entities["robot"]
        self.scene_path = ASSET_DIR / f"scene_{task.family.value}.xml"
        self.model = compile_replay_scene(cfg, self.scene_path)
        self.data = mujoco.MjData(self.model)
        self.decimation = cfg.decimation
        self._actor_terms = cfg.observations["actor"].terms
        action_cfg = cfg.actions["joint_pos"]
        self.joints = tuple(action_cfg.actuator_names)
        if not action_cfg.preserve_order or not action_cfg.use_default_offset:
            raise ValueError("Native replay requires preserved action order and default joint offsets")
        self.action_scale = float(action_cfg.scale)
        self.home = np.array([robot.init_state.joint_pos[name] for name in self.joints])
        self.action_bounds = None
        if action_cfg.clip is not None:
            from mjlab_microduck.tasks.openmd_v2_quiet_roulade import TASK_ID as QUIET_ROULADE, neck_action_bounds

            if task_id != QUIET_ROULADE:
                raise ValueError(f"Unsupported action clipping in {task_id}")
            self.action_bounds = neck_action_bounds(self.joints, self.home, self.action_scale, action_cfg.clip)
        servo, = robot.articulation.actuators
        motor = load_model(motor_name=servo.motor_name, model=servo.model)
        motor.actuator.kp = servo.kp_fw
        self.voltage = float(np.mean(servo.vin_range))
        self.resistance = float(np.mean(servo.vin_drop_resistance_range))
        motor.actuator.vin = self.voltage
        self.slack_pos = self.slack_vel = None
        if backlash_encoder is None:
            backlash_encoder = isinstance(servo, BacklashEncoderBamActuatorCfg)
        if backlash_encoder:
            slack = [self.model.joint(f"passive_{name}_backlash").id for name in self.joints]
            self.slack_pos = self.model.jnt_qposadr[slack]
            self.slack_vel = self.model.jnt_dofadr[slack]
        self.controller = MujocoController(motor, self.joints, self.model, self.data,
                                           vin_drop_resistance=self.resistance, vin_min=servo.vin_min,
                                           encoder_offset_qpos=self.slack_pos)
        self.command_delay = servo.delay_min_lag
        self._targets = deque(maxlen=self.command_delay + 1)
        self.previous_action = np.zeros(len(self.joints), dtype=np.float32)
        self._root = self.model.body("trunk_base").id
        self._floor, self._floor_geoms = floor_contacts(self.model)

    def initial_state(self, pose: str, *, supine_roll_deg: float = 0.0,
                      roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Start at STAND joint angles with the first support at ground contact."""
        angle = roll_deg or (supine_roll_deg if pose == "supine" else 0.0)
        qpos = ground_contact_pose(self.model, self._floor, self._floor_geoms, pose, angle)
        return qpos, np.zeros(self.model.nv)

    def reset(self, qpos, qvel, previous_action=None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        for field in (self.model.dof_frictionloss, self.model.dof_damping):
            field[self.controller.dof_indexes] = 0
        self.previous_action[:] = 0 if previous_action is None else self.effective_action(previous_action)
        self._targets.clear()
        self.controller.reset()
        self.controller.model.actuator.duty_cycle = None
        mujoco.mj_forward(self.model, self.data)

    def observation(self, command=None) -> np.ndarray:
        """Nominal actor input, with zero encoder/IMU bias and synchronized sensor readings."""
        d = self.data
        cmd = np.zeros(13) if command is None else np.asarray(command).reshape(13)
        values = {
            "base_ang_vel": d.qvel[3:6],
            "projected_gravity": -d.xmat[self._root].reshape(3, 3)[2],
            "joint_pos": d.qpos[self.controller.qpos_indexes] - self.home,
            "joint_vel": d.qvel[self.controller.dof_indexes],
            "actions": self.previous_action, "command": cmd[:3],
            "head_command": cmd[3:7], "body_command": cmd[7:],
        }
        if self.slack_pos is not None:
            values["joint_pos"] = values["joint_pos"] + d.qpos[self.slack_pos]
            values["joint_vel"] = values["joint_vel"] + d.qvel[self.slack_vel]
        parts = []
        for name, term in self._actor_terms.items():
            value = values[name]
            if term.clip is not None:
                value = np.clip(value, *term.clip)
            if term.scale is not None:
                value = value * term.scale
            parts.append(value)
        return np.concatenate(parts).astype(np.float32)

    def effective_action(self, action) -> np.ndarray:
        action = np.asarray(action).reshape(len(self.joints))
        return np.clip(action, *self.action_bounds) if self.action_bounds is not None else action

    def targets(self, action) -> np.ndarray:
        return self.home + self.effective_action(action) * self.action_scale

    def step(self, action) -> None:
        effective = self.effective_action(action)
        target = self.home + effective * self.action_scale
        self.previous_action[:] = effective
        for _ in range(self.decimation):
            self._targets.append(target)
            self.controller.q_target[:] = self._targets[0]
            self.controller.update()
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all() or any(self.data.warning.number):
            raise FloatingPointError(f"Native MuJoCo warning or nonfinite state at {self.data.time:.3f} s")

    def ground_forces(self) -> dict[str, float]:
        forces = {}
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            if self._floor not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            other = contact.geom2 if contact.geom1 == self._floor else contact.geom1
            name = self.model.geom(other).name
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if wrench[0] > 0:
                forces[name] = forces.get(name, 0.0) + float(wrench[0])
        return forces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--pose", choices=POSES, default="prone")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--viewer", action="store_true", help="Open the native MuJoCo viewer")
    parser.add_argument("--json", type=Path, help="Save per-control-step states and normal contact forces")
    args = parser.parse_args()
    sim = NativeStandup()
    period = sim.decimation * sim.model.opt.timestep
    if not np.isfinite(args.seconds) or args.seconds < period:
        parser.error(f"--seconds must cover at least one control step ({period:g} s)")
    sim.reset(*sim.initial_state(args.pose))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    obs_input, = session.get_inputs()
    action_output, = session.get_outputs()
    if obs_input.shape[-1] != 61 or action_output.shape[-1] != 14:
        raise ValueError("Expected a 61-input/14-output StandUp actor")
    viewer = None
    if args.viewer:
        import mujoco.viewer as mj_viewer
        viewer = mj_viewer.launch_passive(sim.model, sim.data)
    frames = []
    try:
        for _ in range(round(args.seconds / period)):
            start = monotonic()
            obs = sim.observation()
            actions, = session.run([action_output.name], {obs_input.name: obs[None]})
            if not np.isfinite(actions).all():
                raise FloatingPointError("ONNX returned a non-finite action")
            sim.step(actions[0])
            frames.append(dict(t=float(sim.data.time), base_z_m=float(sim.data.qpos[2]),
                               tilt_deg=float(np.degrees(np.arccos(np.clip(-sim.observation()[5], -1, 1)))),
                               normal_force_n=sim.ground_forces()))
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                sleep(max(0, period - (monotonic() - start)))
    finally:
        if viewer is not None:
            viewer.close()
    result = {"task": TASK_ID, "scene": str(sim.scene_path), "pose": args.pose, "resets": 0,
              "policy": str(args.onnx), "vin": sim.voltage, "command_delay_substeps": sim.command_delay,
              "steps": len(frames), "final": frames[-1]}
    print(json.dumps(result, ensure_ascii=False))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({**result, "frames": frames}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
