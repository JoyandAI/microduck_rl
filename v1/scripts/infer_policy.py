#!/usr/bin/env python3
"""Run OpenMD V1 ONNX policies in CPU MuJoCo, with an optional viewer."""

import argparse
import csv
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree

IS_WINDOWS = sys.platform == "win32"
if IS_WINDOWS:
    import msvcrt  # Windows console keyboard (termios/tty/select are Unix-only)
else:
    import select
    import termios
    import tty

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from mjlab_microduck import replay_scene, standup_replay


MICRODUCK_XML = replay_scene.resolve_scene()
DEFAULT_POSE = np.fromstring(
    ElementTree.parse(MICRODUCK_XML).find("./keyframe/key[@name='STAND']").get("ctrl"),
    sep=" ", dtype=np.float32,
)
TIMESTEP = 0.005
DECIMATION = 4
CONTROL_DT = TIMESTEP * DECIMATION

BAM_MOTOR_NAME = "hd1910"
BAM_MODEL = "m6"
BAM_KP_FW = 5.0
BAM_VIN_RANGE = (7.1, 7.9)       # regulated 7.5 V rail ±5% (per-env DR in training)
BAM_VIN_DROP_RESISTANCE_RANGE = (0.0, 0.069)  # load-dependent sag V_drop = R * I_bat
BAM_VIN_MIN = 6.5                # floor on effective voltage after sag
BAM_MAX_CURRENT = None            # training runs WITHOUT the firmware current limiter
# Stiff joint-friction constraint, copied from bam.mjlab.BamActuator
# (stiff_frictionloss=True in training): warp has no noslip solver, so BAM
# stiffens frictionloss so a statically-held joint does not creep. Mirrored
# here so CPU and warp apply the same friction budget the same way.
BAM_STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
BAM_STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


def load_bam_model(kp_fw: float, vin: float, max_current):
    """Build the BAM model + voltage-controlled actuator (BAM_MOTOR_NAME/BAM_MODEL)."""
    from bam.model import load_model
    bam_model = load_model(motor_name=BAM_MOTOR_NAME, model=BAM_MODEL)
    bam_model.actuator.kp = kp_fw
    bam_model.actuator.vin = vin
    bam_model.actuator.max_current = max_current if (max_current and max_current > 0) else None
    return bam_model


def load_mujoco_with_bam(xml_path, bam_model, timestep, vin_drop_resistance, vin_min, *, ball=False):
    """Load the scene and hand every non-passive actuator to bam.mujoco.MujocoController.

    Mirrors bam.mjlab.BamActuator.edit_spec (what warp does at training time):
    position actuators -> torque motors with the voltage-bounded forcerange,
    joint damping/frictionloss zeroed (BAM rewrites them every step), stiff
    friction constraint. Armature is set on the dofs by MujocoController.
    Returns (model, data, bam_ctrl, actuator_names).
    """
    kt = bam_model.kt.value
    R = bam_model.R.value
    force_limit = bam_model.actuator.vin * kt / R

    spec = replay_scene.load_spec(Path(xml_path), ball=ball)
    names = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))  # MjsJoint expects a (3,1) array
                joint.frictionloss = 0.0
                joint.solref_friction = BAM_STIFF_SOLREF_FRICTION
                joint.solimp_friction = BAM_STIFF_SOLIMP_FRICTION
                break

    model = spec.compile()
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    bam_ctrl = replay_scene.EncoderController(
        bam_model, names, model, data, vin_drop_resistance=vin_drop_resistance, vin_min=vin_min
    )
    print(f"BAM {BAM_MODEL} actuators on {len(names)} joints: kt={kt:.4f} R={R:.4f} "
          f"vin={bam_model.actuator.vin:.2f}V kp_fw={bam_model.actuator.kp:.0f} "
          f"vin_drop_resistance={vin_drop_resistance} vin_min={vin_min} "
          f"max_current={bam_model.actuator.max_current} forcerange=+/-{force_limit:.3f}Nm "
          f"armature={bam_model.actuator.get_extra_inertia():.2e}")
    return model, data, bam_ctrl, names


# Body pose command constants (must match training constants)
BODY_CMD_MAX_Z = 0.03              # ±30 mm
BODY_CMD_MAX_ANGLE = math.radians(30)  # ±30°

# Ball placement for kick behaviors (must match microduck_ball_kick_env_cfg's
# reset_ball_in_front_of_foot params: ball center in the robot's yaw frame).
BALL_OFFSET_X = 0.09
BALL_OFFSET_ABS_Y = 0.042
BALL_RADIUS = 0.035


class TerminalInput:
    """Single-keypress reader on stdin (background thread), cross-platform.

    Replaces the MuJoCo viewer key_callback: keypresses in the viewer window
    also fire the viewer's built-in visualization shortcuts (frames, labels,
    rendering toggles…), so commands are read from the terminal instead.

    POSIX: cbreak mode via termios (keeps ISIG, so Ctrl+C still works); arrow
    keys arrive as ESC [ A/B/C/D escape sequences and are translated to
    symbolic names ("up"/"down"/"left"/"right").
    Windows: msvcrt.kbhit/getwch polling; arrow keys arrive as a \x00 or \xe0
    prefix followed by H/P/K/M and are translated to the same symbolic names.
    Letters are lowercased on both platforms.

    NOTE (Windows): works in real consoles (cmd / PowerShell / Windows
    Terminal). mintty (Git-Bash's default terminal) does not support
    msvcrt console reads — run the script from a real console.
    """

    _ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}
    _ARROWS_WIN = {"H": "up", "P": "down", "K": "left", "M": "right"}

    def __init__(self):
        self._queue = queue.Queue()
        self.enabled = sys.stdin.isatty()
        self._fd = sys.stdin.fileno() if self.enabled else -1
        self._old_attrs = None
        self._stop = threading.Event()

    def __enter__(self):
        if not self.enabled:
            print("WARNING: stdin is not a TTY — keyboard control disabled")
            return self
        if not IS_WINDOWS:
            self._old_attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        threading.Thread(target=self._reader, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._old_attrs is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)

    def _read1(self, timeout):
        """Read one byte from stdin, or None on timeout. os.read (unbuffered):
        buffered sys.stdin.read would swallow escape-sequence bytes past what
        select reported ready."""
        r, _, _ = select.select([self._fd], [], [], timeout)
        if not r:
            return None
        data = os.read(self._fd, 1)
        return data.decode(errors="ignore") if data else None

    def _reader(self):
        if IS_WINDOWS:
            self._reader_windows()
        else:
            self._reader_posix()

    def _read1_win(self, timeout_s: float):
        """Read one getwch() char, polling kbhit() for up to timeout_s.

        Needed for multi-byte keys: after an arrow prefix (\x00/\xe0), the
        code byte may not be in the buffer yet in the same instant (observed
        in Windows Terminal / ConPTY, where the two bytes arrive as separate
        console records) — a bare kbhit() check right after the prefix
        silently drops the key."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                return msvcrt.getwch()
            time.sleep(0.005)
        return ""

    def _reader_windows(self):
        # Stateful prefix handling: \x00/\xe0 are ALWAYS followed by a code
        # byte, but under ConPTY / Windows Terminal / IME the two bytes can
        # arrive as separate console records with unbounded delay. A
        # timeout-based read then drops the code byte, which leaks through
        # as a plain letter ('H' -> 'h' -> accidental head-mode toggles on
        # every short arrow press). So: after a prefix, interpret the NEXT
        # byte unconditionally as the key code, whenever it arrives.
        pending_prefix = False
        while not self._stop.is_set():
            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            ch = msvcrt.getwch()
            if pending_prefix:
                pending_prefix = False
                name = self._ARROWS_WIN.get(ch)
                if name:
                    self._queue.put(name)
                continue
            if ch in ("\x00", "\xe0"):  # legacy console arrow/function prefix
                pending_prefix = True
                continue
            if ch == "\x1b":  # VT input mode: arrows arrive as ESC [ A/B/C/D
                if self._read1_win(0.2) == "[":
                    final = self._read1_win(0.2)
                    name = self._ARROWS.get(final)
                    if name:
                        self._queue.put(name)
                continue  # bare ESC / unknown sequence: ignore
            if ch == "\r":  # Enter also sends \n on POSIX
                ch = "\n"
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def _reader_posix(self):
        while not self._stop.is_set():
            ch = self._read1(0.1)
            if not ch:
                continue
            if ch == "\x1b":  # possible arrow-key escape sequence
                if self._read1(0.05) == "[":
                    final = self._read1(0.05)
                    name = self._ARROWS.get(final) if final else None
                    if name:
                        self._queue.put(name)
                continue  # bare ESC / unknown sequence: ignore
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def get_keys(self):
        """Drain and return all pending keys (symbolic names / characters)."""
        keys = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys


def load_actor(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class PolicyInference:
    def __init__(
        self, model, data, walking_onnx_path=None, action_scale=None, bam_ctrl=None,
        delay_min_lag=0, delay_max_lag=0, standing_onnx_path=None, switch_threshold=0.05,
        ground_pick_onnx_path=None, ground_pick_period=4., sitstand_onnx_path=None,
        kick_left_onnx_path=None, kick_right_onnx_path=None, roulade_onnx_path=None,
        kick_duration=0.5, roulade_duration=1., standing_session=None, standup_task=False,
        walking_session=None,
    ):
        self.model = model
        self.data = data
        self.bam_ctrl = bam_ctrl
        self.switch_threshold = switch_threshold
        self.sessions = {}
        self.scales = {}
        if walking_session is not None:
            self.sessions["walking"] = walking_session
        if standing_session is not None:
            self.sessions["standing"] = standing_session
        paths = {
            "walking": walking_onnx_path,
            "standing": standing_onnx_path,
            "sitstand": sitstand_onnx_path,
            "ground_pick": ground_pick_onnx_path,
            "kick_left": kick_left_onnx_path,
            "kick_right": kick_right_onnx_path,
            "roulade": roulade_onnx_path,
        }
        for name, path in paths.items():
            if path and name not in self.sessions:
                self.sessions[name] = load_actor(path)
        if not self.sessions.keys() & {"walking", "standing", "sitstand"}:
            raise ValueError("Supply --walking, --standing or --sitstand as the base policy")
        for name, session in self.sessions.items():
            meta = session.get_modelmeta().custom_metadata_map
            if "task_id" in meta:
                replay_scene.resolve_scene(task=meta["task_id"])
            self.default_pose, self.scales[name] = standup_replay.policy_settings(
                model, session, action_scale if standup_task else None
            )
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.head_offset = np.zeros(4, dtype=np.float32)
        self.body_cmd = np.zeros(6, dtype=np.float32)
        self.sit_mode = False
        self.durations = {
            "kick_left": kick_duration, "kick_right": kick_duration,
            "roulade": roulade_duration, "ground_pick": ground_pick_period,
        }
        self.elapsed = 0.
        self.current_policy = self.base_policy()
        if action_scale is not None:
            slot = "walking" if "walking" in self.sessions else self.current_policy
            self.scales[slot] = action_scale

        ids = model.actuator_trnid[:, 0]
        self.joint_qpos_indices = model.jnt_qposadr[ids]
        self.joint_qvel_indices = model.jnt_dofadr[ids]
        self.passive_pos, self.passive_vel = replay_scene.backlash_addresses(model)
        self.last_action = np.zeros(model.nu, dtype=np.float32)
        self.previous_joint_vel = None
        lag = np.random.randint(delay_min_lag, delay_max_lag + 1)
        self.targets = deque(maxlen=lag + 1)
        print(f"OpenMD V1: 61 observations, 14 actions, 50 Hz, delay {lag} frame{'s' if lag != 1 else ''}")
        print(f"Action scales: {self.scales}")

    @property
    def action_scale(self):
        return self.scales[self.current_policy]

    def base_policy(self):
        if "standing" in self.sessions and (
            "walking" not in self.sessions or np.linalg.norm(self.vel_cmd) <= self.switch_threshold
        ):
            return "standing"
        return "walking" if "walking" in self.sessions else "sitstand"

    def set_vel_cmd(self, lin_vel_x=0., lin_vel_y=0., ang_vel_z=0.):
        if self.sit_mode or self.current_policy in self.durations:
            return
        self.vel_cmd[:] = lin_vel_x, lin_vel_y, ang_vel_z
        self.current_policy = self.base_policy()
        print(f"{self.current_policy}: velocity {self.vel_cmd}")

    def toggle_sit(self):
        if "sitstand" not in self.sessions or self.current_policy in self.durations:
            return
        self.vel_cmd.fill(0.)
        self.sit_mode = not self.sit_mode
        self.current_policy = "sitstand"
        print("Sit" if self.sit_mode else "Stand")

    def trigger_behavior(self, name):
        if name not in self.sessions or name not in self.durations:
            raise ValueError(f"Missing --{name.replace('_', '-')} policy")
        if self.sit_mode or self.current_policy in self.durations:
            return
        if name in ("kick_left", "kick_right"):
            root = self.data.joint("trunk_base_freejoint").qpos
            qw, qx, qy, qz = root[3:]
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            y = BALL_OFFSET_ABS_Y if name == "kick_left" else -BALL_OFFSET_ABS_Y
            ball = self.data.joint("ball_free")
            ball.qpos[:] = (
                root[0] + math.cos(yaw) * BALL_OFFSET_X - math.sin(yaw) * y,
                root[1] + math.sin(yaw) * BALL_OFFSET_X + math.cos(yaw) * y,
                BALL_RADIUS, 1., 0., 0., 0.,
            )
            ball.qvel.fill(0.)
            mujoco.mj_forward(self.model, self.data)
        self.current_policy = name
        self.vel_cmd.fill(0.)
        self.elapsed = 0.
        print(f"Running {name} for {self.durations[name]:g} s")

    def trigger_ground_pick(self):
        self.trigger_behavior("ground_pick")

    def update_behavior(self, dt):
        if self.current_policy in self.durations:
            self.elapsed += dt
            if self.elapsed >= self.durations[self.current_policy] - 1e-10:
                self.current_policy = self.base_policy()
                print(f"Returned to {self.current_policy}")

    def get_joint_pos_relative(self):
        pos = self.data.qpos[self.joint_qpos_indices]
        if self.passive_pos is not None:
            pos += self.data.qpos[self.passive_pos]
        return pos.astype(np.float32) - self.default_pose

    def get_joint_vel(self):
        vel = self.data.qvel[self.joint_qvel_indices]
        if self.passive_vel is not None:
            vel += self.data.qvel[self.passive_vel]
        return vel.astype(np.float32)

    def get_observations(self):
        command = np.zeros(13, dtype=np.float32)
        if self.current_policy == "ground_pick":
            angle = math.tau * self.elapsed / self.durations["ground_pick"]
            command[:2] = math.cos(angle), math.sin(angle)
        elif self.current_policy == "sitstand":
            command[0] = float(self.sit_mode)
        elif self.current_policy in ("walking", "standing"):
            if self.current_policy == "walking":
                command[:3] = self.vel_cmd
            command[3:7] = self.head_offset
            command[7:] = self.body_cmd
        return np.concatenate((
            self.data.sensor("imu_ang_vel").data,
            -self.data.body("trunk_base").xmat.reshape(3, 3)[2],
            self.get_joint_pos_relative(),
            self.get_joint_vel() if self.previous_joint_vel is None else self.previous_joint_vel,
            self.last_action, command,
        )).astype(np.float32)

    def infer(self, obs=None):
        if obs is None:
            obs = self.get_observations()
        session = self.sessions[self.current_policy]
        actions, = session.run(None, {session.get_inputs()[0].name: obs.reshape(1, 61)})
        if not np.isfinite(actions).all():
            raise FloatingPointError(f"{self.current_policy}: non-finite policy action")
        self.last_action = actions[0].copy()
        self.previous_joint_vel = self.get_joint_vel()
        return self.last_action

    def apply_action(self, action):
        # Delay position targets so a skill switch cannot rescale buffered actions.
        self.targets.append(self.default_pose + action * self.action_scale)
        self.set_position_targets(self.targets[0])

    def set_position_targets(self, target_positions):
        if self.bam_ctrl is None:
            self.data.ctrl[:] = target_positions
        else:
            self.bam_ctrl.q_target[:] = target_positions


SKILL_KEYS = {"g": "ground_pick", "k": "kick_left", "l": "kick_right", "r": "roulade"}


class Controls:
    def __init__(self, policy):
        self.policy = policy
        self.mode = "velocity"
        self.enabled = True
        self.quit = False

    def handle(self, key):
        p = self.policy
        if key == "q":
            self.quit = True
        elif key == "t":
            self.enabled = not self.enabled
        elif key in SKILL_KEYS:
            name = SKILL_KEYS[key]
            if name in p.sessions:
                p.trigger_behavior(name)
            else:
                print(f"Supply --{name.replace('_', '-')} to enable {name}")
        elif key == "y":
            p.toggle_sit()
        elif key in ("h", "b"):
            mode = "head" if key == "h" else "body"
            self.mode = "velocity" if self.mode == mode else mode
            print(f"Keyboard mode: {self.mode}")
        elif self.mode == "velocity":
            x, y, yaw = p.vel_cmd
            commands = {
                " ": (0., 0., 0.), "up": (.3, y, yaw), "down": (-.3, y, yaw),
                "left": (x, .3, yaw), "right": (x, -.3, yaw),
                "a": (x, y, 1.5), "e": (x, y, -1.5),
                "w": (min(.3, x + .05), y, yaw), "s": (max(-.3, x - .05), y, yaw),
            }
            if key in commands:
                p.set_vel_cmd(*commands[key])
        else:
            head = self.mode == "head"
            cmd = p.head_offset if head else p.body_cmd
            if key == " ":
                cmd.fill(0.)
            for i, keys in enumerate((("z", "s"), ("up", "down"), ("left", "right"), ("a", "e"))):
                if key not in keys:
                    continue
                index = i if head else (5, 2, 4, 3)[i]
                if head:
                    step, limit = .1, (1.1, 1.1, 1.4, .31)[i]
                elif index == 2:
                    step, limit = .01, BODY_CMD_MAX_Z
                else:
                    step, limit = math.radians(10), BODY_CMD_MAX_ANGLE
                delta = step if key == keys[0] else -step
                cmd[index] = np.clip(cmd[index] + delta, -limit, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[standup_replay.TASK_ID],
                        help="Identify an untagged, independent OpenMD StandUp actor")
    parser.add_argument("--start-pose", choices=standup_replay.START_POSES)
    parser.add_argument("--scene", type=Path, help="Override the V1 scene (kicks still attach the ball)")
    parser.add_argument("--walking", type=Path)
    parser.add_argument("--standing", "-s", type=Path)
    parser.add_argument("--sitstand", type=Path, help="Y toggles the commanded sit / stand posture")
    for key, name in SKILL_KEYS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=Path,
                            help=f"{name} policy, press {key.upper()} to activate")
    parser.add_argument("--trigger", choices=SKILL_KEYS.values(), help="Run a skill on the first frame")
    parser.add_argument("--ground-pick-period", type=float, default=4.)
    parser.add_argument("--kick-duration", type=float, default=.5)
    parser.add_argument("--roulade-duration", type=float, default=1.)
    parser.add_argument("--lin-vel-x", type=float, default=0.)
    parser.add_argument("--lin-vel-y", type=float, default=0.)
    parser.add_argument("--ang-vel-z", type=float, default=0.)
    parser.add_argument("--action-scale", type=float,
                        help="Runtime scale for walking or the only base policy")
    parser.add_argument("--switch-threshold", type=float, default=.05)
    parser.add_argument("--delay", type=int, nargs="+", help="Actuator delay at 50 Hz: LAG or MIN MAX")
    parser.add_argument("--new-cmd-obs", action="store_true", help="V1 always uses 61D observations")
    parser.add_argument("--headless-steps", type=int, help="Run N control frames without opening a viewer")
    parser.add_argument("--save-csv", type=Path, help="Write observations and raw actions at 50 Hz")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-bam", action="store_true", help="Preview with XML position actuators")
    parser.add_argument("--vin", type=float, default=7.5)
    parser.add_argument("--vin-drop-resistance", type=float, default=.035)
    parser.add_argument("--kp-fw", type=float, default=BAM_KP_FW)
    parser.add_argument("--current-limit", type=float, help="BAM current limiter in A (off by default)")
    args = parser.parse_args()

    if not (args.walking or args.standing or args.sitstand):
        parser.error("Supply at least one of --walking, --standing or --sitstand")
    if args.headless_steps is not None and args.headless_steps < 1:
        parser.error("--headless-steps must be positive")
    if args.trigger and not getattr(args, args.trigger):
        parser.error(f"--trigger {args.trigger} requires --{args.trigger.replace('_', '-')}")
    if min(args.kick_duration, args.roulade_duration, args.ground_pick_period) <= 0:
        parser.error("Skill duration must be positive")
    if args.action_scale is not None and (not math.isfinite(args.action_scale) or args.action_scale <= 0):
        parser.error("--action-scale must be finite and positive")
    skill = any(getattr(args, name) for name in SKILL_KEYS.values()) or bool(args.sitstand)
    standing_only = bool(args.standing and not args.walking and not skill)
    standing = load_actor(args.standing) if args.standing else None
    walking = load_actor(args.walking) if args.walking else None
    base = standing if standing is not None else walking
    exported = base.get_modelmeta().custom_metadata_map.get("task_id") if base else None
    try:
        standup = standup_replay.select_task(args.task, exported, standing_only)
        scene = replay_scene.resolve_scene(
            args.scene, task=standup_replay.TASK_ID if standup else exported,
            standing=bool(args.standing), skill=skill,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if standup and args.no_bam:
        parser.error("Independent StandUp uses HD-1910 m6 BAM")
    if not standup and args.start_pose:
        parser.error("--start-pose requires independent OpenMD StandUp")
    delay = args.delay or [1]
    if len(delay) > 2 or not 0 <= delay[0] <= delay[-1]:
        parser.error("--delay expects a non-negative LAG or MIN MAX")

    if standup:
        print(f"Task: {standup_replay.TASK_ID}, start pose: {args.start_pose or 'stand'}")
    print(f"Loading MuJoCo model from: {scene}")
    ball = bool(args.kick_left or args.kick_right)
    if args.no_bam:
        model = replay_scene.load_spec(scene, ball=ball).compile()
        model.opt.timestep = TIMESTEP
        data = mujoco.MjData(model)
        ctrl = None
    else:
        bam_model = load_bam_model(args.kp_fw, args.vin, args.current_limit)
        model, data, ctrl, _ = load_mujoco_with_bam(
            scene, bam_model, TIMESTEP, args.vin_drop_resistance or None, BAM_VIN_MIN, ball=ball
        )
    policy = PolicyInference(
        model, data, walking_session=walking, standing_session=standing, standup_task=standup,
        action_scale=args.action_scale, bam_ctrl=ctrl, switch_threshold=args.switch_threshold,
        delay_min_lag=delay[0], delay_max_lag=delay[-1], sitstand_onnx_path=args.sitstand,
        ground_pick_onnx_path=args.ground_pick, ground_pick_period=args.ground_pick_period,
        kick_left_onnx_path=args.kick_left, kick_right_onnx_path=args.kick_right,
        roulade_onnx_path=args.roulade, kick_duration=args.kick_duration,
        roulade_duration=args.roulade_duration,
    )
    standup_replay.set_start_pose(model, data, args.start_pose or "stand")
    if ball:
        # Attaching a free body zero-fills its translation in existing keyframes.
        adr = model.joint("ball_free").qposadr[0]
        data.qpos[adr:adr+7] = model.qpos0[adr:adr+7]
    if ctrl is not None:
        ctrl.reset()
    policy.set_position_targets(policy.default_pose)
    mujoco.mj_forward(model, data)
    policy.set_vel_cmd(args.lin_vel_x, args.lin_vel_y, args.ang_vel_z)
    if args.trigger:
        policy.trigger_behavior(args.trigger)
    controls = Controls(policy)
    with ExitStack() as stack:
        viewer = None
        if args.headless_steps is None:
            print("Terminal: arrows/W/S move, A/E turn, Space reset, H head, B body, Y sit/stand,")
            print("G ground pick, K/L left/right kick, R roll, T hold, Q quit")
            terminal = stack.enter_context(TerminalInput())
            viewer = stack.enter_context(mujoco.viewer.launch_passive(model, data))
            viewer.sync()
        writer = None
        if args.save_csv:
            stream = stack.enter_context(args.save_csv.open("w", newline="", encoding="utf-8"))
            writer = csv.writer(stream)
            writer.writerow(["step", "time", *(f"obs_{i}" for i in range(61)),
                             *(f"action_{i}" for i in range(model.nu))])
        step = 0
        while (viewer.is_running() if viewer is not None else step < args.headless_steps):
            start = time.monotonic()
            if viewer is not None:
                for key in terminal.get_keys():
                    controls.handle(key)
                if controls.quit:
                    break
            obs = policy.get_observations()
            if controls.enabled:
                action = policy.infer(obs)
                policy.apply_action(action)
            else:
                action = policy.last_action
            if writer:
                writer.writerow([step + 1, data.time, *obs, *action])
            if args.debug and step % 50 == 0:
                print(f"{step}: {policy.current_policy} obs={obs} action={action}")
            for _ in range(DECIMATION):
                if ctrl is not None:
                    ctrl.update()
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if not np.isfinite(data.qpos).all():
                raise FloatingPointError(f"Non-finite state on frame {step}")
            if controls.enabled:
                policy.update_behavior(CONTROL_DT)
            step += 1
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0., CONTROL_DT - (time.monotonic() - start)))
        print(f"Completed {step} control steps ({data.time:.2f} s)")


if __name__ == "__main__":
    main()
