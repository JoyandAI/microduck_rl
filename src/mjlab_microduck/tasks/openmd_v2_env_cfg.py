"""Bind the flat-foot and roller training recipes to V2 hardware."""

import os
from copy import deepcopy
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.robot.openmd_v2_constants import V2Family, V2Model, model_data, robot_cfg
from mjlab_microduck.robot.toe_contact import FEET, PLATES, ROLLER_FEET
from mjlab_microduck.tasks import openmd_env_cfg as flat
from mjlab_microduck.tasks.openmd_v2_dance import make_dance_env_cfg
from mjlab_microduck.tasks.openmd_v2_fast_run import make_fast_run_env_cfg
from mjlab_microduck.tasks.openmd_v2_quiet_roulade import TASK_ID as QUIET_ROULADE_TASK, make_quiet_roulade_env_cfg
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_standup_env_cfg import SIT_Z, STAND_Z
from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
    MicroduckRollersRlCfg, make_microduck_velocity_rollers_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_swizzle_env_cfg import (
    MicroduckSwizzleRlCfg, make_microduck_velocity_swizzle_env_cfg,
)
from mjlab_microduck.tasks.microduck_roller_crouch_env_cfg import MicroduckRollerCrouchRlCfg
from mjlab_microduck.tasks.microduck_roller_standup_env_cfg import MicroduckRollerStandUpRlCfg
from mjlab_microduck.tasks.microduck_spin_env_cfg import MicroduckSpinRlCfg
from mjlab_microduck.tasks.openmd_v2_roller_skills import roller_crouch, roller_spin, roller_standup


_HEAD = ("neck", "neck_pitch", "yaw_roll_motion", "bottom_head_shell", "jaw_link")


def _set_roulade_head(env, env_ids, top_axis) -> None:
    del env_ids
    env._roulade_head_body_name = "bottom_head_shell"
    env._roulade_head_top_axis = top_axis


def _set_posture_geometry(cfg: ManagerBasedRlEnvCfg, data: V2Model, task: str) -> None:
    stand, sit = data.stand.root[2], data.sit.root[2]
    stand_shift, sit_shift = stand - STAND_Z, sit - SIT_Z
    if task.startswith("SitStand"):
        cfg.commands["twist"].stand_z = stand
        cfg.commands["twist"].sit_z = sit

    for term in cfg.rewards.values():
        params = term.params
        for key, height in (("stand_z", stand), ("sit_z", sit)):
            if key in params:
                params[key] = height
        if "sit_overrides" in params:
            params["sit_overrides"] = {i: data.sit.ctrl[i] for i in params["sit_overrides"]}
        if task.startswith(("StandUp", "BallKick", "Roulade", "SitStand")):
            for key in ("target_height", "max_height", "nominal_height",
                        "height_high", "gate_height_low", "gate_height_high"):
                if key in params:
                    params[key] += stand_shift
            if "height_low" in params:
                params["height_low"] += sit_shift if params["height_low"] <= SIT_Z else stand_shift

    ground = cfg.events.get("set_ground_state")
    reset_poses = []
    if ground is not None:
        reset_poses.append(ground.params)
    prone = cfg.events.get("random_prone_init")
    if prone and "sit_params" in prone.params:
        reset_poses.append(prone.params["sit_params"])
    for p in reset_poses:
        for pose, shift in (("standing", stand_shift), ("sitting", sit_shift)):
            for end in ("min", "max"):
                key = f"{pose}_z_{end}"
                if key in p:
                    p[key] += shift
        if p.get("sitting_joint_overrides"):
            p["sitting_joint_overrides"] = {i: data.sit.ctrl[i] for i in p["sitting_joint_overrides"]}


@dataclass(frozen=True)
class Task:
    name: str
    family: V2Family
    recipe: Callable[[bool], ManagerBasedRlEnvCfg]
    ppo: RslRlOnPolicyRunnerCfg
    head_foot_geoms: tuple[str, ...] = ()
    head_trunk_contacts: bool = False

    @property
    def task_id(self) -> str:
        return f"Mjlab-{self.name}-OpenMD-V2"

    @property
    def has_head_foot_contacts(self) -> bool:
        return bool(self.head_foot_geoms)

    def env_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        cfg = deepcopy(self.recipe(play))
        data = model_data(self.family)
        robot = robot_cfg(self.family)
        robot.spec_fn = partial(self.family.load_spec, head_foot_geoms=self.head_foot_geoms,
                                head_trunk_contacts=self.head_trunk_contacts)
        if self.family.backlash:
            cfg = make_backlash_variant(cfg, robot)
        else:
            cfg.scene.entities["robot"] = robot
        cfg.actions["joint_pos"].actuator_names = data.joints
        cfg.actions["joint_pos"].preserve_order = True
        # MJLab adds this clearance to the generated ground-tangent STAND position.
        cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
        if "randomize_head_com" in cfg.events:
            cfg.events["randomize_head_com"].params["asset_cfg"].body_names = _HEAD
        for sensor in cfg.scene.sensors:
            if sensor.name == "head_ground_contact":
                if self.name.startswith("VelStand"):
                    sensor.primary.pattern = "^(" + "|".join(_HEAD) + ")$"
                else:
                    # SitStand and Roulade read slot zero. The shell subtree includes its jaw.
                    sensor.primary.mode = "subtree"
                    sensor.primary.pattern = "^bottom_head_shell$"
            if self.family.rollers and sensor.name == "feet_ground_contact":
                sensor.primary.pattern = "^(foot_left_link|foot_right_link)$"
        if self.family.rollers:
            if "wheel_speed" in cfg.rewards:
                cfg.rewards["wheel_speed"].params["wheel_radius"], = data.numeric["openmd_v2_wheel_radius"]
            if self.family.backlash:
                cfg.rewards["hip_roll_neutral"].params["asset_cfg"].joint_names = ("left_hip_roll", "right_hip_roll")
        if self.name.startswith("Roulade"):
            event = cfg.events["openmd_roulade_head"]
            event.func = _set_roulade_head
            event.params = {"top_axis": data.numeric["openmd_v2_head_up_axis"]}
        if self.name.startswith("GroundPick"):
            cfg.rewards["mouth_payload_force"].params["asset_cfg"].body_names = ("jaw_link",)
        if self.name.startswith("BallKick"):
            side = "right" if self.name.endswith("Right") else "left"
            toe_x, center_y = data.numeric[f"openmd_v2_{side}_toe_xy"]
            ball = cfg.events["reset_ball"].params
            # Retain the ball recipe's minimum 6 mm clearance at the nearest random spawn.
            ball["offset"] = (toe_x + ball["ball_radius"] + ball["noise_xy"] + 0.006, center_y)
        if self.family != V2Family.ROLLER_STAND:
            _set_posture_geometry(cfg, data, self.name)
        if self.name == "StandUp-Flat-Cold":
            cfg.curriculum["arrival_damping_weight"].params["weight_stages"][-1]["weight"] = -.065
            cfg.curriculum["com_range"].params["range_stages"][-1]["range"] = .010
        return cfg

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        name = "openmd_v2_" + self.name.lower().replace("-", "_")
        cfg = replace(self.ppo, experiment_name=name, run_name=name)
        if self.name.startswith("VelStand") and cfg.algorithm.bc_cfg:
            walk = os.getenv("OPENMD_V2_WALK_TEACHER")
            stand = os.getenv("OPENMD_V2_STAND_TEACHER")
            if bool(walk) != bool(stand):
                raise ValueError("Set both OPENMD_V2_WALK_TEACHER and OPENMD_V2_STAND_TEACHER")
            bc = {**cfg.algorithm.bc_cfg, "checkpoint_path": stand or "models/trained/OpenMD_V2/teachers/standup.pt",
                  "anchor_checkpoint_path": walk or "models/trained/OpenMD_V2/teachers/walk.pt",
                  "wandb_run_path": None, "anchor_wandb_run_path": None,
                  "checkpoint_name": None, "anchor_checkpoint_name": None, "anchor_yaw_remap": None}
            cfg.algorithm = replace(cfg.algorithm, bc_cfg=bc)
        return cfg


TASKS = (
    Task("Velocity-Flat", V2Family.WALK, flat.make_openmd_velocity_env_cfg, flat.OpenMDWalkRlCfg),
    Task("Velocity-Flat-Backlash", V2Family.WALK_BACKLASH, flat.make_openmd_velocity_env_cfg, flat.OpenMDWalkRlCfg),
    Task("FastRun-Flat", V2Family.ALL_BACKLASH, make_fast_run_env_cfg, replace(flat.OpenMDWalkRlCfg, max_iterations=8000)),
    Task("StandUp-Flat", V2Family.STAND, flat.make_openmd_standup_env_cfg, flat.OpenMDStandRlCfg,
         head_foot_geoms=FEET + PLATES),
    Task("StandUp-Flat-Cold", V2Family.STAND, flat.make_openmd_standup_env_cfg, flat.OpenMDStandRlCfg,
         head_foot_geoms=FEET + PLATES),
    Task("SitStand-Flat", V2Family.STAND, flat.make_openmd_sitstand_env_cfg, flat.OpenMDSitStandRlCfg),
    Task("VelStand-Flat", V2Family.ALL, flat.make_openmd_velstand_env_cfg, flat.OpenMDVelStandRlCfg,
         head_foot_geoms=FEET + PLATES, head_trunk_contacts=True),
    Task("VelStand-Flat-Backlash", V2Family.ALL_BACKLASH, flat.make_openmd_velstand_env_cfg, flat.OpenMDVelStandRlCfg,
         head_foot_geoms=FEET + PLATES, head_trunk_contacts=True),
    Task("Roulade-Flat", V2Family.STAND, flat.make_openmd_roulade_env_cfg, flat.OpenMDRouladeRlCfg,
         head_foot_geoms=FEET + PLATES),
    Task("Roulade-QuietHead-Flat", V2Family.STAND, make_quiet_roulade_env_cfg,
         replace(flat.OpenMDRouladeRlCfg, max_iterations=10000), head_foot_geoms=FEET + PLATES),
    Task("GroundPick-Flat", V2Family.STAND, flat.make_openmd_ground_pick_env_cfg, flat.OpenMDGroundPickRlCfg),
    Task("Dance-Flat", V2Family.STAND, make_dance_env_cfg, replace(flat.OpenMDGroundPickRlCfg, max_iterations=10000)),
    Task("BallKick-Flat-Right", V2Family.STAND, partial(flat.make_openmd_ball_kick_env_cfg, kick_foot="right"), flat.OpenMDBallKickRlCfg),
    Task("BallKick-Flat-Left", V2Family.STAND, partial(flat.make_openmd_ball_kick_env_cfg, kick_foot="left"), flat.OpenMDBallKickLeftRlCfg),
    Task("Velocity-Flat-Rollers", V2Family.ROLLER, make_microduck_velocity_rollers_env_cfg, MicroduckRollersRlCfg),
    Task("Velocity-Flat-Backlash-Rollers", V2Family.ROLLER_BACKLASH, make_microduck_velocity_rollers_env_cfg, MicroduckRollersRlCfg),
    Task("Velocity-Swizzle-Rollers", V2Family.ROLLER, make_microduck_velocity_swizzle_env_cfg, MicroduckSwizzleRlCfg),
    Task("RollerCrouch-Flat", V2Family.ROLLER, roller_crouch, MicroduckRollerCrouchRlCfg),
    Task("RollerSpin-Flat", V2Family.ROLLER, roller_spin, MicroduckSpinRlCfg),
    Task("RollerStandUp-Flat", V2Family.ROLLER_STAND, roller_standup, MicroduckRollerStandUpRlCfg,
         head_foot_geoms=ROLLER_FEET),
)


def register_v2_tasks(runner_cls) -> None:
    from .ground_pick_runner import GroundPickRunner
    from .quiet_roulade_runner import QuietRouladeRunner

    runners = {"Mjlab-GroundPick-Flat-OpenMD-V2": GroundPickRunner, QUIET_ROULADE_TASK: QuietRouladeRunner}
    for task in TASKS:
        register_mjlab_task(task_id=task.task_id, env_cfg=task.env_cfg(play=False),
                            play_env_cfg=task.env_cfg(play=True), rl_cfg=task.rl_cfg(),
                            runner_cls=runners.get(task.task_id, runner_cls))
