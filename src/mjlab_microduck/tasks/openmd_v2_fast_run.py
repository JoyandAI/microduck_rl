"""Forward fast gait with contact-timed thigh swing on the V2 flat feet."""

import math

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import mdp
from .microduck_velocity_env_cfg import NUM_STEPS_PER_ENV
from .openmd_env_cfg import make_openmd_velocity_env_cfg


SWING_DURATION = 0.18
SPEED_STAGES = ((0, (.10, .30)), (2000, (.18, .38)),
                (4000, (.28, .44)), (6000, (.38, .48)))


def swing_angles(phase):
    """Forward thigh swing and delayed knee flexion, in anatomical radians."""
    hip = math.radians(-12.) + math.radians(32.) * (1 - torch.cos(math.pi * phase)) / 2
    knee_phase = torch.where(phase <= .65, (phase - .18) / .47, (1 - phase) / .35).clamp(0, 1)
    knee = math.radians(24.) * (1 - torch.cos(math.pi * knee_phase)) / 2
    return hip, knee


def thigh_led_swing(env, asset_cfg):
    air = env.scene["feet_ground_contact"].data.current_air_time
    relative = mdp.joint_pos_rel_backlash(env, biased=True, asset_cfg=asset_cfg)
    hip, knee = swing_angles((air / SWING_DURATION).clamp(0, 1))
    # Left and right pitch servos use mirrored signs in the V2 control frame.
    hip_error = torch.stack((-relative[:, 0], relative[:, 1]), dim=1) - hip
    knee_error = torch.stack((relative[:, 2], -relative[:, 3]), dim=1) - knee
    match = torch.exp(-(hip_error.square() + knee_error.square()) / math.radians(16.) ** 2)
    supported_swing = (air > 0) & (air <= SWING_DURATION) & (air.flip((1,)) == 0)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command("twist")[:, 0]
    progress = (vx / cmd.clamp_min(.10)).clamp(0, 1) * (cmd >= .10)
    return (match * supported_swing).sum(dim=1) * progress


def make_fast_run_env_cfg(play=False):
    cfg = make_openmd_velocity_env_cfg(play=play)
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = SPEED_STAGES[-1 if play else 0][1]
    command.ranges.lin_vel_y = (-.015, .015)
    command.ranges.ang_vel_z = (-.05, .05)
    command.rel_turn_in_place_envs = 0.
    command.rel_forward_envs = 0.
    cfg.curriculum.pop("turn_first", None)
    if not play:
        cfg.curriculum["fast_run_speed"] = CurriculumTermCfg(
            func=mdp.velocity_command_range_curriculum,
            params={"command_name": "twist", "stages": [
                {"step": it * NUM_STEPS_PER_ENV, "lin_vel_x": span,
                 "lin_vel_y": command.ranges.lin_vel_y, "ang_vel_z": command.ranges.ang_vel_z}
                for it, span in SPEED_STAGES
            ]},
        )
    cfg.rewards["track_linear_velocity"].weight = 4.
    cfg.rewards["track_linear_velocity"].params["std"] = .18
    cfg.rewards["air_time"].weight = 1.
    cfg.rewards["air_time"].params.update(threshold_min=.08, threshold_max=.20)
    cfg.rewards["flight"] = RewardTermCfg(
        func=mdp.flight_penalty, weight=1., params={"sensor_name": "feet_ground_contact", "grace_steps": 2},
    )
    cfg.rewards["thigh_led_swing"] = RewardTermCfg(
        func=thigh_led_swing, weight=2.,
        params={"asset_cfg": SceneEntityCfg("robot", preserve_order=True,
            joint_names=("left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee"))},
    )
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(55)
    return cfg
