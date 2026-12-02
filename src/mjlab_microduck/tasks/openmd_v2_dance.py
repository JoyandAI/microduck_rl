"""Four-second, double-support dance for the flat-foot V2."""

import math

import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .openmd_env_cfg import make_openmd_ground_pick_env_cfg


class RhythmTracking:
    def __init__(self, cfg, env):
        self.amplitude = torch.deg2rad(torch.tensor(cfg.params["amplitude_deg"], device=env.device))

    def __call__(self, env, asset_cfg, amplitude_deg, squared, width_deg):
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.joint_ids
        swing = env.command_manager.get_command("twist")[:, 1:2]
        target = (swing.square() if squared else swing) * self.amplitude
        error = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids] - target) / math.radians(width_deg)
        return torch.exp(-error.square().mean(dim=1))


def stationary_speed_cost(env):
    velocity = env.scene["robot"].data.root_link_lin_vel_b
    return velocity[:, :2].square().sum(dim=1)


def make_dance_env_cfg(play=False):
    cfg = make_openmd_ground_pick_env_cfg(play=play)
    for name in ("mouth_ground_proximity", "mouth_perpendicular_to_ground", "ground_pick_return_pose_legs",
                 "ground_pick_return_pose_neck", "return_upright", "neck_vel_descent", "mouth_payload_force"):
        del cfg.rewards[name]
    del cfg.events["sample_mouth_payload"]
    cfg.commands["twist"].period = 4.0
    cfg.commands["twist"].randomize_phase = not play
    cfg.episode_length_s = 12.0
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(35)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["stationary_speed"] = RewardTermCfg(func=stationary_speed_cost, weight=-5.0)
    for name, joints, amplitudes, squared, width, weight in (
        ("head_sway", ("head_yaw", "head_roll"), (12., 4.), False, 4., 5.),
        ("knee_pulse", ("left_knee", "right_knee"), (6., -6.), True, 3., 4.),
        ("level_feet", ("left_hip_pitch", "left_ankle", "right_hip_pitch", "right_ankle"),
         (-3., -3., 3., 3.), True, 4., 2.),
        ("stand_posture", ("left_hip_roll", "right_hip_roll", "left_hip_yaw", "right_hip_yaw",
                           "head_pitch", "neck_pitch"), (0.,) * 6, False, 7., 2.),
    ):
        cfg.rewards[name] = RewardTermCfg(func=RhythmTracking, weight=weight, params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=joints, preserve_order=True),
            "amplitude_deg": amplitudes, "squared": squared, "width_deg": width,
        })
    return cfg
