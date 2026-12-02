"""Geometry-dependent targets for the V2 four-wheel skills."""

from math import pi

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.robot.openmd_v2_constants import V2Family, model_data
from mjlab_microduck.tasks.microduck_roller_crouch_env_cfg import make_microduck_roller_crouch_env_cfg
from mjlab_microduck.tasks.microduck_roller_standup_env_cfg import make_microduck_roller_standup_env_cfg
from mjlab_microduck.tasks.microduck_spin_env_cfg import make_microduck_spin_env_cfg


def roller_crouch(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_roller_crouch_env_cfg(play)
    data = model_data(V2Family.ROLLER)
    stand = dict(zip(data.joints, data.stand.ctrl, strict=True))
    crouch = dict(stand)
    # Hip and ankle flexion sum to knee flexion to keep both skates level.
    for side, sign in (("left", 1), ("right", -1)):
        for joint, bend in (("hip_pitch", .44), ("knee", 1.10), ("ankle", .66)):
            crouch[f"{side}_{joint}"] += sign * bend
    for name in ("crouch_glide_pose", "crouch_glide_pose_l1"):
        cfg.rewards[name].params.update(stand_pose=stand, crouch_pose=crouch)
    return cfg


def roller_spin(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_spin_env_cfg(play)
    data = model_data(V2Family.ROLLER)
    radius, = data.numeric["openmd_v2_wheel_radius"]
    track = data.numeric["openmd_v2_left_toe_xy"][1] - data.numeric["openmd_v2_right_toe_xy"][1]
    term = cfg.rewards["spin_wheel_differential"].params
    term["omega_scale"] = term["rate_max"] * track / radius
    return cfg


def roller_standup(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_roller_standup_env_cfg(play)
    family = V2Family.ROLLER_STAND
    data = model_data(family)
    stand_z = data.stand.root[2]
    prone_z, roll_envelope_z = data.numeric["openmd_v2_fallen_heights"]
    legs = [i for i, name in enumerate(data.joints) if name.startswith(("left_", "right_"))]
    for term in cfg.rewards.values():
        params = term.params
        if "joint_indices" in params:
            params["joint_indices"] = legs
        if "target_height" in params:
            params["target_height"] = stand_z
        if "max_height" in params:
            params["max_height"] = stand_z + .010
        if "height_high" in params:
            params.update(height_high=stand_z, height_low=prone_z)
    clearance = roll_envelope_z + .002
    cfg.events["set_ground_state"].params.update(
        prone_z_min=clearance, prone_z_max=clearance + .012,
        standing_z_min=stand_z + .001, standing_z_max=stand_z + .011,
        face_up_roll_max=pi / 2)
    return cfg
