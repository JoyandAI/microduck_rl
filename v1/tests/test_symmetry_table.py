from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from mjlab_microduck.tasks.symmetry import (
    SYMMETRY_CFG,
    _JOINT_PERM,
    _JOINT_SIGN,
    _OBS_PERM,
    _OBS_SIGN,
    microduck_vel_symmetry,
)

HOME = [
    0.0, -0.0873, -0.4579, 0.0, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0, -0.4530,
]

BLOCKS = {
    "base_ang_vel": (0, 3),
    "projected_gravity": (3, 6),
    "joint_pos": (6, 20),
    "joint_vel": (20, 34),
    "actions": (34, 48),
    "twist": (48, 51),
    "head_command": (51, 55),
    "body_command": (55, 61),
}


def test_tables_are_the_right_shape_and_a_valid_permutation():
    assert len(_OBS_PERM) == 61
    assert len(_OBS_SIGN) == 61
    assert sorted(_OBS_PERM) == list(range(61)), "not a permutation of 0..60"
    assert len(_JOINT_PERM) == 14
    assert sorted(_JOINT_PERM) == list(range(14))
    assert len(_JOINT_SIGN) == 14


def test_permutation_is_an_involution():
    p = torch.tensor(_OBS_PERM)
    assert torch.equal(p[p], torch.arange(61)), "obs permutation is not self-inverse"
    jp = torch.tensor(_JOINT_PERM)
    assert torch.equal(jp[jp], torch.arange(14)), "joint permutation is not self-inverse"


def test_sign_vector_is_consistent_with_the_permutation():
    s = torch.tensor(_OBS_SIGN)
    p = torch.tensor(_OBS_PERM)
    twice = s[p] * s

    assert torch.all(twice == 1.0), twice.nonzero().flatten().tolist()


def test_joint_perm_and_sign_compose_to_the_identity_on_a_mirror_symmetric_pose():
    perm = torch.tensor(_JOINT_PERM)
    sign = torch.tensor(_JOINT_SIGN)
    home = torch.tensor(HOME)
    assert torch.allclose(home[perm] * sign, home, atol=1e-9), (home[perm] * sign - home)


def test_joint_block_order_matches_the_real_model():
    from mjlab_microduck.robot.openmd_constants import get_openmd_walk_spec

    model = get_openmd_walk_spec().compile()
    order = [model.joint(j).name for j in model.actuator_trnid[:, 0]]
    assert len(order) == 14, order
    assert order[:5] == ["left_hip_yaw", "left_hip_roll", "left_hip_pitch",
                         "left_knee", "left_ankle"], order[:5]
    assert order[5:9] == ["neck_pitch", "head_pitch", "head_yaw", "head_roll"], order[5:9]
    assert order[9:] == ["right_hip_yaw", "right_hip_roll", "right_hip_pitch",
                         "right_knee", "right_ankle"], order[9:]

    for i in range(5):
        assert _JOINT_PERM[i] == 9 + i
        assert _JOINT_PERM[9 + i] == i
    for i in range(5, 9):
        assert _JOINT_PERM[i] == i


def test_obs_blocks_match_the_declared_61d_layout():
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Velocity-Flat-OpenMD", play=True)
    terms = cfg.observations["actor"].terms
    order = list(terms)
    expect = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
              "actions", "command", "head_command", "body_command"]
    assert order == expect, order

    off = 0
    for name in expect:
        key = "twist" if name == "command" else name
        lo, hi = BLOCKS[key]
        assert lo == off, (name, lo, off)
        off = hi
    assert off == 61


def _make_obs(n=3):
    zeros3 = torch.zeros(n, 3)
    home = torch.tensor(HOME).repeat(n, 1)
    z = torch.zeros(n, 14)
    actor = torch.cat([zeros3,
                       torch.tensor([0.0, 0.0, -1.0]).repeat(n, 1),
                       home, z, z,
                       zeros3,
                       torch.zeros(n, 4),
                       torch.zeros(n, 6)],
                      dim=-1)
    assert actor.shape == (n, 61)
    return actor


def test_mirroring_a_self_symmetric_state_is_the_identity():
    actor = _make_obs()
    obs = TensorDict({"actor": actor, "critic": actor.clone()}, batch_size=[actor.shape[0]])
    aug, _ = microduck_vel_symmetry(None, obs, None)
    mirrored = aug["actor"][actor.shape[0]:]
    assert torch.allclose(mirrored, actor, atol=1e-6), (mirrored - actor).abs().max()


def test_mirroring_negates_exactly_the_documented_command_entries():
    actor = _make_obs(1)
    actor[0, 48:51] = torch.tensor([1.0, 2.0, 3.0])
    actor[0, 51:55] = torch.tensor([4.0, 5.0, 6.0, 7.0])
    actor[0, 55:61] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    obs = TensorDict({"actor": actor, "critic": actor.clone()}, batch_size=[1])
    aug, _ = microduck_vel_symmetry(None, obs, None)
    m = aug["actor"][1]

    assert m[48].item() == 1.0 and m[49].item() == -2.0 and m[50].item() == -3.0

    assert m[51].item() == 4.0 and m[52].item() == 5.0
    assert m[53].item() == -6.0 and m[54].item() == -7.0

    assert m[55].item() == 1.0 and m[56].item() == -2.0 and m[57].item() == 3.0
    assert m[58].item() == -4.0 and m[59].item() == 5.0 and m[60].item() == -6.0


def test_mirroring_negates_body_roll_and_yaw_angular_velocity_only():
    actor = _make_obs(1)
    actor[0, 0:3] = torch.tensor([1.0, 2.0, 3.0])
    obs = TensorDict({"actor": actor, "critic": actor.clone()}, batch_size=[1])
    aug, _ = microduck_vel_symmetry(None, obs, None)
    m = aug["actor"][1]
    assert m[0].item() == -1.0 and m[1].item() == 2.0 and m[2].item() == -3.0


def test_mirroring_gravity_negates_only_the_lateral_component():
    actor = _make_obs(1)
    actor[0, 3:6] = torch.tensor([0.1, 0.2, -0.9])
    obs = TensorDict({"actor": actor, "critic": actor.clone()}, batch_size=[1])
    aug, _ = microduck_vel_symmetry(None, obs, None)
    m = aug["actor"][1]
    assert m[3].item() == pytest.approx(0.1) and m[4].item() == pytest.approx(-0.2)
    assert m[5].item() == pytest.approx(-0.9)


def test_mirroring_actions_swaps_the_legs_and_negates_every_leg_joint():
    a = torch.arange(14, dtype=torch.float32)[None]
    _, aug_a = microduck_vel_symmetry(None, None, a)
    assert aug_a.shape == (2, 14)
    mirrored = aug_a[1]
    assert mirrored[0].item() == -9.0 and mirrored[9].item() == 0.0 * -1.0
    perm = torch.tensor(_JOINT_PERM)
    sign = torch.tensor(_JOINT_SIGN)
    assert torch.allclose(mirrored, a[0][perm] * sign)


def test_batch_is_doubled_and_mirror_twice_returns_the_original():
    actor = _make_obs(4)
    obs = TensorDict({"actor": actor, "critic": actor.clone()}, batch_size=[4])
    act = torch.randn(4, 14)
    aug_obs, aug_act = microduck_vel_symmetry(None, obs, act)
    assert aug_obs["actor"].shape == (8, 61)
    assert aug_act.shape == (8, 14)
    assert torch.allclose(aug_obs["actor"][:4], actor)
    assert torch.allclose(aug_act[:4], act)

    mirrored_obs = TensorDict(
        {"actor": aug_obs["actor"][4:], "critic": aug_obs["critic"][4:]}, batch_size=[4])
    back, back_a = microduck_vel_symmetry(None, mirrored_obs, aug_act[4:])
    assert torch.allclose(back["actor"][4:], actor, atol=1e-6)
    assert torch.allclose(back_a[4:], act, atol=1e-6)


def test_symmetry_cfg_shape_is_what_rsl_rl_expects():
    assert SYMMETRY_CFG["use_mirror_loss"] is True
    assert SYMMETRY_CFG["use_data_augmentation"] is False
    assert 0.0 < SYMMETRY_CFG["mirror_loss_coeff"] <= 1.0
    assert SYMMETRY_CFG["data_augmentation_func"].endswith("microduck_vel_symmetry")


def test_every_env_cfg_keeps_symmetry_off_until_this_table_is_trusted():
    import importlib

    for mod, attr in (("microduck_velocity_env_cfg", "ENABLE_SYMMETRY"),
                      ("microduck_sitstand_env_cfg", "ENABLE_SYMMETRY")):
        m = importlib.import_module(f"mjlab_microduck.tasks.{mod}")
        assert getattr(m, attr) is False, mod
