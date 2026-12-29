from __future__ import annotations

import pytest
import torch

from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    HEAD_L1_WEIGHT,
    HEAD_FIX_RAMP_ITERS,
    HEAD_GROUND_FORCE_THRESHOLD_N,
    HEAD_GROUND_WEIGHT,
    NECK_LIMIT_PROXIMITY_MARGIN,
    NECK_LIMIT_PROXIMITY_WEIGHT,
    RAMP_DONE_EPS,
)

from mjlab_microduck.robot.openmd_constants import get_openmd_stand_spec
from mjlab_microduck.tasks.openmd_env_cfg import make_openmd_sitstand_env_cfg


NECK_HARD_LO_RAD, NECK_HARD_HI_RAD = get_openmd_stand_spec().compile().joint("neck_pitch").range
NECK_PARKED_RAD = NECK_HARD_LO_RAD - 0.01
NECK_HOME_RAD = 0.3491


def test_sitstand_cfg_registers_head_ground_sensor_and_terms():
    cfg = make_openmd_sitstand_env_cfg()
    names = [getattr(s, "name", None) for s in cfg.scene.sensors]
    assert "head_ground_contact" in names, names

    assert "head_ground" in cfg.rewards
    assert "neck_limit_proximity" in cfg.rewards
    for n in ("head_ground", "neck_limit_proximity"):
        assert isinstance(cfg.rewards[n], RewardTermCfg), n

        assert cfg.rewards[n].weight == 0.0, n

    cur = cfg.curriculum["head_ground_weight"]
    assert isinstance(cur, CurriculumTermCfg)
    stages = cur.params["stages"]
    assert {s["reward_name"] for s in stages} == {"head_ground", "neck_limit_proximity"}
    assert cur.params["ramp_steps"] == HEAD_FIX_RAMP_ITERS * 24


def test_reward_weight_signs_match_what_the_functions_return():
    assert HEAD_GROUND_WEIGHT > 0, "self-negating penalty must carry a POSITIVE weight"
    assert NECK_LIMIT_PROXIMITY_WEIGHT < 0, "stock cost must carry a NEGATIVE weight"

    cfg = make_openmd_sitstand_env_cfg()
    stages = {s["reward_name"]: s["weight"]
              for s in cfg.curriculum["head_ground_weight"].params["stages"]}
    assert stages["head_ground"] > 0
    assert stages["neck_limit_proximity"] < 0


def test_neck_stop_is_inside_the_keepout_band():
    soft_lo = NECK_HARD_LO_RAD + NECK_LIMIT_PROXIMITY_MARGIN
    assert NECK_PARKED_RAD < soft_lo, (NECK_PARKED_RAD, soft_lo)

    assert NECK_HOME_RAD > soft_lo


class _SensorData:
    def __init__(self, n, force_z):
        self.force = torch.zeros(n, 1, 3)
        self.force[:, 0, 2] = torch.as_tensor(force_z, dtype=torch.float32)


class _Sensor:
    def __init__(self, data):
        self.data = data


class _CmdTerm:
    def __init__(self, alpha):
        self.alpha = alpha


class _CmdMgr:
    def __init__(self, cmd, alpha):
        self._cmd = cmd
        self._alpha = alpha

        self._head_cmd = torch.zeros(cmd.shape[0], 4)

    def get_command(self, name):
        return self._head_cmd if name == "head_pose" else self._cmd

    def get_term(self, _name):
        return _CmdTerm(self._alpha)


def _four_head_joints(n: int, neck_q: float) -> torch.Tensor:
    q = torch.zeros(n, 4)
    q[:, 0] = float(neck_q)
    return q


class _RobotData:
    def __init__(self, n, q, limits):
        self.joint_pos = q
        self.joint_pos_limits = limits

        self.default_joint_pos = torch.zeros_like(q)


class _Asset:
    def __init__(self, data):
        self.data = data


class _Scene:
    def __init__(self, d):
        self._d = d
        self.sensors = d

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k):
        return k in self._d


class _Env:
    def __init__(self, n=4, flag=0.0, alpha=0.0, force_z=0.0,
                 neck_q=NECK_PARKED_RAD, neck_lim=(NECK_HARD_LO_RAD, NECK_HARD_HI_RAD)):
        self.num_envs = n
        self.device = torch.device("cpu")
        cmd = torch.zeros(n, 3)
        cmd[:, 0] = flag
        self.command_manager = _CmdMgr(cmd, torch.full((n,), float(alpha)))
        self._d = {
            "head_ground_contact": _Sensor(_SensorData(n, force_z)),
            "robot": _Asset(_RobotData(
                n,
                _four_head_joints(n, neck_q),
                torch.tensor([[list(neck_lim)]] * n, dtype=torch.float32),
            )),
        }
        self.scene = _Scene(self._d)

        self._head_pose_neck_ids = torch.arange(4, dtype=torch.long)
        self._head_pose_bl_ids = torch.arange(4, dtype=torch.long)
        self._head_pose_bl_mask = torch.zeros(4)

    def set(self, *, flag=None, alpha=None, force_z=None, neck_q=None):
        if flag is not None:
            self.command_manager._cmd[:, 0] = flag
        if alpha is not None:
            self.command_manager._alpha[:] = alpha
        if force_z is not None:
            self._d["head_ground_contact"].data.force[:, 0, 2] = force_z
        if neck_q is not None:
            self._d["robot"].data.joint_pos[:, 0] = neck_q
        return self


def _hg(env, **kw):
    return microduck_mdp.posture_head_ground_penalty(
        env, sensor_name="head_ground_contact", command_name="twist",
        ramp_eps=RAMP_DONE_EPS, force_threshold_n=HEAD_GROUND_FORCE_THRESHOLD_N, **kw)


def _nl(env, **kw):
    return microduck_mdp.joint_limit_proximity_standing(
        env, command_name="twist", ramp_eps=RAMP_DONE_EPS,
        margin=NECK_LIMIT_PROXIMITY_MARGIN,
        asset_cfg=type("C", (), {"name": "robot", "joint_ids": [0]})(), **kw)


def test_head_ground_penalty_is_a_cost_and_scales_with_load():
    env = _Env(force_z=3.16)
    out = _hg(env)
    assert torch.all(out <= 0), out

    assert out[0].item() == pytest.approx(-(3.16 - HEAD_GROUND_FORCE_THRESHOLD_N), rel=1e-4)
    heavier = _hg(_Env(force_z=6.0))
    assert heavier[0].item() < out[0].item()


def test_head_ground_penalty_ignores_a_light_brush():
    assert torch.all(_hg(_Env(force_z=0.2)) == 0.0)


def test_head_ground_penalty_is_silent_while_seated():
    env = _Env(flag=1.0, alpha=1.0, force_z=3.16)
    assert torch.all(_hg(env) == 0.0)


def test_head_ground_penalty_is_silent_mid_transition():
    env = _Env(flag=0.0, alpha=0.9, force_z=3.16)
    assert torch.all(_hg(env) == 0.0), _hg(env)

    env.set(alpha=0.0)
    assert torch.all(_hg(env) < 0)


def test_head_ground_penalty_gate_is_exactly_at_the_documented_epsilon():
    env = _Env(flag=0.0, alpha=RAMP_DONE_EPS * 0.5, force_z=3.16)
    assert torch.all(_hg(env) < 0), "inside the epsilon band the gate must be open"
    env.set(alpha=RAMP_DONE_EPS * 2.0)
    assert torch.all(_hg(env) == 0.0), "outside the epsilon band the gate must be shut"


def test_head_ground_penalty_needs_no_sensor():
    env = _Env(force_z=3.16)
    env._d.pop("head_ground_contact")
    env.scene.sensors = env._d
    out = microduck_mdp.posture_head_ground_penalty(
        env, sensor_name="head_ground_contact", command_name="twist")
    assert out.shape == (env.num_envs,)
    assert torch.all(out == 0.0)


def test_neck_limit_term_fires_on_the_stop_and_is_gated():
    on_stop = _Env(neck_q=NECK_PARKED_RAD)
    off_stop = _Env(neck_q=NECK_HOME_RAD)
    assert torch.all(_nl(on_stop) > 0), _nl(on_stop)
    assert torch.all(_nl(off_stop) == 0.0), _nl(off_stop)

    assert torch.all(_nl(_Env(flag=1.0, alpha=1.0, neck_q=NECK_PARKED_RAD)) == 0.0)
    assert torch.all(_nl(_Env(flag=0.0, alpha=0.8, neck_q=NECK_PARKED_RAD)) == 0.0)


def test_neck_limit_term_is_linear_in_the_intrusion():
    soft_lo = NECK_HARD_LO_RAD + NECK_LIMIT_PROXIMITY_MARGIN
    deep = _nl(_Env(neck_q=soft_lo - 0.3))[0].item()
    shallow = _nl(_Env(neck_q=soft_lo - 0.1))[0].item()
    assert deep == pytest.approx(0.3, abs=1e-4)
    assert shallow == pytest.approx(0.1, abs=1e-4)
    assert torch.all(_nl(_Env(neck_q=soft_lo + 0.01)) == 0.0)


def test_head_l1_arm_is_off_by_default_and_env_switchable():
    cfg = make_openmd_sitstand_env_cfg()
    assert "head_pose_l1" not in cfg.rewards
    assert "head_l1_weight" not in cfg.curriculum


def test_head_l1_is_summed_not_averaged_over_joints():
    env = _Env(n=1, neck_q=NECK_PARKED_RAD)
    out = microduck_mdp.head_pose_error_l1_standing(
        env, command_name="head_pose", ramp_eps=RAMP_DONE_EPS, deadband=0.10)

    single = abs(NECK_PARKED_RAD) - 0.10
    assert out[0].item() == pytest.approx(-single, rel=2e-3), out[0].item()

    mean_version = single / 4.0
    assert abs(out[0].item()) == pytest.approx(4.0 * mean_version, rel=1e-3)
    assert abs(out[0].item()) > 3.0 * mean_version, (
        f"value {out[0].item():.3f} looks averaged, not summed")


def test_head_l1_gradient_does_not_vanish_at_large_error():
    STEP = 0.4
    qs = [-0.4 - STEP * k for k in range(5)]
    vals = []
    for q in qs:
        env = _Env(n=1, neck_q=q)
        vals.append(microduck_mdp.head_pose_error_l1_standing(
            env, command_name="head_pose", ramp_eps=RAMP_DONE_EPS, deadband=0.10)[0].item())
    diffs = [vals[i] - vals[i + 1] for i in range(len(vals) - 1)]
    for d in diffs:
        assert d == pytest.approx(STEP, rel=1e-3), (qs, vals, diffs)

    assert diffs[0] == pytest.approx(diffs[-1], rel=1e-3), diffs


def test_head_l1_deadband_makes_small_errors_free():
    for q in (0.0, 0.05, -0.08):
        env = _Env(n=1, neck_q=q)
        out = microduck_mdp.head_pose_error_l1_standing(
            env, command_name="head_pose", ramp_eps=RAMP_DONE_EPS, deadband=0.10)
        assert torch.all(out == 0.0), (q, out)


def test_head_l1_is_gated_to_the_standing_rest_only():
    seated = _Env(n=1, flag=1.0, alpha=1.0, neck_q=NECK_PARKED_RAD)
    mid = _Env(n=1, flag=0.0, alpha=0.8, neck_q=NECK_PARKED_RAD)
    f = lambda e: microduck_mdp.head_pose_error_l1_standing(   # noqa: E731
        e, command_name="head_pose", ramp_eps=RAMP_DONE_EPS, deadband=0.10)
    assert torch.all(f(seated) == 0.0)
    assert torch.all(f(mid) == 0.0)
    assert torch.all(f(_Env(n=1, flag=0.0, alpha=0.0, neck_q=NECK_PARKED_RAD)) < 0)


def test_head_l1_weight_sign_is_positive_and_ramps_from_zero():
    assert HEAD_L1_WEIGHT > 0, "self-negating penalty -> POSITIVE weight"
    import importlib, os
    os.environ["MICRODUCK_HEAD_L1"] = "1"
    try:
        mod = importlib.import_module("mjlab_microduck.tasks.microduck_sitstand_env_cfg")
        importlib.reload(mod)
        cfg = mod.make_microduck_sitstand_env_cfg()
        assert cfg.rewards["head_pose_l1"].weight == 0.0, "must start at 0"
        st = cfg.curriculum["head_l1_weight"].params["stages"][0]
        assert st["reward_name"] == "head_pose_l1" and st["weight"] > 0
    finally:
        os.environ.pop("MICRODUCK_HEAD_L1", None)
        importlib.reload(mod)
