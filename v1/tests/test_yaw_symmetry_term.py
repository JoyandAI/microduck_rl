from __future__ import annotations

import importlib

import pytest
import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    ENABLE_YAW_SYMMETRY,
    YAW_SYMMETRY_RAMP_ITERS,
    YAW_SYMMETRY_TAU_S,
    YAW_SYMMETRY_WEIGHT,
    YAW_SYMMETRY_WZ_CMD_THRESHOLD,
    make_microduck_velocity_env_cfg,
)

DT = 0.02
TAU = YAW_SYMMETRY_TAU_S


class _SensorData:
    def __init__(self, n):
        self.found = torch.zeros(n, 2)


class _Sensor:
    def __init__(self, n):
        self.data = _SensorData(n)


class _RobotData:
    def __init__(self, n):
        self.root_link_ang_vel_b = torch.zeros(n, 3)


class _Asset:
    def __init__(self, n):
        self.data = _RobotData(n)


class _CmdMgr:
    def __init__(self, n):
        self.cmd = torch.zeros(n, 3)

    def get_command(self, _name):
        return self.cmd


class _Scene:
    def __init__(self, d):
        self._d = d
        self.sensors = d

    def __getitem__(self, k):
        return self._d[k]


class _Env:
    def __init__(self, n=1):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.step_dt = DT
        self.episode_length_buf = torch.ones(n, dtype=torch.long)
        self.command_manager = _CmdMgr(n)
        self._d = {"feet_ground_contact": _Sensor(n), "robot": _Asset(n)}
        self.scene = _Scene(self._d)

    def tick(self, wz, cmd=(0.2, 0.0, 0.0), left=True, right=False):
        self._d["robot"].data.root_link_ang_vel_b[:, 2] = wz
        s = self._d.get("feet_ground_contact")
        if s is not None:
            s.data.found[:, 0] = float(left)
            s.data.found[:, 1] = float(right)
        self.command_manager.cmd[0] = torch.tensor(cmd)
        self.episode_length_buf += 1
        return self.dc()

    def dc(self):
        return microduck_mdp.yaw_dc_rate_penalty(
            self, command_name="twist",
            wz_command_threshold=YAW_SYMMETRY_WZ_CMD_THRESHOLD,
            command_threshold=0.05, tau_s=TAU)

def test_arm_is_off_by_default():
    assert ENABLE_YAW_SYMMETRY is False, "must be a deliberate A/B arm, not a default"
    cfg = make_microduck_velocity_env_cfg()
    assert "yaw_dc" not in cfg.rewards
    assert "yaw_dc_weight" not in cfg.curriculum


def test_arm_registers_term_and_curriculum_when_enabled(monkeypatch):
    monkeypatch.setenv("MICRODUCK_YAW_SYMMETRY", "1")
    mod = importlib.import_module("mjlab_microduck.tasks.microduck_velocity_env_cfg")
    importlib.reload(mod)
    try:
        assert mod.ENABLE_YAW_SYMMETRY is True
        cfg = mod.make_microduck_velocity_env_cfg()
        assert "yaw_dc" in cfg.rewards
        assert cfg.rewards["yaw_dc"].weight == 0.0, "must start at 0"
        cur = cfg.curriculum["yaw_dc_weight"]
        assert cur.params["ramp_steps"] == YAW_SYMMETRY_RAMP_ITERS * mod.NUM_STEPS_PER_ENV
        assert cur.params["stages"][0]["reward_name"] == "yaw_dc"

        assert cur.params["stages"][0]["weight"] == YAW_SYMMETRY_WEIGHT > 0
    finally:
        monkeypatch.delenv("MICRODUCK_YAW_SYMMETRY", raising=False)
        importlib.reload(mod)


def _settle(env, n_steps, wz, **kw):
    out = None
    for _ in range(n_steps):
        out = env.tick(wz, **kw)
    return out[0].item()


def test_zero_yaw_rate_costs_nothing():
    env = _Env()
    assert _settle(env, 300, 0.0) == pytest.approx(0.0, abs=1e-6)


def test_a_constant_bias_is_read_at_full_strength():
    env = _Env()
    out = _settle(env, 300, -0.2094)
    assert out == pytest.approx(-0.2094, abs=5e-3), out


def test_step_frequency_wobble_is_averaged_out():
    env = _Env()
    for k in range(1200):
        env.tick(0.4538 if k % 10 < 5 else -0.4538)
    assert abs(env.dc()[0].item()) < 0.05, env.dc()[0].item()


def test_bias_plus_wobble_reads_the_bias():
    env = _Env()
    for k in range(1200):
        wob = 0.4538 if k % 10 < 5 else -0.4538
        env.tick(-0.2094 + wob)
    assert env.dc()[0].item() == pytest.approx(-0.2094, abs=0.05), env.dc()[0].item()


def test_it_is_not_a_plain_wz_penalty():
    a, b = _Env(), _Env()
    for k in range(1200):
        s = 1.0 if k % 10 < 5 else -1.0
        a.tick(0.2 * s)
        b.tick(1.0 * s)

    assert abs(a.dc()[0].item()) < 0.03
    assert abs(b.dc()[0].item()) < 0.12

    assert abs(a.dc()[0].item()) < 0.05


def test_gate_closes_for_a_commanded_turn():
    env = _Env()
    _settle(env, 300, -0.3, cmd=(0.2, 0.0, 0.8))
    assert env.dc()[0].item() == 0.0

    env2 = _Env()
    _settle(env2, 300, -0.3, cmd=(0.2, 0.0, 0.05))
    assert env2.dc()[0].item() < -0.2


def test_gate_closes_at_zero_command():
    env = _Env()
    _settle(env, 300, -0.3, cmd=(0.0, 0.0, 0.0))
    assert env.dc()[0].item() == 0.0


def test_accumulator_resets_on_a_fresh_episode():
    env = _Env()
    _settle(env, 300, -0.3)
    assert env.dc()[0].item() < -0.25

    env.episode_length_buf[:] = 0
    env.tick(0.0)
    assert abs(env.dc()[0].item()) < 0.02, env.dc()[0].item()


def test_term_is_always_a_cost_never_a_reward():
    for wz in (-0.5, 0.0, 0.5):
        env = _Env()
        assert _settle(env, 300, wz) <= 0.0


def test_dc_term_survives_a_missing_sensor():
    env = _Env()
    env._d.pop("feet_ground_contact")
    env.scene.sensors = env._d
    _settle(env, 100, -0.3)
    assert env.dc()[0].item() < -0.2
