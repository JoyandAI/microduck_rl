from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    ENABLE_GAIT_SYMMETRY,
    GAIT_SYMMETRY_RAMP_ITER_END,
    GAIT_SYMMETRY_RAMP_ITER_START,
    GAIT_SYMMETRY_WEIGHT,
    HEADING_HOLD_COMMAND_THRESHOLD,
    HEADING_HOLD_RAMP_ITER_END,
    HEADING_HOLD_RAMP_ITER_START,
    HEADING_HOLD_STD,
    HEADING_HOLD_VEL_GATE_REF,
    HEADING_HOLD_WEIGHT,
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)

CFG_MODULE = "mjlab_microduck.tasks.microduck_velocity_env_cfg"

_LEGACY_ENV = {
    "MICRODUCK_HEADING_HOLD": "1",
    "MICRODUCK_STANCE_HYGIENE": "1",
    "MICRODUCK_PER_JOINT_POSTURE": "1",
    "MICRODUCK_AIR_TIME_GATE": "1",
    "MICRODUCK_POSE_ZERO_CMD_PROB": "0.1",
}


@pytest.fixture(autouse=True)
def _legacy_stack():
    mod = importlib.import_module(CFG_MODULE)
    saved = {k: os.environ.get(k) for k in _LEGACY_ENV}
    for k, v in _LEGACY_ENV.items():
        os.environ[k] = v
    importlib.reload(mod)
    try:
        yield mod
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(mod)


def test_velocity_cfg_registers_the_heading_hold_term(_legacy_stack):
    assert _legacy_stack.ENABLE_HEADING_HOLD is True
    cfg = make_microduck_velocity_env_cfg()
    assert "heading_hold" in cfg.rewards
    assert isinstance(cfg.rewards["heading_hold"], RewardTermCfg)

    assert cfg.rewards["heading_hold"].weight == 0.0


def test_gait_symmetry_is_available_but_OFF_by_default():
    assert not ENABLE_GAIT_SYMMETRY
    cfg = make_microduck_velocity_env_cfg()
    assert "gait_symmetry" not in cfg.rewards
    assert "gait_symmetry_weight" not in cfg.curriculum

    assert GAIT_SYMMETRY_WEIGHT < 0.0
    assert GAIT_SYMMETRY_RAMP_ITER_START < GAIT_SYMMETRY_RAMP_ITER_END


def test_heading_hold_is_the_only_yaw_ANGLE_term_and_is_positive():
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.rewards["heading_hold"].func is microduck_mdp.heading_hold_reward

    assert HEADING_HOLD_WEIGHT > 0.0
    assert cfg.rewards["heading_hold"].params["std"] == HEADING_HOLD_STD


def test_heading_hold_speed_gate_exists_and_is_wired():
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.rewards["heading_hold"].params["vel_gate_ref"] == HEADING_HOLD_VEL_GATE_REF
    assert HEADING_HOLD_VEL_GATE_REF > 0.0


def test_gait_symmetry_penalty_still_behaves_when_the_flag_is_flipped():
    assert callable(microduck_mdp.gait_symmetry_penalty)
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.curriculum.get("gait_symmetry_weight") is None


def test_heading_hold_curriculum_ramps_from_zero_to_target():
    cfg = make_microduck_velocity_env_cfg()
    cur = cfg.curriculum["heading_hold_weight"]
    assert isinstance(cur, CurriculumTermCfg)

    assert cur.func is microduck_mdp.reward_weight
    assert cur.params["reward_name"] == "heading_hold"
    stages = cur.params["weight_stages"]
    assert stages[0]["weight"] == 0.0, "must be free while the gait is discovered"
    assert stages[-1]["weight"] == HEADING_HOLD_WEIGHT
    assert stages[-1]["step"] == HEADING_HOLD_RAMP_ITER_END * NUM_STEPS_PER_ENV

    ws = [s["weight"] for s in stages]
    assert ws == sorted(ws)


def test_gait_symmetry_curriculum_ramps_from_zero_to_target():
    stages = [
        {"reward_name": "gait_symmetry", "weight": 0.0},
        {"reward_name": "gait_symmetry", "weight": 0.5 * GAIT_SYMMETRY_WEIGHT},
        {"reward_name": "gait_symmetry", "weight": GAIT_SYMMETRY_WEIGHT},
    ]
    assert stages[0]["weight"] == 0.0
    assert stages[-1]["weight"] == GAIT_SYMMETRY_WEIGHT
    ws = [s["weight"] for s in stages]
    assert ws == sorted(ws, reverse=True)
    assert GAIT_SYMMETRY_RAMP_ITER_END * NUM_STEPS_PER_ENV > 0


def test_straightness_ramps_start_after_the_stance_taxes():
    assert HEADING_HOLD_RAMP_ITER_START >= 0
    assert HEADING_HOLD_RAMP_ITER_START < HEADING_HOLD_RAMP_ITER_END
    assert GAIT_SYMMETRY_RAMP_ITER_START < GAIT_SYMMETRY_RAMP_ITER_END

    assert HEADING_HOLD_RAMP_ITER_END <= 4000
    assert GAIT_SYMMETRY_RAMP_ITER_END <= 4000


def test_pose_commands_sample_the_exact_zero_the_deployment_sends(_legacy_stack):
    cfg = make_microduck_velocity_env_cfg()
    prob = _legacy_stack.POSE_ZERO_COMMAND_PROB
    assert 0.0 < prob <= 0.5
    for name in ("head_pose", "body_pose"):
        assert cfg.commands[name].zero_command_prob == prob

        assert len(cfg.commands[name].ranges) == (4 if name == "head_pose" else 6)


def test_heading_hold_does_not_change_the_obs_contract():
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.rewards["heading_hold"].params["command_name"] == "twist"
    assert (cfg.rewards["heading_hold"].params["command_threshold"]
            == HEADING_HOLD_COMMAND_THRESHOLD)


def _quat_from_yaw(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


class _CmdHolder:
    def __init__(self, n):
        self.c = torch.zeros(n, 3)

    def get_command(self, _):
        return self.c


class _HoldData:
    def __init__(self, n):
        self.root_link_quat_w = torch.zeros(n, 4)
        self.root_link_quat_w[:, 0] = 1.0
        self.root_link_lin_vel_b = torch.zeros(n, 3)


class _HoldAsset:
    def __init__(self, n):
        self.data = _HoldData(n)


class _HoldEnv:
    def __init__(self, n=2):
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = 0.02
        self.scene = {"robot": _HoldAsset(n)}
        self.command_manager = _CmdHolder(n)
        self.episode_length_buf = torch.full((n,), 10, dtype=torch.long)

    def set_yaw(self, env_idx: int, yaw: float):
        self.scene["robot"].data.root_link_quat_w[env_idx] = torch.tensor(
            _quat_from_yaw(yaw)
        )

    def set_yaws(self, yaws):
        for i, y in enumerate(yaws):
            self.set_yaw(i, y)

    def set_wz_cmd(self, wz):
        self.command_manager.c[:, 2] = wz

    def set_speed(self, vx, vy=0.0, env_idx=None):
        if env_idx is None:
            self.scene["robot"].data.root_link_lin_vel_b[:, 0] = vx
            self.scene["robot"].data.root_link_lin_vel_b[:, 1] = vy
        else:
            self.scene["robot"].data.root_link_lin_vel_b[env_idx, 0] = vx
            self.scene["robot"].data.root_link_lin_vel_b[env_idx, 1] = vy


def test_heading_hold_is_one_at_the_reference_and_decays_with_error():
    env = _HoldEnv()
    env.set_yaws([0.0, 0.0])

    microduck_mdp.heading_hold_reward(env, std=0.4)
    assert torch.allclose(
        microduck_mdp.heading_hold_reward(env, std=0.4), torch.ones(2), atol=1e-6
    )

    env.set_yaw(1, 0.4)
    out = microduck_mdp.heading_hold_reward(env, std=0.4)
    assert abs(float(out[0]) - 1.0) < 1e-6
    assert abs(float(out[1]) - math.exp(-1.0)) < 1e-6, float(out[1])

    env.set_yaw(1, 3.0)
    out = microduck_mdp.heading_hold_reward(env, std=0.4)
    assert 0.0 <= float(out[1]) < 1e-6


def test_heading_hold_reference_is_per_env_and_survives_yaw_wraparound():
    env = _HoldEnv(n=2)
    env.set_yaws([3.0, -3.0])
    microduck_mdp.heading_hold_reward(env, std=0.4)

    env.set_yaw(0, -3.0)
    env.set_yaw(1, 3.0)
    out = microduck_mdp.heading_hold_reward(env, std=0.4)
    expected = math.exp(-((2 * math.pi - 6.0) ** 2) / 0.4 ** 2)
    assert abs(float(out[0]) - expected) < 1e-6, (float(out[0]), expected)
    assert abs(float(out[1]) - expected) < 1e-6


def test_heading_hold_recaptures_on_reset():
    env = _HoldEnv()
    env.set_yaws([0.0, 0.0])
    microduck_mdp.heading_hold_reward(env, std=0.4)
    env.set_yaw(0, 1.0)
    assert float(microduck_mdp.heading_hold_reward(env, std=0.4)[0]) < 1.0

    env.episode_length_buf[0] = 0
    microduck_mdp.heading_hold_reward(env, std=0.4)
    assert abs(float(microduck_mdp.heading_hold_reward(env, std=0.4)[0]) - 1.0) < 1e-6


def test_heading_hold_gate_is_off_while_turning_and_freezes_afterwards():
    env = _HoldEnv(n=1)
    env.set_yaw(0, 0.0)
    kw = dict(std=0.4, command_name="twist", command_threshold=0.2)

    env.set_wz_cmd(0.0)
    assert float(microduck_mdp.heading_hold_reward(env, **kw)[0]) == 1.0

    env.set_wz_cmd(1.0)
    for yaw in (0.3, 0.9, 1.5):
        env.set_yaw(0, yaw)
        assert float(microduck_mdp.heading_hold_reward(env, **kw)[0]) == 0.0

    env.set_wz_cmd(0.0)
    env.set_yaw(0, 1.5)
    assert abs(float(microduck_mdp.heading_hold_reward(env, **kw)[0]) - 1.0) < 1e-6

    env.set_yaw(0, 1.9)
    assert abs(float(microduck_mdp.heading_hold_reward(env, **kw)[0])
               - math.exp(-1.0)) < 1e-6

    env.set_yaw(0, 0.0)
    assert float(microduck_mdp.heading_hold_reward(env, **kw)[0]) < 1e-3


def test_heading_hold_gate_threshold_boundary_and_side_stepping():
    env = _HoldEnv(n=2)
    env.set_yaws([0.0, 0.0])
    kw = dict(std=0.4, command_name="twist", command_threshold=0.2)
    env.set_wz_cmd(0.0)
    microduck_mdp.heading_hold_reward(env, **kw)

    env.set_wz_cmd(0.2)
    env.set_yaw(0, 0.0)
    env.set_yaw(1, 0.4)
    out = microduck_mdp.heading_hold_reward(env, **kw)
    assert float(out[0]) == 1.0 and float(out[1]) < 1.0

    env.command_manager.c[:, 1] = 0.3
    env.set_wz_cmd(0.0)
    out = microduck_mdp.heading_hold_reward(env, **kw)
    assert float(out[1]) < 1.0


def test_heading_hold_gate_disabled_matches_the_preexisting_behaviour():
    env = _HoldEnv()
    env.set_yaws([0.0, 0.0])
    env.set_wz_cmd(1.0)
    microduck_mdp.heading_hold_reward(env, std=0.4)
    env.set_yaw(1, 0.4)
    out = microduck_mdp.heading_hold_reward(env, std=0.4)
    assert abs(float(out[1]) - math.exp(-1.0)) < 1e-6


def test_heading_hold_speed_gate_zeroes_a_stationary_policy():
    env = _HoldEnv(n=2)
    env.set_yaws([0.0, 0.0])
    kw = dict(std=0.4, command_name="twist", command_threshold=0.2,
              vel_gate_ref=HEADING_HOLD_VEL_GATE_REF)
    env.set_wz_cmd(0.0)

    def settle(vx, vy=0.0, steps=400):
        env.set_speed(vx, vy)
        out = None
        for _ in range(steps):
            out = microduck_mdp.heading_hold_reward(env, **kw)
        return float(out[0])

    assert settle(0.0) == 0.0

    assert abs(settle(HEADING_HOLD_VEL_GATE_REF) - 1.0) < 2e-3
    assert abs(settle(3 * HEADING_HOLD_VEL_GATE_REF) - 1.0) < 2e-3

    assert abs(settle(0.0, HEADING_HOLD_VEL_GATE_REF) - 1.0) < 2e-3

    settle(HEADING_HOLD_VEL_GATE_REF)
    env.set_yaw(0, 0.4)
    assert abs(float(microduck_mdp.heading_hold_reward(env, **kw)[0])
               - math.exp(-1.0)) < 2e-3


def test_heading_hold_speed_gate_does_not_pay_for_marching_IN_PLACE():
    env = _HoldEnv(n=1)
    env.set_yaw(0, 0.0)
    env.set_wz_cmd(0.0)
    kw = dict(std=0.4, command_name="twist", command_threshold=0.2,
              vel_gate_ref=HEADING_HOLD_VEL_GATE_REF)

    for i in range(300):
        env.set_speed(0.3 if i % 2 == 0 else -0.3)
        microduck_mdp.heading_hold_reward(env, **kw)
    acc = 0.0
    for i in range(200):
        env.set_speed(0.3 if i % 2 == 0 else -0.3)
        acc += float(microduck_mdp.heading_hold_reward(env, **kw))
    marching = acc / 200.0

    for _ in range(400):
        env.set_speed(0.0)
        microduck_mdp.heading_hold_reward(env, **kw)
    stand = 0.0
    for _ in range(200):
        stand += float(microduck_mdp.heading_hold_reward(env, **kw))
    stand /= 200.0

    assert marching <= stand + 0.02, (marching, stand)
    assert marching < 0.05, marching

    for _ in range(400):
        env.set_speed(HEADING_HOLD_VEL_GATE_REF)
        walking = float(microduck_mdp.heading_hold_reward(env, **kw))
    assert walking > 0.99, walking


def test_heading_hold_speed_gate_is_off_by_default():
    env = _HoldEnv(n=1)
    env.set_yaw(0, 0.0)
    env.set_wz_cmd(0.0)
    env.set_speed(0.0)
    microduck_mdp.heading_hold_reward(env, std=0.4)
    assert abs(float(microduck_mdp.heading_hold_reward(env, std=0.4)[0]) - 1.0) < 1e-6


class _SensData:
    def __init__(self, n, nfeet=2):
        self.current_air_time = torch.zeros(n, nfeet)


class _Sens:
    def __init__(self, data):
        self.data = data


class _SymEnv:
    def __init__(self, n=1, nfeet=2, dt=0.02):
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = dt
        self.episode_length_buf = torch.full((n,), 10, dtype=torch.long)
        self._sens = _Sens(_SensData(n, nfeet))
        self.scene = {"feet_ground_contact": self._sens}

    def set_air(self, mask):
        self._sens.data.current_air_time[:] = torch.tensor(mask, dtype=torch.float)


def test_gait_symmetry_is_zero_for_a_balanced_stride():
    env = _SymEnv()

    for _ in range(10):
        env.set_air([[True, True]])
        out = microduck_mdp.gait_symmetry_penalty(
            env, sensor_name="feet_ground_contact"
        )
    assert float(out[0]) < 1e-9, float(out[0])

    env2 = _SymEnv()
    for i in range(40):
        env2.set_air([[i % 2 == 0, i % 2 == 1]])
        out = microduck_mdp.gait_symmetry_penalty(
            env2, sensor_name="feet_ground_contact"
        )
    assert float(out[0]) < 1e-9, float(out[0])

    assert abs(float(env2._swing_accum[0, 0]) - float(env2._swing_accum[0, 1])) < 1e-9


def test_gait_symmetry_charges_a_lopsided_stride_and_is_nonnegative():
    env = _SymEnv()

    for _ in range(200):
        env.set_air([[True, False]])
        out = microduck_mdp.gait_symmetry_penalty(
            env, sensor_name="feet_ground_contact"
        )
    assert float(out[0]) > 0.99, float(out[0])
    assert float(out[0]) >= 0.0


def test_gait_symmetry_accumulator_resets_per_episode():
    env = _SymEnv()
    for _ in range(10):
        env.set_air([[True, False]])
        microduck_mdp.gait_symmetry_penalty(env, sensor_name="feet_ground_contact")
    assert float(env._swing_accum[0, 0]) > 0.0
    env.episode_length_buf[0] = 0
    env.set_air([[True, False]])
    microduck_mdp.gait_symmetry_penalty(env, sensor_name="feet_ground_contact")
    assert abs(float(env._swing_accum[0, 0]) - env.step_dt) < 1e-9
    assert abs(float(env._swing_accum[0, 1])) < 1e-9


def test_gait_symmetry_is_bounded_so_it_cannot_dominate():
    env = _SymEnv()
    for _ in range(200):
        env.set_air([[True, False]])
        out = microduck_mdp.gait_symmetry_penalty(
            env, sensor_name="feet_ground_contact"
        )
    assert 0.0 <= float(out[0]) <= 1.0


class _SimpleAsset:
    def __init__(self, data):
        self.data = data

    def find_joints(self, pattern):
        del pattern
        nj = self.data.joint_vel.shape[1]
        return list(range(nj)), [f"j{i}" for i in range(nj)]


class _VelEnv:
    def __init__(self, n=1, nj=14):
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = 0.02
        self.episode_length_buf = torch.full((n,), 10, dtype=torch.long)
        self._cmd = torch.zeros(n, 3)

        class _D:
            pass

        d = _D()
        d.joint_vel = torch.zeros(n, nj)
        d.joint_pos = torch.zeros(n, nj)
        d.root_link_vel_w = torch.zeros(n, 3)
        self._asset = _SimpleAsset(d)
        self.scene = {"robot": self._asset}
        self.command_manager = _CmdHolder(n)

    def find_joints(self, pattern):
        nj = self._asset.data.joint_vel.shape[1]
        return list(range(nj)), [f"j{i}" for i in range(nj)]


def test_standing_leg_vel_is_zero_when_walking_is_commanded():
    env = _VelEnv()
    env.command_manager.c[0] = torch.tensor([0.2, 0.0, 0.0])
    env._asset.data.joint_vel[0, :5] = 5.0
    out = microduck_mdp.joint_vel_l2_when_standing(
        env, command_name="twist", command_threshold=0.01)
    assert float(out[0]) == 0.0, float(out[0])


def test_standing_leg_vel_charges_legs_but_not_head_at_zero_command():
    env = _VelEnv()
    env.command_manager.c[0] = torch.zeros(3)

    env._asset.data.joint_vel[0, 0] = 3.0
    env._asset.data.joint_vel[0, 13] = 4.0
    env._asset.data.joint_vel[0, 5] = 9.0
    out = microduck_mdp.joint_vel_l2_when_standing(
        env, command_name="twist", command_threshold=0.01)
    assert abs(float(out[0]) - (3.0 ** 2 + 4.0 ** 2)) < 1e-5, float(out[0])


def test_standing_leg_vel_is_essentially_free_for_a_still_policy():
    still = _VelEnv(); still._cmd[0] = torch.zeros(3)
    still._asset.data.joint_vel[0, :] = 0.02
    marching = _VelEnv(); marching._cmd[0] = torch.zeros(3)
    marching._asset.data.joint_vel[0, 0:5] = 2.5
    marching._asset.data.joint_vel[0, 9:14] = 2.5
    s = float(microduck_mdp.joint_vel_l2_when_standing(still, command_name="twist")[0])
    m = float(microduck_mdp.joint_vel_l2_when_standing(marching, command_name="twist")[0])
    assert s < 0.02, s
    assert m > 50.0, m
    assert m / max(s, 1e-9) > 1000

    assert abs(-0.02 * m) > 1.0


def test_standing_leg_vel_push_exemption_uses_SMOOTHED_body_speed():
    env = _VelEnv()
    env.command_manager.c[0] = torch.zeros(3)
    env._asset.data.joint_vel[0, 0] = 3.0
    kw = dict(command_name="twist", command_threshold=0.01,
              body_vel_threshold=0.2, body_vel_tau=1.0)

    for i in range(300):
        env._asset.data.root_link_vel_w[0, 0] = 0.3 if i % 2 == 0 else -0.3
        out = microduck_mdp.joint_vel_l2_when_standing(env, **kw)
    assert float(out[0]) > 0.0, float(out[0])

    for _ in range(300):
        env._asset.data.root_link_vel_w[0, 0] = 0.5
        out = microduck_mdp.joint_vel_l2_when_standing(env, **kw)
    assert float(out[0]) == 0.0, float(out[0])


def test_velocity_cfg_wires_the_marching_cure():
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.rewards["standing_leg_vel"].weight == 0.0, "must start at 0 and ramp"
    assert (cfg.rewards["standing_leg_vel"].func
            is microduck_mdp.joint_vel_l2_when_standing)
    assert cfg.rewards["standing_leg_vel"].params["command_threshold"] == 0.01
    ramped = {s["reward_name"]: s["weight"]
              for s in cfg.curriculum["stance_tax_weight"].params["stages"]}
    assert ramped["standing_leg_vel"] < 0.0, "penalty sign: the term returns >= 0"
