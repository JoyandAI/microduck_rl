from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import openmd_v2_fast_run as run


TASK = "Mjlab-FastRun-Flat-OpenMD-V2"


def test_thigh_moves_before_knee_flexion_and_both_set_up_landing():
    hip, knee = run.swing_angles(torch.tensor([0., .18, .4, .65, 1.]))
    assert torch.all(torch.diff(hip) > 0)
    assert knee[0] == knee[1] == knee[-1] == 0
    assert 0 < knee[2] < knee[3]
    assert torch.isclose(torch.rad2deg(knee[3]), torch.tensor(24.))


def test_fast_run_cold_start_and_speed_stages():
    walk = load_env_cfg("Mjlab-Velocity-Flat-Backlash-OpenMD-V2")
    cfg = load_env_cfg(TASK)
    play = load_env_cfg(TASK, play=True)
    assert cfg.commands["twist"].ranges.lin_vel_x == (.10, .30)
    assert play.commands["twist"].ranges.lin_vel_x == (.38, .48)
    assert play.commands["twist"].ranges.lin_vel_x[1] > walk.commands["twist"].ranges.lin_vel_x[1]
    assert "fast_run_speed" not in play.curriculum
    assert len(cfg.actions["joint_pos"].actuator_names) == 14
    rl = load_rl_cfg(TASK)
    assert rl.max_iterations == 8000
    assert not getattr(rl.algorithm, "bc_cfg", None)


def test_swing_reward_requires_support_progress_and_command(monkeypatch):
    cfg = load_env_cfg(TASK)
    term = cfg.rewards["thigh_led_swing"]
    air = torch.tensor([[.09, 0.], [0., .09], [.09,.09], [.09,0.], [.09,0.], [.25,0.]])
    hip, knee = run.swing_angles((air / run.SWING_DURATION).clamp(0, 1))
    q = torch.stack((-hip[:,0], hip[:,1], knee[:,0], -knee[:,1]), dim=-1)
    monkeypatch.setattr(run.mdp, "joint_pos_rel_backlash", lambda *args, **kwargs: q)
    speed = torch.full((6,3), .4)
    speed[3,0] = 0.
    command = torch.full((6,3), .4)
    command[4,0] = 0.
    env = SimpleNamespace(
        scene={"robot":SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=speed)),
               "feet_ground_contact":SimpleNamespace(data=SimpleNamespace(current_air_time=air))},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    assert torch.allclose(term.func(env, **term.params), torch.tensor([1.,1.,0.,0.,0.,0.]))
