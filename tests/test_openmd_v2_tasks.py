"""Training and play must resolve the same V2 hardware and policy interface."""

from pathlib import Path
from functools import cache
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def test_audit_rejects_a_recovery_scene_without_task_contacts():
    from scripts.check_openmd_v2_training import audit_task

    task = "Mjlab-StandUp-Flat-OpenMD-V2"
    cfg = load_env_cfg(task)
    shared_xml = load_env_cfg("Mjlab-SitStand-Flat-OpenMD-V2")
    cfg.scene.entities["robot"] = shared_xml.scene.entities["robot"]
    with pytest.raises(ValueError, match="missing head-foot"):
        audit_task(task, cfg)


def test_audit_and_native_replay_report_the_same_velstand_contact_rules():
    from mjlab_microduck.robot.contact_signature import robot_contact_sha256
    from mjlab_microduck.standup_replay import NativeStandup
    from scripts.check_openmd_v2_training import audit_task

    task = "Mjlab-VelStand-Flat-Backlash-OpenMD-V2"
    result = audit_task(task, load_env_cfg(task))
    assert result["robot_contact_sha256"] == robot_contact_sha256(NativeStandup(task).model)


@cache
def compiled(spec_fn):
    return spec_fn().compile()


@pytest.mark.parametrize(
    ("task", "family", "wheel_count"),
    [
        ("Velocity-Flat", "walk", 0),
        ("Velocity-Flat-Backlash", "walk_backlash", 0),
        ("Velocity-Flat-Rollers", "roller", 4),
        ("Velocity-Flat-Backlash-Rollers", "roller_backlash", 4),
        ("Velocity-Swizzle-Rollers", "roller", 4),
        ("StandUp-Flat", "stand", 0),
        ("SitStand-Flat", "stand", 0),
        ("VelStand-Flat", "allcollisions", 0),
        ("VelStand-Flat-Backlash", "allcollisions_backlash", 0),
        ("BallKick-Flat-Right", "stand", 0),
        ("BallKick-Flat-Left", "stand", 0),
        ("Roulade-Flat", "stand", 0),
        ("GroundPick-Flat", "stand", 0),
    ],
)
def test_v2_train_play_and_m6_contract(task, family, wheel_count):
    task_id = f"Mjlab-{task}-OpenMD-V2"
    assert load_rl_cfg(task_id).experiment_name.startswith("openmd_v2_")
    for play in (False, True):
        cfg = load_env_cfg(task_id, play=play)
        robot = cfg.scene.entities["robot"]
        model = compiled(robot.spec_fn)
        text_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "openmd_v2_family")
        assert text_id >= 0
        start, size = model.text_adr[text_id], model.text_size[text_id]
        assert bytes(model.text_data[start:start + size - 1]).decode() == family
        assert sum(j.endswith("_wheel") for j in (model.joint(i).name for i in range(model.njnt))) == wheel_count
        motor, = robot.articulation.actuators
        assert (motor.motor_name, motor.model) == ("hd1910", "m6")
        assert model.nu == 14
        assert len(robot.init_state.joint_pos) == 14 + bool(wheel_count or "backlash" in family)
        for name in ("left_ankle", "neck_pitch", "head_yaw", "right_ankle"):
            assert name in robot.init_state.joint_pos
        assert cfg.events["reset_base"].params["pose_range"]["z"][1] <= 0.02
        if wheel_count:
            assert "wheel_vel" not in cfg.observations["actor"].terms
            assert "wheel_vel" in cfg.observations["critic"].terms
            assert cfg.rewards["wheel_speed"].params["wheel_radius"] == pytest.approx(0.015, abs=1e-5)


def test_v2_standup_uses_v2_keyframe_height():
    cfg = load_env_cfg("Mjlab-StandUp-Flat-OpenMD-V2")
    directory = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/openmd_v2"
    key = ET.parse(directory / "scene_stand.xml").find(".//key[@name='STAND']")
    expected = float(key.attrib["qpos"].split()[2])
    assert cfg.scene.entities["robot"].init_state.pos[2] == pytest.approx(expected)
    heights = [term.params["target_height"] for term in cfg.rewards.values() if "target_height" in term.params]
    assert heights and all(h == pytest.approx(expected) for h in heights)


def test_v2_velstand_requires_two_local_flatfoot_teachers():
    bc = load_rl_cfg("Mjlab-VelStand-Flat-Backlash-OpenMD-V2").algorithm.bc_cfg
    assert bc["checkpoint_path"] == "models/trained/OpenMD_V2/teachers/standup.pt"
    assert bc["anchor_checkpoint_path"] == "models/trained/OpenMD_V2/teachers/walk.pt"
    assert bc["wandb_run_path"] is None and bc["anchor_wandb_run_path"] is None
    assert bc["anchor_yaw_remap"] is None


@pytest.mark.parametrize("name", ["Roulade", "SitStand"])
def test_head_contact_rewards_see_shell_and_jaw_in_one_sensor_slot(name):
    cfg = load_env_cfg(f"Mjlab-{name}-Flat-OpenMD-V2")
    sensor, = [s for s in cfg.scene.sensors if s.name == "head_ground_contact"]
    assert sensor.primary.mode == "subtree" and sensor.primary.pattern == "^bottom_head_shell$"
    model = compiled(cfg.scene.entities["robot"].spec_fn)
    assert model.body_parentid[model.body("jaw_link").id] == model.body("bottom_head_shell").id


@pytest.mark.parametrize("task", ["Velocity-Flat-Rollers", "Velocity-Flat-Backlash-Rollers",
                                  "Velocity-Swizzle-Rollers"])
def test_loaded_roller_feet_report_tire_forces_from_both_subtrees(task):
    from mjlab.scene import Scene

    cfg = load_env_cfg(f"Mjlab-{task}-OpenMD-V2")
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    data.qpos[2] -= .0005
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        prefix = f"feet_ground_contact_foot_{side}_link"
        assert data.sensor(prefix + "_found").data[0] > 0
        assert np.linalg.norm(data.sensor(prefix + "_force").data) > .01
    for name in ("LF", "LR", "RF", "RR"):
        geom = model.geom(f"robot/{name}_wheel_collision")
        assert geom.condim[0] == 3 and geom.friction[0] > 0


@pytest.mark.parametrize("side", ["left", "right"])
def test_v2_ball_spawn_clears_own_toe_at_the_nearest_random_spawn(side):
    cfg = load_env_cfg(f"Mjlab-BallKick-Flat-{side.title()}-OpenMD-V2")
    model = compiled(cfg.scene.entities["robot"].spec_fn)
    numeric_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"openmd_v2_{side}_toe_xy")
    assert numeric_id >= 0
    adr = model.numeric_adr[numeric_id]
    toe, center = model.numeric_data[adr:adr + model.numeric_size[numeric_id]]
    ball = cfg.events["reset_ball"].params
    x, y = ball["offset"]
    assert y == pytest.approx(center)
    assert x - ball["noise_xy"] - ball["ball_radius"] - toe == pytest.approx(.006)
