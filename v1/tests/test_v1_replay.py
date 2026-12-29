import importlib.util
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mjlab_microduck import replay_scene


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "policies"
SCENES = ROOT / "cad/openmd_v1"


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location("infer_policy", ROOT / "scripts/infer_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v1_scene_selection():
    assert replay_scene.resolve_scene().name == "scene_walk_backlash.xml"
    assert replay_scene.resolve_scene(standing=True).name == "scene_allcollisions.xml"
    assert replay_scene.resolve_scene(skill=True).name == "scene_stand.xml"
    assert replay_scene.resolve_scene(task="Mjlab-Velocity-Flat-OpenMD").name == "scene_walk.xml"
    assert replay_scene.resolve_scene(task="Mjlab-VelStand-Flat-Backlash-OpenMD").name == "scene_allcollisions_backlash.xml"
    assert replay_scene.resolve_scene(task="Mjlab-Roulade-Flat-OpenMD").name == "scene_stand.xml"
    selected = SCENES / "scene_stand.xml"
    assert replay_scene.resolve_scene(selected, standing=True) == selected
    with pytest.raises(ValueError, match="V1"):
        replay_scene.resolve_scene(task="Mjlab-Velocity-Flat-OpenMD-V2")
    with pytest.raises(ValueError, match="contact"):
        replay_scene.resolve_scene(SCENES / "scene_walk.xml", skill=True)


def test_export_with_full_training_joint_metadata(ip):
    import onnx
    import onnxruntime as ort

    model = mujoco.MjModel.from_xml_path(str(SCENES / "scene_walk_backlash.xml"))
    actor = onnx.load(POLICIES / "OpenMD_walk.onnx")
    names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    onnx.helper.set_model_props(actor, {
        "joint_names": ",".join(names),
        "default_joint_pos": ",".join(f"{q:.3f}" for q in model.key("STAND").qpos[7:]),
    })
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(actor.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    home, _ = ip.standup_replay.policy_settings(model, session, None)
    np.testing.assert_allclose(home, ip.DEFAULT_POSE)


@pytest.mark.parametrize("task", [
    "Mjlab-Velocity-Flat-Backlash-OpenMD", "Mjlab-VelStand-Flat-OpenMD",
    "Mjlab-BallKick-Flat-OpenMD-Right",
])
def test_scene_matches_task_contract(ip, task):
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task, play=True)
    scene = replay_scene.resolve_scene(task=task)
    model = replay_scene.load_spec(scene, ball="BallKick" in task).compile()
    robot = cfg.scene.entities["robot"]
    training = robot.build().spec.compile()
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], training.actuator_trnid[:, 0])
    for jid, target in zip(model.actuator_trnid[:, 0], training.actuator_trnid[:, 0], strict=True):
        assert model.joint(jid).name == training.joint(target).name
    assert cfg.sim.mujoco.timestep == ip.TIMESTEP
    assert cfg.decimation == ip.DECIMATION
    assert ip.CONTROL_DT == pytest.approx(.02)
    assert cfg.observations["actor"].terms["joint_vel"].delay_min_lag == 1
    assert cfg.observations["actor"].terms["joint_vel"].delay_max_lag == 1
    assert tuple(cfg.observations["actor"].terms) == ip.standup_replay.OBSERVATION_NAMES
    if "BallKick" in task:
        reset = cfg.events["reset_ball"].params
        assert reset["offset"] == (ip.BALL_OFFSET_X, -ip.BALL_OFFSET_ABS_Y)
        assert reset["ball_radius"] == ip.BALL_RADIUS
        assert model.body("ball").mass[0] == pytest.approx(.015)
    for field in ("contype", "conaffinity", "condim", "priority"):
        np.testing.assert_array_equal(
            getattr(model, f"geom_{field}")[1:1+training.ngeom], getattr(training, f"geom_{field}")
        )


def test_backlash_encoder_and_explicit_walk_scale(ip):
    model = mujoco.MjModel.from_xml_path(str(SCENES / "scene_walk_backlash.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    mujoco.mj_forward(model, data)
    policy = ip.PolicyInference(model, data, walking_onnx_path=POLICIES / "OpenMD_walk.onnx", action_scale=.7)
    obs = policy.get_observations()
    assert obs.shape == (61,)
    np.testing.assert_allclose(obs[6:20], 0, atol=1e-7)
    for i, jid in enumerate(model.actuator_trnid[:, 0]):
        passive = model.joint(f"passive_{model.joint(jid).name}_backlash")
        data.qpos[passive.qposadr[0]] = .001 * (i + 1)
        data.qvel[passive.dofadr[0]] = .01 * (i + 1)
    obs = policy.get_observations()
    np.testing.assert_allclose(obs[6:20], .001 * np.arange(1, 15), atol=1e-7)
    np.testing.assert_allclose(obs[20:34], .01 * np.arange(1, 15), atol=1e-7)
    policy.apply_action(np.full(14, .1))
    np.testing.assert_allclose(data.ctrl, policy.default_pose + .07, atol=1e-7)


def test_six_policies_and_task_ball(ip):
    scene = replay_scene.resolve_scene(SCENES / "scene_stand.xml", skill=True)
    model = replay_scene.load_spec(scene, ball=True).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    mujoco.mj_forward(model, data)
    policy = ip.PolicyInference(
        model, data, walking_onnx_path=POLICIES / "OpenMD_walk.onnx",
        standing_onnx_path=POLICIES / "OpenMD_stand.onnx",
        sitstand_onnx_path=POLICIES / "OpenMD_sitstand.onnx",
        ground_pick_onnx_path=POLICIES / "OpenMD_ground_pick.onnx",
        kick_right_onnx_path=POLICIES / "OpenMD_kick_right.onnx",
        roulade_onnx_path=POLICIES / "OpenMD_roulade.onnx",
    )
    policy.set_vel_cmd(.1)
    assert policy.current_policy == "walking"
    assert policy.get_observations()[48] == pytest.approx(.1)
    assert np.isfinite(policy.infer()).all()
    policy.set_vel_cmd()
    assert policy.current_policy == "standing"
    assert np.isfinite(policy.infer()).all()
    policy.toggle_sit()
    assert policy.get_observations()[48] == 1
    assert np.isfinite(policy.infer()).all()
    policy.toggle_sit()
    assert policy.get_observations()[48] == 0
    policy.trigger_ground_pick()
    policy.update_behavior(3.0)
    assert policy.current_policy == "ground_pick"
    np.testing.assert_allclose(policy.get_observations()[48:51], [0, -1, 0], atol=1e-6)
    assert np.isfinite(policy.infer()).all()
    policy.update_behavior(1.0)
    assert policy.current_policy == "standing"
    for behavior in ("kick_right", "roulade"):
        policy.trigger_behavior(behavior)
        assert policy.current_policy == behavior
        if behavior == "kick_right":
            np.testing.assert_allclose(data.joint("ball_free").qpos[:3], [.09, -.042, .035])
        np.testing.assert_array_equal(policy.get_observations()[48:], 0)
        assert np.isfinite(policy.infer()).all()
        policy.update_behavior(4.0)
        assert policy.current_policy == "standing"


def test_headless_walk_from_cli(ip, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "infer_policy", "--walking", str(POLICIES / "OpenMD_walk.onnx"),
        "--new-cmd-obs", "--action-scale", "0.7", "--headless-steps", "3",
    ])
    ip.main()
    output = capsys.readouterr().out
    assert "scene_walk_backlash.xml" in output and "BAM m6" in output
    assert "61" in output and "delay 1 frame" in output
