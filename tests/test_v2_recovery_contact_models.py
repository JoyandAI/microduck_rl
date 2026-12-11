import sys
from pathlib import Path

import mujoco
import numpy as np
import onnx
import pytest
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.sim.replay_scene import replay_scene, replay_spec
from mjlab_microduck.standup_replay import NativeStandup


RECOVERY_TASKS = ("StandUp-Flat", "StandUp-Flat-Cold", "VelStand-Flat", "VelStand-Flat-Backlash",
                  "Roulade-Flat", "Roulade-QuietHead-Flat", "RollerStandUp-Flat")
HEAD = {"bottom_head_shell_collision", "top_head_shell_collision", "face_part_collision",
        "jaw_collision", "noenoeil_collision"}
FEET = {"left_foot_collision", "right_foot_collision", "foot_left_visual", "foot_right_visual"}
ROLLER_FEET = {"LF_wheel_collision", "LR_wheel_collision", "RF_wheel_collision",
               "RR_wheel_collision", "roller_blade2_collision", "roller_blade3_collision"}
SUSPENDED_POSES_DEG = {
    "left": [58.07, 4.95, -154.60, 26.78, -29.06, -57.43, 84.50, -144.62,
             -12.10, -86.72, 17.22, 69.80, -29.37, -61.44],
    "right": [40.93, -13.29, -145.51, -42.60, 18.80, -145.82, 68.77, 125.12,
              -14.09, -15.04, -9.89, 77.48, -55.64, 28.06],
}


def assert_recovery_physics(model, rollers=False):
    def name(geom_id):
        return model.geom(int(geom_id)).name.removeprefix("robot/")

    pairs = {frozenset((name(a), name(b)))
             for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)}
    feet = ROLLER_FEET if rollers else FEET
    expected = {frozenset((foot, head)) for foot in feet for head in HEAD}
    assert pairs == expected
    assert model.npair == len(expected)
    assert (model.pair_dim == 3).all()
    np.testing.assert_allclose(model.pair_friction, np.tile([1., 1., .005, .0001, .0001], (len(expected), 1)))
    for side, angles in SUSPENDED_POSES_DEG.items():
        plate_name = f"roller_blade{2 if side == 'left' else 3}_collision" if rollers else f"foot_{side}_visual"
        if not rollers:
            plate = next(i for i in range(model.ngeom) if name(i) == plate_name)
            assert model.geom_contype[plate] == model.geom_conaffinity[plate] == 0
        data = mujoco.MjData(model)
        data.qpos[2] = 0.5
        data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = np.deg2rad(angles)
        mujoco.mj_forward(model, data)
        loaded = set()
        for index, contact in enumerate(data.contact):
            names = {name(i) for i in contact.geom}
            if contact.efc_address < 0 or not names & HEAD or not names & feet:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] > 0.02:
                loaded.update(names & feet)
        assert loaded == {plate_name}


@pytest.mark.parametrize("name", RECOVERY_TASKS)
def test_train_play_native_and_interactive_share_recovery_physics(name):
    task = f"Mjlab-{name}-OpenMD-V2"
    rollers = name.startswith("Roller")
    for play in (False, True):
        cfg = load_env_cfg(task, play=play)
        cfg.scene.num_envs = 1
        compiled = Scene(cfg.scene, device="cpu").spec.compile()
        cfg.sim.mujoco.apply(compiled)
        assert_recovery_physics(compiled, rollers)
    assert_recovery_physics(NativeStandup(task).model, rollers)
    path = replay_scene(task, False, True)
    spec, _ = replay_spec(path, [], task_id=task)
    compiled = spec.compile()
    assert_recovery_physics(compiled, rollers)
    original = mujoco.MjModel.from_xml_path(str(path))
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_array_equal(getattr(compiled, field), getattr(original, field))
    expected_types = original.geom_contype.copy()
    expected_affinities = original.geom_conaffinity.copy()
    if name.startswith("VelStand"):
        for geom in ("top_head_shell_collision", "bottom_head_shell_collision"):
            expected_types[compiled.geom(geom).id] |= 2
        for geom in ("body_left_shell_collision", "body_right_shell_collision"):
            expected_affinities[compiled.geom(geom).id] |= 2
    np.testing.assert_array_equal(compiled.geom_contype, expected_types)
    np.testing.assert_array_equal(compiled.geom_conaffinity, expected_affinities)


@pytest.mark.parametrize("name", ["Velocity-Flat", "Velocity-Flat-Backlash", "FastRun-Flat"])
def test_walking_and_running_keep_original_contacts(name):
    task = f"Mjlab-{name}-OpenMD-V2"
    entity = load_env_cfg(task).scene.entities["robot"]
    path = replay_scene(task, False, False)
    spec, _ = replay_spec(path, [], task_id=task)
    original = mujoco.MjModel.from_xml_path(str(path))
    assert entity.build().spec.compile().npair == spec.compile().npair == original.npair


@pytest.mark.parametrize("name", ["StandUp-Flat", "VelStand-Flat", "VelStand-Flat-Backlash"])
def test_suspended_head_pitch_loads_only_the_external_torso_shells(name):
    task = f"Mjlab-{name}-OpenMD-V2"
    model = NativeStandup(task).model
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("STAND").qpos
    data.qpos[2] = .5
    data.qpos[model.joint("head_pitch").qposadr] = -1.
    mujoco.mj_forward(model, data)
    head = {"top_head_shell_collision", "bottom_head_shell_collision"}
    trunk = {"body_left_shell_collision", "body_right_shell_collision"}
    pairs, normal = set(), 0.
    for index, contact in enumerate(data.contact):
        names = frozenset(model.geom(int(i)).name for i in contact.geom)
        if contact.efc_address >= 0 and names & trunk:
            pairs.add(names)
            assert contact.dim == 1
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            normal += force[0]
    assert pairs == {frozenset((h, t)) for h in head for t in trunk}
    assert normal > 0.02


@pytest.mark.parametrize("explicit", [False, True])
def test_interactive_policy_receives_task_physics(monkeypatch, tmp_path, explicit):
    from scripts import infer_policy

    class PolicyReady(Exception):
        pass

    def verify_contacts(model, data, **kwargs):
        assert_recovery_physics(model)
        raise PolicyReady

    task = "Mjlab-VelStand-Flat-Backlash-OpenMD-V2"
    path = tmp_path / "policy.onnx"
    graph = onnx.helper.make_graph([], "contact-test", [], [])
    actor = onnx.helper.make_model(graph)
    onnx.helper.set_model_props(actor, {"task_id": task})
    onnx.save(actor, path)
    args = ["infer_policy", "--walking", str(path)]
    monkeypatch.setattr(sys, "argv", args + (["--task", task] if explicit else []))
    monkeypatch.setattr(infer_policy, "PolicyInference", verify_contacts)
    with pytest.raises(PolicyReady):
        infer_policy.main()


@pytest.mark.parametrize("slot", ["standing", "roller-standing", "roulade"])
def test_untagged_skill_slot_selects_its_collision_scene(monkeypatch, tmp_path, slot):
    from scripts import infer_policy

    class PolicyReady(Exception):
        pass

    def verify_contacts(model, data, **kwargs):
        assert_recovery_physics(model, rollers=slot == "roller-standing")
        raise PolicyReady

    path = tmp_path / "untagged.onnx"
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "untagged", [], [])), path)
    args = ["infer_policy"]
    if slot == "roulade":
        actor = Path(__file__).resolve().parents[1] / "policies/OpenMD_v2_roulade.onnx"
        args += ["--walking", str(path), "--roulade", str(actor), "--new-cmd-obs"]
    else:
        args += ["--standing", str(path)]
        if slot == "roller-standing":
            args.append("--roller")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(infer_policy, "PolicyInference", verify_contacts)
    with pytest.raises(PolicyReady):
        infer_policy.main()
