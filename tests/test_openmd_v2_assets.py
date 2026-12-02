"""Verify V2 scene mechanics independently of mjlab and the asset generator."""

import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad/openmd_v2"
ASSETS = ROOT / "src/mjlab_microduck/robot/openmd_v2"
FAMILIES = ("walk", "walk_backlash", "stand", "allcollisions", "allcollisions_backlash", "roller", "roller_backlash", "roller_stand")


@pytest.mark.parametrize("family", FAMILIES)
def test_v2_scene_mechanics(family):
    roller = family.startswith("roller")
    backlash = family.endswith("_backlash")
    variant = "roller" if roller else "walk"
    layout = json.loads((CAD / "control_layout.json").read_text(encoding="utf-8"))
    joints = [item["name"] for item in layout["policy_joints"]]
    urdf = CAD / layout["urdf_by_variant"][variant]
    robot = ET.parse(ASSETS / f"robot_{family}.xml")
    metadata = robot.find("./custom/text[@name='openmd_v2_urdf_sha256']")
    assert metadata.attrib["data"] == hashlib.sha256(urdf.read_bytes()).hexdigest()
    source_mass = sum(float(b.attrib["value"]) for b in ET.parse(urdf).findall("./link/inertial/mass"))

    model = mujoco.MjModel.from_xml_path(str(ASSETS / f"scene_{family}.xml"))
    data = mujoco.MjData(model)
    assert model.body_mass.sum() == pytest.approx(source_mass, abs=1e-10)
    assert model.nu == 14
    assert model.nq == 21 + 4 * roller + 14 * backlash
    assert [model.actuator(i).name for i in range(model.nu)] == joints
    active_hinges = [model.joint(i).name for i in range(1, model.njnt)
                     if not model.joint(i).name.startswith("passive_")]
    assert active_hinges == joints
    assert "jaw_link" == model.body("jaw_link").name and model.body("jaw_link").jntnum[0] == 0
    contact_names = ({"LF_wheel_collision", "LR_wheel_collision", "RF_wheel_collision", "RR_wheel_collision"}
                     if roller else {"left_foot_collision", "right_foot_collision"})
    for name in contact_names:
        assert model.geom(name).contype[0] != 0
    for site in ("imu", "left_foot", "right_foot", "mouth_tip"):
        assert model.site(site).id >= 0
    mujoco.mj_resetDataKeyframe(model, data, model.key("INIT").id)
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        frame = data.site(side + "_foot").xmat.reshape(3, 3)
        assert frame[0, 0] > .99 and frame[2, 2] > .99
    mouth_forward = data.site("mouth_tip").xmat.reshape(3, 3)[:, 0]
    assert mouth_forward[0] > .95 and -.4 < mouth_forward[2] < -.05
    head = data.body("bottom_head_shell").xmat.reshape(3, 3)
    up = np.fromstring(robot.find("custom/numeric[@name='openmd_v2_head_up_axis']").get("data"), sep=" ")
    assert head @ up == pytest.approx([0., 0., 1.], abs=1e-8)
    for key in ("INIT", "STAND", "SIT", "FOLD"):
        mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
        mujoco.mj_forward(model, data)
        for name, value in zip(joints, data.ctrl, strict=True):
            assert data.qpos[model.joint(name).qposadr[0]] == pytest.approx(value)
        distances = [mujoco.mj_geomDistance(model, data, model.geom("floor").id, model.geom(name).id, 1, None)
                     for name in contact_names]
        assert abs(min(distances)) < 2e-4
    mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    mujoco.mj_forward(model, data)
    assert model.key("STAND").qpos[2] == pytest.approx(.140705 if roller else .117580, abs=.0001)
    for side in ("left", "right"):
        xy = np.fromstring(robot.find(f"custom/numeric[@name='openmd_v2_{side}_toe_xy']").get("data"), sep=" ")
        assert xy[0] > data.site(side + "_foot").xpos[0]
        assert xy[1] == pytest.approx(data.site(side + "_foot").xpos[1])
    if roller:
        for end in ("LF", "RF", "LR", "RR"):
            joint = model.joint(f"passive_{end}_wheel")
            assert not joint.limited[0]
            # At the contact patch a positive axle rotation moves the tread backward, propelling the chassis +X.
            axis = data.xaxis[joint.id]
            assert np.cross(axis, [0., 0., -1.])[0] < -.99
        for side in ("L", "R"):
            assert data.xanchor[model.joint(f"passive_{side}F_wheel").id, 0] > data.xanchor[model.joint(f"passive_{side}R_wheel").id, 0]
        assert model.geom("LF_wheel_collision").condim[0] >= 3
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()


@pytest.mark.parametrize("variant", ("walk", "roller"))
def test_training_coordinates_reproduce_cad_motion_and_inertials(variant):
    layout = json.loads((CAD / "control_layout.json").read_text(encoding="utf-8"))
    p = CAD / layout["urdf_by_variant"][variant]
    source = ET.parse(p).getroot()
    compiler = ET.SubElement(ET.SubElement(source, "mujoco"), "compiler")
    compiler.attrib.update(discardvisual="true", fusestatic="false", strippath="true",
                           meshdir=(p.parents[1] / "meshes/stl").as_posix())
    spec = mujoco.MjSpec.from_string(ET.tostring(source, encoding="unicode"))
    spec.body("base_link").add_freejoint()
    cad = spec.compile()
    model = mujoco.MjModel.from_xml_path(str(ASSETS / f"robot_{variant}.xml"))
    src, dst = mujoco.MjData(cad), mujoco.MjData(model)
    src.qpos[:7] = dst.qpos[:7]
    body_names = {"base_link": "trunk_base", "neck_link": "neck", "head_pitch_link": "neck_pitch",
                  "head_yaw_link": "yaw_roll_motion", "head_roll_link": "bottom_head_shell", "yaw_link": "jaw_link"}
    for i, j in enumerate(layout["policy_joints"]):
        value = (-1) ** i * (i+1)*.012
        src.qpos[cad.joint(j["urdf_joint"]).qposadr[0]] = j["cad_to_control_axis_sign"] * value
        dst.qpos[model.joint(j["name"]).qposadr[0]] = value
    mujoco.mj_forward(cad, src)
    mujoco.mj_forward(model, dst)
    for link in source.findall("link"):
        old = link.attrib["name"]
        name = body_names.get(old, old)
        assert dst.body(name).xpos == pytest.approx(src.body(old).xpos, abs=1e-9)
        assert dst.body(name).xmat == pytest.approx(src.body(old).xmat, abs=1e-9)
        assert model.body(name).mass == pytest.approx(cad.body(old).mass, abs=1e-10)
        assert dst.body(name).xipos == pytest.approx(src.body(old).xipos, abs=1e-9)
        r1, r2 = dst.body(name).ximat.reshape(3, 3), src.body(old).ximat.reshape(3, 3)
        assert r1 @ np.diag(model.body(name).inertia) @ r1.T == pytest.approx(
            r2 @ np.diag(cad.body(old).inertia) @ r2.T, abs=1e-11)
