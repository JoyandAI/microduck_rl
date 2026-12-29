import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad/openmd_v1"


def test_urdf_and_training_meshes_resolve_to_the_same_files():
    relative = CAD / "urdf/openmicroduck_relative_path.urdf"
    ros = CAD / "urdf/openmicroduck.urdf"
    assert ros.read_bytes().replace(b"package://ros_description/", b"../") == relative.read_bytes()
    meshes = {p.resolve() for p in (CAD / "meshes/stl").glob("*.stl")}
    assert meshes
    references = ET.parse(relative).findall(".//mesh")
    assert {(relative.parent / m.attrib["filename"]).resolve() for m in references} == meshes
    for mesh in references:
        np.testing.assert_array_equal(np.fromstring(mesh.attrib["scale"], sep=" "), [0.001] * 3)
    for scene in sorted(CAD.glob("scene_*.xml")):
        model = mujoco.MjModel.from_xml_path(str(scene))
        assert model.nu == 14
        assert model.nmesh == len(meshes)


def test_control_layout_matches_urdf_and_mjcf():
    layout = json.loads((CAD / "control_layout.json").read_text(encoding="utf-8"))
    urdf = ET.parse(CAD / layout["urdf"])
    joints = {j.attrib["name"]: j for j in urdf.findall("joint[@type='revolute']")}
    assert len(joints) == len(layout["policy_joints"]) == 14
    assert {entry["urdf_joint"] for entry in layout["policy_joints"]} == set(joints)
    for model_name in ("walk", "stand", "allcollisions"):
        model = mujoco.MjModel.from_xml_path(str(CAD / f"robot_{model_name}.xml"))
        for index, entry in enumerate(layout["policy_joints"]):
            source = joints[entry["urdf_joint"]]
            joint = model.joint(int(model.actuator_trnid[index, 0]))
            assert joint.name == entry["name"]
            limit = source.find("limit")
            np.testing.assert_allclose(joint.range, [float(limit.get(k)) for k in ("lower", "upper")])
            np.testing.assert_array_equal(joint.axis, np.fromstring(source.find("axis").get("xyz"), sep=" "))
            origin = source.find("origin")
            body = model.body(int(joint.bodyid[0]))
            np.testing.assert_allclose(body.pos, np.fromstring(origin.get("xyz"), sep=" "), atol=1e-8)
            expected = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            actual = Rotation.from_quat(np.roll(body.quat, -1))
            assert (expected.inv() * actual).magnitude() < 1e-5


def test_policy_digests():
    directory = ROOT / "policies"
    rows = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {path: digest for digest, path in (row.split() for row in rows)}
    assert len(expected) == len(rows)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    models = manifest["models"]
    assert len(models) == len(expected) > 0
    assert {m["file"]: m["sha256"] for m in models.values()} == expected
    assert {p.name for p in directory.glob("*.onnx")} == expected.keys()
    for path, digest in expected.items():
        assert hashlib.sha256((directory / path).read_bytes()).hexdigest() == digest
