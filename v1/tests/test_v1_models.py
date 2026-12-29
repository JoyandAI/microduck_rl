"""Check V1 scene files, source keyframes and task coverage without regenerating assets."""

import json
import runpy
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAD = Path("cad/openmd_v1")
VARIANTS = {"walk", "walk_backlash", "stand", "allcollisions", "allcollisions_backlash"}


def test_raw_mjcf_matches_the_v1_layout_and_all_scene_keyframes():
    raw = mujoco.MjModel.from_xml_path(str(ROOT / CAD / "openmicroduck_flat_scene.xml"))
    layout = json.loads((ROOT / CAD / "control_layout.json").read_text(encoding="utf-8"))
    joints = layout["policy_joints"]
    assert raw.nq == 21 and raw.nu == 0 and raw.nmesh == 55
    assert [raw.joint(i).name for i in range(1, raw.njnt)] == [j["urdf_joint"] for j in joints]
    for variant in VARIANTS:
        scene = mujoco.MjModel.from_xml_path(str(ROOT / CAD / f"scene_{variant}.xml"))
        targets = scene.actuator_trnid[:, 0]
        assert [scene.joint(i).name for i in targets] == [j["name"] for j in joints]
        for key in ("INIT", "STAND", "SIT", "FOLD"):
            pose = raw.key(key).qpos
            actual = scene.key(key)
            np.testing.assert_allclose(actual.qpos[:7], pose[:7])
            np.testing.assert_allclose(actual.qpos[scene.jnt_qposadr[targets]], pose[7:])
            np.testing.assert_allclose(actual.ctrl, pose[7:])
            if variant.endswith("_backlash"):
                np.testing.assert_array_equal(actual.qpos[8::2], np.zeros(14))


def test_v1_training_scenes_reference_their_matching_robots():
    import xml.etree.ElementTree as ET

    assets = ROOT / CAD
    for kind in ("robot", "scene"):
        expected = {f"{kind}_{variant}.xml" for variant in VARIANTS}
        assert {path.name for path in assets.glob(f"{kind}_*.xml")} == expected
    meshes = {path.relative_to(assets).as_posix() for path in (assets / "meshes/stl").glob("*.stl")}
    for variant in VARIANTS:
        scene = ET.parse(assets / f"scene_{variant}.xml")
        (include,) = scene.findall("include")
        assert include.get("file") == f"robot_{variant}.xml"
        robot = ET.parse(assets / include.attrib["file"])
        assert {mesh.attrib["file"] for mesh in robot.findall("asset/mesh")} == meshes


def test_preflight_covers_every_v1_task(capsys):
    from mjlab.tasks.registry import list_tasks

    preflight = runpy.run_path(str(ROOT / "scripts/check_openmd_training.py"))
    registered = {name for name in list_tasks() if "-OpenMD" in name}
    assert len(registered) == 14
    assert registered == set(preflight["TASK_SPECS"])
    preflight["check_training"]()
    output = capsys.readouterr().out.splitlines()
    assert {line.split()[0] for line in output if line.startswith("Mjlab-")} == registered
