"""Check physical contacts after mjlab builds each full-body V1 robot."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.robot.openmd_constants import (
    OPENMD_ALLCOLLISIONS_BACKLASH_XML,
    OPENMD_ALLCOLLISIONS_XML,
    OPENMD_STAND_XML,
)


def _compile(robot):
    entity = robot.build()
    entity.spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], contype=1, conaffinity=1
    )
    return entity.compile()


def _active(model):
    return {
        model.geom(i).name for i in range(model.ngeom)
        if model.geom(i).name != "floor" and (model.geom_contype[i] or model.geom_conaffinity[i])
    }


def _head_contacts(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    root = data.joint("trunk_base_freejoint").qpos
    root[:] = (0, 0, .5, 0, 0, 1, 0)
    mujoco.mj_forward(model, data)
    floor = model.geom("floor").id
    head = [
        i for i in range(model.ngeom)
        if model.geom(i).name in {
            "bottom_head_shell.001", "top_head_shell.001", "jaw.001",
            "bottom_head_shell_collision", "top_head_shell_collision", "jaw_collision",
        }
    ]
    distance = min(mujoco.mj_geomDistance(model, data, floor, i, 2., None) for i in head)
    root[2] -= distance + .001
    mujoco.mj_forward(model, data)
    contacts = []
    for k, contact in enumerate(data.contact):
        if floor in contact.geom:
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, k, force)
            other, = (i for i in contact.geom if i != floor)
            contacts.append((model.geom(other).name, contact.dist, force[0]))
    return contacts


@pytest.mark.parametrize(("task", "xml"), [
    ("Mjlab-StandUp-Flat-OpenMD", OPENMD_STAND_XML),
    ("Mjlab-VelStand-Flat-OpenMD", OPENMD_ALLCOLLISIONS_XML),
    ("Mjlab-VelStand-Flat-Backlash-OpenMD", OPENMD_ALLCOLLISIONS_BACKLASH_XML),
])
def test_full_body_collision_masks_and_head_load(task, xml):
    robot = load_env_cfg(task).scene.entities["robot"]
    raw = _compile(replace(robot, spec_fn=lambda: mujoco.MjSpec.from_file(str(xml))))
    training = _compile(robot)
    np.testing.assert_array_equal(training.body_mass, raw.body_mass)
    np.testing.assert_array_equal(training.body_inertia, raw.body_inertia)

    spec = robot.spec_fn()
    source = {g.name for g in spec.geoms if g.contype or g.conaffinity}
    assert source <= _active(training)
    assert len(_active(training)) >= len(_active(raw))
    for part in ("top_head_shell", "bottom_head_shell", "jaw", "neck_pitch", "trunk_base"):
        assert {part + ".001", part + "_collision"} & {raw.geom(i).name for i in range(raw.ngeom)}
        geom = training.geom(part + "_collision")
        assert geom.contype[0] and geom.conaffinity[0]

    contacts = _head_contacts(training)
    assert any(name == "top_head_shell_collision" and force > 0 for name, _, force in contacts)
    if xml == OPENMD_STAND_XML:
        assert _active(raw) == _active(training)
        assert _head_contacts(raw) == contacts
    elif "top_head_shell.001" not in _active(raw) and any(
        raw.geom(i).name == "top_head_shell.001" for i in range(raw.ngeom)
    ):
        assert not _head_contacts(raw)
