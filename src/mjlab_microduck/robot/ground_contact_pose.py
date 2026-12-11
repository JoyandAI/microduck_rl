"""Ground-tangent V2 initial states shared by training resets and native replay."""

from dataclasses import replace
from functools import partial

import mujoco
import numpy as np


POSES = ("stand", "prone", "supine", "side", "opposite_side")


def compile_replay_scene(cfg, scene_path):
    robot = cfg.scene.entities["robot"]
    scene = replace(robot, spec_fn=partial(robot.spec_fn, scene_path))
    model = scene.build().spec.compile()
    cfg.sim.mujoco.apply(model)
    return model


def floor_contacts(model):
    floor = model.geom("floor").id
    typ, affinity = model.geom_contype[floor], model.geom_conaffinity[floor]
    geoms = [g for g in range(model.ngeom) if g != floor and
             (model.geom_contype[g] & affinity or model.geom_conaffinity[g] & typ)]
    return floor, geoms


def ground_contact_pose(model, floor, geoms, pose, roll_deg=0.0):
    half = np.sqrt(0.5)
    orientations = {"stand": (1, 0, 0, 0), "prone": (half, 0, half, 0),
                    "supine": (half, 0, -half, 0), "side": (half, half, 0, 0),
                    "opposite_side": (half, -half, 0, 0)}
    if pose not in orientations:
        raise ValueError(f"Unknown starting pose {pose!r}")
    if not np.isfinite(roll_deg) or (roll_deg and pose not in ("prone", "supine")):
        raise ValueError("Body-axis roll requires a finite angle and a prone or supine pose")
    probe = mujoco.MjData(model)
    probe.qpos[:] = model.key("STAND").qpos
    probe.qpos[2] = 0.5
    probe.qpos[3:7] = orientations[pose]
    if roll_deg:
        half_angle = np.deg2rad(roll_deg) / 2
        local_z = np.array([np.cos(half_angle), 0., 0., np.sin(half_angle)])
        mujoco.mju_mulQuat(probe.qpos[3:7], probe.qpos[3:7].copy(), local_z)
    mujoco.mj_forward(model, probe)
    gap = min(mujoco.mj_geomDistance(model, probe, floor, geom, 1.0, None) for geom in geoms)
    probe.qpos[2] -= gap + .0001
    return probe.qpos.copy()
