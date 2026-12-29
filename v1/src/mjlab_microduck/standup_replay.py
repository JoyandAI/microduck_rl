"""Shared OpenMD V1 actor contract and StandUp start poses."""

import mujoco
import numpy as np
from onnxruntime import InferenceSession

from mjlab_microduck.robot import OPENMD_ASSETS

TASK_ID = "Mjlab-StandUp-Flat-OpenMD"
SCENE = OPENMD_ASSETS / "scene_stand.xml"
OBSERVATION_NAMES = (
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
    "command", "head_command", "body_command",
)
START_POSES = ("stand", "sit", "prone", "supine")


def select_task(requested: str | None, exported: str | None, standing_only: bool) -> bool:
    if requested and not standing_only:
        raise ValueError(f"--task {requested} requires a single --standing policy")
    if requested and exported and exported != requested:
        raise ValueError(f"ONNX task_id {exported!r} disagrees with --task {requested!r}")
    return standing_only and (requested or exported) == TASK_ID


def policy_settings(
    model: mujoco.MjModel, session: InferenceSession, action_scale: float | None,
) -> tuple[np.ndarray, float | np.ndarray]:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1 or len(outputs) != 1 or model.nu != 14
        or len(inputs[0].shape) != 2 or inputs[0].shape[1] != 61
        or len(outputs[0].shape) != 2 or outputs[0].shape[1] != model.nu
    ):
        raise ValueError("OpenMD V1 expects one [batch,61] input and one [batch,14] output")
    meta = session.get_modelmeta().custom_metadata_map
    ids = model.actuator_trnid[:, 0]
    joints = [model.joint(j).name for j in ids]
    declared_ids = ids
    if "joint_names" in meta and meta["joint_names"].split(",") != joints:
        # mjlab exports include interleaved passive backlash joints in joint metadata.
        declared_ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        names = [model.joint(j).name for j in declared_ids]
        if (meta["joint_names"].split(",") != names
                or [n for n in names if not n.startswith("passive_")] != joints):
            raise ValueError("ONNX joint_names do not match the OpenMD V1 actuators")
    if "observation_names" in meta and tuple(meta["observation_names"].split(",")) != OBSERVATION_NAMES:
        raise ValueError("ONNX observation_names do not match the OpenMD V1 actor")
    stand = model.key("STAND").qpos
    home = stand[model.jnt_qposadr[ids]].astype(np.float32)
    if "default_joint_pos" in meta:
        declared = np.asarray(meta["default_joint_pos"].split(","), dtype=np.float32)
        expected = stand[model.jnt_qposadr[declared_ids]]
        # mjlab writes joint metadata to three decimal places.
        if declared.shape != expected.shape or not np.allclose(declared, expected, atol=.00051, rtol=0):
            raise ValueError("ONNX default_joint_pos does not match the OpenMD STAND keyframe")
    if "action_scale" in meta:
        scales = np.asarray(meta["action_scale"].split(","), dtype=np.float32)
        if scales.size not in (1, model.nu) or not np.isfinite(scales).all():
            raise ValueError("Invalid ONNX action_scale")
        if action_scale is not None and not np.allclose(scales, action_scale):
            raise ValueError("--action-scale disagrees with ONNX action_scale")
        action_scale = float(scales[0]) if np.all(scales == scales[0]) else scales
    return home, 1.0 if action_scale is None else action_scale


def set_start_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: str) -> None:
    """Place reproducible unperturbed poses in the independent flat scene."""
    if pose not in START_POSES:
        raise ValueError(f"Unknown StandUp pose {pose!r}")
    mujoco.mj_resetDataKeyframe(model, data, model.key("SIT" if pose == "sit" else "STAND").id)
    if pose in ("prone", "supine"):
        root = int(model.joint("trunk_base_freejoint").qposadr[0])
        half = np.sqrt(0.5)
        data.qpos[root + 3:root + 7] = (half, 0, half if pose == "prone" else -half, 0)
        mujoco.mj_forward(model, data)
        floor = model.geom("floor").id
        active = np.flatnonzero((model.geom_bodyid != 0) & (model.geom_contype != 0))
        gap = min(mujoco.mj_geomDistance(model, data, floor, g, 1., None) for g in active)
        data.qpos[root + 2] += 0.001 - gap
    mujoco.mj_forward(model, data)
