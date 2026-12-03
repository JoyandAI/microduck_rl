"""Resolve the V2 geometry and task props for native MuJoCo playback."""

from pathlib import Path

import mujoco
from mjlab_microduck.robot.openmd_v2_constants import ASSET_DIR, V2Family


def replay_scene(task_id: str | None, rollers: bool, body_contacts: bool) -> Path:
    if task_id:
        from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS

        families = {task.task_id: task.family for task in TASKS}
        if task_id not in families:
            raise ValueError(f"Unknown V2 task {task_id!r}. Use list-envs to find its complete ID.")
        family = families[task_id]
        if rollers and not family.rollers:
            raise ValueError(f"--roller conflicts with {task_id}")
        if body_contacts and family in (V2Family.WALK, V2Family.WALK_BACKLASH):
            raise ValueError("This skill needs body contacts. Select a StandUp or VelStand scene.")
    elif rollers:
        family = V2Family.ROLLER
    elif body_contacts:
        family = V2Family.STAND
    else:
        family = V2Family.WALK_BACKLASH
    return ASSET_DIR / f"scene_{family.value}.xml"


def replay_spec(scene: Path, kick_sides):
    """Attach the training ball once and retain the per-foot, V2-specific spawn offsets."""
    spec = mujoco.MjSpec.from_file(str(scene))
    placements = {}
    if kick_sides:
        from mjlab.tasks.registry import load_env_cfg
        import mjlab_microduck.tasks  # Registers project tasks with mjlab.

        if any("wheel" in joint.name for joint in spec.joints):
            raise ValueError("The V2 kick policies require the flat-foot robot.")
        for side in kick_sides:
            cfg = load_env_cfg(f"Mjlab-BallKick-Flat-{side.title()}-OpenMD-V2", play=True)
            reset = cfg.events["reset_ball"].params
            placements[side] = (*reset["offset"], reset["ball_radius"])
            if spec.joint("ball_free") is None:
                ball = cfg.scene.entities["ball"].spec_fn()
                spec.attach(ball, prefix="", frame=spec.worldbody.add_frame())
    return spec, placements


def backlash_encoder_addresses(model: mujoco.MjModel):
    """Return output-side gear-play coordinates, excluding the independent wheel joints."""
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                          f"passive_{model.joint(int(joint_id)).name}_backlash")
        for joint_id in model.actuator_trnid[:, 0]
    ]
    if all(joint < 0 for joint in joints):
        return None, None
    if any(joint < 0 for joint in joints):
        raise ValueError("Expected a V2 backlash hinge for every actuated joint")
    return model.jnt_qposadr[joints].copy(), model.jnt_dofadr[joints].copy()
