"""Resolve the V2 geometry and task props for native MuJoCo playback."""

from pathlib import Path

import mujoco
from mjlab_microduck.robot.openmd_v2_constants import ASSET_DIR, V2Family


def recovery_task_from_policies(*walking: str | Path | None, standing: str | Path | None = None,
                               roulade: str | Path | None = None, rollers: bool = False) -> str | None:
    """Match exported task IDs, using explicit skill slots for untagged recovery policies."""
    import onnx
    from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS

    tasks = {task.task_id: task for task in TASKS}
    selected = []
    foot_types = {True} if rollers else set()
    untagged = set()
    slots = [("walk", path) for path in walking]
    slots.extend([("stand", standing), ("roulade", roulade)])
    for slot, path in slots:
        if not path:
            continue
        actor = onnx.load(str(path), load_external_data=False)
        task_id = next((item.value for item in actor.metadata_props if item.key == "task_id"), None)
        task = tasks.get(task_id)
        if task is None:
            untagged.add(slot)
        else:
            foot_types.add(task.family.rollers)
            if task.has_head_foot_contacts:
                selected.append(task_id)
    if roulade:
        foot_types.add(False)
    if len(foot_types) > 1:
        raise ValueError("Policy slots mix flat feet and rollers; select matching policies and an explicit --task.")
    if selected:
        return selected[0]
    if "roulade" in untagged:
        return "Mjlab-Roulade-Flat-OpenMD-V2"
    if "stand" in untagged:
        return "Mjlab-RollerStandUp-Flat-OpenMD-V2" if any(foot_types) else "Mjlab-StandUp-Flat-OpenMD-V2"
    return None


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


def replay_spec(scene: Path, kick_sides, *, task_id: str | None = None):
    """Use the selected task's geometry and attach its training ball when requested."""
    if task_id or kick_sides:
        from mjlab.tasks.registry import load_env_cfg
        import mjlab_microduck.tasks  # Registers project tasks with mjlab.

    if task_id:
        spec = load_env_cfg(task_id, play=True).scene.entities["robot"].spec_fn(scene)
    else:
        spec = mujoco.MjSpec.from_file(str(scene))
    placements = {}
    if kick_sides:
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
