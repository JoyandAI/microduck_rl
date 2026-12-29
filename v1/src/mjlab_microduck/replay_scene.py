"""V1 native MuJoCo scenes, task props and output-side encoders."""

from pathlib import Path

import mujoco
from bam.mujoco import MujocoController

from mjlab_microduck import standup_replay
from mjlab_microduck.robot import BALL_XML, OPENMD_ASSETS


def resolve_scene(
    scene: Path | None = None,
    *,
    task: str | None = None,
    standing: bool = False,
    skill: bool = False,
) -> Path:
    if task and not task.endswith(("-OpenMD", "-OpenMD-Left", "-OpenMD-Right")):
        raise ValueError(f"Expected a V1 OpenMD task, got {task!r}")
    if task and task.startswith(("Mjlab-BallKick-", "Mjlab-Roulade-", "Mjlab-SitStand-", "Mjlab-GroundPick-")):
        skill = True
    if scene is not None:
        path = Path(scene).resolve()
        if path.parent != OPENMD_ASSETS or not path.match("scene_*.xml") or not path.is_file():
            raise ValueError(f"--scene must select a V1 scene from {OPENMD_ASSETS}")
    elif skill or task == standup_replay.TASK_ID:
        path = standup_replay.SCENE
    elif standing or (task and task.startswith("Mjlab-VelStand-")):
        path = OPENMD_ASSETS / ("scene_allcollisions_backlash.xml" if task and "-Backlash-" in task
                         else "scene_allcollisions.xml")
    elif task and "-Backlash-" not in task:
        path = OPENMD_ASSETS / "scene_walk.xml"
    else:
        path = OPENMD_ASSETS / "scene_walk_backlash.xml"

    if task == standup_replay.TASK_ID and path != standup_replay.SCENE:
        raise ValueError(f"{task} requires {standup_replay.SCENE.name}")
    if skill and path.name.startswith("scene_walk"):
        raise ValueError("This skill requires body contacts. Use scene_stand.xml.")
    return path


def load_spec(scene: Path, *, ball: bool = False) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(scene))
    if scene != standup_replay.SCENE:
        # Match FULL_COLLISION on active robot geoms without modifying the floor.
        for geom in spec.geoms:
            if geom.name == "floor" or not geom.contype:
                continue
            foot = geom.name in ("left_foot_collision", "right_foot_collision")
            geom.conaffinity = 1
            geom.condim = 3 if foot else 1
            geom.priority = int(foot)
    if ball:
        prop = mujoco.MjSpec.from_file(str(BALL_XML))
        spec.attach(prop, prefix="", frame=spec.worldbody.add_frame())
    return spec


def backlash_addresses(model: mujoco.MjModel):
    ids = [
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{model.joint(jid).name}_backlash"
        )
        for jid in model.actuator_trnid[:, 0]
    ]
    if all(jid < 0 for jid in ids):
        return None, None
    if any(jid < 0 for jid in ids):
        raise ValueError("Expected a backlash hinge for every actuator")
    return model.jnt_qposadr[ids], model.jnt_dofadr[ids]


class EncoderController(MujocoController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backlash_pos, self.backlash_vel = backlash_addresses(self.mujoco_model)

    def update(self):
        if self.backlash_pos is None:
            super().update()
            return
        # P error = target - (shaft + play). Back-EMF and friction stay motor-side.
        target = self.q_target
        self.q_target = target - self.mujoco_data.qpos[self.backlash_pos]
        try:
            super().update()
        finally:
            self.q_target = target
