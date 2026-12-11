"""Compile V2 train/play scenes on CPU and check task contacts and HOME support."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import Scene
from mjlab.tasks.registry import list_tasks, load_env_cfg


ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad/openmd_v2"
ASSETS = ROOT / "src/mjlab_microduck/robot/openmd_v2"
CORE_TASKS = {
    "Mjlab-Velocity-Flat-OpenMD-V2",
    "Mjlab-Velocity-Flat-Backlash-OpenMD-V2",
    "Mjlab-Velocity-Flat-Rollers-OpenMD-V2",
    "Mjlab-StandUp-Flat-OpenMD-V2",
    "Mjlab-VelStand-Flat-OpenMD-V2",
}
SOLES = {"left_foot_collision", "right_foot_collision"}
WHEELS = {f"{position}_wheel_collision" for position in ("LF", "LR", "RF", "RR")}


def verify_registration(registered: Iterable[str]) -> None:
    from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS
    missing = (CORE_TASKS | {task.task_id for task in TASKS}).difference(registered)
    if missing:
        raise ValueError(f"Missing V2 task registrations: {sorted(missing)}")


def _probe_home(model: mujoco.MjModel, support: set[str], family: str) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    mujoco.mj_forward(model, data)
    root_id = model.body("robot/trunk_base").id
    joint_id = model.body_jntadr[root_id]
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("V2 trunk has no floating base")
    qadr = model.jnt_qposadr[joint_id]
    stand = ET.parse(ASSETS / f"scene_{family}.xml").find("keyframe/key[@name='STAND']")
    if stand is None:
        raise ValueError(f"{family}: missing STAND keyframe")
    stand_qpos = np.fromstring(stand.attrib["qpos"], sep=" ")
    if not np.allclose(data.qpos[qadr:qadr + len(stand_qpos)], stand_qpos, rtol=0, atol=1e-6):
        raise ValueError(f"{family}: robot HOME differs from the generated STAND keyframe")
    floors = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    if len(floors) != 1:
        raise ValueError(f"Expected a single flat ground plane, found {len(floors)}")
    floor = int(floors[0])
    distances = {
        name: float(mujoco.mj_geomDistance(model, data, floor, model.geom("robot/" + name).id, 1, None))
        for name in sorted(support)
    }
    # A small translation tests active masks even when the nominal HOME just touches.
    home_z = float(data.qpos[qadr + 2])
    lowest = min(distances.values())
    if abs(lowest) > 0.003:
        raise ValueError(f"HOME is {lowest:.6f} m from first support, root z={home_z:.6f}")
    data.qpos[qadr + 2] -= lowest + 0.0005
    mujoco.mj_forward(model, data)
    contacts = set()
    for item in data.contact:
        pair = (item.geom1, item.geom2)
        if floor in pair:
            other = model.geom(pair[1] if pair[0] == floor else pair[0]).name
            if other.startswith("robot/"):
                contacts.add(other.removeprefix("robot/"))
    if contacts != support:
        raise ValueError(f"HOME contacts {contacts}, expected {support}; initial gaps={distances}")
    # This is a native, zero-torque contact probe; PPO and BAM closed-loop stability need a rollout.
    data.ctrl[:] = 0
    mujoco.mj_step(model, data)
    if not np.isfinite(data.qacc).all() or any(data.warning.number):
        raise ValueError(f"{family}: native HOME contact step produced a nonfinite acceleration or solver warning")
    return {"home_z_m": home_z, "support_gaps_m": distances, "home_contacts": sorted(contacts)}


def audit_task(task: str, cfg: ManagerBasedRlEnvCfg) -> dict:
    from mjlab_microduck.robot.contact_signature import robot_contact_sha256
    from mjlab_microduck.robot.toe_contact import HEAD, head_foot_pairs
    from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS

    recipe = next((t for t in TASKS if t.task_id == task), None)
    if recipe is None:
        raise ValueError(f"Expected a registered V2 task, got {task}")
    family = recipe.family.value
    roller = family.startswith("roller")
    backlash = family.endswith("_backlash")
    support = WHEELS if roller else SOLES
    layout = json.loads((CAD / "control_layout.json").read_text(encoding="utf-8"))
    urdf = CAD / layout["urdf_by_variant"]["roller" if roller else "walk"]
    source_hash = hashlib.sha256(urdf.read_bytes()).hexdigest()
    robot_cfg = cfg.scene.entities["robot"]
    source = robot_cfg.spec_fn()
    tags = {text.name: text.data for text in source.texts}
    if tags.get("openmd_v2_family") != family or tags.get("openmd_v2_urdf_sha256") != source_hash:
        raise ValueError(f"{task}: expected V2 asset {family} generated from {urdf.name} ({source_hash}), got {tags}")

    raw_xml = ASSETS / f"robot_{family}.xml"
    raw = mujoco.MjSpec.from_file(str(raw_xml))
    source_on = {g.name for g in raw.geoms if g.contype or g.conaffinity}
    required = set(support)
    if family.startswith(("stand", "allcollisions")) or family == "roller_stand":
        required.update(("top_head_shell_collision", "bottom_head_shell_collision", "jaw_collision"))
    if family.startswith("allcollisions") and not any(n.endswith("_servo_collision") for n in source_on):
        raise ValueError(f"{family}: missing servo impact collision geoms")
    if missing := required - source_on:
        raise ValueError(f"{family}: required collisions missing from source: {sorted(missing)}")
    servo, = robot_cfg.articulation.actuators
    if (servo.motor_name, servo.model, servo.kp_fw) != ("hd1910", "m6", 5):
        raise ValueError(f"{task}: expected the calibrated HD-1910 m6 actuator with kp_fw=5")
    from mjlab_microduck.actuator.friction_dr_bam import BacklashEncoderBamActuatorCfg
    if isinstance(servo, BacklashEncoderBamActuatorCfg) != backlash:
        raise ValueError(f"{task}: BAM encoder does not match the selected backlash model")
    if not np.isclose(cfg.decimation * cfg.sim.mujoco.timestep, 0.020):
        raise ValueError(f"{task}: expected a 50 Hz policy control loop")
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    if "feet_ground_contact" not in sensors:
        raise ValueError(f"{task}: missing feet_ground_contact sensor")
    if family.startswith("walk") or "foot_height_scan" in sensors:
        scan = sensors.get("foot_height_scan")
        if scan is None or [(f.entity, f.type, f.name) for f in scan.frame] != [
            ("robot", "site", "left_foot"), ("robot", "site", "right_foot")
        ]:
            raise ValueError(f"{task}: foot_height_scan must resolve the two V2 foot sites in policy order")

    scene_cfg = deepcopy(cfg.scene)
    scene_cfg.num_envs = 1
    scene = Scene(scene_cfg, device="cpu")
    model = scene.compile()
    expected = set(head_foot_pairs(recipe.head_foot_geoms))
    foot_geoms = {name for t in TASKS for name in t.head_foot_geoms}
    actual = []
    for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True):
        names = [model.geom(int(i)).name.removeprefix("robot/") for i in (a, b)]
        actual.extend((foot, head) for foot, head in (names, names[::-1])
                      if foot in foot_geoms and head in HEAD)
    missing, extra = expected - set(actual), set(actual) - expected
    if missing or extra or len(actual) != len(set(actual)):
        raise ValueError(f"{task}: missing head-foot pairs={sorted(missing)}, "
                         f"unexpected={sorted(extra)}, duplicates={len(actual) - len(set(actual))}")
    active = {
        model.geom(i).name.removeprefix("robot/") for i in range(model.ngeom)
        if model.geom(i).name.startswith("robot/") and (model.geom_contype[i] or model.geom_conaffinity[i])
    }
    lost = sorted(source_on - active)
    if lost or active - source_on:
        raise ValueError(f"{task}: lost_on_entity_build={lost}, unexpected={sorted(active - source_on)}")
    for name in ("imu", "left_foot", "right_foot", *(("mouth_tip",) if "GroundPick" in task else ())):
        model.site("robot/" + name)
    foot_sensor = sensors["feet_ground_contact"]
    expected_targets = support if foot_sensor.primary.mode == "geom" else {"foot_left_link", "foot_right_link"}
    contact_targets = {
        name.removeprefix("feet_ground_contact_").removesuffix("_found")
        for i in range(model.nsensor) if (name := model.sensor(i).name).startswith("feet_ground_contact_")
        and name.endswith("_found")
    }
    if contact_targets != expected_targets:
        raise ValueError(f"{task}: feet_ground_contact targets {contact_targets}, expected {expected_targets}")

    policy = [record["name"] for record in layout["policy_joints"]]
    action = cfg.actions["joint_pos"]
    if tuple(action.actuator_names) != tuple(policy) or not action.preserve_order:
        raise ValueError(f"{task}: policy action selector does not preserve the 14-channel CAD mapping")
    actuator_ids = [i for i in range(model.nu) if model.actuator(i).name.startswith("robot/")]
    joint_ids = model.actuator_trnid[actuator_ids, 0]
    actuated = [model.joint(i).name.removeprefix("robot/") for i in joint_ids]
    if actuated != policy:
        raise ValueError(f"{task}: actuator target order {actuated}, expected {policy}")
    calibration_path = ROOT / "vendor/bam/bam/params/hd1910/m6.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    armature = model.dof_armature[model.jnt_dofadr[joint_ids]]
    if not np.allclose(armature, calibration["armature"], rtol=1e-6, atol=0):
        raise ValueError(f"{task}: compiled armature does not match {calibration_path}")
    if servo.vin_range is not None:
        limit = max(servo.vin_range) * calibration["kt"] / calibration["R"]
        if not np.all(model.actuator_forcelimited[actuator_ids]) or not np.allclose(
            model.actuator_forcerange[actuator_ids], (-limit, limit)
        ):
            raise ValueError(f"{task}: compiled m6 torque limit differs from the configured voltage envelope")
    robot_joints = [model.joint(i).name[6:] for i in range(model.njnt)
                    if model.joint(i).name.startswith("robot/") and model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    passive = {"passive_" + joint + "_backlash" for joint in policy} if backlash else set()
    if roller:
        passive.update("passive_" + n.removesuffix("_collision") for n in WHEELS)
    if set(robot_joints) != set(policy) | passive:
        raise ValueError(f"{task}: unexpected passive, jaw or missing joints: {set(robot_joints) ^ (set(policy) | passive)}")
    return {
        "task": task, "family": family, "urdf_sha256": source_hash,
        "mjcf_sha256": hashlib.sha256(raw_xml.read_bytes()).hexdigest(),
        "actuator_count": len(actuated), "nq_robot": 7 + len(robot_joints),
        "active_geom_count": len(active), "lost_on_entity_build": lost,
        "head_foot_pair_count": len(actual),
        "robot_contact_sha256": robot_contact_sha256(model, prefix="robot/"),
        **_probe_home(model, support, family),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", help="Audit just these V2 tasks (repeatable)")
    parser.add_argument("--mode", choices=("train", "play", "both"), default="both")
    parser.add_argument("--json", type=Path, help="Write the completed CPU audit as JSON")
    args = parser.parse_args()
    import mjlab_microduck.tasks
    if not Path(mjlab_microduck.tasks.__file__).resolve().is_relative_to(ROOT / "src"):
        raise ValueError("Install this V2 project into the active environment before auditing")
    registered = list_tasks()
    verify_registration(registered)
    selected = args.task or sorted(t for t in registered if t.endswith("-OpenMD-V2"))
    results = []
    for task in selected:
        for mode in (("train", "play") if args.mode == "both" else (args.mode,)):
            cfg = load_env_cfg(task, play=mode == "play")
            result = {"mode": mode, **audit_task(task, cfg)}
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    if args.json:
        report = {"mujoco": mujoco.__version__, "tasks": results}
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
