"""Audit V2 StandUp contact filtering, load-bearing surfaces and CAD shell interference."""
from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "src/mjlab_microduck/robot/openmd_v2/scene_stand.xml"
TASK = "Mjlab-StandUp-Flat-OpenMD-V2"
HEAD = ("top_head_shell_collision", "bottom_head_shell_collision")
TORSO = ("body_left_shell_collision", "body_right_shell_collision")
NECK_AXES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def compile_variant(spec, variant):
    spec = spec.copy()
    for geom in spec.geoms:
        name = geom.name.removeprefix("robot/")
        if not name.endswith("_collision") or not geom.contype:
            continue
        if variant == "all":
            geom.contype, geom.conaffinity = 1, 1
        elif variant == "baseline":
            geom.contype, geom.conaffinity = 1, 0
        elif variant == "shells":
            geom.contype = 3 if name in HEAD else 1
            geom.conaffinity = 2 if name in TORSO else 0
        elif variant != "source":
            raise ValueError(variant)
    return spec.compile()


def keyframes(model):
    prefix = "robot/" if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/trunk_base") >= 0 else ""
    robot = ET.parse(SCENE.parent / "robot_stand.xml")
    qadr = [model.jnt_qposadr[model.joint(prefix + act.attrib["joint"]).id] for act in robot.findall("./actuator/position")]
    free, = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    base = model.jnt_qposadr[free]
    result = {}
    for key in ET.parse(SCENE).findall("./keyframe/key"):
        pose = np.fromstring(key.attrib["qpos"], sep=" ")
        qpos = model.qpos0.copy()
        qpos[base:base + 7] = pose[:7]
        qpos[qadr] = pose[7:]
        result[key.attrib["name"]] = qpos
    return result


def air_contacts(model, pose, angles, data=None):
    data = mujoco.MjData(model) if data is None else data
    data.qpos[:] = pose
    free, = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    data.qpos[model.jnt_qposadr[free] + 2] += .5
    prefix = "robot/" if model.joint(free).name.startswith("robot/") else ""
    for joint, angle in angles.items():
        data.qpos[model.jnt_qposadr[model.joint(prefix + joint).id]] = angle
    mujoco.mj_forward(model, data)
    pairs = {}
    for contact in data.contact:
        pair = "|".join(sorted(model.geom(g).name.removeprefix("robot/") for g in contact.geom))
        pairs[pair] = max(pairs.get(pair, 0.), -1000 * contact.dist)
    return data, pairs


class TriangleSurfaces:
    """Intersect the original triangles using MuJoCo's mesh ray BVH, independent of the convex contact solver."""
    def __init__(self, model):
        self.model = model
        self.edges = {}
        self.prefix = "robot/" if model.joint(0).name.startswith("robot/") else ""

    def crossing(self, data, a, b):
        model = self.model
        ids = [model.geom(self.prefix + name).id for name in (a, b)]
        vertices = {}
        for geom in ids:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices[geom] = model.mesh_vert[start:start + count] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            if mesh not in self.edges:
                start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
                faces = model.mesh_face[start:start + count]
                self.edges[mesh] = np.unique(np.sort(faces[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2), axis=1), axis=0)
        for src, target in (ids, ids[::-1]):
            target_v = vertices[target]
            segments = vertices[src][self.edges[model.geom_dataid[src]]]
            segments = segments[(segments.max(axis=1) >= target_v.min(axis=0)).all(axis=1)
                                & (segments.min(axis=1) <= target_v.max(axis=0)).all(axis=1)]
            origins = segments[:, 0]
            rays = segments[:, 1] - origins
            lengths = np.linalg.norm(rays, axis=1)
            keep = lengths > 2e-7
            lengths = lengths[keep]
            for origin, ray, length in zip(origins[keep], rays[keep] / lengths[:, None], lengths, strict=True):
                dist = mujoco.mj_rayMesh(model, data, target, origin, ray)
                if 1e-7 < dist < length - 1e-7:
                    return (origin + dist * ray).tolist()
        return None


def ground_probes(model, keys):
    cases = {
        "left_foot_collision": ("STAND", 0, 0), "right_foot_collision": ("STAND", 0, 0),
        "top_head_shell_collision": ("STAND", 0, -150),
        "bottom_head_shell_collision": ("SIT", 30, -120), "jaw_collision": ("STAND", 120, -15),
        "body_left_shell_collision": ("SIT", 60, -120), "body_right_shell_collision": ("SIT", 120, -60),
    }
    floor, = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    active = [i for i in range(model.ngeom) if i != floor and model.geom_contype[i]]
    free, = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    base = model.jnt_qposadr[free]
    data = mujoco.MjData(model)
    results = {}
    for name, (key, roll, pitch) in cases.items():
        data.qpos[:] = keys[key]
        data.qpos[base + 2] = .5
        data.qpos[base + 3:base + 7] = Rotation.from_euler("xy", (roll, pitch), degrees=True).as_quat(scalar_first=True)
        for i, jid in enumerate(model.actuator_trnid[:, 0]):
            if model.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE:
                data.ctrl[i] = data.qpos[model.jnt_qposadr[jid]]
        mujoco.mj_forward(model, data)
        gap = min(mujoco.mj_geomDistance(model, data, floor, i, 1., None) for i in active)
        data.qpos[base + 2] -= gap + .0005
        mujoco.mj_forward(model, data)
        loads, dimensions = {}, {}
        for i, con in enumerate(data.contact):
            if floor not in con.geom:
                continue
            other = next(g for g in con.geom if g != floor)
            other_name = model.geom(other).name.removeprefix("robot/")
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            loads[other_name] = loads.get(other_name, 0.) + float(force[0])
            dimensions[other_name] = int(con.dim)
        results[name] = {"key": key, "roll_deg": roll, "pitch_deg": pitch, "press_mm": .5,
                         "normal_force_n": loads, "contact_dimensions": dimensions}
    return results


def geometry(model):
    geoms = {}
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        body = model.geom_bodyid[i]
        name = model.geom(i).name.removeprefix("robot/")
        label = "ground" if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE else name
        geoms[label] = dict(name=name, body=model.body(body).name.removeprefix("robot/"),
                            welded_to=model.body(model.body_weldid[body]).name.removeprefix("robot/"),
                            parent=model.body(model.body_parentid[body]).name.removeprefix("robot/"),
                            contype=int(model.geom_contype[i]), conaffinity=int(model.geom_conaffinity[i]),
                            condim=int(model.geom_condim[i]), friction=model.geom_friction[i].tolist(),
                            priority=int(model.geom_priority[i]), solref=model.geom_solref[i].tolist(),
                            solimp=model.geom_solimp[i].tolist())
    return {"geoms": geoms, "exclude_signature": model.exclude_signature.tolist(), "pair_count": model.npair,
            "filter_parent_enabled": not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)}


def air_sweep(model, keys):
    prefix = "robot/" if model.joint(0).name.startswith("robot/") else ""
    data = mujoco.MjData(model)
    poses = [(name, {}) for name in ("STAND", "SIT", "FOLD")]
    for axis in NECK_AXES:
        lo, hi = model.jnt_range[model.joint(prefix + axis).id]
        poses.extend(("STAND", {axis: float(q)}) for q in np.linspace(lo, hi, 33))
    poses.extend(("STAND", dict(zip(NECK_AXES, angles, strict=True)))
                 for angles in product((-.85, .35), (-1., .35), (-.65, .65), (-.3, .3)))
    return [{"key": name, "joint_rad": angles, "pairs_mm": air_contacts(model, keys[name], angles, data)[1]}
            for name, angles in poses]


def shell_onset(model, key, yaw, roll, surfaces):
    """Find the first hull and triangle contact going from HOME pitch towards the lower limit."""
    start = key[model.jnt_qposadr[model.joint("head_pitch").id]]
    end = model.jnt_range[model.joint("head_pitch").id, 0]
    data = mujoco.MjData(model)
    pairs = list(product(TORSO, HEAD))
    def intersections(pitch, mesh):
        _, observed = air_contacts(model, key, {"head_pitch": pitch, "head_roll": roll, "head_yaw": yaw}, data)
        for a, b in pairs:
            pair = "|".join(sorted((a, b)))
            if pair in observed and (not mesh or surfaces.crossing(data, a, b) is not None):
                return {"pair": pair, "hull_depth_mm": observed[pair]}
        return None
    result = {"yaw_rad": yaw, "roll_rad": roll}
    for mesh, label in ((False, "hull"), (True, "stl")):
        prev = start
        for angle in np.linspace(start, end, 25):
            if hit := intersections(angle, mesh):
                first, last = prev, angle
                for _ in range(6):
                    mid = (first + last) / 2
                    if probe := intersections(mid, mesh):
                        last, hit = mid, probe
                    else:
                        first = mid
                result[label] = {"pitch_rad": float(last), **hit}
                break
            prev = angle
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab_microduck.standup_replay import NativeStandup
    native = load_env_cfg(TASK, play=True).scene.entities["robot"].spec_fn(SCENE)
    specs = {"cpu_scene": (native, None)}
    for mode in ("train", "play"):
        cfg = load_env_cfg(TASK, play=mode == "play")
        scene = deepcopy(cfg.scene)
        scene.num_envs = 1
        specs[mode] = (Scene(scene, device="cpu").spec, cfg.sim.mujoco)
    urdf = ROOT / "cad/openmd_v2/walk/urdf/microduck v2.urdf"
    report = {"mujoco": mujoco.__version__, "sha256": {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (SCENE, SCENE.parent / "robot_stand.xml", urdf)}, "models": {}}
    for mode, (spec, sim_options) in specs.items():
        profiles = {}
        for variant in ("source", "baseline", "all", "shells"):
            model = compile_variant(spec, variant)
            if sim_options is not None:
                sim_options.apply(model)
            keys = keyframes(model)
            profiles[variant] = {"geometry": geometry(model), "air": air_sweep(model, keys),
                                 "ground": ground_probes(model, keys)}
        report["models"][mode] = profiles
    runtime = NativeStandup().model
    keys = keyframes(runtime)
    report["models"]["cpu_replay"] = {"source": {"geometry": geometry(runtime),
        "air": air_sweep(runtime, keys), "ground": ground_probes(runtime, keys)}}
    model = compile_variant(native, "all")
    key = keyframes(model)["STAND"]
    surfaces = TriangleSurfaces(model)
    data, contacts = air_contacts(model, key, {})
    report["home_surface_witness"] = {
        pair: surfaces.crossing(data, *pair.split("|")) for pair in contacts}
    report["onset"] = [shell_onset(model, key, yaw, roll, surfaces)
                       for yaw, roll in ((0, 0), (.6, .25), (-.6, -.25), (.6, -.25), (-.6, .25))]
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["onset"], indent=2))


if __name__ == "__main__":
    main()
