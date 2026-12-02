"""Build V2 training MJCFs from the two delivered URDFs and the control layout."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
CAD = HERE.parents[3] / "cad/openmd_v2"
FAMILIES = ("walk", "walk_backlash", "stand", "allcollisions", "allcollisions_backlash", "roller", "roller_backlash", "roller_stand")
BODY_NAMES = {
    "base_link": "trunk_base", "neck_link": "neck", "head_pitch_link": "neck_pitch",
    "head_yaw_link": "yaw_roll_motion", "head_roll_link": "bottom_head_shell", "yaw_link": "jaw_link",
}
SOLE_NAMES = {"foot_soft_left.001": "left_foot_collision", "foot_right_bottom.001": "right_foot_collision"}
WHEELS = {"tire_l_1_link": "LF", "tire_l_2_link": "LR", "tire_r_1_link": "RF", "tire_r_2_link": "RR"}
STAND_HEAD_SHELLS = {"top_head_shell_collision", "bottom_head_shell_collision"}
STAND_TRUNK_SHELLS = {"body_left_shell_collision", "body_right_shell_collision"}
# Controller-space poses. Heights are solved for each V2 contact family.
POSES = {
    "INIT": [0] * 14,
    "STAND": [0, -np.deg2rad(5), -.457924, 0, .452984, np.deg2rad(20), np.deg2rad(20),
              0, 0, 0, np.deg2rad(5), .457924, 0, -.452984],
    "SIT": [0, 0, -.5236, 1.0472, 0, .5, 1.6, 0, 0, 0, 0, .5236, -1.0472, 0],
    "FOLD": [0, 0, 1.57, 1.57, 0, 1, 1, 0, 0, 0, 0, -1.57, -1.57, 0],
}


def numbers(values) -> str:
    return " ".join(f"{v:.16g}" for v in values)


def origin(node: ET.Element) -> tuple[np.ndarray, Rotation]:
    frame = node.find("origin")
    if frame is None:
        return np.zeros(3), Rotation.identity()
    return (np.fromstring(frame.get("xyz", "0 0 0"), sep=" "),
            Rotation.from_euler("xyz", np.fromstring(frame.get("rpy", "0 0 0"), sep=" ")))


def pose(node: ET.Element) -> dict[str, str]:
    pos, rot = origin(node)
    return {"pos": numbers(pos), "quat": numbers(rot.as_quat(scalar_first=True))}


def collision_name(source_name: str, body: str) -> str:
    if source_name in SOLE_NAMES:
        return SOLE_NAMES[source_name]
    if body in WHEELS:
        return f"{WHEELS[body]}_wheel_collision"
    stem = source_name.rsplit(".", 1)[0]
    if stem.startswith("ID") and stem[2:].isdigit():
        return f"{stem.lower()}_servo_collision"
    return f"{stem}_collision"


def write_xml(node: ET.Element, path: Path) -> None:
    ET.indent(node, space="  ")
    path.write_text(ET.tostring(node, encoding="unicode") + "\n", encoding="utf-8", newline="\n")


def build_robot(family: str, layout: dict) -> tuple[ET.Element, Path]:
    roller = family.startswith("roller")
    bare = family.removesuffix("_backlash")
    ground_recovery = bare in ("stand", "roller_stand")
    variant = "roller" if roller else "walk"
    urdf = CAD / layout["urdf_by_variant"][variant]
    root = ET.parse(urdf).getroot()
    assets_dir = urdf.parents[1] / "meshes/stl"
    mjcf = ET.Element("mujoco", model=f"openmd_v2_{family}")
    ET.SubElement(mjcf, "compiler", angle="radian", autolimits="true", fusestatic="false",
                  meshdir=Path(os.path.relpath(assets_dir, HERE)).as_posix())
    custom = ET.SubElement(mjcf, "custom")
    ET.SubElement(custom, "text", name="openmd_v2_urdf_sha256", data=hashlib.sha256(urdf.read_bytes()).hexdigest())
    ET.SubElement(custom, "text", name="openmd_v2_family", data=family)
    ET.SubElement(custom, "text", name="openmd_v2_imu_reference", data="V1 training site, trunk axes; V2 mount unmeasured")
    ET.SubElement(custom, "text", name="openmd_v2_jaw_reference", data="Fixed at URDF zero (assumed closed)")
    ET.SubElement(custom, "text", name="openmd_v2_actuation", data="Native preview: position PD. Training Entity: HD-1910 m6 BAM")
    defaults = ET.SubElement(mjcf, "default")
    servo = ET.SubElement(defaults, "default", {"class": "servo"})
    # Standalone position drive for viewing and smoke tests; mjlab installs HD-1910 m6 when building its Entity.
    ET.SubElement(servo, "joint", damping=".053", frictionloss=".0048", armature=".0018")
    ET.SubElement(servo, "position", kp=".55", kv="0", forcerange="-.96 .96", ctrlrange="-10 10")
    if family.endswith("_backlash"):
        b = ET.SubElement(defaults, "default", {"class": "backlash"})
        ET.SubElement(b, "joint", damping=".01", frictionloss="0", armature=".001", limited="true",
                      range=numbers(np.deg2rad([-1, 1])), solreflimit=".01 1", solimplimit=".95 .99 .001 .5 2")
    assets = ET.SubElement(mjcf, "asset")
    mesh_specs: dict[str, str] = {}
    colors = {mat.get("name"): mat.find("color").get("rgba") for mat in root.findall("material")
              if mat.find("color") is not None}
    world = ET.SubElement(mjcf, "worldbody")
    links = {link.attrib["name"]: link for link in root.findall("link")}
    channels = layout["policy_joints"]
    policies = {j["urdf_joint"]: j for j in channels}
    mouth, = layout["auxiliary_joints"]
    wheel_joints = set(layout["passive_joints_by_variant"][variant])
    joints = root.findall("joint")
    if {j.attrib["name"] for j in joints} != set(policies) | wheel_joints | {mouth["urdf_joint"]}:
        raise ValueError(f"{urdf}: joint mapping does not match the CAD")
    # mjlab resolves regex joint selectors in kinematic order.
    order = {j["urdf_joint"]: i for i, j in enumerate(channels)}
    children = {}
    for j in sorted(joints, key=lambda el: order.get(el.attrib["name"], len(channels))):
        children.setdefault(j.find("parent").attrib["link"], []).append(j)

    def append_link(cad_name: str, parent: ET.Element, joint: ET.Element | None) -> None:
        link = links[cad_name]
        body = ET.SubElement(parent, "body", name=BODY_NAMES.get(cad_name, cad_name),
                             **(pose(joint) if joint is not None else {}))
        if joint is None:
            ET.SubElement(body, "freejoint", name="trunk_base_freejoint")
        elif joint.attrib["name"] in policies:
            policy = policies[joint.attrib["name"]]
            sign = policy["cad_to_control_axis_sign"]
            axis = numbers(sign * np.fromstring(joint.find("axis").attrib["xyz"], sep=" "))
            limit = joint.find("limit")
            bounds = sorted(sign * float(limit.attrib[key]) for key in ("lower", "upper"))
            ET.SubElement(body, "joint", {"name": policy["name"], "type": "hinge", "axis": axis,
                                          "range": numbers(bounds), "class": "servo"})
            if family.endswith("_backlash"):
                ET.SubElement(body, "joint", {"name": f"passive_{policy['name']}_backlash", "type": "hinge",
                                              "axis": axis, "class": "backlash"})
        elif joint.attrib["name"] in wheel_joints:
            ET.SubElement(body, "joint", name=f"passive_{WHEELS[cad_name]}_wheel", type="hinge",
                          axis=joint.find("axis").attrib["xyz"], limited="false")
        elif joint.attrib["name"] != mouth["urdf_joint"]:
            raise ValueError(joint.attrib["name"])
        inertia = link.find("inertial")
        ipos, rotation = origin(inertia)
        tensor = inertia.find("inertia").attrib
        matrix = np.array([[float(tensor["i" + "".join(sorted((i, j)))]) for j in "xyz"] for i in "xyz"])
        orient = rotation.as_matrix()
        matrix = orient @ matrix @ orient.T
        ET.SubElement(body, "inertial", pos=numbers(ipos), mass=inertia.find("mass").attrib["value"],
                      fullinertia=numbers(matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
        for item in [*link.findall("visual"), *link.findall("collision")]:
            raw = item.attrib["name"]
            visual = item.tag == "visual"
            name = f"{raw}_visual" if visual else collision_name(raw, cad_name)
            support = raw in SOLE_NAMES or cad_name in WHEELS
            if not visual and not support:
                if bare in ("walk", "roller") or (ground_recovery and
                        (name.endswith("_servo_collision") or "rigidity_plate" in name)):
                    continue
            mesh = item.find("geometry/mesh")
            filename = Path(mesh.attrib["filename"]).name
            scale = mesh.get("scale", "1 1 1")
            if mesh_specs.setdefault(filename, scale) != scale:
                raise ValueError(f"Conflicting mesh scale for {filename}")
            opts = {"name": name, "type": "mesh", "mesh": filename, **pose(item)}
            if visual:
                material = item.find("material")
                opts.update(group="2", contype="0", conaffinity="0", density="0",
                            rgba=colors.get(material.attrib["name"], ".7 .7 .7 1") if material is not None else ".7 .7 .7 1")
            else:
                # Bit 1 is the existing floor channel. Bit 2 admits only external head-to-trunk shell contacts.
                contype = 3 if ground_recovery and name in STAND_HEAD_SHELLS else 1
                conaffinity = int(bare in ("walk", "roller"))
                if ground_recovery and name in STAND_TRUNK_SHELLS:
                    conaffinity = 2
                opts.update(group="3", contype=str(contype), conaffinity=str(conaffinity),
                            condim="3" if support else "1",
                            friction="1 .005 .0001", priority="1" if support else "0")
            ET.SubElement(body, "geom", opts)
        if cad_name == "base_link":
            # The V1 generator used its trunk CoM for this site. V2 mount measurements supersede this convention.
            ET.SubElement(body, "site", name="imu", pos="-.0205627 -.000051616 .00446662", group="3")
        for j in children.get(cad_name, ()):
            append_link(j.find("child").attrib["link"], body, j)

    append_link("base_link", world, None)
    for file, scale in sorted(mesh_specs.items()):
        ET.SubElement(assets, "mesh", name=file, file=file, scale=scale)
    actuators = ET.SubElement(mjcf, "actuator")
    for joint in channels:
        name = joint["name"]
        ET.SubElement(actuators, "position", {"name": name, "joint": name, "class": "servo"})
    sensors = ET.SubElement(mjcf, "sensor")
    ET.SubElement(sensors, "framequat", name="orientation", objtype="site", objname="imu")
    for kind, name in (("gyro", "angular-velocity"), ("gyro", "imu_ang_vel"), ("velocimeter", "imu_lin_vel"),
                       ("accelerometer", "imu_accel")):
        ET.SubElement(sensors, kind, name=name, site="imu")
    ET.SubElement(sensors, "subtreeangmom", name="root_angmom", body="trunk_base")
    return mjcf, assets_dir


def geometry_vertices(model: mujoco.MjModel, data: mujoco.MjData, geo: int) -> np.ndarray:
    mesh = model.geom_dataid[geo]
    start = model.mesh_vertadr[mesh]
    verts = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    return verts @ data.geom_xmat[geo].reshape(3, 3).T + data.geom_xpos[geo]


def sole_patch(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """Center and outward-up normal of the dominant flat tread facet group."""
    mesh = model.geom_dataid[geom]
    start = model.mesh_faceadr[mesh]
    faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
    triangles = geometry_vertices(model, data, geom)[faces]
    vectors = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(vectors, axis=1)
    usable = areas > 1e-14
    normals = vectors[usable] / areas[usable, None]
    down = normals[:, 2] < -.8
    directions, ids = np.unique(normals[down].round(3), axis=0, return_inverse=True)
    if not len(directions):
        raise ValueError("No downward-facing tread in the sole mesh")
    facets = np.bincount(ids, weights=areas[usable][down]).argmax() == ids
    weights = areas[usable][down][facets]
    centers = triangles[usable][down][facets].mean(axis=1)
    up = -np.average(normals[down][facets], axis=0, weights=weights)
    return np.average(centers, axis=0, weights=weights), up / np.linalg.norm(up)


def add_sites_and_poses(robot: ET.Element, assets: Path, family: str) -> ET.Element:
    compiler = robot.find("compiler")
    relative = compiler.attrib["meshdir"]
    compiler.set("meshdir", assets.as_posix())
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    compiler.set("meshdir", relative)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    active = np.flatnonzero(model.geom_contype)
    bodies = {b.attrib["name"]: b for b in robot.findall(".//worldbody//body")}
    custom = robot.find("custom")
    head_up = data.body("bottom_head_shell").xmat.reshape(3, 3).T @ np.array([0., 0., 1.])
    ET.SubElement(custom, "numeric", name="openmd_v2_head_up_axis", data=numbers(head_up))
    if family.startswith("roller"):
        radii = []
        for wheel in WHEELS.values():
            joint = model.joint(f"passive_{wheel}_wheel").id
            points = geometry_vertices(model, data, model.geom(f"{wheel}_wheel_collision").id)
            distances = np.linalg.norm(np.cross(points - data.xanchor[joint], data.xaxis[joint]), axis=1)
            radii.append(distances.max())
        if np.ptp(radii) > 1e-5:
            raise ValueError(f"Roller radius differs between wheels: {radii}")
        ET.SubElement(custom, "numeric", name="openmd_v2_wheel_radius", data=numbers([np.mean(radii)]))
    # Sites derived at neutral CAD pose; convert contact points into the carrying link frame.
    contact_ids = {}
    foot_position = {}
    for side, initial in (("left", "L"), ("right", "R")):
        geoms = ([f"{initial}F_wheel_collision", f"{initial}R_wheel_collision"]
                 if family.startswith("roller") else [f"{side}_foot_collision"])
        ids = [model.geom(n).id for n in geoms]
        contact_ids[side] = ids
        if family.startswith("roller"):
            front, rear = [model.joint(f"passive_{initial}{end}_wheel").id for end in ("F", "R")]
            forward = data.xanchor[front] - data.xanchor[rear]
            up = np.cross(forward, data.xaxis[front])
            up /= np.linalg.norm(up)
            center = (data.xanchor[front] + data.xanchor[rear]) / 2 - up * np.mean(radii)
        else:
            center, up = sole_patch(model, data, ids[0])
        forward = np.array([1., 0., 0.]) - up[0] * up
        forward /= np.linalg.norm(forward)
        frame = np.column_stack((forward, np.cross(up, forward), up))
        name = f"foot_{side}_link"
        body = data.body(name)
        rotation = body.xmat.reshape(3, 3)
        local = rotation.T @ (center - body.xpos)
        foot_position[side] = local
        ET.SubElement(bodies[name], "site", name=f"{side}_foot", pos=numbers(local), group="3",
                      quat=numbers(Rotation.from_matrix(rotation.T @ frame).as_quat(scalar_first=True)))
    jaw = data.body("jaw_link")
    # Front edge of the delivered jaw in trunk coordinates at the zero (closed) mouth pose.
    jaw_geom, = [g for g in range(model.ngeom) if model.geom_bodyid[g] == jaw.id and
                 model.geom(g).name.endswith("_visual") and model.geom(g).name.startswith("jaw")]
    vs = geometry_vertices(model, data, jaw_geom)
    tip = vs[vs[:, 0] > vs[:, 0].max() - .0005].mean(axis=0)
    R = jaw.xmat.reshape(3, 3)
    # The hinge origin is lateral to the beak. Its sagittal projection is the beak centerline pivot.
    beak = tip - jaw.xpos
    beak[1] = 0.
    beak /= np.linalg.norm(beak)
    lateral = np.array([0., 1., 0.])
    frame = np.column_stack((beak, lateral, np.cross(beak, lateral)))
    ET.SubElement(bodies["jaw_link"], "site", name="mouth_tip", pos=numbers(R.T @ (tip - jaw.xpos)),
                  quat=numbers(Rotation.from_matrix(R.T @ frame).as_quat(scalar_first=True)), group="3")
    scene = ET.Element("mujoco", model=f"scene_openmd_v2_{family}")
    ET.SubElement(scene, "include", file=f"robot_{family}.xml")
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", rgba=".35 .4 .42 1")
    keys = ET.SubElement(scene, "keyframe")
    ids = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    for key, goal in POSES.items():
        data.qpos[:] = model.qpos0
        data.qpos[ids] = goal
        mujoco.mj_forward(model, data)
        z = -min(geometry_vertices(model, data, g)[:, 2].min() for g in active)
        data.qpos[2] = z
        ET.SubElement(keys, "key", name=key, qpos=numbers(data.qpos), ctrl=numbers(goal))
        if key == "STAND":
            bodies["trunk_base"].set("pos", numbers((0, 0, z)))
            for side, geoms in contact_ids.items():
                toe_x = max(geometry_vertices(model, data, g)[:, 0].max() for g in geoms)
                foot = data.body(f"foot_{side}_link")
                center_y = (foot.xpos + foot.xmat.reshape(3, 3) @ foot_position[side])[1]
                ET.SubElement(custom, "numeric", name=f"openmd_v2_{side}_toe_xy", data=numbers((toe_x, center_y)))
    if family == "roller_stand":
        data.qpos[:] = model.qpos0
        data.qpos[ids] = POSES["STAND"]
        mujoco.mj_forward(model, data)
        points = np.vstack([geometry_vertices(model, data, g) for g in active]) - data.qpos[:3]
        # Fallen resets lie on the sagittal or lateral side; local Z is horizontal.
        ET.SubElement(custom, "numeric", name="openmd_v2_fallen_heights",
                      data=numbers((points[:, 0].max(), np.linalg.norm(points[:, :2], axis=1).max())))
    return scene


def main() -> None:
    layout = json.loads((CAD / "control_layout.json").read_text(encoding="utf-8"))
    for family in FAMILIES:
        robot, assets = build_robot(family, layout)
        scene = add_sites_and_poses(robot, assets, family)
        write_xml(robot, HERE / f"robot_{family}.xml")
        write_xml(scene, HERE / f"scene_{family}.xml")
        print(family, flush=True)


if __name__ == "__main__":
    main()
