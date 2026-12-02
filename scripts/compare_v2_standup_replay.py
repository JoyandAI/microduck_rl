"""Compare registered PT and ONNX recovery with native CPU MuJoCo."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


TASK = "Mjlab-StandUp-Flat-OpenMD-V2"
from mjlab_microduck.standup_replay import POSES
ENGINES = ("mjlab_pt", "mjlab_onnx", "native_onnx")


def geoms_on_assembly(model, names, bodies):
    welds = {int(model.body_weldid[model.body(body).id]) for body in bodies}
    return {n for n in names if int(model.body_weldid[model.geom(n).bodyid.item()]) in welds}


def outcome(qpos, forces, names, home_z, dt, head_geoms, foot_geoms):
    valid = np.isfinite(qpos).all(axis=1)
    q = qpos[valid]
    f = forces[valid]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.sum(q[:, 4:6] ** 2, axis=1), -1, 1)))
    head = f[:, [n in head_geoms for n in names]].sum(axis=1)
    feet = f[:, [n in foot_geoms for n in names]].sum(axis=1)
    loaded = head > 0.5
    stable = (np.abs(q[:, 2] - home_z) <= 0.015) & (tilt <= 15) & (feet > 1) & ~loaded
    tail_samples = len(stable) - np.flatnonzero(~stable)[-1] - 1 if (~stable).any() else len(stable)
    tail_s = max(0.0, (tail_samples - 1) * dt)
    changes = np.diff(np.r_[False, loaded, False].astype(int))
    runs = np.where(changes == -1)[0] - np.where(changes == 1)[0]
    return {
        "scored_seconds": float((len(q) - 1) * dt),
        "final_height_m": float(q[-1, 2]), "final_tilt_deg": float(tilt[-1]),
        "stable_at_end": bool(valid.all() and tail_s >= 0.5),
        "final_continuous_stable_s": float(tail_s),
        "head_loaded_fraction": float(loaded.mean()), "head_peak_n": float(head.max()),
        "head_longest_loaded_s": float(max(0, runs.max(initial=0) - 1) * dt),
        "loaded_ground_geoms": {k: float(f[:, i].max()) for i, k in enumerate(names) if f[:, i].max() > 0.05},
    }


def first_divergence(q1, q2, dt):
    good = np.isfinite(q1).all(axis=1) & np.isfinite(q2).all(axis=1)
    a, b = q1[good], q2[good]
    xyz = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    qa, qb = (x[:, 3:7] / np.linalg.norm(x[:, 3:7], axis=1, keepdims=True) for x in (a, b))
    angle = np.degrees(2 * np.arccos(np.clip(abs((qa * qb).sum(axis=1)), 0, 1)))
    joint = np.max(abs(a[:, 7:] - b[:, 7:]), axis=1)
    passed = np.flatnonzero((xyz > 0.005) | (angle > 2) | (joint > np.deg2rad(2)))
    if not len(passed):
        return {"first_sample": None}
    i = passed[0]
    step = int(np.flatnonzero(good)[i])
    return {"first_sample": step, "time_s": step * dt, "root_m": float(xyz[i]),
            "orientation_deg": float(angle[i]), "max_joint_deg": float(np.degrees(joint[i]))}


def nominal_config(seed, task_config, task=TASK):
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task, play=task_config == "play")
    cfg.seed, cfg.scene.num_envs = seed, 2 * len(POSES)
    cfg.auto_reset = False
    cfg.events = {k: cfg.events[k] for k in ("expand_bam_friction_fields", "reset_action_history")}
    cfg.curriculum.clear()
    for group in cfg.observations.values():
        group.enable_corruption = False
        for term in group.terms.values():
            term.delay_min_lag = term.delay_max_lag = 0
            if "max_angle_deg" in term.params:
                term.params["max_angle_deg"] = 0.0
    motor, = cfg.scene.entities["robot"].articulation.actuators
    motor.delay_max_lag = motor.delay_min_lag
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (1e9, 1e9)
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = twist.ranges.ang_vel_z = (0.0, 0.0)
    for name in ("head_pose", "body_pose"):
        term = cfg.commands[name]
        term.zero_command_prob = 1.0
        term.ranges = tuple((0.0, 0.0) for _ in term.ranges)
    return cfg


class ContactTrace:
    """Read solver contact pairs and normal forces directly from both engines."""

    def __init__(self, model, names):
        self.index = {n: i for i, n in enumerate(names)}
        planes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        self.floor, = planes
        self.geom_names = [model.geom(i).name.removeprefix("robot/") for i in range(model.ngeom)]
        self.self_pairs = {}

    def collect(self, force_out, g1, g2, force, dist):
        a, b = self.geom_names[g1], self.geom_names[g2]
        if self.floor in (g1, g2):
            geom = b if g1 == self.floor else a
            force_out[self.index[geom]] += force
        else:
            pair = "|".join(sorted((a, b)))
            row = self.self_pairs.setdefault(pair, {"min_distance_m": 0., "max_normal_n": 0.})
            row["min_distance_m"] = min(row["min_distance_m"], float(dist))
            row["max_normal_n"] = max(row["max_normal_n"], float(force))


def warp_normal_forces(model, data, ids, wrench):
    import mujoco_warp as mw
    import warp as wp

    with wp.ScopedDevice(data.contact.frame.device):
        mw.contact_force(model, data, ids, False, wrench)
    return wrench.numpy()[:, 0]


def set_state(env, qpos, qvel, previous, command):
    import torch
    raw = env.unwrapped
    raw.reset()
    entity = raw.scene.entities["robot"]
    entity.reset()
    sim = raw.sim
    sim.data.qpos.copy_(torch.as_tensor(qpos, dtype=torch.float32))
    sim.data.qvel.copy_(torch.as_tensor(qvel, dtype=torch.float32))
    sim.data.ctrl.zero_()
    sim.data.qacc_warmstart.zero_()
    raw.action_manager.action.copy_(torch.as_tensor(previous, dtype=torch.float32))
    for name, s in [("twist", slice(0, 3)), ("head_pose", slice(3, 7)), ("body_pose", slice(7, 13))]:
        raw.command_manager.get_command(name).copy_(torch.as_tensor(command[s], dtype=torch.float32))
    sim.forward()
    sim.sense()
    raw.observation_manager.compute(update_history=True)
    return env.get_observations()


def max_error(a, b):
    delta = np.abs(a - b)
    flat = int(np.argmax(delta))
    return {"absolute": float(delta.flat[flat]), "channel": int(np.unravel_index(flat, delta.shape)[-1])}


def compare(args):
    import onnxruntime as ort
    import torch
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from mjlab_microduck.standup_replay import NativeStandup
    import mjlab_microduck.tasks  # register this checkout

    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = nominal_config(args.seed, args.task_config, args.task)
    agent = load_rl_cfg(args.task)
    if hasattr(agent.algorithm, "bc_cfg"):
        agent.algorithm.bc_cfg = None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def infer(x):
        return np.vstack([session.run(None, {input_name: row[None, :].astype(np.float32)})[0] for row in x])

    native = [NativeStandup(args.task) for _ in POSES]
    source = native[0].model
    names = sorted(source.geom(i).name.removeprefix("robot/") for i in range(source.ngeom)
                   if source.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE and (source.geom_contype[i] or source.geom_conaffinity[i]))
    head_geoms = geoms_on_assembly(source, names, ("bottom_head_shell", "jaw_link"))
    foot_geoms = geoms_on_assembly(source, names, ("foot_left_link", "foot_right_link"))
    raw = ManagerBasedRlEnv(cfg, device="cpu")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(args.task)(env, asdict(agent), device="cpu")
        runner.load(str(args.pt), map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")
        entity = raw.scene.entities["robot"]
        servo, = entity.actuators
        active_ids = [entity.joint_names.index(name) for name in native[0].joints]
        servo.vin_tensor.fill_(np.mean(servo.cfg.vin_range))
        servo.vin_drop_resistance.fill_(np.mean(servo.cfg.vin_drop_resistance_range))
        sim = raw.sim
        model = sim.mj_model
        joints = lambda m: [m.joint(i).name.removeprefix("robot/") for i in range(m.njnt)]
        if joints(source) != joints(model) or source.nu != model.nu or model.nu != 14:
            raise ValueError("Native and registered joint arrays differ")
        if agent.clip_actions is not None:
            raise ValueError("Replay comparison requires the registered unfiltered action contract")
        dt = raw.step_dt
        n = round(args.seconds / dt)
        if n < 1:
            raise ValueError("Specify at least one control step")
        supine_roll_deg = getattr(args, "supine_roll_deg", 0.0)
        states = [world.initial_state(pose, supine_roll_deg=supine_roll_deg)
                  for pose, world in zip(POSES, native, strict=True)]
        q0 = np.repeat(np.array([q for q, v in states]), 2, axis=0)
        v0 = np.repeat(np.array([v for q, v in states]), 2, axis=0)
        prev = np.linspace(-0.16, 0.15, 14)
        command = np.linspace(-0.05, 0.07, 13)
        qp, vp = q0[0].copy(), np.linspace(-0.27, 0.32, model.nv)
        qp[7:] += np.linspace(-0.03, 0.03, model.nq - 7)
        qp[3:7] = [0.944003, 0.120384, -0.222748, 0.211922]
        qp[3:7] /= np.linalg.norm(qp[3:7])
        probe_obs = set_state(env, qp, vp, prev, command)
        native[0].reset(qp, vp, prev)
        obs_a = probe_obs["actor"][0].numpy()
        obs_b = native[0].observation(command)
        with torch.inference_mode():
            ref = policy(probe_obs).cpu().numpy().copy()
        ort_a = infer(obs_a[None])[0]
        ort_b = infer(obs_b[None])[0]
        raw.action_manager.process_action(torch.from_numpy(ref))
        raw.action_manager.apply_action()
        target = entity.data.joint_pos_target[0, active_ids].numpy().copy()
        probe = {"observation": max_error(obs_a, obs_b), "same_input_pt_onnx": max_error(ref[0], ort_a),
                 "own_input_pt_onnx": max_error(ref[0], ort_b), "joint_target": max_error(target, native[0].targets(ort_b))}
        layout = raw.observation_manager
        terms = dict(zip(layout.active_terms["actor"], layout.group_obs_term_dim["actor"], strict=True))
        obs_names = [f"{name}[{i}]" for name, (dim,) in terms.items() for i in range(dim)]
        for name, error in probe.items():
            error["component"] = (obs_names if name == "observation" else native[0].joints)[error["channel"]]
        outputs = {"probe_obs_mjlab": obs_a, "probe_obs_native": obs_b, "probe_actions_pt": ref[0],
                   "probe_actions_onnx": ort_b, "probe_targets_mjlab": target, "probe_targets_native": native[0].targets(ort_b)}
        obs = set_state(env, q0, v0, np.zeros(14), np.zeros(13))
        for world, (q, v) in zip(native, states, strict=True):
            world.reset(q, v)
        shape = (len(POSES), len(ENGINES), n + 1)
        qpos = np.full(shape + (model.nq,), np.nan)
        qvel = np.full(shape + (model.nv,), np.nan)
        force = np.zeros(shape + (len(names),))
        act = np.full(shape + (14,), np.nan)
        targets = np.full_like(act, np.nan)
        motor_ctrl = np.full_like(act, np.nan)
        obs_log = np.full(shape + (61,), np.nan)
        reset_at = np.full((len(POSES), len(ENGINES)), -1)
        resets = np.zeros_like(reset_at)
        terminal_reasons = {}
        pending_reset = []
        contact = [[ContactTrace(model if i < 2 else source, names) for i in range(3)] for _ in POSES]
        wdata = sim.wp_data
        slots = wdata.naconmax
        ids = wp.array(np.arange(slots, dtype=np.int32), device=wdata.contact.frame.device, dtype=int)
        wrench = wp.zeros(slots, dtype=wp.spatial_vector, device=wdata.contact.frame.device)
        export_error = 0.0
        for step in range(n + 1):
            count = int(wdata.nacon.numpy()[0])
            if count > slots or np.any(wdata.nefc.numpy() > wdata.njmax):
                raise ValueError("MuJoCo Warp contact/constraint buffer overflow")
            normal_forces = warp_normal_forces(sim.wp_model, wdata, ids, wrench)
            worlds = wdata.contact.worldid.numpy()[:count]
            for w, (a, b), f, d in zip(worlds, wdata.contact.geom.numpy()[:count], normal_forces[:count],
                                       wdata.contact.dist.numpy()[:count], strict=True):
                p, engine = divmod(int(w), 2)
                if reset_at[p, engine] < 0 or step == reset_at[p, engine]:
                    contact[p][engine].collect(force[p, engine, step], a, b, f, d)
            with torch.inference_mode():
                pt = policy(obs).cpu().numpy()
            x = obs["actor"].numpy()
            if np.any(x[:, 48:] != 0):
                raise ValueError("Recovery comparison requires zero commands in every environment")
            a_ort = infer(x)
            export_error = max(export_error, float(np.abs(a_ort[::2] - pt[::2]).max()))
            action = pt.copy()
            action[1::2] = a_ort[1::2]
            for p, world in enumerate(native):
                data = world.data
                qpos[p, 2, step] = data.qpos
                qvel[p, 2, step] = data.qvel
                motor_ctrl[p, 2, step] = data.ctrl
                obs_log[p, 2, step] = world.observation()
                act[p, 2, step] = infer(obs_log[p, 2, step][None])[0]
                targets[p, 2, step] = world.targets(act[p, 2, step])
                for ci, c in enumerate(data.contact):
                    cf = np.empty(6)
                    mujoco.mj_contactForce(world.model, data, ci, cf)
                    contact[p][2].collect(force[p, 2, step], c.geom1, c.geom2, cf[0], c.dist)
                for engine in (0, 1):
                    if 0 <= reset_at[p, engine] < step:
                        continue
                    w = p * 2 + engine
                    qpos[p, engine, step] = sim.data.qpos[w].numpy()
                    qvel[p, engine, step] = sim.data.qvel[w].numpy()
                    motor_ctrl[p, engine, step] = sim.data.ctrl[w].numpy()
                    act[p, engine, step] = action[w]
                    obs_log[p, engine, step] = obs["actor"][w].numpy()
                if step < n:
                    world.step(act[p, 2, step])
            present = (reset_at < 0) | (reset_at >= step)
            for field in (qpos, qvel, obs_log, act, force):
                if not np.isfinite(field[:, :, step][present]).all():
                    raise ValueError(f"Non-finite active state, policy or contact force at step {step}")
            if step < n:
                if pending_reset:
                    raw.reset(env_ids=torch.tensor(pending_reset))
                    for w in pending_reset:
                        resets[divmod(w, 2)] += 1
                    pending_reset = []
                obs, _, done, _ = env.step(torch.from_numpy(action))
                processed = entity.data.joint_pos_target[:, active_ids].numpy()
                for w, first in enumerate(done.numpy()):
                    p, e = divmod(w, 2)
                    if reset_at[p, e] < 0:
                        targets[p, e, step] = processed[w]
                        if first:
                            reset_at[p, e] = step + 1
                            terminal_reasons[p, e] = [key for key in raw.termination_manager.active_terms
                                if raw.termination_manager.get_term(key)[w].item()]
                    if first:
                        pending_reset.append(w)
        outputs.update(qpos=qpos, qvel=qvel, pose_names=POSES, engine_names=ENGINES, dt=dt,
                       actor_observation=obs_log, raw_action=act, joint_target=targets, applied_motor_ctrl=motor_ctrl, ground_force_n=force,
                       ground_geom_names=names, first_done_sample=reset_at, resets=resets)
        np.savez_compressed(args.out / "paired_trace.npz", **outputs)
        report = {}
        for p, name in enumerate(POSES):
            report[name] = {
                e: {**outcome(qpos[p, i], force[p, i], names, source.key("STAND").qpos[2], dt, head_geoms, foot_geoms),
                    "first_done_sample": int(reset_at[p, i]) if reset_at[p, i] >= 0 else None,
                    "termination_terms": terminal_reasons.get((p, i), []), "resets": int(resets[p, i]),
                    "self_pairs": contact[p][i].self_pairs} for i, e in enumerate(ENGINES)
            }
            for key, left, right in (("warp_pt_vs_warp_onnx", 0, 1), ("warp_onnx_vs_native_onnx", 1, 2)):
                diff = first_divergence(qpos[p, left], qpos[p, right], dt)
                at = diff["first_sample"]
                if at is not None:
                    diff["active_contacts_n"] = {
                        ENGINES[e]: {g: float(f) for g, f in zip(names, force[p, e, at], strict=True) if f > 0.05}
                        for e in (left, right)}
                    diff["action_difference"] = max_error(act[p, left, at], act[p, right, at])
                    diff["motor_control_difference"] = max_error(motor_ctrl[p, left, at], motor_ctrl[p, right, at])
                report[name][key] = diff
        summary = {"task": args.task, "mjlab_task_config": args.task_config, "seed": args.seed, "steps": n, "dt": dt,
                   "actor_terms": terms, "supine_roll_deg": supine_roll_deg,
                   "joint_channels": list(native[0].joints),
                   "pt_sha256": hashlib.sha256(args.pt.read_bytes()).hexdigest(),
                   "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
                   "probe_tolerance": 1e-5, "nonzero_state_probe": probe, "rollout_same_input_max_abs": export_error,
                   "head_load_geoms": sorted(head_geoms), "foot_load_geoms": sorted(foot_geoms),
                   "stable_definition": "Final 0.5 s continuously within 15 mm of STAND and tilt <=15 deg, feet >1 N, head/jaw <=0.5 N; post-reset samples excluded.",
                   "force_sampling": "Solver contact-frame normal force per geom at 50 Hz after forward kinematics/dynamics; multiple simultaneous contacts summed. No substep peak reconstruction.",
                   "divergence_definition": "First 50 Hz sample with root separation >5 mm, quaternion angle >2 deg or any joint error >2 deg.",
                   "nominal_control": {"motor": servo.cfg.model, "voltage": float(servo.vin_tensor[0].item()),
                                       "drop_ohm": float(servo.vin_drop_resistance[0].item()),
                                       "motor_delay_substeps": servo.cfg.delay_min_lag, "obs_lag_steps": 0,
                                       "observation_noise": False, "push": False}, "poses": report}
        (args.out / "paired_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        if max(export_error, *(v["absolute"] for v in probe.values())) > summary["probe_tolerance"]:
            raise ValueError(f"Actor parity failed: probe={probe}, rollout_same_input={export_error}")
        print(json.dumps(probe))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt", type=Path, required=True)
    parser.add_argument("--task", default=TASK, choices=(
        TASK, "Mjlab-StandUp-Flat-Cold-OpenMD-V2", "Mjlab-VelStand-Flat-Backlash-OpenMD-V2",
    ))
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--task-config", choices=("train", "play"), default="play")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--supine-roll-deg", type=float, default=0.0,
                        help="Rotate the supine start about body +Z before settling it onto the floor.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    compare(parser.parse_args())
