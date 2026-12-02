"""V2 Roulade with bounded neck commands and a leg-supported landing."""
from dataclasses import dataclass, fields
from math import radians

import numpy as np
import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp, openmd_env_cfg


TASK_ID = "Mjlab-Roulade-QuietHead-Flat-OpenMD-V2"
NECK_LIMITS = {
    "neck_pitch": (radians(-65), radians(45)),
    "head_pitch": (radians(-45), radians(70)),
    "head_yaw": (radians(-15), radians(15)),
    "head_roll": (radians(-8), radians(8)),
}


def neck_action_bounds(joint_names, home, scale, limits=NECK_LIMITS):
    """Effective action-space bounds; physical angle = HOME + scale * action."""
    names = tuple(joint_names)
    home = np.asarray(home, dtype=np.float64)
    if home.shape != (len(names),) or len(set(names)) != len(names) or not np.isfinite(home).all():
        raise ValueError("Expected a finite HOME angle for each unique joint")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive action scale")
    low = np.full(home.shape, -np.inf)
    high = np.full(home.shape, np.inf)
    if limits.keys() != NECK_LIMITS.keys():
        raise ValueError("The QuietHead envelope must specify exactly the four neck axes")
    for name, (lower, upper) in limits.items():
        i = names.index(name)
        if not np.isfinite([lower, upper]).all() or not lower <= home[i] <= upper or lower >= upper:
            raise ValueError(f"Invalid absolute angle bounds for {name}")
        low[i], high[i] = (lower - home[i]) / scale, (upper - home[i]) / scale
    return low, high


@dataclass(kw_only=True)
class QuietPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return QuietPositionAction(self, env)


class QuietPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.neck_slots = [self.target_names.index(n) for n in NECK_LIMITS]
        self.neck_ids = self.target_ids[self.neck_slots]
        self.neck_low = self._clip[:, self.neck_slots, 0]
        self.neck_high = self._clip[:, self.neck_slots, 1]
        self.previous_neck_delta = torch.zeros_like(self.neck_low)
        self.reversal = torch.zeros_like(self.neck_low)
        self._processed_actions.copy_(self.offset)

    @property
    def effective_action(self):
        return (self._processed_actions - self.offset) / self.scale

    def process_actions(self, actions):
        previous = self._processed_actions[:, self.neck_slots]
        super().process_actions(actions)
        delta = self._processed_actions[:, self.neck_slots] - previous
        self.reversal = torch.where(delta * self.previous_neck_delta < 0,
                                    torch.minimum(delta.abs(), self.previous_neck_delta.abs()), 0.)
        self.previous_neck_delta = delta

    def apply_actions(self):
        # Encoder-bias DR shifts the physical target after the normal angle clip.
        target = self._processed_actions - self._entity.data.encoder_bias[:, self.target_ids]
        self._entity.set_joint_position_target(
            target.clamp(self._clip[:, :, 0], self._clip[:, :, 1]), joint_ids=self.target_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        selection = slice(None) if env_ids is None else env_ids
        self._processed_actions[selection] = self.offset[selection]
        self.previous_neck_delta[selection] = 0.
        self.reversal[selection] = 0.


def effective_last_action(env):
    return env.action_manager.get_term("joint_pos").effective_action


def reset_neck_envelope(env, env_ids):
    term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    selection = slice(None) if env_ids is None else env_ids
    pose = robot.data.joint_pos[selection][:, term.neck_ids]
    pose = pose.clamp(term.neck_low[selection], term.neck_high[selection])
    robot.write_joint_position_to_sim(pose, joint_ids=term.neck_ids, env_ids=env_ids)


def raw_overshoot(env):
    term = env.action_manager.get_term("joint_pos")
    error = (term.raw_action - term.effective_action)[:, term.neck_slots] * term.scale
    return error.abs().mean(dim=1)


def near_neck_limit(env):
    term = env.action_manager.get_term("joint_pos")
    angle = env.scene["robot"].data.joint_pos[:, term.neck_ids]
    distance = torch.minimum(angle - term.neck_low, term.neck_high - angle)
    return (1. - distance / radians(3)).clamp_min(0.).mean(dim=1)


def settle_neck(env):
    robot = env.scene["robot"]
    mdp._update_roulade_accum(env, robot)
    phase = mdp._roulade_completion_gate(env, radians(180), radians(315), require_head=True)
    ids = env.action_manager.get_term("joint_pos").neck_ids
    deviation = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    return phase * deviation.abs().mean(dim=1)


def neck_motion(env):
    term = env.action_manager.get_term("joint_pos")
    velocity = env.scene["robot"].data.joint_vel[:, term.neck_ids]
    # Express both measured travel and command reversals in radians per second.
    return velocity.abs().mean(dim=1) + term.reversal.mean(dim=1) / env.step_dt


def bilateral_support(feet_force, head_force):
    if feet_force.shape[1] != 2:
        raise ValueError("Quiet landing requires separate left and right foot forces")
    return (feet_force[:, :, 2].abs().amin(dim=1) > .5) & (head_force[:, :, 2].abs().sum(dim=1) <= .5)


def quiet_landing(env, **params):
    robot = env.scene["robot"]
    feet = env.scene.sensors["feet_ground_contact"].data.force
    head = env.scene.sensors["head_ground_contact"].data.force
    mdp._update_roulade_accum(env, robot)
    completion = mdp._roulade_completion_gate(env, radians(345), radians(355), require_head=True)
    quat = robot.data.root_link_quat_w
    upright = (1. - 2. * quat[:, 1:3].square().sum(dim=1)) >= np.cos(radians(15))
    return mdp.standing_composite_score(env, **params) * completion * bilateral_support(feet, head) * upright


def make_quiet_roulade_env_cfg(play=False):
    cfg = openmd_env_cfg.make_openmd_roulade_env_cfg(play=play)
    base = cfg.actions["joint_pos"]
    settings = {f.name: getattr(base, f.name) for f in fields(base)}
    settings["clip"] = dict(NECK_LIMITS)
    cfg.actions["joint_pos"] = QuietPositionActionCfg(**settings)
    for name in ("actor", "critic"):
        cfg.observations[name].terms["actions"].func = effective_last_action
        cfg.observations[name].terms["actions"].params = {}
    cfg.events["reset_neck_envelope"] = EventTermCfg(func=reset_neck_envelope, mode="reset")
    for sensor in cfg.scene.sensors:
        if sensor.name == "head_ground_contact":
            sensor.fields = ("found", "force")
            sensor.reduce = "netforce"
    landing = cfg.rewards.pop("roulade_landing_composite")
    for name in ("roulade_landing_sharp", "roulade_height_after_roll", "roulade_upright_after_roll"):
        del cfg.rewards[name]
    params = {k: v for k, v in landing.params.items() if k not in ("gate_lo", "gate_hi")}
    cfg.rewards["quiet_landing"] = RewardTermCfg(func=quiet_landing, weight=8.5, params=params)
    cfg.rewards["neck_raw_overshoot"] = RewardTermCfg(func=raw_overshoot, weight=-.6)
    cfg.rewards["neck_boundary"] = RewardTermCfg(func=near_neck_limit, weight=-.15)
    cfg.rewards["neck_settle"] = RewardTermCfg(func=settle_neck, weight=-1.5)
    cfg.rewards["neck_motion"] = RewardTermCfg(func=neck_motion, weight=-.01)
    cfg.curriculum["neck_motion_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight, params={"reward_name": "neck_motion", "weight_stages": [
            {"step": 0, "weight": -.01}, {"step": 2000 * 24, "weight": -.04},
            {"step": 4000 * 24, "weight": -.08}]})
    return cfg
