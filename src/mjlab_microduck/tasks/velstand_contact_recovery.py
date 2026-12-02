"""Fixed ground-contact starts for the V2 VelStand recovery continuation."""

import math

import numpy as np
import torch

from mjlab_microduck.robot.ground_contact_pose import compile_replay_scene, floor_contacts, ground_contact_pose
from mjlab_microduck.robot.openmd_v2_constants import ASSET_DIR, V2Family
from mjlab_microduck.tasks.mdp import maybe_set_random_prone_orientation


CONTACT_ROLL_DEG = (0, -1, 1, -5, 5, -10, 10, -20, 20)


class ContactRecoveryReset:
    def __init__(self, cfg, env):
        scene = ASSET_DIR / f"scene_{V2Family.ALL_BACKLASH.value}.xml"
        model = compile_replay_scene(env.cfg, scene)
        runtime = env.sim.mj_model
        joints = [runtime.joint(i).name.removeprefix("robot/") for i in range(runtime.njnt)]
        if joints != [model.joint(i).name for i in range(model.njnt)]:
            raise ValueError("VelStand ground-contact poses require the V2 flat-foot backlash joint order")
        floor, geoms = floor_contacts(model)
        poses = [[ground_contact_pose(model, floor, geoms, pose, angle) for angle in CONTACT_ROLL_DEG]
                 for pose in ("supine", "prone")]
        self.poses = torch.as_tensor(np.array(poses), device=env.device, dtype=env.sim.data.qpos.dtype)

    def __call__(self, env, env_ids, *, contact_supine_prob, contact_prone_prob,
                 prone_prob, crouch_prob, sit_prob, **params):
        contact_prob = contact_supine_prob + contact_prone_prob
        if not (0 <= contact_supine_prob <= contact_prob <= prone_prob and contact_prob < 1):
            raise ValueError("Contact samples must fit inside the existing prone reset probability")
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        draw = torch.rand(len(env_ids), device=env.device)
        contact = draw < contact_prob
        ids = env_ids[contact].long()
        bucket = (draw[contact] >= contact_supine_prob).long()
        angle = torch.randint(len(CONTACT_ROLL_DEG), (len(ids),), device=env.device)
        pose = self.poses[bucket, angle]
        yaw = (torch.rand(len(ids), device=env.device) - .5) * math.pi
        c, s = torch.cos(yaw), torch.sin(yaw)
        w, x, y, z = pose[:, 3:7].unbind(1)
        pose[:, 3:7] = torch.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), dim=1)
        pose[:, 2] += env.scene.env_origins[ids, 2]
        env.sim.data.qpos[ids, 2:] = pose[:, 2:]
        env.sim.data.qvel[ids] = 0

        remaining = 1 - contact_prob
        maybe_set_random_prone_orientation(
            env, env_ids[~contact], prone_prob=(prone_prob-contact_prob) / remaining,
            crouch_prob=crouch_prob / remaining, sit_prob=sit_prob / remaining, **params,
        )


def configure_contact_recovery(cfg):
    event = cfg.events["random_prone_init"]
    stages = cfg.curriculum["prone_init_prob"].params["param_stages"]
    final = {**stages[-1]["params"], "contact_supine_prob": .15, "contact_prone_prob": .05,
             "belly_to_supine_prob": .5, "supine_roll_max": math.radians(20)}
    stages[:] = [{"step": 0, "params": final}]
    event.params.update(final)
    event.func = ContactRecoveryReset
