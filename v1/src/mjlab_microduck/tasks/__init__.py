from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .openmd_env_cfg import (
    OpenMDBallKickLeftRlCfg,
    OpenMDBallKickRlCfg,
    OpenMDGroundPickRlCfg,
    OpenMDRouladeRlCfg,
    OpenMDSitStandRlCfg,
    OpenMDStandRlCfg,
    OpenMDVelStandRlCfg,
    OpenMDWalkRlCfg,
    make_openmd_ball_kick_env_cfg,
    make_openmd_ground_pick_env_cfg,
    make_openmd_roulade_env_cfg,
    make_openmd_sitstand_env_cfg,
    make_openmd_standup_env_cfg,
    make_openmd_velocity_env_cfg,
    make_openmd_velstand_backlash_env_cfg,
    make_openmd_velstand_env_cfg,
    make_openmd_walk_backlash_env_cfg,
)


# OpenMicroDuck with HD-1910 servos.
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-OpenMD",
    env_cfg=make_openmd_standup_env_cfg(),
    play_env_cfg=make_openmd_standup_env_cfg(play=True),
    rl_cfg=OpenMDStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-OpenMD",
    env_cfg=make_openmd_velocity_env_cfg(),
    play_env_cfg=make_openmd_velocity_env_cfg(play=True),
    rl_cfg=OpenMDWalkRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Backlash-OpenMD",
    env_cfg=make_openmd_walk_backlash_env_cfg(),
    play_env_cfg=make_openmd_walk_backlash_env_cfg(play=True),
    rl_cfg=OpenMDWalkRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-OpenMD",
    env_cfg=make_openmd_velstand_env_cfg(),
    play_env_cfg=make_openmd_velstand_env_cfg(play=True),
    rl_cfg=OpenMDVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-OpenMD",
    env_cfg=make_openmd_velstand_env_cfg(rough=True),
    play_env_cfg=make_openmd_velstand_env_cfg(play=True, rough=True),
    rl_cfg=OpenMDVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-Backlash-OpenMD",
    env_cfg=make_openmd_velstand_backlash_env_cfg(),
    play_env_cfg=make_openmd_velstand_backlash_env_cfg(play=True),
    rl_cfg=OpenMDVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-Backlash-OpenMD",
    env_cfg=make_openmd_velstand_backlash_env_cfg(rough=True),
    play_env_cfg=make_openmd_velstand_backlash_env_cfg(play=True, rough=True),
    rl_cfg=OpenMDVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-OpenMD-Right",
    env_cfg=make_openmd_ball_kick_env_cfg(kick_foot="right"),
    play_env_cfg=make_openmd_ball_kick_env_cfg(play=True, kick_foot="right"),
    rl_cfg=OpenMDBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-OpenMD-Left",
    env_cfg=make_openmd_ball_kick_env_cfg(kick_foot="left"),
    play_env_cfg=make_openmd_ball_kick_env_cfg(play=True, kick_foot="left"),
    rl_cfg=OpenMDBallKickLeftRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-OpenMD",
    env_cfg=make_openmd_ground_pick_env_cfg(),
    play_env_cfg=make_openmd_ground_pick_env_cfg(play=True),
    rl_cfg=OpenMDGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-OpenMD",
    env_cfg=make_openmd_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_openmd_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=OpenMDGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-OpenMD",
    env_cfg=make_openmd_sitstand_env_cfg(),
    play_env_cfg=make_openmd_sitstand_env_cfg(play=True),
    rl_cfg=OpenMDSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-OpenMD",
    env_cfg=make_openmd_sitstand_env_cfg(rough=True),
    play_env_cfg=make_openmd_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=OpenMDSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-OpenMD",
    env_cfg=make_openmd_roulade_env_cfg(),
    play_env_cfg=make_openmd_roulade_env_cfg(play=True),
    rl_cfg=OpenMDRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
