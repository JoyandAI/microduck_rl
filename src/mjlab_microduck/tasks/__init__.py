"""Default training registry for the OpenMD V2 workspace."""

from functools import partial

from mjlab_microduck.train_hook import maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()

from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab_microduck.code_snapshot import store_code_state


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        """Use this runner's device when restoring a checkpoint from another host."""
        return super().load(path, load_cfg, strict, map_location or self.device)

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self.logger._store_code_state = partial(store_code_state, self.logger)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from mjlab_microduck.tasks.openmd_v2_env_cfg import register_v2_tasks

register_v2_tasks(MicroduckOnPolicyRunner)
