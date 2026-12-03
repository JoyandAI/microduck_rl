from . import MicroduckOnPolicyRunner


class GroundPickRunner(MicroduckOnPolicyRunner):
    """Keep the exported observation transform stable across PPO updates and restarts."""

    actor_source_sha256: str | None = None

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None or load_cfg.get("actor"):
            self.actor_source_sha256 = (infos or {}).get("fixed_actor_source_sha256")
            self.alg.actor.obs_normalizer.until = 0 if self.actor_source_sha256 else None
        return infos

    def save(self, path: str, infos=None) -> None:
        if self.actor_source_sha256:
            infos = {**(infos or {}), "fixed_actor_source_sha256": self.actor_source_sha256}
        super().save(path, infos)
