"""PPO + fallen-gated behavior cloning from a frozen expert policy.

Why (protective-fall velstand, 2026-09-10): two warm-started runs (4otqmkb4,
1bqctpkq) fell on command and NEVER got up — 0 recoveries in ~1000 iterations,
fallen action rate 1/4 of upright. Removing the attempt tax did not help: with
the warm-started walk's low action noise (std ≈ 0.2), random flailing from
lying never produces a partial rise, so the potential-based recovery terms
never pay and there is no gradient at all. Meanwhile the deployed stand expert
(wandb 69u48n8l @ model_9750 = alpha_stand.onnx) recovers 100 % from
face-down / face-up and 95 % from the side on the SAME 61D obs and the same
all-collisions model, within ~1 s. The skill exists; the student cannot
discover it. So we distill it.

Mechanism (DAgger-flavoured): after every PPO update, run a behavior-cloning
pass over the observations the STUDENT just collected, restricted to fallen
frames (tilt > gate, read from the projected-gravity block of the actor obs),
regressing the student's deterministic action onto the expert's. States come
from the student's own distribution, labels from the expert, so the imitation
covers exactly the states the student visits. Upright frames are untouched:
the walk is never pulled toward the stand expert.

The expert is instantiated as a deep copy of the student actor (identical
architecture across the policy family) and loaded from its rsl_rl checkpoint,
so its OWN obs normalizer is used. Its twist command slot is zeroed on input:
the stand expert never saw a non-zero twist (normalizer std 0.005) and would
receive a 40σ input otherwise.

Run-3 lesson (wandb 4lflk7ii, 2026-09-10): the stand-up was learned within
~100 iterations — and the WALK died at the very first BC pass. Iterations 0-7
had too few fallen frames for a pass; iteration 8 ran 20 Adam steps at 1e-3 on
a few hundred fallen frames and by iteration 12 fall terminations went 2 → 72.
Nothing constrained the shared weights on upright frames, so the imitation
rewrote the walk, which produced more falls, more fallen frames, more BC. Fix:
a second frozen teacher — the warm-start WALK checkpoint itself — anchors the
upright frames (tilt < anchor gate) to the behavior the student started with,
while the stand expert teaches the fallen frames (tilt > gate). The band in
between belongs to PPO alone, as does everything the reward shapes on top
(protective landing, impact costs, the last mile of the rise). The pass is also
gentler: lr 3e-4 and a minimum mini-batch so a first pass on a handful of
frames cannot take 20 full steps.

Obs-contract dependencies (61D actor obs, see AGENTS.md): projected gravity at
[3:6], twist command at [48:51]. Both are cfg parameters, defaulted here.
"""

from __future__ import annotations

import copy
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

EXPERT_CACHE_DIR = Path("logs/rsl_rl/expert_cache")


def default_bc_cfg() -> dict:
    return {
        # Expert checkpoint: either a local ``checkpoint_path`` or a wandb run.
        "wandb_run_path": "pollen-robotics/mjlab_microduck/69u48n8l",
        "checkpoint_name": "model_9750.pt",
        "checkpoint_path": None,
        "coef": 1.0,               # MSE weight (actions in rad)
        "learning_rate": 3e-4,     # dedicated Adam (PPO's adaptive-KL LR must not throttle the BC)
        "gate_tilt_deg": 35.0,     # stand expert teaches frames with tilt > this
        "epochs": 5,               # × mini_batches = up to 20 BC steps/iter
        "mini_batches": 4,
        "min_mini_batch": 512,     # never take a full 20-step pass on a handful of frames
        "min_samples": 64,         # skip the fallen term when fewer fallen frames were collected
        "gravity_slice": (3, 6),   # projected gravity in the actor obs
        "twist_slice": (48, 51),   # twist command slot → zeroed for the stand expert
        # Walk anchor (run-3 lesson): the warm-start walk teaches frames with tilt < anchor_tilt_deg.
        "anchor_wandb_run_path": "pollen-robotics/mjlab_microduck/441tzs6d",
        "anchor_checkpoint_name": "model_3750.pt",
        "anchor_checkpoint_path": None,
        "anchor_coef": 1.0,
        "anchor_tilt_deg": 25.0,
        # Body-control routing (2026-10, branch improve_velstand2). When body_slice is set,
        # STANDING frames (twist obs exactly 0) with a non-zero body command on
        # body_active_axes are taken off the walk anchor (the walk expert ignores body
        # commands and would pin them to a level stance). Of those, frames whose
        # body_no_teacher_axes are all zero (tilt-only) are taught by the stand expert,
        # which tracks roll/pitch (9.2-9.5° for 10° commanded); frames commanding any of
        # body_no_teacher_axes (z: the stand expert does not crouch) are left to PPO.
        # The command is in the obs, so these frames are separable — unlike the
        # rise-catch / push-stumble split that leaked in run rqunethx.
        "body_slice": None,
        # Turn-in-place frames (linear command exactly 0, |yaw command| > 0) are taken
        # off the walk anchor: alpha_walking stands still below ~0.6 rad/s (the dead zone
        # being trained out), and coef-1.0 BC pinned every earlier yaw fix. Separable:
        # the command is in the obs.
        "unanchor_turn_in_place": False,
        # Teacher-side yaw remap (2026-10-12, branch improve_standup_velstand). The walk
        # anchor has a yaw dead zone (in place: fed 0.6 → 0.0 rad/s, 1.0 → ~0.25; walking
        # ≈ 0.6 × the command) and coef-1.0 BC copies it into every student. Unanchoring
        # turn frames lost turning twice (sape62zb, brkpcnn8: PPO does not discover slow
        # turning), but the anchor turns monotonically when fed a bigger yaw. So the anchor
        # is fed the yaw command that makes IT achieve the student's commanded rate,
        # looked up in a table calibrated on the anchor itself
        # (claude_experiments/calibrate_walk_yaw.py): {"lin": |v_xy| knots, "targets":
        # |wz| knots, "pos"/"neg": fed |wz| per (lin, target)}. A pure function of the obs,
        # so labels stay consistent; zero yaw (standing, straight walking) is unchanged.
        "anchor_yaw_remap": None,
        "body_active_axes": (2, 3, 4),
        "body_no_teacher_axes": (2,),
        # Flat actor-obs columns ZEROED in the stand expert's input on fallen frames (tilt >
        # gate_tilt_deg; never on body-control frames). Zero = HOME for joint_pos_rel / zero
        # velocity / zero last action. 2026-10 (branch improve_standup_velstand): alpha_stand
        # freezes on its back in a fixed point it reads off its own joints, and the student copies
        # it. Masking only the head moved the freeze (run s4jdgkux); masking every joint col
        # (6:48) above 75° makes the label the HOME-pose rise, which gets the teacher up from
        # random-joint / random-orientation / sitting starts and rescues 98-99 % of the student's
        # stuck states (emulated). A pure function of the obs, so labels stay consistent. Masking
        # from the 35° BC gate broke the END of the rise (the expert needs its joints there).
        "expert_mask_cols": (),
        "expert_mask_tilt_deg": 75.0,
    }


@dataclass
class PpoWithExpertBcCfg(PpoWithSymmetryCfg):
    """PpoWithSymmetryCfg + fallen-gated expert behavior cloning."""

    bc_cfg: dict | None = field(default_factory=default_bc_cfg)
    class_name: str = "mjlab_microduck.tasks.distill.PpoWithExpertBc"


def fallen_mask_from_obs(obs: torch.Tensor, gravity_slice: tuple[int, int], gate_tilt_deg: float) -> torch.Tensor:
    """tilt > gate from the projected-gravity block: upright → g = (0, 0, -1), cos(tilt) = -g_z."""
    g = obs[:, gravity_slice[0]:gravity_slice[1]]
    g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-6)  # obs noise / IMU DR: renormalize
    cos_tilt = -g[:, 2]
    return cos_tilt < torch.cos(torch.deg2rad(torch.tensor(gate_tilt_deg, device=obs.device)))


def turn_in_place_mask(obs: torch.Tensor, twist_slice: tuple[int, int], eps: float = 1e-6) -> torch.Tensor:
    """Linear command exactly 0 and a non-zero yaw command (command obs carry no noise)."""
    tw = obs[:, twist_slice[0]:twist_slice[1]]
    return (tw[:, :2].abs().amax(dim=1) <= eps) & (tw[:, 2].abs() > eps)


def body_frame_masks(
    obs: torch.Tensor, twist_slice: tuple[int, int], body_slice: tuple[int, int],
    active_axes: tuple[int, ...], no_teacher_axes: tuple[int, ...], eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(body frames → off the walk anchor, teach frames → stand expert). Command obs carry
    no noise, so "twist == 0" and "axis == 0" are exact tests."""
    standing = obs[:, twist_slice[0]:twist_slice[1]].abs().amax(dim=1) <= eps
    body = obs[:, body_slice[0]:body_slice[1]]
    active = body[:, list(active_axes)].abs().amax(dim=1) > eps
    frames = standing & active
    if no_teacher_axes:
        frames_teach = frames & (body[:, list(no_teacher_axes)].abs().amax(dim=1) <= eps)
    else:
        frames_teach = frames
    return frames, frames_teach


def expert_input(
    obs: torch.Tensor, twist_slice: tuple[int, int],
    mask_cols: tuple[int, ...] = (), mask_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    out = obs.clone()
    out[:, twist_slice[0]:twist_slice[1]] = 0.0
    if mask_cols and mask_rows is not None and mask_rows.any():
        cols = torch.as_tensor(mask_cols, device=obs.device, dtype=torch.long)
        rows = mask_rows.nonzero().flatten()
        out[rows.unsqueeze(1), cols.unsqueeze(0)] = 0.0
    return out


def _interp_rows(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation of x (n,) on knots xp (K,) for per-row values fp (n, K); x clamped to the knots."""
    x = x.clamp(xp[0], xp[-1])
    hi = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    lo = hi - 1
    w = (x - xp[lo]) / (xp[hi] - xp[lo])
    return fp.gather(1, lo.unsqueeze(1)).squeeze(1) * (1 - w) + fp.gather(1, hi.unsqueeze(1)).squeeze(1) * w


def remap_anchor_yaw(obs: torch.Tensor, twist_slice: tuple[int, int], table: dict) -> torch.Tensor:
    """Copy of the flat obs with the yaw command replaced by the one the walk anchor needs to
    actually turn at that rate (bilinear in |v_xy| and |wz|, sign kept, 0 → 0)."""
    out = obs.clone()
    tw = obs[:, twist_slice[0]:twist_slice[1]]
    wz = tw[:, 2]
    lin = tw[:, :2].norm(dim=1)
    dev = obs.device
    lk = torch.as_tensor(table["lin"], dtype=obs.dtype, device=dev)
    tk = torch.as_tensor([0.0, *table["targets"]], dtype=obs.dtype, device=dev)
    fed = torch.zeros_like(wz)
    for key, sign in (("pos", 1.0), ("neg", -1.0)):
        rows = (wz * sign) > 0
        if not rows.any():
            continue
        grid = torch.as_tensor([[0.0, *r] for r in table[key]], dtype=obs.dtype, device=dev)  # (L, K)
        c = wz[rows].abs()
        n = c.numel()
        per_lin = torch.stack([_interp_rows(c, tk, grid[i].expand(n, -1)) for i in range(lk.numel())], dim=1)  # (n, L)
        fed[rows] = sign * _interp_rows(lin[rows], lk, per_lin)
    out[:, twist_slice[0] + 2] = fed
    return out


def _with_flat(td: TensorDict, groups: list[str], flat: torch.Tensor) -> TensorDict:
    """Rebuild the obs groups of ``td`` from a modified flat obs."""
    off = 0
    for g in groups:
        d = td[g].shape[-1]
        td[g] = flat[:, off:off + d]
        off += d
    return td


def load_expert_from(actor: torch.nn.Module, state_dict: dict) -> torch.nn.Module:
    expert = copy.deepcopy(actor)
    expert.load_state_dict(state_dict, strict=True)
    expert.eval()
    for p in expert.parameters():
        p.requires_grad_(False)
    return expert


def load_supine_demonstrations(
    path: str | Path, fingerprint: str, device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError("Supine demonstration hash mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        obs, actions = data["obs"], data["actions"]
    if not (obs.ndim == 2 and len(obs) and obs.shape[1] == 61 and actions.shape == (len(obs), 14)):
        raise ValueError("Expected paired [N,61] observations and [N,14] actions")
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (obs, actions)):
        raise ValueError("Expected finite float32 supine demonstrations")
    return torch.from_numpy(obs).to(device), torch.from_numpy(actions).to(device)


def _resolve_checkpoint(bc_cfg: dict, prefix: str = "") -> Path | None:
    """Local ``<prefix>checkpoint_path`` if given, else download ``<prefix>wandb_run_path``."""
    if bc_cfg.get(f"{prefix}checkpoint_path"):
        return Path(bc_cfg[f"{prefix}checkpoint_path"])
    run = bc_cfg.get(f"{prefix}wandb_run_path")
    if not run:
        return None
    from mjlab.utils.os import get_wandb_checkpoint_path

    path, cached = get_wandb_checkpoint_path(EXPERT_CACHE_DIR, Path(run), bc_cfg.get(f"{prefix}checkpoint_name"))
    print(f"[distill] {prefix or 'expert_'}checkpoint {path} ({'cached' if cached else 'downloaded'})")
    return path


class PpoWithExpertBc(PPO):
    def __init__(self, actor, critic, storage, *args, bc_cfg: dict | None = None, **kwargs) -> None:
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.bc_cfg = bc_cfg
        self.expert = None
        self.anchor = None
        self.supine_demo = None
        if bc_cfg:
            if bc_cfg.get("supine_demo_path") is not None:
                if not 0 < bc_cfg["supine_demo_fraction"] < 1:
                    raise ValueError("Supine demonstration sample fraction must be in (0,1)")
                self.supine_demo = load_supine_demonstrations(
                    bc_cfg["supine_demo_path"], bc_cfg["supine_demo_sha256"], self.device
                )
            ckpt = torch.load(_resolve_checkpoint(bc_cfg), map_location=self.device, weights_only=False)
            self.expert = load_expert_from(self.actor, ckpt["actor_state_dict"]).to(self.device)
            anchor_path = _resolve_checkpoint(bc_cfg, "anchor_") if bc_cfg.get("anchor_coef", 0.0) > 0 else None
            if anchor_path is not None:
                ack = torch.load(anchor_path, map_location=self.device, weights_only=False)
                self.anchor = load_expert_from(self.actor, ack["actor_state_dict"]).to(self.device)
            # Own optimizer: PPO's adaptive-KL schedule and shared Adam moments
            # would otherwise throttle/mix the BC step (first path check: 4 BC
            # steps through the PPO optimizer lost to 20 PPO steps per iteration).
            self.bc_optimizer = torch.optim.Adam(self.actor.parameters(), lr=bc_cfg["learning_rate"])
            print(
                f"[distill] expert BC ON: stand expert (iter {ckpt.get('iter')}) on tilt>{bc_cfg['gate_tilt_deg']}° coef={bc_cfg['coef']}; "
                f"walk anchor {'ON on tilt<' + str(bc_cfg['anchor_tilt_deg']) + '° coef=' + str(bc_cfg['anchor_coef']) if self.anchor is not None else 'OFF'}; "
                f"lr={bc_cfg['learning_rate']} epochs={bc_cfg['epochs']} mini_batches={bc_cfg['mini_batches']} min_mb={bc_cfg.get('min_mini_batch', 1)}"
            )

    def save(self) -> dict:
        state = super().save()
        if self.expert is not None:
            state["bc_optimizer_state_dict"] = self.bc_optimizer.state_dict()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        iteration = super().load(loaded_dict, load_cfg, strict)
        if (self.expert is not None and "bc_optimizer_state_dict" in loaded_dict
                and (load_cfg is None or load_cfg.get("optimizer"))):
            self.bc_optimizer.load_state_dict(loaded_dict["bc_optimizer_state_dict"])
        return iteration

    # ── BC pass ───────────────────────────────────────────────────────────────

    def _bc_update(self) -> dict[str, float]:
        cfg = self.bc_cfg
        obs_td: TensorDict = self.storage.observations.flatten(0, 1)  # (T*N, ...)
        groups = list(self.actor.obs_groups)
        flat = torch.cat([obs_td[g] for g in groups], dim=-1)
        gsl = tuple(cfg["gravity_slice"])
        fallen = fallen_mask_from_obs(flat, gsl, cfg["gate_tilt_deg"])
        upright = ~fallen_mask_from_obs(flat, gsl, cfg["anchor_tilt_deg"]) if self.anchor is not None else torch.zeros_like(fallen)
        body_teach = torch.zeros_like(fallen)
        if cfg.get("body_slice") is not None:
            body_frames, body_teach = body_frame_masks(flat, tuple(cfg["twist_slice"]), tuple(cfg["body_slice"]),
                                                       tuple(cfg["body_active_axes"]), tuple(cfg["body_no_teacher_axes"]))
            upright = upright & ~body_frames
            body_teach = body_teach & ~fallen
        turn_free = torch.zeros_like(fallen)
        if cfg.get("unanchor_turn_in_place"):
            turn_free = turn_in_place_mask(flat, tuple(cfg["twist_slice"]))
            upright = upright & ~turn_free
        stats = {"expert_bc_fallen_frac": fallen.float().mean().item(), "expert_bc_anchor_frac": upright.float().mean().item(),
                 "expert_bc_body_teach_frac": body_teach.float().mean().item(),
                 "expert_bc_turn_free_frac": turn_free.float().mean().item()}
        tilted = fallen_mask_from_obs(flat, gsl, cfg.get("expert_mask_tilt_deg", 75.0)) & fallen  # expert_mask_cols rows
        if self.supine_demo is not None:
            g = torch.nn.functional.normalize(flat[:, gsl[0]:gsl[1]], dim=1)
            supine = fallen & (g[:, 0] < -.5) & (-g[:, 0] > g[:, 1].abs())
            tilted = tilted & ~supine
            stats["expert_bc_supine_frac"] = supine.float().mean().item()
            stats["expert_bc_supine_rmse"] = 0.
            stats["expert_bc_demo_fraction"] = 0.
            stats["expert_bc_demo_mse"] = 0.
        fallen = fallen | body_teach
        if fallen.sum().item() < cfg["min_samples"]:
            fallen = torch.zeros_like(fallen)  # too few fallen frames: anchor-only pass (or nothing)
        use = fallen | upright
        idx = use.nonzero().flatten()
        if idx.numel() == 0:
            stats["expert_bc"] = 0.0
            return stats
        obs_td = obs_td[idx]
        fallen = fallen[idx]
        tilted = tilted[idx]
        weight = torch.where(fallen, torch.full_like(fallen, cfg["coef"], dtype=torch.float),
                             torch.full_like(fallen, cfg.get("anchor_coef", 0.0), dtype=torch.float))
        with torch.no_grad():
            target = torch.zeros(idx.numel(), self.storage.actions.shape[-1], device=self.device)
            if fallen.any():
                exp_td = obs_td[fallen].clone()
                exp_flat = expert_input(torch.cat([exp_td[g] for g in groups], dim=-1), tuple(cfg["twist_slice"]),
                                        tuple(cfg.get("expert_mask_cols", ())), tilted[fallen])
                target[fallen] = self.expert(_with_flat(exp_td, groups, exp_flat))
            if (~fallen).any():
                anc_td = obs_td[~fallen]
                if cfg.get("anchor_yaw_remap"):
                    anc_td = anc_td.clone()
                    anc_flat = remap_anchor_yaw(torch.cat([anc_td[g] for g in groups], dim=-1), tuple(cfg["twist_slice"]),
                                                cfg["anchor_yaw_remap"])
                    anc_td = _with_flat(anc_td, groups, anc_flat)
                target[~fallen] = self.anchor(anc_td)
            if self.supine_demo is not None:
                supine_rows = (supine[idx] & fallen).nonzero().flatten()
                if supine_rows.numel():
                    stats["expert_bc_supine_rmse"] = (self.actor(obs_td[supine_rows]) - target[supine_rows]).square().mean().sqrt().item()
                demo_x, demo_y = self.supine_demo
                sizes = [obs_td[group].shape[-1] for group in groups]
                demo_obs = TensorDict(dict(zip(groups, demo_x.split(sizes, dim=1), strict=True)), batch_size=[len(demo_x)])
                demo_total = torch.zeros((), device=self.device)
                demo_count = 0
        n = idx.numel()
        mb = max(cfg.get("min_mini_batch", 1), n // cfg["mini_batches"])
        total = 0.0
        steps = 0
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, mb):
                sel = perm[s:s + mb]
                pred = self.actor(obs_td[sel])
                loss = (weight[sel] * (pred - target[sel]).pow(2).mean(dim=1)).mean()
                if self.supine_demo is not None:
                    fraction = cfg["supine_demo_fraction"]
                    count = max(1, round(len(sel) * fraction / (1 - fraction)))
                    chosen = torch.randint(len(demo_y), (count,), device=self.device)
                    demo_loss = (self.actor(demo_obs[chosen]) - demo_y[chosen]).square().mean()
                    loss = torch.lerp(loss, demo_loss, count / (count + len(sel)))
                    demo_total += count * demo_loss.detach()
                    demo_count += count
                self.bc_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.bc_optimizer.step()
                total += loss.item()
                steps += 1
        stats["expert_bc"] = total / max(steps, 1)
        if self.supine_demo is not None:
            stats["expert_bc_demo_mse"] = (demo_total / demo_count).item()
            stats["expert_bc_demo_fraction"] = demo_count / (demo_count + n * cfg["epochs"])
        return stats

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        if self.expert is not None:
            loss_dict.update(self._bc_update())
        return loss_dict
