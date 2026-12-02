from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.standup_replay import NativeStandup
from mjlab_microduck.tasks.velstand_contact_recovery import (
    CONTACT_ROLL_DEG, ContactRecoveryReset, configure_contact_recovery,
)


TASK = "Mjlab-VelStand-Flat-Backlash-OpenMD-V2"


@pytest.mark.parametrize("play", [False, True])
def test_contact_curriculum_applies_from_first_reset(play):
    cfg = load_env_cfg(TASK, play=play)
    configure_contact_recovery(cfg)
    event = cfg.events["random_prone_init"]
    assert event.func is ContactRecoveryReset
    stages = cfg.curriculum["prone_init_prob"].params["param_stages"]
    assert len(stages) == 1 and stages[0]["step"] == 0
    for key, val in stages[0]["params"].items():
        assert event.params[key] == val
    assert event.params["prone_prob"] == .45
    assert event.params["contact_supine_prob"] == .15
    assert event.params["contact_prone_prob"] == .05


def test_exclusive_contact_resets_are_static_and_match_native(monkeypatch):
    from mjlab_microduck.tasks import velstand_contact_recovery as recipe

    native = NativeStandup(TASK)
    n = 8192
    origins = torch.zeros(n, 3)
    origins[:, 2] = .75
    q = torch.zeros(n, native.model.nq)
    v = torch.ones(n, native.model.nv)
    q[:, :2] = 2.
    env = SimpleNamespace(num_envs=n, device="cpu", cfg=load_env_cfg(TASK, play=False),
                          scene=SimpleNamespace(env_origins=origins),
                          sim=SimpleNamespace(mj_model=native.model, data=SimpleNamespace(qpos=q,qvel=v)))
    reset = ContactRecoveryReset(cfg=None, env=env)
    remainder = {}
    def capture(env, ids, **kw):
        remainder.update(ids=ids, **kw)
    monkeypatch.setattr(recipe, "maybe_set_random_prone_orientation", capture)
    with torch.random.fork_rng():
        torch.manual_seed(121)
        reset(env, None, prone_prob=.45, crouch_prob=.2, sit_prob=.05,
              contact_supine_prob=.15, contact_prone_prob=.05)
    assert remainder["prone_prob"] == pytest.approx(.25 / .8)
    assert remainder["sit_prob"] == pytest.approx(.05 / .8)
    assert remainder["crouch_prob"] == pytest.approx(.2 / .8)
    assert (v[remainder["ids"]] == 1).all()
    chosen = v[:, 0] == 0
    assert (v[chosen] == 0).all()
    assert (q[:, :2] == 2).all()
    # Gravity projected onto body X distinguishes prone and supine regardless of yaw.
    w, x, y, z = q[chosen, 3:7].T
    gx = 2 * (w*y - z*x)
    for pose, sign, share in (("supine", -1, .15), ("prone", 1, .05)):
        mask = gx*sign > .9
        assert mask.sum().item() / n == pytest.approx(share, abs=.012)
        states = [native.initial_state(pose, roll_deg=a)[0] for a in CONTACT_ROLL_DEG]
        valid_z = np.array([s[2] for s in states])
        sampled = q[chosen][mask]
        assert np.all(np.min(abs(sampled[:, 2].numpy()[:, None] - .75 - valid_z), axis=1) < 1e-6)
        np.testing.assert_allclose(sampled[:, 7:], np.broadcast_to(states[0][7:], sampled[:, 7:].shape),
                                   atol=1e-6)
