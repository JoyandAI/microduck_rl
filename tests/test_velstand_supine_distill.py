import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict


def test_demonstration_hash_and_contract(tmp_path):
    from mjlab_microduck.tasks.distill import load_supine_demonstrations

    path = tmp_path / "demo.npz"
    obs = np.ones((4, 61), np.float32)
    actions = np.zeros((4, 14), np.float32)
    np.savez(path, obs=obs, actions=actions)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    xs, ys = load_supine_demonstrations(path, fingerprint, "cpu")
    np.testing.assert_equal(xs.numpy(), obs)
    np.testing.assert_equal(ys.numpy(), actions)
    with pytest.raises(ValueError, match="hash"):
        load_supine_demonstrations(path, "0" * 64, "cpu")
    obs[0, 3] = np.nan
    np.savez(path, obs=obs, actions=actions)
    with pytest.raises(ValueError, match="finite"):
        load_supine_demonstrations(path, hashlib.sha256(path.read_bytes()).hexdigest(), "cpu")


def test_supine_bc_keeps_other_routes_and_supervises_success_trajectory():
    from mjlab_microduck.tasks.distill import PpoWithExpertBc, default_bc_cfg

    class Actor(torch.nn.Module):
        obs_groups = ["actor"]

        def __init__(self, scale):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(scale))
            self.seen = []

        def forward(self, td):
            x = td["actor"]
            self.seen.append(x.detach().clone())
            return x[:, 6:7].expand(-1, 14) * self.scale

    flat = torch.zeros(4, 61)
    flat[:, 3:6] = torch.tensor([[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1.]])
    flat[:, 6] = 2
    original = flat.clone()
    algo = object.__new__(PpoWithExpertBc)
    algo.bc_cfg = dict(default_bc_cfg(), min_samples=1, epochs=1, mini_batches=1,
                       expert_mask_cols=tuple(range(6, 48)), supine_demo_fraction=.2)
    algo.device = "cpu"
    algo.storage = SimpleNamespace(observations=TensorDict({"actor": flat[None]}, batch_size=[1, 4]),
                                   actions=torch.zeros(1, 4, 14))
    algo.actor, algo.expert, algo.anchor = Actor(0.), Actor(1.), Actor(1.)
    algo.bc_optimizer = torch.optim.SGD(algo.actor.parameters(), lr=0.01)
    algo.max_grad_norm = 100
    algo.supine_demo = (torch.ones(3, 61), torch.full((3, 14), 3.))
    stats = algo._bc_update()
    assert stats["expert_bc_supine_frac"] == pytest.approx(.25)
    assert stats["expert_bc_supine_rmse"] == pytest.approx(2.)
    assert stats["expert_bc_demo_mse"] == pytest.approx(9.)
    assert stats["expert_bc_demo_fraction"] == pytest.approx(.2)
    assert len(algo.actor.seen[-1]) == 1
    assert stats["expert_bc"] == pytest.approx(.8 * 2. + .2 * 9.)
    assert algo.expert.seen[0][:, 6].tolist() == [2., 0., 0.]
    assert algo.anchor.seen[0][:, 6].tolist() == [2.]
    assert torch.equal(flat, original)
    assert algo.actor.scale.item() > 0
