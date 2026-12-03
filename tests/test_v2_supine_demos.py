import numpy as np
import pytest

from scripts.build_v2_supine_demos import recovery_prefix


def test_recovery_prefix_stops_before_standing_and_preserves_the_input_action_pair():
    obs = np.arange(4 * 61, dtype=np.float32).reshape(4, 61)
    act = np.arange(4 * 14, dtype=np.float32).reshape(4, 14)
    selected, labels = recovery_prefix(obs, act, [True, True, False, True])
    np.testing.assert_array_equal(selected, obs[:2])
    np.testing.assert_array_equal(labels, act[:2])


def test_recovery_prefix_rejects_empty_fallen_trace():
    with pytest.raises(ValueError):
        recovery_prefix(np.zeros((1,61)), np.zeros((1,14)), [False])
