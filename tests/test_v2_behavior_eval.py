import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_v2_behavior import ground_pick_program, pick_verdict


def test_pick_handoff_preserves_timing_and_clears_phase_command():
    steps = list(ground_pick_program(4., .7, .02))
    assert len(steps) == 290
    assert all(name == "pick" for name, _ in steps[:140])
    np.testing.assert_allclose(steps[0][1][:3], [1, 0, 0])
    assert all(name == "hold" and not cmd.any() for name, cmd in steps[140:190])
    assert all(name == "walk" and cmd[0] == .2 and not cmd[1:].any() for name, cmd in steps[190:])


def test_pick_verdict_reserves_head_clearance_and_checks_both_feet():
    low = {"mouth_mm": 12., "down_error_deg": 9., "left_n": 3., "right_n": 3.}
    end = dict(low, height_m=.116, tilt_deg=2.)
    assert pick_verdict(low, end, .117, 0.)
    assert not pick_verdict(low, end, .117, 1.)
    assert not pick_verdict(low, dict(end, left_n=0.), .117, 0.)
    assert not pick_verdict(dict(low, mouth_mm=-1.), end, .117, 0.)
