import csv
import hashlib
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "check_walk_replay", Path(__file__).parents[1] / "scripts" / "check_walk_replay.py"
)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_screenshot_waits_for_two_new_completed_control_reports(tmp_path):
    log = tmp_path / "viewer.log"
    zero = b"[vel 1s avg] achieved/cmd  fwd=+0.08/+0.00  lat=+0.01/+0.00\n"
    forward = zero.replace(b"/+0.00  lat", b"/+0.10  lat")
    log.write_bytes(zero * 2)
    offset = log.stat().st_size
    with log.open("ab") as out:
        out.write(zero + forward + zero + zero.rstrip())
    with pytest.raises(TimeoutError, match="two consecutive"):
        replay.wait_for_command_reports(log, offset, 0., lambda: None, timeout=0)
    with log.open("ab") as out:
        out.write(b"\n")
    assert replay.wait_for_command_reports(log, offset, 0., lambda: None, timeout=0) == [
        zero.decode().strip(), zero.decode().strip()
    ]


def test_checkpoint_provenance_rejects_another_run_with_same_filename(tmp_path):
    first = tmp_path / "experiment-a" / "model_4.pt"
    second = tmp_path / "experiment-b" / first.name
    for path, content in [(first, b"first checkpoint"), (second, b"second checkpoint")]:
        path.parent.mkdir()
        path.write_bytes(content)
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    replay.verify_checkpoint_digest(first, {"source_checkpoint_sha256": digest})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay.verify_checkpoint_digest(second, {"source_checkpoint_sha256": digest})
    with pytest.raises(ValueError, match="Re-export"):
        replay.verify_checkpoint_digest(first, {"run_path": first.name})


@pytest.mark.parametrize("speeds, expected_failure", [
    ([0, 0, .05, .05, .1, .1, 0, 0], None),
    ([0, 0, .05, .05, .1, .1, .1, .1], "forward velocity sequence"),
    ([0, 0, .05, .05, .1, .1, float("nan"), 0], "non-finite"),
])
def test_walk_keys_and_outputs(tmp_path, speeds, expected_failure):
    path = tmp_path / "trace.csv"
    fields = ["time", "step"] + [f"obs_{i}" for i in range(61)] + [f"action_{i}" for i in range(14)]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i, vx in enumerate(speeds):
            writer.writerow(dict.fromkeys(fields, 0) | {"step": i, "time": .02*i, "obs_48": vx})
    if expected_failure:
        with pytest.raises(ValueError, match=expected_failure):
            replay.check_csv(path)
    else:
        result = replay.check_csv(path)
        assert result["forward_command_changes"] == [(0, 0), (2, .05), (4, .1), (6, 0)]
