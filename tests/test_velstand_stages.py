import hashlib
import json

import pytest

from mjlab_microduck.robot.contact_signature import robot_contact_sha256
from mjlab_microduck.robot.openmd_v2_constants import V2Family
from mjlab_microduck.standup_replay import NativeStandup
from scripts.train_velstand import TASK, configure_stage


def test_stages_bind_teachers_resets_and_demonstrations(tmp_path):
    walk = tmp_path / "walk.pt"
    stand = tmp_path / "stand.pt"
    stand.write_bytes(b"teacher")
    demo = tmp_path / "demos.npz"
    demo.write_bytes(b"pairs")
    metadata = {
        "sha256": hashlib.sha256(demo.read_bytes()).hexdigest(),
        "teacher_pt_sha256": hashlib.sha256(stand.read_bytes()).hexdigest(),
        "mjcf_sha256": hashlib.sha256(V2Family.ALL_BACKLASH.robot_xml.read_bytes()).hexdigest(),
        "robot_contact_sha256": robot_contact_sha256(NativeStandup(TASK).model),
    }
    demo.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    base = configure_stage("base", walk, stand, None)
    assert base.agent.algorithm.bc_cfg["anchor_checkpoint_path"] == str(walk)
    assert base.agent.algorithm.bc_cfg["checkpoint_path"] == str(stand)
    recovery = configure_stage("recovery", walk, stand, None)
    assert recovery.env.events["random_prone_init"].params["belly_to_supine_prob"] == .5
    supine = configure_stage("supine", walk, stand, demo)
    assert supine.env.events["random_prone_init"].params["contact_supine_prob"] == .15
    assert supine.agent.algorithm.bc_cfg["supine_demo_fraction"] == .2
    assert "supine_demo_path" not in base.agent.algorithm.bc_cfg
    stand.write_bytes(b"different")
    with pytest.raises(ValueError, match="teacher_pt_sha256"):
        configure_stage("supine", walk, stand, demo)
    stand.write_bytes(b"teacher")
    metadata.pop("robot_contact_sha256")
    demo.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="robot_contact_sha256"):
        configure_stage("supine", walk, stand, demo)
    spec = supine.env.scene.entities["robot"].spec_fn()
    for feet, count in (({"foot_left_visual", "foot_right_visual"}, 10),
                        ({"left_foot_collision", "right_foot_collision"}, 0)):
        for pair in list(spec.pairs):
            if {pair.geomname1, pair.geomname2} & feet:
                spec.delete(pair)
        legacy = spec.compile()
        assert legacy.npair == count
        metadata["robot_contact_sha256"] = robot_contact_sha256(legacy)
        demo.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ValueError, match="robot_contact_sha256"):
            configure_stage("supine", walk, stand, demo)
