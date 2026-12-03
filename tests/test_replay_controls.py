import numpy as np

from scripts.infer_policy import FASTRUN_VEL_LIMITS, WALK_VEL_LIMITS, PolicyInference, gait_kind


def controller(*gaits):
    policy = PolicyInference.__new__(PolicyInference)
    policy.gait_bank = [
        {"name": name, "kind": kind, "session": object(),
         "limits": FASTRUN_VEL_LIMITS if kind == "fastrun" else WALK_VEL_LIMITS}
        for name, kind in gaits
    ]
    policy.gait_index = 0
    policy._fastrun_index = next((i for i, (_, kind) in enumerate(gaits) if kind == "fastrun"), None)
    policy.current_policy = "walking"
    policy.walking_session = policy.ort_session = policy.gait_bank[0]["session"]
    policy.apply_gait_limits()
    policy.vel_cmd = np.array([0.45, 0., 0.])
    policy.behavior_mode = policy.ground_pick_session = policy.sit_session = policy.slope_session = None
    policy.behavior_sessions = {}
    policy.is_sitstand = policy.head_mode = policy.body_pose_mode = False
    policy.new_cmd_obs = True
    policy.head_offset = np.zeros(4)
    policy.body_cmd = np.zeros(6)
    return policy


def overlay(policy):
    return "\n".join(item[-1] for item in policy.overlay_texts())


def test_single_walk_only_displays_usable_controls(capsys):
    p = controller(("Normal-8000", "walk"))
    assert "Normal-8000" in overlay(p)
    assert p.policy_shortcuts() == []
    p.apply_gait(0)
    p.cycle_gait()
    for text in (overlay(p), capsys.readouterr().out):
        assert "FastRun" not in text and "C " not in text


def test_alternate_walk_names_and_loaded_skill_slots():
    p = controller(("A", "walk"), ("B", "walk"))
    p.behavior_sessions["kick_right"] = object()
    assert ("C", "B") in p.policy_shortcuts()
    assert ("L", "kick_right") in p.policy_shortcuts()
    assert "FastRun" not in overlay(p)
    p.cycle_gait()
    assert p.ort_session is p.gait_bank[1]["session"]
    assert ("C", "A") in p.policy_shortcuts()
    p.current_policy = "kick_right"
    assert p.overlay_texts()[0][-1].splitlines()[0] == "kick_right"


def test_number_shortcuts_and_last_selected_fastrun(capsys):
    p = controller(("Walk", "walk"), ("FastRun-8000", "fastrun"), ("FastRun-6000", "fastrun"))
    assert ("6", "FastRun-6000") in p.policy_shortcuts()
    assert ("8", "FastRun-8000") in p.policy_shortcuts()
    p.select_gait_named("6000")
    assert p.gait_index == 2
    p.cycle_gait()
    assert p.gait_index == 0
    assert p.vel_cmd[0] == WALK_VEL_LIMITS["vel_max_x"]
    p.cycle_gait()
    assert p.gait_index == 2 and p.ort_session is p.gait_bank[2]["session"]
    assert "FastRun-6000" in capsys.readouterr().out


def test_task_metadata_identifies_gait_independently_of_display_label():
    assert gait_kind("Mjlab-FastRun-Flat-OpenMD-V2", "candidate", "policy") == "fastrun"
    assert gait_kind("Mjlab-VelStand-Flat-Backlash-OpenMD-V2", "FastRun", "policy") == "walk"
    assert gait_kind("", "candidate", "OpenMD_v2_fast_run") == "fastrun"


def test_standalone_posture_policy_displays_its_own_controls():
    p = controller(("Walk", "walk"))
    p.gait_bank.clear()
    p.walking_session = None
    p.sit_session = p.ort_session = object()
    p.is_sitstand = True
    p.current_policy = "sit"
    assert p.policy_shortcuts() == [("Y", "sitstand")]
    text = overlay(p)
    assert "sitstand" in text and "P push" in text
    assert "speed" not in text and "FastRun" not in text
