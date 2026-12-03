import mujoco
import pytest
from itertools import combinations, product

from scripts.check_openmd_v2_standup_contacts import (
    SCENE, TriangleSurfaces, air_contacts, compile_variant, ground_probes, keyframes,
)


def test_standup_ground_probes_load_the_named_external_parts():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    checks = ground_probes(model, keyframes(model))
    for name, check in checks.items():
        assert check["normal_force_n"][name] > 0, check


@pytest.mark.parametrize("variant", ["source", "shells"])
def test_standup_selective_shell_contacts_respect_rest_and_interference(variant):
    model = compile_variant(mujoco.MjSpec.from_file(str(SCENE)), variant)
    geoms = [i for i in range(model.ngeom) if model.geom(i).name.endswith("_collision")]
    enabled = {frozenset((model.geom(a).name, model.geom(b).name)) for a, b in combinations(geoms, 2)
               if model.geom_contype[a] & model.geom_conaffinity[b] or model.geom_contype[b] & model.geom_conaffinity[a]}
    expected = {frozenset(pair) for pair in product(
        ("top_head_shell_collision", "bottom_head_shell_collision"), ("body_left_shell_collision", "body_right_shell_collision"))}
    assert enabled == expected
    keys = keyframes(model)
    for name in ("STAND", "SIT", "FOLD"):
        assert not air_contacts(model, keys[name], {})[1]
    data, pairs = air_contacts(model, keys["STAND"], {"head_pitch": -1.0})
    surfaces = TriangleSurfaces(model)
    for side in ("left", "right"):
        pair = (f"body_{side}_shell_collision", "top_head_shell_collision")
        assert "|".join(sorted(pair)) in pairs
        assert surfaces.crossing(data, *pair) is not None


def test_all_on_detects_false_hull_contacts_at_home():
    model = compile_variant(mujoco.MjSpec.from_file(str(SCENE)), "all")
    data, pairs = air_contacts(model, keyframes(model)["STAND"], {})
    pair = ("jaw_collision", "neck_pitch_collision")
    assert pairs["|".join(pair)] == pytest.approx(2.45, abs=0.02)
    assert TriangleSurfaces(model).crossing(data, *pair) is None
