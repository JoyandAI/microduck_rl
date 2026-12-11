import mujoco
import pytest

from mjlab_microduck.robot.contact_signature import robot_contact_sha256


def contact_model(prefix="", *, floor=False, reverse=False, pair=True):
    geoms = {"foot": "sphere", "head": "box", "plate": "capsule"}
    if reverse:
        geoms = dict(reversed(geoms.items()))
    shapes = "".join(
        f'<geom name="{prefix}{name}" type="{shape}" size=".01 .02 .03"/>'
        for name, shape in geoms.items()
    )
    partners = ("head", "foot") if reverse else ("foot", "head")
    a, b = partners
    ground = '<geom name="ground" type="plane" size="1 1 .1"/>' if floor else ""
    contact = f'<pair geom1="{prefix}{a}" geom2="{prefix}{b}"/>' if pair else ""
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody>{ground}<body name="{prefix}trunk_base"><freejoint/>{shapes}'
        f'</body></worldbody><contact>{contact}'
        f'</contact></mujoco>'
    )


def test_contact_signature_uses_robot_names_independent_of_scene_and_compiler_order():
    robot = contact_model()
    assembled = contact_model("robot/", floor=True, reverse=True)
    assert robot_contact_sha256(robot) == robot_contact_sha256(assembled, prefix="robot/")


@pytest.mark.parametrize("field", [
    "pair_dim", "pair_friction", "pair_solref", "pair_solreffriction", "pair_solimp",
    "pair_margin", "pair_gap", "geom_contype", "geom_conaffinity",
])
def test_contact_signature_tracks_compiled_contact_parameters(field):
    model = contact_model()
    digest = robot_contact_sha256(model)
    getattr(model, field).flat[0] += 1
    assert robot_contact_sha256(model) != digest


def test_contact_signature_distinguishes_explicit_partners_and_missing_pairs():
    model = contact_model()
    digest = robot_contact_sha256(model)
    model.pair_geom1[0] = model.geom("plate").id
    assert robot_contact_sha256(model) != digest
    assert robot_contact_sha256(contact_model(pair=False)) != digest
