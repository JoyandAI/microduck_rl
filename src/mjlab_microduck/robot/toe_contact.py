"""External surfaces used for task-specific V2 self-contact."""

from itertools import product

import mujoco


HEAD = ("bottom_head_shell_collision", "top_head_shell_collision", "face_part_collision",
        "jaw_collision", "noenoeil_collision")
FEET = ("left_foot_collision", "right_foot_collision")
PLATES = ("foot_left_visual", "foot_right_visual")
# Each roller blade's visual mesh is coincident with its collision mesh.
ROLLER_FEET = ("LF_wheel_collision", "LR_wheel_collision", "RF_wheel_collision",
               "RR_wheel_collision", "roller_blade2_collision", "roller_blade3_collision")


def head_foot_pairs(feet: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(product(feet, HEAD))


def add_toe_contacts(spec: mujoco.MjSpec, feet: tuple[str, ...]) -> None:
    # Explicit pairs leave each surface's existing floor collision filters intact.
    for foot, head in head_foot_pairs(feet):
        spec.add_pair(geomname1=foot, geomname2=head, condim=3,
                      friction=[1., 1., .005, .0001, .0001])
