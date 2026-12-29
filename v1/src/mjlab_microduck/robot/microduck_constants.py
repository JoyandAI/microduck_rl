"""HD-1910 actuation, contact parameters and the ball shared by V1 tasks."""

import mujoco
from mjlab.entity import EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.actuator import BacklashEncoderBamActuatorCfg, FrictionDRBamActuatorCfg
from mjlab_microduck.robot import BALL_XML

SERVO_GEOM_SUFFIX = "_servo_collision"

FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

_BAM_ACTUATOR_KWARGS = dict(
    motor_name="hd1910",
    model="m6",
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.1, 7.9),
    vin_drop_resistance_range=(0.0, 0.069),
    vin_min=6.5,
    # BAM samples the command delay in physics substeps (5 ms each).
    delay_min_lag=4,
    delay_max_lag=7,
)
actuators = FrictionDRBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# Same BAM actuator, but the firmware position loop reads the encoder THROUGH
# the passive_<joint>_backlash hinges (the real encoder is on the output side
# of the gear play). Only for the backlash model; the target regex already
# excludes the passive_* backlash joints from actuation.
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)


def get_ball_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(BALL_XML))


MICRODUCK_BALL_CFG = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.3, 0.0, 0.035)),
)
