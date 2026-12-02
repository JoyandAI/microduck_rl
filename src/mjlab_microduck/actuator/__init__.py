from mjlab_microduck.actuator.friction_dr_bam import (
    BacklashEncoderBamActuator,
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuator,
    FrictionDRBamActuatorCfg,
)

from mjlab_microduck.hd1910 import BAM_PARAMETERS as _BAM_ACTUATOR_KWARGS

actuators = FrictionDRBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

__all__ = [
    "actuators",
    "backlash_actuators",
    "BacklashEncoderBamActuator",
    "BacklashEncoderBamActuatorCfg",
    "FrictionDRBamActuator",
    "FrictionDRBamActuatorCfg",
]
