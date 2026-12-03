"""V2 entity settings derived from the generated training model and its scene."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import mujoco

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg


ASSET_DIR = Path(__file__).resolve().parent / "openmd_v2"


class V2Family(str, Enum):
    WALK = "walk"
    WALK_BACKLASH = "walk_backlash"
    STAND = "stand"
    ALL = "allcollisions"
    ALL_BACKLASH = "allcollisions_backlash"
    ROLLER = "roller"
    ROLLER_BACKLASH = "roller_backlash"
    ROLLER_STAND = "roller_stand"

    @property
    def backlash(self) -> bool:
        return self.value.endswith("_backlash")

    @property
    def rollers(self) -> bool:
        return self.value.startswith("roller")

    @property
    def robot_xml(self) -> Path:
        return ASSET_DIR / f"robot_{self.value}.xml"

    def load_spec(self) -> mujoco.MjSpec:
        return mujoco.MjSpec.from_file(str(self.robot_xml))


@dataclass(frozen=True)
class Pose:
    root: tuple[float, ...]
    ctrl: tuple[float, ...]


@dataclass(frozen=True)
class V2Model:
    joints: tuple[str, ...]
    stand: Pose
    sit: Pose
    numeric: dict[str, tuple[float, ...]]


@cache
def model_data(family: V2Family) -> V2Model:
    robot = ET.parse(family.robot_xml)
    scene = ET.parse(ASSET_DIR / f"scene_{family.value}.xml")
    keys = {
        key.get("name"): Pose(tuple(map(float, key.attrib["qpos"].split()[:7])),
                             tuple(map(float, key.attrib["ctrl"].split())))
        for key in scene.findall("./keyframe/key")
    }
    numeric = {item.attrib["name"]: tuple(map(float, item.attrib["data"].split()))
               for item in robot.findall("./custom/numeric")}
    joints = tuple(act.attrib["joint"] for act in robot.findall("./actuator/position"))
    return V2Model(joints, keys["STAND"], keys["SIT"], numeric)


def robot_cfg(family: V2Family) -> EntityCfg:
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab_microduck.actuator import actuators, backlash_actuators

    data = model_data(family)
    joint_pos = dict(zip(data.joints, data.stand.ctrl, strict=True))
    if family.backlash or family.rollers:
        joint_pos["passive_.*"] = 0.0
    return EntityCfg(
        spec_fn=family.load_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=data.stand.root[:3], rot=data.stand.root[3:],
            joint_pos=joint_pos, joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(replace(backlash_actuators if family.backlash else actuators,
                               target_names_expr=data.joints),),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
