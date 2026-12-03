"""Export the QuietHead actor's effective action, including its observation normalizer."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper

from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks.openmd_v2_quiet_roulade import neck_action_bounds


def bound_actor_output(model: onnx.ModelProto, lower: np.ndarray, upper: np.ndarray) -> None:
    graph = model.graph
    [output] = graph.output
    original = output.name
    raw = "quiet_head/raw_action"
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                if name == original:
                    names[index] = raw
    for value in graph.value_info:
        if value.name == original:
            value.name = raw
    graph.initializer.extend([
        numpy_helper.from_array(np.asarray(lower, np.float32), "quiet_head/lower"),
        numpy_helper.from_array(np.asarray(upper, np.float32), "quiet_head/upper"),
    ])
    graph.node.extend([
        helper.make_node("Max", [raw, "quiet_head/lower"], ["quiet_head/above_lower"]),
        helper.make_node("Min", ["quiet_head/above_lower", "quiet_head/upper"], [original]),
    ])
    model.metadata_props.add(key="action_feedback", value="effective_action")
    onnx.checker.check_model(model, full_check=True)


class QuietRouladeRunner(MicroduckOnPolicyRunner):
    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        cfg = self.env.unwrapped.cfg
        action = cfg.actions["joint_pos"]
        home = cfg.scene.entities["robot"].init_state.joint_pos
        bounds = neck_action_bounds(action.actuator_names, [home[n] for n in action.actuator_names],
                                    action.scale, action.clip)
        destination = Path(path) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as stage:
            super().export_policy_to_onnx(stage, destination.name, verbose)
            temporary = Path(stage) / destination.name
            model = onnx.load(temporary)
            bound_actor_output(model, *bounds)
            onnx.save(model, temporary)
            os.replace(temporary, destination)
