from __future__ import annotations

import contextlib
import dataclasses
import importlib
import os

import pytest

CFG_MODULE = "mjlab_microduck.tasks.microduck_velocity_env_cfg"
SWITCH = "MICRODUCK_ZERO_CMD_TERMS"

TRIO = {"stillness_zero_cmd", "no_stepping", "yaw_hold_zero_cmd"}

BASE = {
    "MICRODUCK_STANCE_HYGIENE": "0",
    "MICRODUCK_STANCE_HIP_ROLL": "0",
    "MICRODUCK_PER_JOINT_POSTURE": "0",
    "MICRODUCK_AIR_TIME_GATE": "0",
    "MICRODUCK_HEADING_HOLD": "0",

    "MICRODUCK_YAW_HOLD_ZERO_CMD": "1",
    "MICRODUCK_ABDUCTION": "0",
    "MICRODUCK_YAW_DC": "0",
    "MICRODUCK_YAW_SYMMETRY": "0",
    "MICRODUCK_TURN_FIRST": "0",
    "MICRODUCK_SYMMETRY": "0",
    "MICRODUCK_HIP_ROLL_STD": "0.05",
    "MICRODUCK_POSE_ZERO_CMD_PROB": "0.0",
    "MICRODUCK_HEAD_STABILITY": "1",
    "MICRODUCK_FLIGHT_PENALTY": "1",
}


@contextlib.contextmanager
def _cfg_builder(extra: dict[str, str] | None = None):
    env = dict(BASE)
    env.update(extra or {})
    mod = importlib.import_module(CFG_MODULE)
    saved = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            os.environ[k] = v
        importlib.reload(mod)
        yield mod.make_microduck_velocity_env_cfg
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(mod)


def test_default_is_off():
    with _cfg_builder() as make:
        cfg = make()
    assert TRIO.isdisjoint(cfg.rewards), sorted(TRIO & set(cfg.rewards))
    assert "zero_cmd_tax_weight" not in cfg.curriculum
    assert "yaw_hold_zero_cmd" not in cfg.rewards


def _snap(cfg) -> dict:
    import json

    def enc(o):
        if callable(o):
            return f"<{getattr(o, '__name__', type(o).__name__)}>"
        if dataclasses.is_dataclass(o):
            return {f.name: enc(getattr(o, f.name)) for f in dataclasses.fields(o)}
        if isinstance(o, dict):
            return {str(k): enc(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [enc(v) for v in o]
        return o

    d = enc(cfg)
    d.get("scene", {}).get("terrain", {}).pop("spec_fn", None)
    d.pop("metrics", None)
    return json.loads(json.dumps(d, default=str))


def test_switch_adds_exactly_the_trio_and_its_ramp():
    with _cfg_builder() as make:          # noqa: F841  (BASE only, switch off)
        base = make()
    with _cfg_builder({SWITCH: "1"}) as make:
        capped = make()
    assert set(capped.rewards) - set(base.rewards) == TRIO, sorted(set(capped.rewards) ^ set(base.rewards))
    assert not set(base.rewards) - set(capped.rewards), "the switch removed a reward term"
    assert "zero_cmd_tax_weight" in capped.curriculum and "zero_cmd_tax_weight" not in base.curriculum

    a, b = _snap(base), _snap(capped)
    for section in sorted(set(a) | set(b)):
        if section in ("rewards", "curriculum"):
            continue
        assert a.get(section) == b.get(section), f"{section} changed: {a.get(section)} vs {b.get(section)}"

    changed = {k for k in set(a["rewards"]) | set(b["rewards"]) if a["rewards"].get(k) != b["rewards"].get(k)}
    assert changed == TRIO, changed

    names = [s["reward_name"] for s in capped.curriculum["zero_cmd_tax_weight"].params["stages"]]
    assert set(names) == TRIO, names


def test_the_trio_only_pays_at_zero_command():
    with _cfg_builder({SWITCH: "1"}) as make:
        cfg = make()
    for name in sorted(TRIO):
        term = cfg.rewards[name]
        thr = (term.params or {}).get("command_threshold")
        assert thr is not None, f"{name} is not command-gated: {term.params}"
        assert thr <= 0.01, f"{name} gate {thr} is reachable while walking"


def test_sanctioned_weights_are_the_documented_ones():
    with _cfg_builder({SWITCH: "1"}) as make:
        cfg = make()
    w = {s["reward_name"]: s["weight"] for s in cfg.curriculum["zero_cmd_tax_weight"].params["stages"]}
    assert w["stillness_zero_cmd"] == pytest.approx(0.8)
    assert w["no_stepping"] == pytest.approx(-0.4)
    assert w["yaw_hold_zero_cmd"] == pytest.approx(0.8)
