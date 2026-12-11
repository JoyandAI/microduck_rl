"""Compare a compiled OpenMD robot's contact rules across training and native scenes."""

import hashlib
import json

import mujoco


def robot_contact_sha256(model: mujoco.MjModel, *, prefix: str = "") -> str:
    root = model.body(f"{prefix}trunk_base").id
    geom_names = {
        i: model.geom(i).name.removeprefix(prefix)
        for i in range(model.ngeom)
        if model.body_rootid[model.geom_bodyid[i]] == root
    }
    if not geom_names or not all(geom_names.values()) or len(set(geom_names.values())) != len(geom_names):
        raise ValueError("Robot contact signature requires a robot with unique, named geoms")
    geom_fields = ("geom_contype", "geom_conaffinity", "geom_condim", "geom_priority",
                   "geom_friction", "geom_solmix", "geom_solref", "geom_solimp",
                   "geom_margin", "geom_gap")
    geoms = {
        name: {key: getattr(model, key)[geom_id].tolist() for key in geom_fields}
        for geom_id, name in geom_names.items()
    }
    pair_fields = ("pair_dim", "pair_friction", "pair_solref", "pair_solreffriction",
                   "pair_solimp", "pair_margin", "pair_gap")
    pairs = []
    for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True)):
        if a in geom_names and b in geom_names:
            names = sorted((geom_names[a], geom_names[b]))
            params = {key: getattr(model, key)[i].tolist() for key in pair_fields}
            pairs.append((names, params))
    signature = {"geoms": geoms, "pairs": sorted(pairs, key=lambda pair: pair[0])}
    data = json.dumps(signature, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()
