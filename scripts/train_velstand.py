"""Train the OpenMD V2 VelStand student with two local PPO teachers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

import torch
from mjlab.scripts.train import TrainConfig, run_train

from mjlab_microduck.robot.contact_signature import robot_contact_sha256
from mjlab_microduck.robot.openmd_v2_constants import V2Family
from mjlab_microduck.tasks.velstand_contact_recovery import configure_contact_recovery


TASK = "Mjlab-VelStand-Flat-Backlash-OpenMD-V2"
TARGETS = {"base": 15000, "recovery": 20000, "supine": 30000}


def configure_stage(stage, walk, stand, demos):
    cfg = TrainConfig.from_task(TASK)
    bc = cfg.agent.algorithm.bc_cfg
    bc.update(anchor_checkpoint_path=str(walk), checkpoint_path=str(stand))
    if stage == "recovery":
        stages = cfg.env.curriculum["prone_init_prob"].params["param_stages"]
        params = dict(stages[-1]["params"], belly_to_supine_prob=0.5,
                      supine_roll_max=math.radians(20))
        stages[:] = [{"step": 0, "params": params}]
        cfg.env.events["random_prone_init"].params.update(params)
    if stage == "supine":
        configure_contact_recovery(cfg.env)
        metadata = json.loads(demos.with_suffix(".json").read_text(encoding="utf-8"))
        files = {"sha256": demos, "teacher_pt_sha256": stand,
                 "mjcf_sha256": V2Family.ALL_BACKLASH.robot_xml}
        for key, path in files.items():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.get(key):
                    raise ValueError(f"Demonstration mismatch ({key}): {path}")
        student_model = cfg.env.scene.entities["robot"].build().spec.compile()
        if metadata.get("robot_contact_sha256") != robot_contact_sha256(student_model):
            raise ValueError("Demonstration mismatch (robot_contact_sha256). "
                             "Regenerate the demonstrations with scripts/build_v2_supine_demos.py.")
        bc.update(supine_demo_path=str(demos), supine_demo_sha256=metadata["sha256"],
                  supine_demo_fraction=0.20)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=TARGETS)
    parser.add_argument("--walk", type=Path, required=True, help="Walk teacher PT")
    parser.add_argument("--stand", type=Path, required=True, help="StandUp teacher PT")
    parser.add_argument("--student", type=Path, help="Student PT to resume in any stage")
    parser.add_argument("--demos", type=Path, help="Successful demonstrations (.npz + .json)")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--total", type=int, help="Target cumulative student updates")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.stage != "base" and not args.student:
        parser.error("recovery and supine require --student")
    if (args.stage == "supine") != bool(args.demos):
        parser.error("Supply --demos for supine only")
    for path in (args.walk, args.stand, args.student):
        if path and (path.suffix != ".pt" or not path.is_file()):
            parser.error(f"Expected a PPO checkpoint (.pt): {path}")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif not os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0") or not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small smoke test.")

    cfg = configure_stage(args.stage, args.walk, args.stand, args.demos)
    target = TARGETS[args.stage] if args.total is None else args.total
    completed = 0
    if args.student:
        state = torch.load(args.student, map_location="cpu", weights_only=False)
        completed, extra = divmod(state["infos"]["env_state"]["common_step_counter"],
                                 cfg.agent.num_steps_per_env)
        if extra or "bc_optimizer_state_dict" not in state:
            parser.error("Expected a VelStand student saved after a complete update")
        del state
    if target <= completed or args.num_envs < 1:
        parser.error(f"Require --total > {completed} and --num-envs > 0")
    os.environ["MICRODUCK_WARM_START"] = "0" if args.student else "1"
    cfg.env.scene.num_envs = args.num_envs
    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = args.stage
    cfg.agent.max_iterations = target - completed
    cfg.agent.save_interval = 250
    cfg.agent.resume = True
    # mjlab resolves local resume paths under the new run's parent directory.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.student or args.walk, out / "seed.pt")
    cfg.agent.load_run = "^" + re.escape(out.name) + "$"
    cfg.agent.load_checkpoint = r"^seed\.pt$"
    print(f"{TASK} {args.stage}: {completed} -> {target} updates")
    run_train(TASK, cfg, out)


if __name__ == "__main__":
    main()
