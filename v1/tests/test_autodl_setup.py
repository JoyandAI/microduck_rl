"""Check the AutoDL setup plan without installing, downloading or launching training."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from types import SimpleNamespace

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/autodl_standup_retrain_guide.md"


def test_autodl_requirements_match_lock_and_editable_bam():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {(p["name"], p["version"]) for p in lock["package"]}
    lines = (ROOT / "requirements-autodl.txt").read_text(encoding="utf-8").splitlines()
    entries = [p for line in lines if (p := line.split("#", 1)[0].strip())]
    assert entries.count("-e ./vendor/bam") == 1
    entries.remove("-e ./vendor/bam")
    names = set()
    for entry in entries:
        req = Requirement(entry)
        package = canonicalize_name(req.name)
        names.add(package)
        assert any(name == package and version in req.specifier for name, version in packages), entry
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    direct = {canonicalize_name(Requirement(dep).name) for dep in project["project"]["dependencies"]}
    assert direct - {"better-actuator-models"} <= names
    assert {"mujoco", "mujoco-warp", "mjlab", "torch", "onnx", "onnxruntime"} <= names


def test_autodl_guide_references_packaged_files():
    text = GUIDE.read_text(encoding="utf-8")
    assert "cd microduck_rl/v1" in text
    assert "Mjlab-StandUp-Flat-OpenMD" in text
    assert "cad/openmd_v1/meshes/stl/sole_left.stl" in text
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if not link.startswith("https://"):
            path = (GUIDE.parent / link.split("#")[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), link
    for script in re.findall(r"scripts/[\w.-]+\.(?:sh|py)", text):
        assert (ROOT / script).is_file(), script


def test_autodl_bash_syntax_and_dry_run(tmp_path):
    bash = shutil.which("bash")
    git = shutil.which("git")
    if os.name == "nt" and git:
        git_bash = Path(git).parents[1] / "bin/bash.exe"
        if git_bash.is_file():
            bash = str(git_bash)
    if not bash:
        pytest.skip("Bash is needed to validate the Linux installer")
    setup = ROOT / "scripts/autodl_setup.sh"
    subprocess.run([bash, "-n", str(setup)], check=True)
    guide = GUIDE.read_text(encoding="utf-8")
    for block in re.findall(r"```bash\n(.*?)```", guide, re.S):
        subprocess.run([bash, "-n"], input=block.encode(), check=True)
    result = subprocess.run(
        [bash, str(setup), "--list", "--upstream"], cwd=tmp_path,
        capture_output=True, check=True, encoding="utf-8",
    )
    assert "Mjlab-StandUp-Flat-OpenMD" in result.stdout
    assert "./vendor/bam" in result.stdout
    assert not list(tmp_path.iterdir())


def test_standup_omits_the_unused_velocity_joystick():
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly

    cfg = load_env_cfg("Mjlab-StandUp-Flat-OpenMD", play=True).commands["twist"]
    assert cfg.debug_vis is False
    assert cfg.ranges.lin_vel_x == (-0.01, 0.01)
    command = object.__new__(VelocityCommandCommandOnly)
    command.cfg = cfg
    command.create_gui("twist", SimpleNamespace(), lambda: 0)
    walk = load_env_cfg("Mjlab-Velocity-Flat-OpenMD", play=True).commands["twist"]
    assert walk.debug_vis is True
