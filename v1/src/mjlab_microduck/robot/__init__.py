"""Filesystem locations shared by V1 training and standalone playback."""

from pathlib import Path

OPENMD_ASSETS = Path(__file__).resolve().parents[3] / "cad/openmd_v1"
BALL_XML = Path(__file__).resolve().parent / "microduck/ball.xml"
