"""Which chess board the robot plays on - chosen once, at import, so every module agrees on the square size.

  big    (default) the 279 mm board, 34.875 mm squares: config/robot_demo_calibration.json (never touched by `small`)
  small  the 240 mm board, 30 mm squares, one Dobot (COM6): config/robot_demo_calibration_small.json

Select with `--board small` on the command line (robot_game) or the environment variable CHESS_BOARD=small
(run-chess.ps1 -Board small). The square size is read from the board's own calibration file ("square_mm"), so a
measured value replaces the nominal one without touching code.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
FILES = {"big": "robot_demo_calibration.json", "small": "robot_demo_calibration_small.json"}
NOMINAL_SQUARE_MM = {"big": 34.875, "small": 30.0}


def _name(argv=None, env=None):
    argv = sys.argv if argv is None else argv; env = os.environ if env is None else env
    for i, a in enumerate(argv):
        if a == "--board" and i + 1 < len(argv):
            return argv[i + 1].strip().lower()
        if a.startswith("--board="):
            return a.split("=", 1)[1].strip().lower()
    return str(env.get("CHESS_BOARD", "big")).strip().lower() or "big"


NAME = _name()
if NAME not in FILES:
    raise SystemExit(f"unknown board {NAME!r} (CHESS_BOARD / --board): use one of {sorted(FILES)}")
_env_cfg = os.environ.get("CALIBRATION_PATH", "").strip()
CFG_PATH = Path(_env_cfg) if _env_cfg else (CONFIG_DIR / FILES[NAME])


def _square_mm():
    try:
        return float(json.loads(CFG_PATH.read_text()).get("square_mm", NOMINAL_SQUARE_MM[NAME]))
    except (OSError, ValueError):
        return NOMINAL_SQUARE_MM[NAME]


SQUARE_MM = _square_mm()
IS_DEFAULT = NAME == "big"
