"""Board profiles: the big 279 mm board stays the default and unchanged; the small 240 mm board (30 mm squares, one
Dobot) has its own calibration file, slots and speeds (2026-11-27)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import chess

from chess_robot_hardware import board_profile, piece_vision, robot_demo, robot_game

PKG = Path(__file__).resolve().parents[1]


def test_big_board_is_the_default_and_unchanged():
    assert board_profile.NAME == "big" and board_profile.CFG_PATH.name == "robot_demo_calibration.json"
    assert piece_vision.SQ_MM == 34.875
    assert robot_demo.square_xy(chess.A1) == (-122.0625, -122.0625) and robot_demo.square_xy(chess.H8) == (122.0625, 122.0625)
    assert robot_game.ON_BOARD_MM == 150.0 and robot_game.SLOTS["right"][0] == (-185.0, -140.0)


def test_board_is_chosen_by_argument_or_environment():
    assert board_profile._name(["x", "--board", "small"], {}) == "small"
    assert board_profile._name(["x", "--board=small"], {}) == "small"
    assert board_profile._name(["x"], {"CHESS_BOARD": "Small"}) == "small"
    assert board_profile._name(["x"], {}) == "big"


def test_small_board_profile_in_its_own_process():
    code = ("import json, chess; from chess_robot_hardware import robot_demo as d, piece_vision as v, robot_game as g, "
            "board_registration as b; print(json.dumps([d.BOARD_NAME, d.CFG_PATH.name, v.SQ_MM, d.square_xy(chess.A1), "
            "b.corner_mm(8, 8), g.ON_BOARD_MM, g.SLOTS['right'][0]]))")
    env = dict(os.environ, CHESS_BOARD="small")
    out = subprocess.run([sys.executable, "-c", code], cwd=PKG, env=env, capture_output=True, text=True, check=True).stdout
    name, cfg, sq, a1, corner, on_board, slot = json.loads(out.strip().splitlines()[-1])
    assert (name, cfg, sq) == ("small", "robot_demo_calibration_small.json", 30.0)
    assert a1 == [-105.0, -105.0] and corner == [120.0, 120.0] and on_board == 130.5 and slot == [-165.0, -115.0]


def test_small_board_file_is_separate_and_one_dobot():
    small = json.loads((PKG / "config" / "robot_demo_calibration_small.json").read_text())
    big = json.loads((PKG / "config" / "robot_demo_calibration.json").read_text())
    assert small["square_mm"] == 30.0 and small["single_arm"] == "right"
    assert "square_mm" not in big and "single_arm" not in big          # the big board's file knows nothing of it
    assert small["profile"]["coord_speed_mm_s"] <= big["profile"]["coord_speed_mm_s"]          # never faster than the big one
    assert small["fast_profile"]["coord_speed_mm_s"] <= big["fast_profile"]["coord_speed_mm_s"]
    # capture slots and spare queens are off the 276 mm board (138 mm half) with room for a piece base
    for x, y in small["capture_slots_mm"]["right"] + list(small["spare_queen_xy_mm"].values()):
        assert abs(x) >= 138.0 + 20.0 or abs(y) >= 138.0 + 20.0


def test_small_board_one_dobot_reaches_its_back_rank_with_the_low_way():
    """2026-11-28: with the cup parked over e1 the arm cannot rise to travel height over b1-f1 (rear arm past -5 deg);
    the low way in/out (near_base_lift_out) makes the king, queen and bishops movable and castling plannable."""
    code = r'''
import json, chess
from chess_robot_hardware.robot_demo import CFG_PATH, Arm
from chess_robot_hardware.untagged_game import UntaggedGame
from chess_robot_hardware.end_effector import make_effector
cfg = json.loads(CFG_PATH.read_text())
cfg["arms"]["right"].update(axis=[-1.34, -243.1], yaw=90.0, tool=60.5)
g = UntaggedGame.__new__(UntaggedGame); g.cfg = cfg; g.effector = make_effector(cfg, None); g.disabled = {"left"}
g.arms = {s: Arm(s, cfg["arms"][s], cfg) for s in ("right", "left")}
for a in g.arms.values():
    a.pick_z, a.reach_extra = g.effector.pick_z, g.effector.reach_extra
g.setup_piece_heights(); g.arms["right"].home = {"x_mm": 78.02, "y_mm": -9.23, "z_mm": -5.25}
b = chess.Board()
out = {n: g.can("right", chess.parse_square(n), b.piece_at(chess.parse_square(n))) for n in ("c1", "d1", "e1", "f1")}
b2 = chess.Board("rnbqkbnr/pppppppp/8/8/8/5NP1/PPPPPPBP/RNBQK2R w KQkq - 0 1")   # only a pawn (36.6 mm) on the way out
legs, why = g.plan_move(b2, chess.Move.from_uci("e1g1"))
print(json.dumps({"can": out, "castle": why, "legs": len(legs or [])}))
'''
    env = dict(os.environ, CHESS_BOARD="small")
    out = subprocess.run([sys.executable, "-c", code], cwd=PKG, env=env, capture_output=True, text=True, check=True).stdout
    r = json.loads(out.strip().splitlines()[-1])
    assert all(r["can"].values()), r
    assert r["castle"] == "ok" and r["legs"] == 2, r



def test_small_board_refuses_castling_when_the_low_way_is_blocked():
    """Bishop on e2: the king carried low out of e1 would hit it (41 mm clearance, 49 mm needed) - not planned."""
    code = r'''
import json, chess
from chess_robot_hardware.robot_demo import CFG_PATH, Arm
from chess_robot_hardware.untagged_game import UntaggedGame
from chess_robot_hardware.end_effector import make_effector
cfg = json.loads(CFG_PATH.read_text())
cfg["arms"]["right"].update(axis=[-1.34, -243.1], yaw=90.0, tool=60.5)
g = UntaggedGame.__new__(UntaggedGame); g.cfg = cfg; g.effector = make_effector(cfg, None); g.disabled = {"left"}
g.arms = {s: Arm(s, cfg["arms"][s], cfg) for s in ("right", "left")}
for a in g.arms.values():
    a.pick_z, a.reach_extra = g.effector.pick_z, g.effector.reach_extra
g.setup_piece_heights(); g.arms["right"].home = {"x_mm": 78.02, "y_mm": -9.23, "z_mm": -5.25}
b2 = chess.Board("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPBPPP/RNBQK2R w KQkq - 0 1")
legs, why = g.plan_move(b2, chess.Move.from_uci("e1g1"))
print(json.dumps({"legs": legs, "why": why}))
'''
    env = dict(os.environ, CHESS_BOARD="small")
    out = subprocess.run([sys.executable, "-c", code], cwd=PKG, env=env, capture_output=True, text=True, check=True).stdout
    r = json.loads(out.strip().splitlines()[-1])
    assert r["legs"] is None and "blocked" in r["why"], r
