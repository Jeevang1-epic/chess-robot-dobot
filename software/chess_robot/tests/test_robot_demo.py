"""Offline tests for robot_demo helpers (no camera, no serial, no engine)."""

import chess
import pytest

from chess_robot_hardware.robot_demo import Arm, Demo, square_xy, tag_identity

CFG = {"pick_z_mm": -46.0, "limits": {"max_flange_radius_mm": 265.0, "max_j2_deg_at_pick": 80.0}}
COM6 = {"name": "COM6", "axis": [-5.4, -329.0], "yaw": 84.06, "tool": 62.4, "transit_z_mm": 5.32}
COM5 = {"name": "COM5", "axis": [-0.2, 341.0], "yaw": -96.24, "tool": 65.7, "transit_z_mm": -2.11}


def test_tag_identity_matches_allocation():
    assert tag_identity(100) == (chess.WHITE, chess.PAWN)
    assert tag_identity(111) == (chess.WHITE, chess.QUEEN) and tag_identity(112) == (chess.WHITE, chess.KING)
    assert tag_identity(120) == (chess.BLACK, chess.PAWN)
    assert tag_identity(124) == (chess.BLACK, chess.ROOK) and tag_identity(128) == (chess.BLACK, chess.KING)
    assert tag_identity(40) is None and tag_identity(148) is None
    # 132-147: queens promoted from pawns (no printed tag; the camera reads only 100-131)
    assert tag_identity(132) == (chess.WHITE, chess.QUEEN) and tag_identity(133) == (chess.BLACK, chess.QUEEN)


def test_square_xy_board_frame():
    assert square_xy(chess.A1) == pytest.approx((-122.0625, -122.0625))
    assert square_xy(chess.H8) == pytest.approx((122.0625, 122.0625))
    assert square_xy(chess.E4) == pytest.approx((17.4375, -17.4375))


@pytest.mark.parametrize("c", [COM6, COM5])
def test_board_flange_round_trip(c):
    arm = Arm("right", c, CFG)
    for sq in (chess.E2, chess.D4, chess.G1, chess.C6):
        x, y = square_xy(sq)
        assert arm.f2b(*arm.b2f(x, y)) == pytest.approx((x, y), abs=1e-6)


def test_reachability_home_ranks_ok_far_side_rejected():
    white, black = Arm("right", COM6, CFG), Arm("left", COM5, CFG)
    assert white.reachable(*square_xy(chess.G1))[0] and white.reachable(*square_xy(chess.F3))[0]
    assert not white.reachable(*square_xy(chess.E7))[0]
    assert black.reachable(*square_xy(chess.B8))[0] and black.reachable(*square_xy(chess.C6))[0]
    assert not black.reachable(*square_xy(chess.E2))[0]


def test_executable_filter_rejects_captures_and_unreachable():
    demo = Demo.__new__(Demo)
    demo.arms = {"right": Arm("right", COM6, CFG), "left": Arm("left", COM5, CFG)}
    board = chess.Board()
    assert Demo.executable(demo, board, chess.Move.from_uci("g1f3"))[0]
    for u in ("e2e4", "e7e5", "d2d4", "d7d5"):
        board.push_uci(u)
    assert not Demo.executable(demo, board, chess.Move.from_uci("e4d5"))[0]   # capture
    board = chess.Board()
    ok, why = Demo.executable(demo, board, chess.Move.from_uci("a2a4"))  # reach-dependent; must not raise
    assert isinstance(ok, bool) and why
