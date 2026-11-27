"""Per-piece heights for real chess pieces in the Dobot game (config piece_top_mm)."""
import json
from types import SimpleNamespace

import pytest

from chess_robot_hardware.robot_demo import CFG_PATH, Arm, Vision
from chess_robot_hardware.robot_game import Game, piece_tops
from chess_robot_hardware.safety import SafetyFault

CFG = json.loads(CFG_PATH.read_text())
TOPS = {"pawn": 45.0, "knight": 55.0, "bishop": 60.0, "rook": 48.0, "queen": 70.0, "king": 80.0}


def fake_game(tops):
    cfg = dict(CFG, piece_top_mm=tops, board_thickness_mm=0.0)     # arithmetic against the taught surface
    g = SimpleNamespace(cfg=cfg, effector=SimpleNamespace(name="suction", pick_z=CFG["pick_z_mm"], retry_z=CFG["retry_pick_z_mm"]),
                        arms={s: Arm(s, CFG["arms"][s], cfg) for s in ("right", "left")})
    for name in ("pick_z_for", "travel_z_for", "setup_piece_heights"):
        setattr(g, name, getattr(Game, name).__get__(g))
    g.setup_piece_heights()
    return g


def test_shipped_config_has_the_measured_real_pieces():
    import chess
    t = piece_tops(CFG)                                # taught on the real pieces 2026-11-21 (pawn lowest, king highest)
    assert t is not None
    assert t[chess.PAWN] == min(t.values()) and t[chess.KING] == max(t.values())
    assert all(30.0 < h < 60.0 for h in t.values())


def test_all_null_means_cubes_and_nothing_changes():
    g = fake_game({k: None for k in TOPS})
    assert g.tops is None and g.tag_top == {}
    assert g.travel_z_for(CFG["cube_top_mm"], 0.0) == 0.0
    assert all(a.extra_z == [] for a in g.arms.values())


def test_partial_or_absurd_table_is_refused():
    with pytest.raises(SafetyFault, match="incomplete"):
        piece_tops(dict(CFG, piece_top_mm=dict(TOPS, king=None)))
    with pytest.raises(SafetyFault, match="out of range"):
        piece_tops(dict(CFG, piece_top_mm=dict(TOPS, king=400)))


def test_pick_heights_keep_the_cube_press_depth():
    g = fake_game(TOPS)
    cup = CFG["cup_height_offset_mm"]
    press = CFG["cube_top_mm"] - (CFG["pick_z_mm"] + cup)          # how far the cup is pressed onto a cube
    for name, h in TOPS.items():
        z, rz = g.pick_z_for(h)
        assert h - (z + cup) == pytest.approx(press)
        assert rz == pytest.approx(z + CFG["retry_pick_z_mm"] - CFG["pick_z_mm"])
    # every tag gets its own piece height: tag 112 = white king, tag 100 = white pawn
    assert g.tag_top[112] == TOPS["king"] and g.tag_top[100] == TOPS["pawn"]


def test_carried_piece_clears_the_tallest_piece():
    g = fake_game(TOPS)
    for h in TOPS.values():
        tz = g.travel_z_for(h, 0.0)
        bottom = tz - g.pick_z_for(h)[0]                  # carried piece bottom above the board
        assert bottom >= max(TOPS.values()) + CFG["piece_clearance_mm"] - 1e-9
    assert g.travel_z_for(TOPS["pawn"], 500.0) == 500.0  # never below the arm's own travel height


def test_vision_uses_each_tag_height():
    v = Vision.__new__(Vision)
    v.T = __import__("numpy").array(CFG["camera_T_board"], float); v.hc = CFG["cube_top_mm"]; v.tag_h = {112: 80.0}
    intr = json.loads((CFG_PATH.parents[3] / CFG["intrinsics_path"]).read_text())
    import numpy as np
    v.K = np.array(intr["camera_matrix_K"], float); v.dist = np.array(intr["distortion_coeffs"], float).ravel()
    uv = v.project(100.0, 50.0, 80.0)
    assert np.allclose(v.ray(uv, v.tag_h.get(112, v.hc)), [100.0, 50.0], atol=0.05)
    assert not np.allclose(v.ray(uv, v.hc), [100.0, 50.0], atol=2.0)   # cube height would misplace a king tag


def test_shipped_board_thickness_changes_nothing():
    from chess_robot_hardware.robot_game import board_raise_mm
    assert -10.0 <= board_raise_mm(CFG) <= 15.0        # the shipped value is a measured one
    assert board_raise_mm({k: v for k, v in CFG.items() if k != "board_thickness_mm"}) == 0.0


def test_thicker_board_lifts_pick_place_and_travel_by_its_thickness():
    flat = fake_game(TOPS)
    thick = fake_game(TOPS); thick.cfg["board_thickness_mm"] = 3.0; thick.setup_piece_heights()
    for h in TOPS.values():
        assert thick.pick_z_for(h)[0] == pytest.approx(flat.pick_z_for(h)[0] + 3.0)
        assert thick.pick_z_for(h)[1] == pytest.approx(flat.pick_z_for(h)[1] + 3.0)
        assert thick.travel_z_for(h, 0.0) == pytest.approx(flat.travel_z_for(h, 0.0) + 3.0)
    # the reach check covers the raised heights
    assert thick.arms["right"].extra_z == pytest.approx([z + 3.0 for z in flat.arms["right"].extra_z])


@pytest.mark.parametrize("bad", [-11.0, 16.0, "3", True])
def test_absurd_board_thickness_is_refused(bad):
    from chess_robot_hardware.robot_game import board_raise_mm
    with pytest.raises(SafetyFault, match="board_thickness_mm"):
        board_raise_mm(dict(CFG, board_thickness_mm=bad))


def test_a_disabled_helper_arm_is_never_planned():
    from chess_robot_hardware.robot_game import Game
    g = fake_game(TOPS)
    g.disabled = set(); g.captured = {"right": [], "left": []}
    for name in ("can", "free_slot", "disable_helper", "usable_slots"):
        setattr(g, name, getattr(Game, name).__get__(g))
    g.log = lambda *a, **k: None
    import chess
    assert g.can("left", chess.E7) and g.free_slot("left") is not None
    g.disable_helper("left", "no sweep pose keeps the cup in camera view")
    assert not any(g.can("left", q) for q in chess.SQUARES)
    assert g.free_slot("left") is None
    assert g.can("right", chess.E2)                       # the robot's own arm keeps playing
