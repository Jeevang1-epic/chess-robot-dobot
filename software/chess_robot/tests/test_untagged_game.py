"""Dobot game without piece tags: board checks, human moves, resume and resync from square classes only."""
import queue
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_robot_hardware.piece_vision import label_vector, occupancy
from chess_robot_hardware.robot_demo import Arm
from chess_robot_hardware.robot_game import start_tags
from chess_robot_hardware.safety import SafetyFault
from chess_robot_hardware.untagged_game import UntaggedGame

CFG = {"pick_z_mm": -46.0, "limits": {"max_flange_radius_mm": 265.0, "max_j2_deg_at_pick": 80.0}}
GEOM = {"right": {"name": "COM6", "axis": [-5.0, -290.0], "yaw": 84.06, "tool": 62.4, "transit_z_mm": 5.32},
        "left": {"name": "COM5", "axis": [0.0, 300.0], "yaw": -96.24, "tool": 65.7, "transit_z_mm": -2.11}}


def probs_of(board, hidden=(), p=0.95):
    """Camera probabilities for a position; squares in `hidden` look empty (hand / piece in the hand)."""
    y = label_vector(occupancy(board)); out = np.full((64, 3), (1 - p) / 2)
    out[np.arange(64), y] = p
    for sq in hidden:
        out[sq] = [p, (1 - p) / 2, (1 - p) / 2]
    return out


def make(seq=None):
    g = UntaggedGame.__new__(UntaggedGame)
    g.arms = {s: Arm(s, GEOM[s], CFG) for s in ("right", "left")}
    g.captured = {"right": [], "left": []}; g.relay_tag = None
    g.cmds = queue.Queue(); g.paused = False; g.logs = []
    g.log = lambda kind, **kw: g.logs.append(kind)
    g.shown = []; g.show = lambda **kw: g.shown.append(kw)
    g.cam = type("C", (), {"quit_requested": False, "set": lambda self, **kw: None})()
    g.args = type("A", (), {"guide": False, "mode": "human"})(); g.run_dir = Path(".")
    if seq is not None:
        it = iter(seq); g.probs = lambda frames=2: next(it)
    return g


def after(moves, board=None):
    b = board.copy() if board else chess.Board(); t = start_tags()
    for u in moves.split():
        t = UntaggedGame.apply_tags(None, b, chess.Move.from_uci(u), t); b.push_uci(u)
    return b, t


def fake_clock(monkeypatch):
    import chess_robot_hardware.untagged_game as ug
    clock = {"t": 0.0}
    monkeypatch.setattr(ug.time, "time", lambda: clock["t"])
    monkeypatch.setattr(ug.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))


def test_start_position_check_by_colour():
    g = make(); b = chess.Board()
    g.probs = lambda frames=2: probs_of(b)
    assert g.compare(g.scan_union(), start_tags())[0]
    moved = b.copy(); moved.push_uci("e2e4")
    g.probs = lambda frames=2: probs_of(moved)
    ok, wrong, _ = g.compare(g.scan_union(), start_tags())
    assert not ok and wrong == ["e2", "e4"]


def test_human_move_with_hand_in_view_then_legal_move(monkeypatch):
    fake_clock(monkeypatch)
    b, t = after("e2e4"); legal = b.copy(); legal.push_uci("e7e5")
    seq = [probs_of(b)] * 10 + [probs_of(b, hidden=[chess.E7])] * 10 + [probs_of(legal)] * 12
    g = make(seq)
    assert g.wait_human_move(b, t, {}).uci() == "e7e5"
    assert "illegal_move" not in g.logs                        # piece briefly in the hand is not an illegal move


def test_illegal_board_is_reported_until_restored(monkeypatch):
    fake_clock(monkeypatch)
    b, t = after("e2e4"); bad = b.copy(); bad.remove_piece_at(chess.E7); bad.set_piece_at(chess.E3, chess.Piece(chess.PAWN, chess.BLACK))
    legal = b.copy(); legal.push_uci("g8f6")
    seq = [probs_of(bad)] * 40 + [probs_of(b)] * 12 + [probs_of(legal)] * 12
    g = make(seq)
    assert g.wait_human_move(b, t, {}).uci() == "g8f6"
    assert "illegal_move" in g.logs and "illegal_undone" in g.logs
    assert any("does not match" in (s.get("banner") or "") for s in g.shown)


def test_capture_castling_and_en_passant_are_recognised(monkeypatch):
    fake_clock(monkeypatch)
    for pre, reply in (("e2e4 d7d5", "e4d5"), ("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6", "e1g1"), ("e2e4 a7a6 e4e5 d7d5", "e5d6")):
        b, t = after(pre); a = b.copy(); a.push_uci(reply)
        g = make([probs_of(a)] * 12)
        assert g.wait_human_move(b, t, {}).uci() == reply


def test_resume_saved_game_and_saved_game_plus_one_move():
    moves = "g1f3 d7d6 d2d4 g7g6 b1c3".split()
    b, t = after(" ".join(moves))
    st = {"moves": moves, "tags": {str(k): v for k, v in t.items()}, "captured": {"right": [], "left": []}}
    g = make(); g.probs = lambda frames=2: probs_of(b)
    assert g.resume_match(st, g.scan_union())[2] == "resumed saved game"
    b2 = b.copy(); b2.push_uci("g8f6"); g.probs = lambda frames=2: probs_of(b2)
    board, tags, why = g.resume_match(st, g.scan_union())
    assert board.move_stack[-1].uci() == "g8f6" and "completed move" in why
    with pytest.raises(SafetyFault, match="cannot tell which piece"):
        g.board_from_placement({}, chess.WHITE)


def test_resync_and_early_human_reply():
    b, t = after("e2e4"); mv = chess.Move.from_uci("e7e5")
    g = make(); g.probs = lambda frames=2: probs_of(b)
    assert g.resync(b, t, mv)[2] and len(g.resync(b, t, mv)[0].move_stack) == 1        # not done yet: retry
    a = b.copy(); a.push(mv); g.probs = lambda frames=2: probs_of(a)
    b2, t2, ok = g.resync(b, t, mv)
    assert ok and b2.move_stack[-1] == mv and t2[chess.E5] == t[chess.E7]
    reply = a.copy(); reply.push_uci("g1f3"); g.probs = lambda frames=2: probs_of(reply)
    assert g.early_human_move(a, t2).uci() == "g1f3"
    g.probs = lambda frames=2: probs_of(a, hidden=[chess.D1])                             # unexplained: paused
    assert g.resync(b, t, mv)[2] is False and "board_mismatch" in g.logs


def test_board_check_names_wrong_squares_and_pick_check(monkeypatch, tmp_path):
    fake_clock(monkeypatch)
    b, t = after("e2e4"); g = make(); g.run_dir = tmp_path; (tmp_path / "snapshots").mkdir()
    g.vision = type("V", (), {"grab": lambda self: np.zeros((972, 1296, 3), np.uint8)})()
    g.probs = lambda frames=2: probs_of(b)
    assert g.check(b, t, "x")[0] == []
    g.probs = lambda frames=2: probs_of(b, hidden=[chess.E4])
    errors, _ = g.check(b, t, "y")
    assert errors and errors[0].startswith("e4: expected white, camera sees empty")
    from chess_robot_hardware.robot_demo import square_xy
    assert g.piece_still_at(t[chess.D2], square_xy(chess.D2))           # d2 occupied: pick missed
    assert not g.piece_still_at(t[chess.E4], square_xy(chess.E4))       # e4 empty now: piece lifted
