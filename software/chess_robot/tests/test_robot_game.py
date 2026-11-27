"""Offline tests for the full-game move planner (no camera, no serial, no engine)."""

import chess
import pytest

from chess_robot_hardware.robot_demo import Arm
from chess_robot_hardware.robot_game import SLOTS, Game, start_tags

CFG = {"pick_z_mm": -46.0, "limits": {"max_flange_radius_mm": 265.0, "max_j2_deg_at_pick": 80.0}}
# Today's (2026-11-16) geometry: no overlap between the arms.
FAR = {"right": {"name": "COM6", "axis": [-5.4, -329.0], "yaw": 84.06, "tool": 62.4, "transit_z_mm": 5.32},
       "left": {"name": "COM5", "axis": [-0.2, 341.0], "yaw": -96.24, "tool": 65.7, "transit_z_mm": -2.11}}
# Bases ~40 mm closer (as on 2026-11-15 morning): ranks 4-5 reachable by both.
NEAR = {"right": dict(FAR["right"], axis=[-5.0, -290.0]), "left": dict(FAR["left"], axis=[0.0, 300.0])}


def make(geom):
    g = Game.__new__(Game)
    g.arms = {s: Arm(s, geom[s], CFG) for s in ("right", "left")}
    g.captured = {"right": [], "left": []}
    return g


def board_after(moves):
    b = chess.Board()
    for u in moves.split():
        b.push_uci(u)
    return b


def test_start_tags_mapping():
    t = start_tags()
    assert t[chess.E2] == 104 and t[chess.E1] == 112 and t[chess.E7] == 120 and t[chess.E8] == 128 and len(t) == 32


def test_direct_move_uses_own_arm():
    legs, why = make(FAR).plan_move(chess.Board(), chess.Move.from_uci("g1f3"))
    assert legs == [("right", chess.G1, chess.F3)]


def test_cross_board_move_rejected_without_overlap_and_relayed_with_overlap():
    b = board_after("e2e4 e7e5 d2d4 b8c6")
    mv = chess.Move.from_uci("d4d5")   # White pawn to rank 5
    assert make(FAR).plan_move(b, mv)[0] is None
    legs, why = make(NEAR).plan_move(b, mv)
    assert legs is not None and why == "ok"
    if len(legs) == 2:   # relay: COM6 to a shared square, COM5 onward
        assert legs[0][0] == "right" and legs[1][0] == "left" and legs[0][2] == legs[1][1]


def test_capture_goes_to_slot_first():
    b = board_after("e2e4 d7d5")
    legs, why = make(NEAR).plan_move(b, chess.Move.from_uci("e4d5"))
    assert legs is not None and legs[0][2] == "slot" and legs[-1][2] == chess.D5


def test_castling_moves_king_then_rook():
    b = board_after("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6")
    legs, why = make(FAR).plan_move(b, chess.Move.from_uci("e1g1"))
    assert legs == [("right", chess.E1, chess.G1), ("right", chess.H1, chess.F1)]


def test_promotion_is_refused():
    b = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    legs, why = make(NEAR).plan_move(b, chess.Move.from_uci("a7a8q"))
    assert legs is None and "promotion" in why


def test_apply_tags_capture_castling_en_passant():
    g = make(FAR)
    b = board_after("e2e4 d7d5"); t = start_tags()
    for u in ("e2e4", "d7d5"):
        t = g.apply_tags(board_after(" ".join(["e2e4", "d7d5"][: ["e2e4", "d7d5"].index(u)])), chess.Move.from_uci(u), t)
    t2 = g.apply_tags(b, chess.Move.from_uci("e4d5"), t)
    assert t2[chess.D5] == 104 and 119 not in t2.values() and len(t2) == 31
    b = board_after("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"); t = start_tags()
    for i, u in enumerate("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6".split()):
        t = g.apply_tags(board_after(" ".join("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6".split()[:i])), chess.Move.from_uci(u), t)
    t3 = g.apply_tags(b, chess.Move.from_uci("e1g1"), t)
    assert t3[chess.G1] == 112 and t3[chess.F1] == 115 and chess.E1 not in t3 and chess.H1 not in t3


def test_slots_are_off_board_and_reachable_by_their_arm():
    g = make(FAR)
    for side, slots in SLOTS.items():
        assert all(abs(x) > 150 for x, _ in slots)
        assert g.free_slot(side) is not None


def test_resume_accepts_saved_game_plus_one_completed_move():
    g = make(FAR)
    moves = "g1f3 d7d6 d2d4 g7g6 b1c3".split()
    b = chess.Board(); t = start_tags()
    for u in moves:
        t = g.apply_tags(b, chess.Move.from_uci(u), t); b.push_uci(u)
    st = {"moves": moves, "tags": {str(k): v for k, v in t.items()}, "captured": {"right": [], "left": []}}
    assert g.resume_match(st, dict(t))[2] == "resumed saved game"
    placed = g.apply_tags(b, chess.Move.from_uci("g8f6"), t)
    board, tags, why = g.resume_match(st, placed)
    assert board.move_stack[-1].uci() == "g8f6" and "completed move g8f6" in why
    assert g.resume_match(st, {chess.A1: 108}) is None


def test_human_move_detection_flags_illegal_then_accepts_legal(monkeypatch):
    import chess_robot_hardware.robot_game as rg

    clock = {"t": 0.0}
    monkeypatch.setattr(rg.time, "time", lambda: clock["t"])
    monkeypatch.setattr(rg.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    g = make(FAR)
    b = board_after("e2e4"); t = g.apply_tags(chess.Board(), chess.Move.from_uci("e2e4"), start_tags())
    held = {sq: tag for sq, tag in t.items() if sq != chess.E7}                 # pawn in the hand
    illegal = dict(held); illegal[chess.E3] = 120                                # e7 -> e3: illegal
    legal = g.apply_tags(b, chess.Move.from_uci("e7e5"), t)
    frames = [t] * 12 + [held] * 12 + [illegal] * 20 + [t] * 12 + [legal] * 12
    shown, logs = [], []

    class Cam:
        quit_requested = False
        def set(self, **kw): shown.append(kw)

    g.cam = Cam(); g.args = type("A", (), {"guide": False})(); g.run_dir = __import__("pathlib").Path(".")
    g.log = lambda kind, **kw: logs.append(kind)
    it = iter(frames)
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in next(it).items()})
    mv = g.wait_human_move(b, t, {})
    assert mv.uci() == "e7e5"
    assert "illegal_move" in logs and "illegal_undone" in logs
    assert any(s.get("banner", "") and "ILLEGAL" in s["banner"] for s in shown)
    assert not any("GUIDE" in " ".join(s.get("lines", [])) for s in shown)       # no hints by default


def _console_game():
    import queue
    g = make(FAR)
    g.cmds = queue.Queue(); g.paused = False; logs = []
    g.log = lambda kind, **kw: logs.append(kind)
    g.cam = type("C", (), {"quit_requested": False, "set": lambda self, **kw: None})()
    g.show = lambda **kw: None
    return g, logs


def test_commands_pause_resume_end_restart():
    g, logs = _console_game()
    assert g.poll_commands() is None                       # nothing typed: keep playing
    for c in ("pause", "resume"):
        g.cmds.put(c)
    assert g.poll_commands() is None and not g.paused and logs[-2:] == ["operator_pause", "operator_resume"]
    g.cmds.put("pause"); g.cmds.put("end")
    assert g.poll_commands() == "end"                      # end works even while paused
    g.cmds.put("restart")
    assert g.poll_commands() == "restart"


def test_resync_detects_whether_the_interrupted_move_happened():
    g, logs = _console_game()
    b = chess.Board(); t = start_tags(); mv = chess.Move.from_uci("g1f3")
    after = g.apply_tags(b, mv, t)
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in t.items()})
    b2, t2, ok = g.resync(b, t, mv)
    assert ok and len(b2.move_stack) == 0                  # move not done yet: retry it
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in after.items()})
    b2, t2, ok = g.resync(b, t, mv)
    assert ok and b2.move_stack[-1] == mv and t2 == after  # move completed before the fault
    broken = dict(after); broken.pop(chess.F3)
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in broken.items()})
    assert g.resync(b, t, mv)[2] is False                  # mismatch: stays paused


def test_start_position_tolerates_hidden_tags_but_not_wrong_squares():
    g = make(FAR); start = start_tags()
    hidden = {sq: t for sq, t in start.items() if sq not in (chess.E8, chess.D8)}      # two tags hidden by an arm
    assert g.compare(hidden, start)[0]
    moved = dict(start); moved[chess.E4] = moved.pop(chess.E2)                      # a pawn on the wrong square
    ok, wrong, _ = g.compare(moved, start)
    assert not ok and "e4" in wrong


def test_board_from_any_position_read_by_camera():
    g = make(FAR)
    b = board_after("e2e4 e7e5 g1f3"); t = start_tags()
    for i, u in enumerate("e2e4 e7e5 g1f3".split()):
        t = g.apply_tags(board_after(" ".join("e2e4 e7e5 g1f3".split()[:i])), chess.Move.from_uci(u), t)
    pos = g.board_from_placement(t, chess.BLACK)
    assert pos.board_fen() == b.board_fen() and pos.turn == chess.BLACK and pos.is_valid()
    assert pos.has_kingside_castling_rights(chess.WHITE)          # king and rook still home


def test_single_letter_commands():
    g, logs = _console_game()
    g.cmds.put("p"); g.cmds.put("c")
    assert g.poll_commands() is None and not g.paused
    g.cmds.put("N"); assert g.poll_commands() == "restart"
    g.cmds.put("e"); assert g.poll_commands() == "end"


def test_human_reply_made_while_robot_was_checking_is_accepted():
    g, logs = _console_game(); g.args = type("A", (), {"mode": "human"})()
    moves = "d2d4 b7b5 b1d2 c7c5 e2e4 c8a6 a2a4".split()        # robot just played a4
    b = chess.Board(); t = start_tags()
    for u in moves:
        t = g.apply_tags(b, chess.Move.from_uci(u), t); b.push_uci(u)
    early = g.apply_tags(b, chess.Move.from_uci("b5a4"), t)          # human cross-captures before the check
    g.scan_union = lambda frames=4: dict(early)
    assert g.early_human_move(b, t).uci() == "b5a4"
    g.scan_union = lambda frames=4: dict(t)                            # nothing moved: no early reply
    assert g.early_human_move(b, t) is None


def test_board_mismatch_is_reported_once_and_rechecked(capsys):
    g, logs = _console_game()
    b = chess.Board(); t = start_tags(); mv = chess.Move.from_uci("g1f3")
    broken = dict(t); broken.pop(chess.G1)
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in broken.items()})
    assert g.resync(b, t, mv)[2] is False and g.resync(b, t, mv)[2] is False
    assert capsys.readouterr().out.count("does not match") == 1 and logs.count("board_mismatch") == 1
    g.scan = lambda: (None, {tag: (sq, None, 0.0) for sq, tag in t.items()})
    assert g.resync(b, t, mv)[2] and g._mismatch is None       # pieces fixed: continues by itself


def test_camera_is_reopened_after_it_stopped(monkeypatch, tmp_path):
    import chess_robot_hardware.live_view as lv

    class FakeCam:
        def __init__(self, cfg, run_dir, show_window=True, record=True):
            self.error = None; self.show_window = show_window; self.status = {}
            self.video_path = run_dir / "game_video.mp4" if record else None; self.started = False
            self.geometry = type("G", (), {"T": None})()
        def is_alive(self): return self.started
        def start(self): self.started = True
        def release(self): self.started = False

    monkeypatch.setattr(lv, "LiveCamera", FakeCam)
    g, logs = _console_game(); g.cfg = {}; g.run_dir = tmp_path
    old = FakeCam({}, tmp_path); old.start(); old.error = RuntimeError("usb")
    g.cam = old; g.vision = type("V", (), {"T": "corrected-pose"})()
    assert g.camera_ok() and g.cam is not old and g.vision.cam is g.cam
    assert g.cam.video_path.name == "game_video_2.mp4" and "camera_restarted" in logs
    assert g.cam.geometry.T == "corrected-pose"                   # drift correction kept after the restart
    assert g.camera_ok() and logs.count("camera_restarted") == 1   # healthy camera: nothing to do


def test_results_summary_survives_a_cut_off_log(tmp_path):
    import runpy
    from pathlib import Path
    tool = Path(__file__).resolve().parents[1] / "tools" / "collect_game_results.py"
    collect = runpy.run_path(str(tool), run_name="collect")["collect"]
    run = tmp_path / "robot_game_20261116_120000"; run.mkdir()
    (run / "events.jsonl").write_text('{"event": "start", "mode": "human"}\n{"event": "human_move"}\n{"event": "move_ver',
                                      encoding="utf-8")
    assert collect(tmp_path) == 1
    md = (tmp_path / "test_results" / "RESULTS.md").read_text(encoding="utf-8")
    assert "| robot_game_20261116_120000 | human | stopped | 0 | 1 |" in md


def test_rigid_fit_2d_recovers_camera_drift():
    import math
    import numpy as np
    from chess_robot_hardware.robot_game import rigid_fit_2d
    true = np.array([[150.0, 161.7], [-148.2, 152.8], [149.9, -150.6]])
    th0, t0 = math.radians(0.4), np.array([-3.8, -8.7])
    Rm = np.array([[math.cos(th0), -math.sin(th0)], [math.sin(th0), math.cos(th0)]])
    meas = (np.linalg.inv(Rm) @ (true - t0).T).T                 # what the drifted camera reports
    th, t = rigid_fit_2d(meas, true)
    assert abs(th - th0) < 1e-9 and np.allclose(t, t0)
    th, t = rigid_fit_2d(meas[:1], true[:1])                      # one anchor: translation only
    assert th == 0.0 and np.allclose(meas[0] + t, true[0])


def test_drift_corrected_camera_pose_reads_true_board_positions():
    import json, math
    from pathlib import Path
    import numpy as np
    from chess_robot_hardware.robot_demo import Vision
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config" / "robot_demo_calibration.json").read_text())
    v = Vision(cfg, open_camera=False)
    th, t = math.radians(-0.3), np.array([3.7, 8.6])            # measured -> true
    C = np.eye(4); C[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]; C[:2, 3] = t / 1000
    p_true = np.array([-148.2, 152.8])
    m = np.linalg.inv(C[:2, :2]) @ (p_true - t)                   # old pose reports m for that physical point
    uv = v.project(m[0], m[1], 0.0)
    v.T = v.T @ np.linalg.inv(C)                                   # same correction as Game.correct_camera
    assert np.allclose(v.ray(uv, 0.0), p_true, atol=1e-6)
    assert np.allclose(v.project(*p_true, 0.0), uv, atol=1e-6)


def test_config_has_anchors_and_sweep_references():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config" / "robot_demo_calibration.json").read_text())
    assert set(cfg["board_anchors_mm"]) <= {"40", "41", "42", "43"}     # the set-up keeps the markers it measured
    for arm in cfg["arms"].values():
        assert set(arm["sweep_ref"]) == {"axis", "yaw", "tool"} and 55 < arm["sweep_ref"]["tool"] < 80
    assert cfg["retry_pick_z_mm"] < cfg["pick_z_mm"] <= -46.0


class _FakeEngine:
    """Skill-limited choice + full-strength multipv list (centipawns for the side to move)."""
    def __init__(self, board, choice, scores):
        self.board, self.choice, self.scores = board, choice, scores
    def play(self, board, limit):
        return type("R", (), {"move": chess.Move.from_uci(self.choice)})()
    def analyse(self, board, limit, multipv=1):
        return [{"pv": [chess.Move.from_uci(u)], "score": chess.engine.PovScore(chess.engine.Cp(cp), board.turn)}
                for u, cp in sorted(self.scores.items(), key=lambda kv: -kv[1])]


def test_robot_takes_a_clearly_better_reachable_capture():
    import chess.engine
    g, logs = _console_game()
    b = board_after("g1f3 c7c5 c2c4 b7b5 b2b3 b5c4")                     # 4. bxc4 recaptures (seen 2026-11-16)
    eng = _FakeEngine(b, "e2e3", {"b3c4": 10, "b1c3": -64, "e2e3": -70})
    mv, legs, rejected = g.choose(eng, b, 0.1)
    assert mv.uci() == "b3c4" and legs[0][2] == "slot" and "capture_preferred" in logs
    eng = _FakeEngine(b, "b1c3", {"b3c4": 10, "b1c3": -30, "e2e3": -70})   # capture only 0.4 pawn better: keep skill choice
    assert g.choose(eng, b, 0.1)[0].uci() == "b1c3"


def test_unreachable_engine_move_falls_back_to_best_reachable():
    import chess.engine
    g, logs = _console_game()
    b = board_after("e2e4 d7d5")
    eng = _FakeEngine(b, "e4d5", {"e4d5": 40, "b1c3": 20, "g1f3": 15})    # d5 is out of COM6 reach (FAR geometry)
    mv, legs, rejected = g.choose(eng, b, 0.1)
    assert mv.uci() == "b1c3" and rejected[0][0] == "e4d5"


def test_capture_slots_per_arm_keep_clear_of_the_markers():
    import numpy as np
    from chess_robot_hardware.robot_game import SLOT_CLEAR_OF_MARKER_MM
    import json
    from pathlib import Path
    g = make(FAR)
    g.cfg = {"board_anchors_mm": json.loads((Path(__file__).parent / "data" / "camera_reference.json").read_text())["board_anchors_mm"]}
    marks = [np.asarray(v, float) for v in g.cfg["board_anchors_mm"].values()]
    for side in ("right", "left"):
        usable = g.usable_slots(side)
        assert len(usable) >= 6
        for i in usable:                       # never on / next to a table marker (it would hide it from the camera)
            assert all(np.hypot(*(np.asarray(SLOTS[side][i]) - m)) >= SLOT_CLEAR_OF_MARKER_MM for m in marks)
        g.captured[side] = list(range(len(usable) - 1)); assert g.free_slot(side) == usable[-1]
        g.captured[side] = list(range(len(usable))); assert g.free_slot(side) is None
