"""Untagged game at a busy demo: one stubbornly misread square must not freeze the game, but nothing the robot or the
human actually moved may ever be excused.

The classifier's answer is judged against the image change since the last confirmed position: a disagreement on a
square that did not change (and is not part of the move) is a classifier error; anything else is real.
"""
import queue

import chess
import numpy as np

from chess_robot_hardware.untagged_game import STATIC_MAX, UntaggedGame, move_squares


def game(changes=None):
    g = UntaggedGame.__new__(UntaggedGame)
    g.logs = []; g.log = lambda kind, **kw: g.logs.append(kind)
    g.show = lambda **kw: None
    g.cmds = queue.Queue()
    c = np.zeros(64) if changes is None else changes
    g.changes_since_reference = lambda: c
    g.set_reference = lambda: g.logs.append("reference")
    return g


def err(*names):
    return [f"{n}: expected white, camera sees empty" for n in names]


def test_move_squares_include_castling_rook_and_en_passant_pawn():
    b = chess.Board("r3k2r/8/8/3Pp3/8/8/8/R3K2R w KQkq e6 0 1")
    assert move_squares(b, chess.Move.from_uci("e1g1")) == {chess.E1, chess.G1, chess.H1, chess.F1}
    assert move_squares(b, chess.Move.from_uci("e1c1")) == {chess.E1, chess.C1, chess.A1, chess.D1}
    assert move_squares(b, chess.Move.from_uci("d5e6")) == {chess.D5, chess.E6, chess.E5}


def test_static_doubt_is_excused_but_never_on_the_move_squares():
    c = np.zeros(64); c[chess.E4] = 30.0                          # only e4 changed in the image
    g = game(c)
    real, static = g.split_static(err("a2", "e4", "e2"), protected=frozenset({chess.E2, chess.E4}))
    assert [e[:2] for e in static] == ["a2"]                       # unchanged, not part of the move: classifier error
    assert sorted(e[:2] for e in real) == ["e2", "e4"]             # move squares always count


def test_without_a_reference_nothing_is_excused():
    g = game(); g.changes_since_reference = lambda: None
    real, static = g.split_static(err("a2"))
    assert len(real) == 1 and static == []


def test_check_after_a_robot_move_passes_with_a_static_doubt_only():
    g = game(); g._move_sq = frozenset({chess.E2, chess.E4})
    g._check_once = lambda board, tags, label: (err("h2"), {})
    errors, _ = g.check(chess.Board(), {}, "ply01", wait_clear_s=0.0)
    assert errors == [] and "classifier_doubt_static" in g.logs and "reference" in g.logs


def test_check_after_a_robot_move_fails_when_the_move_square_disagrees():
    g = game(); g._move_sq = frozenset({chess.E2, chess.E4})
    g._check_once = lambda board, tags, label: (err("e4"), {})      # piece not placed / pick missed
    errors, _ = g.check(chess.Board(), {}, "ply01", wait_clear_s=0.0)
    assert [e[:2] for e in errors] == ["e4"]


def test_start_check_waits_for_the_operator_to_confirm_a_doubtful_board():
    g = game(); g.changes_since_reference = lambda: None              # first check of a game: no reference yet
    g._check_once = lambda board, tags, label: (err("b1"), {})
    g.cmds.put("ok")
    errors, _ = g.check(chess.Board(), {}, "start_00", wait_clear_s=0.0)
    assert errors == [] and "operator_confirmed_board" in g.logs


def test_start_check_ends_when_the_operator_types_another_command():
    g = game(); g.changes_since_reference = lambda: None
    g._check_once = lambda board, tags, label: (err("b1"), {})
    g.cmds.put("e")
    errors, _ = g.check(chess.Board(), {}, "start_00", wait_clear_s=0.0)
    assert errors and g.cmds.get_nowait() == "e"                     # handed back to the game loop


def test_human_move_accepted_despite_a_static_doubt_elsewhere():
    b = chess.Board(); mv = chess.Move.from_uci("e2e4")
    c = np.zeros(64); c[chess.E2] = c[chess.E4] = 25.0
    g = game(c)
    info = {"status": "mismatch", "margin": 6.0, "disagree": ["h7"]}
    assert g.judge_human_move(b, mv, info) == mv


def test_human_move_refused_when_the_doubtful_square_changed_or_the_move_did_not():
    b = chess.Board(); mv = chess.Move.from_uci("e2e4"); info = {"status": "mismatch", "margin": 6.0, "disagree": ["h7"]}
    c = np.zeros(64); c[chess.E2] = c[chess.E4] = 25.0; c[chess.H7] = 10.0                # hand / piece really at h7
    assert game(c).judge_human_move(b, mv, info) is None
    c = np.zeros(64); c[chess.E2] = 25.0                                                  # to-square unchanged
    assert game(c).judge_human_move(b, mv, info) is None


def test_confident_classifier_answer_is_taken_as_before():
    b = chess.Board(); mv = chess.Move.from_uci("g8f6")
    assert game().judge_human_move(b, mv, {"status": "ok", "margin": 9.0, "disagree": []}) == mv
    assert game().judge_human_move(b, mv, {"status": "ambiguous", "margin": 0.5, "disagree": []}) is None


def test_robot_waits_while_something_moves_over_the_board(monkeypatch):
    import chess_robot_hardware.untagged_game as ug
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    g = game(); still = np.zeros((576, 576), np.uint8); hand = np.full((576, 576), 90, np.uint8)
    seq = iter([still, hand, still, hand] + [still] * 40); clock = iter(np.arange(0, 100, 0.25))
    monkeypatch.setattr(ug.time, "time", lambda: next(clock))
    g.top_or_none = lambda: still; g.top_grey = lambda: next(seq)
    g.wait_board_clear(frozenset())
    assert "waiting_for_clear_board" in g.logs and "board_clear" in g.logs


def test_lasting_change_outside_the_move_pauses_the_game(monkeypatch):
    import pytest
    import chess_robot_hardware.untagged_game as ug
    from chess_robot_hardware.safety import SafetyFault
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    clock = iter(np.arange(0, 1000, 1.0)); monkeypatch.setattr(ug.time, "time", lambda: next(clock))
    c = np.zeros(64); c[chess.C3] = 40.0                       # someone moved / left something on c3
    g = game(c); img = np.zeros((576, 576), np.uint8); g.top_or_none = lambda: img; g.top_grey = lambda: img
    with pytest.raises(SafetyFault, match="c3"):
        g.wait_board_clear(frozenset({chess.E2, chess.E4}))
    c2 = np.zeros(64); c2[chess.E4] = 40.0                     # change only on the move's own squares: fine
    g2 = game(c2); g2.top_or_none = lambda: img; g2.top_grey = lambda: img
    g2.wait_board_clear(frozenset({chess.E2, chess.E4}))


def test_start_of_a_new_game_never_excuses_a_doubt():
    """The previous game's last picture is not a reference for a new game: a leftover piece looks 'unchanged'."""
    g = game(np.zeros(64))                                     # a reference exists (previous game), nothing changed
    g._check_once = lambda board, tags, label: (err("d4"), {})
    g.cmds.put("e")
    errors, _ = g.check(chess.Board(), {}, "start_00", wait_clear_s=0.0)
    assert [e[:2] for e in errors] == ["d4"] and "classifier_doubt_static" not in g.logs


def _probs_for(board):
    """Confident classifier output for the occupancy of `board`."""
    from chess_robot_hardware.piece_vision import label_vector, occupancy
    p = np.full((64, 3), 0.01); p[np.arange(64), label_vector(occupancy(board))] = 0.98
    return p


def test_collect_takes_the_move_the_classifier_sees_not_the_guide():
    """2026-11-23: the guide said c5c4, the human played cxb4; a shadow on c4 made the old test take c4."""
    b = chess.Board("rnbqkbnr/pp1ppppp/8/2p5/1P6/8/P1PPPPPP/RNBQKBNR b KQkq - 0 2")
    real = b.copy(); real.push_uci("c5b4")
    g = game(); g.probs = lambda frames=2: _probs_for(real)
    g.square_changed = lambda q, a, c: 6.0 if q in (chess.C5, chess.B4, chess.C4) else 0.5
    assert g.collect_decide(b, chess.Move.from_uci("c5c4"), None, None) == chess.Move.from_uci("c5b4")


def test_collect_waits_when_nothing_was_played_even_if_the_light_changed():
    b = chess.Board("rnbqkbnr/pp1ppppp/8/2p5/1P6/8/P1PPPPPP/RNBQKBNR b KQkq - 0 2")
    g = game(); g.probs = lambda frames=2: _probs_for(b)                   # the board still shows the old position
    g.square_changed = lambda q, a, c: 9.0                                  # whole board brighter (a shadow left)
    assert g.collect_decide(b, chess.Move.from_uci("c5c4"), None, None) is None


def _reads(*boards):
    """probs() that answers with these positions one read after the other (the last one repeats)."""
    seq = [_probs_for(b) for b in boards]
    state = {"i": 0}

    def probs(frames=2):
        p = seq[min(state["i"], len(seq) - 1)]; state["i"] += 1
        return p
    return probs


def test_one_fooled_camera_read_never_becomes_a_human_move(monkeypatch):
    """2026-11-23 double robot move: a human move accepted from a single read. Two fresh reads must agree."""
    import chess_robot_hardware.untagged_game as ug
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    b = chess.Board(); b.push_uci("e2e4")
    moved = b.copy(); moved.push_uci("e7e5")
    g = game(); g.probs = _reads(moved, b)                                   # fooled once, then the real board
    assert g.early_human_move(b, None) is None
    g = game(); g.probs = _reads(moved, moved)
    assert g.early_human_move(b, None) == chess.Move.from_uci("e7e5")


def test_collect_needs_a_second_read_before_taking_the_classifier_move(monkeypatch):
    import chess_robot_hardware.untagged_game as ug
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    b = chess.Board("rnbqkbnr/pp1ppppp/8/2p5/1P6/8/P1PPPPPP/RNBQKBNR b KQkq - 0 2")
    real = b.copy(); real.push_uci("c5b4")
    g = game(); g.probs = _reads(real, b)
    g.square_changed = lambda q, a, c: 0.5
    assert g.collect_decide(b, chess.Move.from_uci("c5c4"), None, None) is None


def _shadow_game(monkeypatch, classifier_agrees):
    import chess_robot_hardware.untagged_game as ug
    from chess_robot_hardware.piece_vision import label_vector, occupancy
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    clock = iter(np.arange(0, 1000, 1.0)); monkeypatch.setattr(ug.time, "time", lambda: next(clock))
    c = np.zeros(64)
    for q in (chess.C1, chess.D1, chess.E1, chess.A2, chess.B2, chess.C2):
        c[q] = 20.0                                             # 2026-11-27: shadow over White's queenside
    g = game(c); img = np.zeros((576, 576), np.uint8); g.top_or_none = lambda: img; g.top_grey = lambda: img
    expected = label_vector(occupancy(chess.Board()))
    p = np.eye(3)[expected]
    if not classifier_agrees:
        p = p.copy(); p[chess.D1] = [0.8, 0.1, 0.1]              # the queen is really gone from d1
    g.probs = lambda frames=2: p
    g.set_reference = lambda: g.logs.append("reference_reset")
    return g, expected


def test_shadow_over_unmoved_pieces_does_not_pause_the_game(monkeypatch):
    g, expected = _shadow_game(monkeypatch, classifier_agrees=True)
    g.wait_board_clear(frozenset({chess.B1, chess.C3}), expected=expected)
    assert "light_change_accepted" in g.logs and "reference_reset" in g.logs


def test_a_really_moved_piece_still_pauses_the_game(monkeypatch):
    import pytest
    from chess_robot_hardware.safety import SafetyFault
    g, expected = _shadow_game(monkeypatch, classifier_agrees=False)
    with pytest.raises(SafetyFault, match="d1"):
        g.wait_board_clear(frozenset({chess.B1, chess.C3}), expected=expected)
    assert "light_change_accepted" not in g.logs


def test_near_squares_are_the_square_and_its_neighbours():
    from chess_robot_hardware.untagged_game import near
    assert near({chess.D4}) == {chess.C3, chess.D3, chess.E3, chess.C4, chess.D4, chess.E4, chess.C5, chess.D5, chess.E5}
    assert near({chess.A1}) == {chess.A1, chess.B1, chess.A2, chess.B2}


def test_movement_on_the_table_margin_does_not_stop_the_robot(monkeypatch):
    import chess_robot_hardware.untagged_game as ug
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    clock = iter(np.arange(0, 100, 0.25)); monkeypatch.setattr(ug.time, "time", lambda: next(clock))
    g = game(); still = np.zeros((576, 576), np.uint8)
    hand_at_edge = still.copy(); hand_at_edge[:20, :] = 200; hand_at_edge[:, -20:] = 200    # only the margin changes
    seq = iter([still, hand_at_edge, still, hand_at_edge] * 10)
    g.top_or_none = lambda: still; g.top_grey = lambda: next(seq)
    g.wait_board_clear(frozenset())
    assert "waiting_for_clear_board" not in g.logs


def test_camera_recheck_keeps_the_old_pose_when_it_fails():
    from chess_robot_hardware.safety import SafetyFault
    g = game()

    def fails(**kw):
        raise SafetyFault("none of the table markers 40-43 is visible")
    g.correct_camera = fails
    assert g.recheck_camera() is False and "camera_recheck_failed" in g.logs
    g2 = game(); g2.correct_camera = lambda **kw: {"ok": True, "change_mm": 6.6, "mode": "in-plane", "rms_mm": 0.5}
    assert g2.recheck_camera() is True and "camera_rechecked" in g2.logs


def test_lasting_board_mismatch_while_paused_rechecks_the_camera_once(monkeypatch):
    import chess_robot_hardware.untagged_game as ug
    from chess_robot_hardware.piece_vision import label_vector, occupancy
    b = chess.Board()
    p = np.eye(3)[label_vector(occupancy(b))].copy()
    for q in (chess.D3, chess.F3, chess.H3, chess.G6):       # 2026-11-27: empty squares read as occupied
        p[q] = [0.1, 0.8, 0.1]
    ch = np.zeros(64); ch[[chess.D3, chess.F3, chess.H3, chess.G6]] = 40.0      # those squares' pictures really changed
    g = game(ch); g.probs = lambda frames=4: p; g._mismatch = None
    calls = []; g.recheck_camera = lambda: calls.append(1) or True
    clock = iter([0.0, 3.0, 9.0, 12.0, 20.0]); monkeypatch.setattr(ug.time, "time", lambda: next(clock))
    results = [g._resync(b, {}, None)[2] for _ in range(5)]
    assert results == [False] * 5 and len(calls) == 1          # re-aligned once (after 8 s), never on every round


def test_set_up_keeps_the_exposure_that_reads_the_start_position_best(monkeypatch):
    """2026-11-27 new board: 7.8 ms -> 3 black pieces on dark squares unread, 18 ms -> all 64 sure, 30 ms -> glare."""
    import json as _json
    import chess_robot_hardware.robot_game as rg
    import chess_robot_hardware.untagged_game as ug
    from chess_robot_hardware.piece_vision import label_vector, occupancy
    monkeypatch.setattr(ug.time, "sleep", lambda s: None); monkeypatch.setattr(rg.time, "sleep", lambda s: None)
    g = game(); g.cfg = {"camera_exposure_us": 7759}; cur = {"us": 7759.0}
    exp = label_vector(occupancy(chess.Board()))

    def probs(frames=2):
        p = np.eye(3)[exp].astype(float)
        us = cur["us"]
        if us < 12000:
            for q in (chess.A7, chess.C7, chess.B8):
                p[q] = [0.8, 0.0, 0.2]                    # black on dark read as empty
        elif us > 26000:
            p[chess.G5] = [0.3, 0.7, 0.0]                 # glare read as a white piece
        else:
            p[chess.B8] = [0.0, 0.0, 1.0 - abs(us - 18000) / 20000.0]
        return p
    g.probs = probs; g.set_exposure = lambda us: cur.update(us=us) or True
    written = []
    monkeypatch.setattr(rg, "CFG_PATH", type("P", (), {"write_text": lambda self, s: written.append(_json.loads(s))})())
    g.tune_exposure_by_pieces()
    assert 15000 <= g.cfg["camera_exposure_us"] <= 22000 and written


def test_a_nudged_piece_is_not_taken_for_a_pick():
    """2026-11-27: a missed pick nudged the knight on b8 (image change 4.65 > 3) while the classifier still saw it there
    (P(empty) 0.0): it was taken as picked and the move 'happened' without the knight. Now the robot tries again."""
    from chess_robot_hardware.piece_vision import square_xy as sxy
    g = game(); g.collect = False
    p = np.zeros((64, 3)); p[:, 0] = 1.0; p[chess.B8] = [0.0, 0.0, 1.0]
    g.probs = lambda frames=1: p
    g._before = np.zeros((576, 576), np.uint8); g.top_or_none = lambda: g._before
    g.square_changed = lambda sq, a, b: 4.65
    assert g.piece_still_at(125, sxy(chess.B8)) is True
    p[chess.B8] = [0.9, 0.0, 0.1]                                      # really gone
    assert g.piece_still_at(125, sxy(chess.B8)) is False


def _resume_game(hidden_everywhere):
    from chess_robot_hardware.untagged_game import tag_colors
    g = UntaggedGame.__new__(UntaggedGame); g.log = lambda *a, **k: None

    def fill(placement, tags):                     # stand-in camera: every expected square may be "hidden"
        if not hidden_everywhere:
            return dict(placement), []
        exp = tag_colors(tags); out = dict(placement); filled = [q for q in exp if q not in out]
        out.update({q: exp[q] for q in filled}); return out, filled
    g.fill_hidden = fill
    return g


def test_resume_never_guesses_between_moves_that_need_hidden_squares():
    """2026-11-27: Bxe3 was played, e3 hidden from the side camera; filling hidden squares let Be7 match as well and
    the resume took the wrong one. Fewest fills wins; a tie is not guessed."""
    from chess_robot_hardware.robot_game import start_tags
    from chess_robot_hardware.untagged_game import tag_colors
    tags = start_tags(); st = {"moves": [], "tags": {str(k): v for k, v in tags.items()}, "captured": {"right": [], "left": []}}
    seen = tag_colors(tags); seen.pop(chess.E2)                   # e2 pawn gone, its new square unseen (hidden)
    g = _resume_game(True)
    assert g.resume_match(json_copy(st), seen) is None             # e2e3 / e2e4 / saved game all need one fill: no guess
    seen2 = tag_colors(tags); seen2.pop(chess.E2); seen2[chess.E4] = seen2[chess.D2]    # the pawn is seen on e4
    r = g.resume_match(json_copy(st), seen2)
    assert r is not None and r[2].endswith("e2e4")


def json_copy(st):
    import json
    return json.loads(json.dumps(st))



SIDE_CAMERA_T = [[0.856782, 0.394660, 0.331917, 0.053494],
          [0.405131, -0.913372, 0.040259, -0.020952],
          [0.319052, 0.099977, -0.942449, 1.367408],
          [0.000000, 0.000000, 0.000000, 1.000000]]   # 2026-11-27 side camera (fixed copy, not the live config)


def _hiding_game():
    import chess_robot_hardware.untagged_game as ug
    g = ug.UntaggedGame.__new__(ug.UntaggedGame)

    class V:
        T = np.array(SIDE_CAMERA_T)
    g.vision = V(); g.log = lambda *a, **k: None
    return g


def test_neighbour_colour_misread_is_explained_by_the_side_view():
    """2026-11-27 20:39: after 5. Bc4 (white bishop next to the black knight on d4) the camera read d4 'white'; the
    re-sync then waited for good ('board mismatch c4 d4 b5'). A square hidden behind pieces of the colour it reads is
    explained; the move itself and a wrong move are not."""
    from chess_robot_hardware.piece_vision import CLS, occupancy
    g = _hiding_game()
    b = chess.Board(); [b.push_san(m) for m in "e4 e5 Nf3 Nc6 Bb5 Nf6 Nc3 Nd4".split()]
    after = b.copy(); after.push_san("Bc4")
    seen = dict(occupancy(after)); seen[chess.D4] = CLS["white"]                # what the camera read
    p = np.zeros((64, 3)); p[:, CLS["empty"]] = 1.0
    for sq, c in seen.items():
        p[sq] = 0.0; p[sq, c] = 1.0
    assert g.unexplained(after, p) == []
    assert set(g.unexplained(b, p)) >= {"b5", "c4"}                            # the move is not hidden away
    wrong = b.copy(); wrong.push_san("Ba4")
    assert "a4" in g.unexplained(wrong, p)


def test_human_move_is_read_although_a_square_stays_hidden():
    """After 5. Bc4 the knight on d4 keeps reading 'white'; Black's next move must still be read, not 'mismatch'."""
    from chess_robot_hardware.piece_vision import CLS, occupancy
    g = _hiding_game()
    b = chess.Board(); [b.push_san(m) for m in "e4 e5 Nf3 Nc6 Bb5 Nf6 Nc3 Nd4 Bc4".split()]
    after = b.copy(); after.push_san("d6")                                       # the human plays d6
    seen = dict(occupancy(after)); seen[chess.D4] = CLS["white"]
    p = np.full((64, 3), 0.0); p[:, CLS["empty"]] = 1.0
    for sq, c in seen.items():
        p[sq] = 0.0; p[sq, c] = 1.0
    mv, info = g.infer(b, p)
    assert mv == chess.Move.from_uci("d7d6") and info["status"] == "ok", info


# ---------- typed fallback (venue: glare / steep camera angle) ----------
def _console_game():
    from argparse import Namespace
    g = game(); g.paused = False; g.collect = False; g.args = Namespace(guide=False)
    g.cam = Namespace(key_cmds=queue.Queue(), quit_requested=False)
    g.status_lines = lambda board, extra=None: []
    g.probs = lambda n=1: None
    g.infer = lambda board, p: (None, {"status": "ok", "disagree": []})     # camera sees nothing happen
    return g


def test_typed_move_is_taken_when_the_camera_does_not_see_it():
    from chess_robot_hardware.robot_game import parse_typed_move
    b = chess.Board(); b.push_uci("e2e4")
    for text, uci in (("e7e5", "e7e5"), ("E7E5", "e7e5"), ("Nf6", "g8f6"), ("nf6", "g8f6"), ("b6", "b7b6"), ("d5", "d7d5")):
        assert parse_typed_move(b, text) == chess.Move.from_uci(uci)
    assert parse_typed_move(b, "e2e4") is None and parse_typed_move(b, "Ke2") is None and parse_typed_move(b, "ok") is None
    c = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
    assert parse_typed_move(c, "o-o") == parse_typed_move(c, "0-0") == chess.Move.from_uci("e8g8")
    assert parse_typed_move(c, "O-O-O") == chess.Move.from_uci("e8c8")
    g = _console_game(); g.cmds.put("xx9"); g.cmds.put("e5e4"); g.cmds.put("Nf6")
    assert g.wait_human_move(b, None, {}) == chess.Move.from_uci("g8f6")
    assert "human_move_typed" in g.logs and "reference" in g.logs


def test_commands_still_work_and_ok_after_a_problem_continues():
    g = _console_game(); g.cmds.put("E")
    assert g.poll_commands() == "end"
    g = _console_game(); g.paused = True; g.cmds.put("DONE")
    assert g.poll_commands() is None and not g.paused and g.take_typed() == "DONE" and g.take_typed() is None
    g = _console_game(); g.cmds.put("hello")
    assert g.poll_commands() is None and g.take_typed() is None              # not a move: only "unknown command"


def test_a_made_pick_with_a_hidden_source_is_not_repeated():
    """2026-11-29 pick test: Ng1-f3 made at the first try, but the f1 bishop leaning over g1 (side camera) kept the
    classifier at 'there' (P(empty) 0.0, change 15.6); the arm went 5 more times. A big source change plus a piece
    arriving at the target = picked. A nudge (small change) or nothing arriving still means: try again."""
    from chess_robot_hardware.piece_vision import square_xy as sxy
    g = game(); g.collect = False
    p = np.zeros((64, 3)); p[:, 0] = 1.0; p[chess.G1] = [0.0, 0.0, 1.0]
    g.probs = lambda frames=1: p
    g._before = np.zeros((576, 576), np.uint8); g.top_or_none = lambda: g._before
    ch = {chess.G1: 15.6, chess.F3: 30.0}
    g.square_changed = lambda sq, a, b: ch.get(sq, 0.0)
    assert g.piece_still_at(114, sxy(chess.G1), dst_xy=sxy(chess.F3)) is True   # f3 changed, camera sees it empty
    p[chess.F3] = [0.0, 0.0, 1.0]                                       # (17:34: e4 changed 122, no pawn there)
    assert g.piece_still_at(114, sxy(chess.G1), dst_xy=sxy(chess.F3)) is False
    assert "pick_check_source_hidden" in g.logs
    ch[chess.F3] = 1.0                                                  # nothing arrived: the pick missed
    assert g.piece_still_at(114, sxy(chess.G1), dst_xy=sxy(chess.F3)) is True
    ch[chess.F3] = 30.0; ch[chess.G1] = 5.2                             # 14:56: Bf1-c4 made, king leaning over f1
    assert g.piece_still_at(114, sxy(chess.G1), dst_xy=sxy(chess.F3)) is False
    ch[chess.F3] = 1.0; ch[chess.G1] = 4.65                             # only nudged, nothing arrived
    assert g.piece_still_at(114, sxy(chess.G1), dst_xy=sxy(chess.F3)) is True


def test_a_wrong_cup_detection_gives_way_to_the_usual_correction():
    """2026-11-29 game: COM6 corrections +2/-6 mm on every pick, then the cup finder took the dark knight on d4 for the
    cup (-1.8/+7.8) and the capture missed 6 times. Far from the usual one -> the usual one; none found -> usual."""
    import json as _json
    from types import SimpleNamespace
    import chess_robot_hardware.robot_game as rg
    g = rg.Game.__new__(rg.Game); g.logs = []; g.log = lambda kind, **kw: g.logs.append(kind)
    g.cfg = {}; g.arms = {"right": SimpleNamespace(c={"name": "COM6", "axis": [-10.75, -301.8], "yaw": 88.37})}
    assert np.allclose(g.steady_correction("right", [1.5, 2.0])[0], [1.5, 2.0])            # no history yet: as seen
    assert np.allclose(g.steady_correction("right", [-2.54, 7.83])[0], [0.0, 0.0])        # ...unless big (17:34 e2)
    assert np.allclose(g.steady_correction("right", None)[0], [0.0, 0.0])
    g._hover_store("right")["mm"] = [[2.07, -6.57], [4.97, -5.12], [2.32, -6.23], [1.7, -6.4], [-0.92, -5.99]]
    used, keep = g.steady_correction("right", [-1.76, 7.8])
    assert np.allclose(used, [2.07, -6.23]) and keep is None and "hover_correction_outlier" in g.logs
    used, keep = g.steady_correction("right", [3.0, -5.0])                                    # a normal reading
    assert np.allclose(used, [3.0, -5.0]) and np.allclose(keep, [3.0, -5.0])
    assert np.allclose(g.steady_correction("right", None)[0], [2.07, -6.23])                 # cup not found
    g.arms["right"].c["yaw"] = 90.0                                                           # recalibrated: history void
    assert np.allclose(g.steady_correction("right", None)[0], [0.0, 0.0])


def test_a_picked_source_hidden_by_a_neighbour_does_not_fail_the_move_check():
    """2026-11-29 15:10: Bxa6 relay done (bishop arrived on c4), but the e1 king leaning over f1 kept f1 'white': the
    check after the move paused the game. A source whose pick was proven + hidden by that colour = accepted."""
    from chess_robot_hardware.piece_vision import CLS
    g = game(); exp = {chess.E1: CLS["white"], chess.G1: CLS["white"]}
    g.hiding = lambda sq, expected, seen: (1.0, None)
    e = "f1: expected empty, camera sees white"
    assert g._left_hidden(e, exp, frozenset({chess.F1}))
    assert not g._left_hidden(e, exp, frozenset())                     # pick not proven there: stays an error
    g.hiding = lambda sq, expected, seen: (0.0, None)
    assert not g._left_hidden(e, exp, frozenset({chess.F1}))           # nothing hides it: a real piece
    assert not g._left_hidden("f1: expected white, camera sees empty", exp, frozenset({chess.F1}))


def test_resume_treats_an_empty_square_hidden_by_a_leaning_piece_as_empty():
    """2026-11-29 15:16: resume waited 10 min - f1 (empty) behind the e1 king read 'white'."""
    from chess_robot_hardware.piece_vision import CLS
    from chess_robot_hardware.robot_game import start_tags
    g = game(); tags = {k: v for k, v in start_tags().items() if k != chess.F1}
    g.hiding = lambda sq, expected, seen: (1.0 if sq == chess.F1 and seen == "white" else 0.0, None)
    from chess_robot_hardware.untagged_game import tag_colors
    placement = {sq: int(c) for sq, c in tag_colors(tags).items()}; placement[chess.F1] = CLS["white"]
    out, filled = g.fill_hidden(placement, tags)
    assert chess.F1 not in out and chess.F1 in filled
    g.hiding = lambda sq, expected, seen: (0.0, None)                    # nothing leaning over it: a real piece
    out, filled = g.fill_hidden(placement, tags)
    assert out[chess.F1] == CLS["white"] and not filled


def test_a_latched_alarm_is_cleared_and_a_pushed_arm_goes_home_before_a_move(monkeypatch):
    """2026-11-29 17:13: COM6 pushed by hand while parked -> alarm 73 latched, every resume paused; then the move started
    0.8 mm low and hit the Z floor. Now: alarm cleared, arm back to the park pose; an alarm that comes back stops."""
    from types import SimpleNamespace
    import pytest
    import chess_robot_hardware.robot_game as rg
    import chess_robot_hardware.guarded_motion as gm
    from chess_robot_hardware.safety import SafetyFault
    g = rg.Game.__new__(rg.Game); g.logs = []; g.log = lambda kind, **kw: g.logs.append(kind)
    home = {"x_mm": 67.5, "y_mm": -10.6, "z_mm": -1.3}
    g.arms = {"right": SimpleNamespace(c={"name": "COM6"}, home=home)}
    g.travel_z = lambda arm: 20.0; g.effector = SimpleNamespace(off=lambda: []); g.vertical = lambda a, b: []
    st = {"alarm": True, "pose": {"x_mm": 76.7, "y_mm": 6.4, "z_mm": -2.1}}; moved = []
    def program(side, steps, execute=False, name="", **kw):
        if st["alarm"]:
            raise SafetyFault("Active Dobot hardware alarms (73,): ('Parallelogram negative limit alarm',)")
        if execute:
            moved.append(name)
        return {"start_pose": st["pose"]}
    g.program = program
    g.come_home = lambda side, at, z, name: (moved.append(name), st.update(pose=dict(home)))
    def clear(side, port=None):
        st["alarm"] = False; return {"before": [73], "after": [], "after_text": [], "pose": st["pose"]}
    monkeypatch.setattr(gm, "clear_alarms", clear)
    g.ready_arm("right")
    assert "alarm_cleared" in g.logs and "arm_recovered_home" in g.logs and moved == ["recover_lift", "recover_home"]
    moved.clear(); g.ready_arm("right"); assert moved == []                    # parked: nothing to do
    st["alarm"] = True
    monkeypatch.setattr(gm, "clear_alarms", lambda side, port=None: {"before": [73], "after": [73],
                                                                     "after_text": ["Parallelogram negative limit alarm"], "pose": {}})
    with pytest.raises(SafetyFault, match="unlock button"):
        g.ready_arm("right")


def test_an_arm_that_restarted_mid_game_is_recalibrated_from_where_it_stands(monkeypatch):
    """2026-11-29 17:13: COM6 restarted mid-game (uptime 540 s vs 5.5 h): J1 zero moved 13.6 deg, alarm 73, recovery
    drove it to the OLD park coordinates, picks missed. Now: alarm cleared, present pose = park, camera recalibration."""
    from types import SimpleNamespace
    import chess_robot_hardware.robot_game as rg
    import chess_robot_hardware.guarded_motion as gm
    g = rg.Game.__new__(rg.Game); g.logs = []; g.log = lambda kind, **kw: g.logs.append(kind); g.show = lambda **kw: None
    g.disabled = set(); g._uptimes = {"right": 19546.0, "left": 19533.0}
    g.arms = {s: SimpleNamespace(c={"name": n}, home={"x_mm": 67.5, "y_mm": -10.6, "z_mm": -1.3}) for s, n in (("right", "COM6"), ("left", "COM5"))}
    g.read_uptimes = lambda skip=(): {s: u for s, u in {"right": 540.0, "left": 20117.0}.items() if s not in skip}
    new_pose = {"x_mm": 76.7, "y_mm": 6.4, "z_mm": -2.1}
    g.program = lambda side, steps, execute=False, name="", **kw: {"start_pose": new_pose}
    calls = []; g.recalibrate = lambda side, up, rebooted: calls.append((side, up, rebooted))
    monkeypatch.setattr(gm, "clear_alarms", lambda side, port=None: {"before": [73], "after": [], "after_text": [], "pose": new_pose})
    assert g.check_midgame_reboot() is True
    assert calls == [("right", 540.0, True)] and g.arms["right"].home == new_pose and "midgame_reboot" in g.logs
    assert g.arms["left"].home["x_mm"] == 67.5                                  # COM5 did not restart: untouched
    calls.clear(); g.read_uptimes = lambda skip=(): {s: u for s, u in {"right": 560.0, "left": 20140.0}.items() if s not in skip}
    assert g.check_midgame_reboot() is False and calls == []                     # no new restart


def test_resume_never_invents_a_robot_move_that_was_not_pending():
    """2026-11-29 17:28: missed picks knocked the g2 pawn onto g3; the resume took 2.g3 as played while the robot's
    Nf3 was pending. On the robot's turn only the pending move may be found completed; on the human's any legal move."""
    from argparse import Namespace
    from chess_robot_hardware.piece_vision import CLS
    from chess_robot_hardware.robot_game import start_tags
    from chess_robot_hardware.untagged_game import tag_colors
    g = _resume_game(False); g.args = Namespace(mode="human", human_color="black")
    b0 = chess.Board(); t = g.apply_tags(b0, chess.Move.from_uci("e2e4"), start_tags()); b0.push_uci("e2e4")
    t = g.apply_tags(b0, chess.Move.from_uci("e7e5"), t)
    st = {"moves": ["e2e4", "e7e5"], "tags": {str(k): v for k, v in t.items()}, "captured": {"right": [], "left": []}}
    seen = {sq: int(c) for sq, c in tag_colors(t).items()}; del seen[chess.G2]; seen[chess.G3] = CLS["white"]
    assert g.resume_match(json_copy(st), seen) is None                       # 2.g3 was never the robot's move
    st["pending"] = "g2g3"
    r = g.resume_match(json_copy(st), seen)
    assert r is not None and r[2].endswith("g2g3")                           # the pending move, completed: accepted
    b1 = chess.Board(); b1.push_uci("e2e4")                                  # human's turn: any legal move
    t1 = g.apply_tags(chess.Board(), chess.Move.from_uci("e2e4"), start_tags())
    st1 = {"moves": ["e2e4"], "tags": {str(k): v for k, v in t1.items()}, "captured": {"right": [], "left": []}}
    seen1 = {sq: int(c) for sq, c in tag_colors(g.apply_tags(b1, chess.Move.from_uci("e7e5"), t1)).items()}
    r = g.resume_match(json_copy(st1), seen1)
    assert r is not None and r[2].endswith("e7e5")


def test_brightness_keys_and_automatic_light_correction(monkeypatch):
    """Up / Down in the camera window (or + / - typed) change the exposure by x1.25; at the human's turn a big light
    change (evening) is corrected automatically back to ~90 grey on the empty light squares."""
    import json as _json
    import chess_robot_hardware.robot_game as rg
    g = _console_game(); g.cfg = {"camera_exposure_us": 6686}; set_to = []
    g.set_exposure = lambda us: set_to.append(round(us)) or True
    monkeypatch.setattr(rg, "CFG_PATH", type("P", (), {"read_text": lambda self: "{}", "write_text": lambda self, s: None})())
    monkeypatch.setattr(rg.time, "sleep", lambda s: None)
    g.cam.key_cmds.put("bright+"); assert g.poll_commands() is None
    assert set_to == [8358] and g.cfg["camera_exposure_us"] == 8358 and "reference" in g.logs
    g.cmds.put("-"); g.poll_commands(); assert set_to[-1] == 6686
    g.light_report = lambda frame, squares=None: {"light": 45.0, "dark": 10.0, "verdict": ""}
    g.vision = type("V", (), {"grab": lambda self: None})()
    g.auto_brightness(chess.Board()); assert set_to[-1] == round(6686 * 90 / 45)       # dark room: twice as long
    n = len(set_to); g.light_report = lambda frame, squares=None: {"light": 95.0, "dark": 12.0, "verdict": ""}
    g.auto_brightness(chess.Board()); assert len(set_to) == n                           # in range: untouched


def test_a_half_finished_capture_is_recognised():
    """2026-11-29 18:15: Qxd4 paused with the knight already in the slot and the queen still on d1."""
    from chess_robot_hardware.piece_vision import CLS
    g = game(); b = chess.Board(); [b.push_uci(u) for u in ("e2e4", "b8c6", "d2d4", "c6d4")]
    mv = chess.Move.from_uci("d1d4")
    p = np.zeros((64, 3)); p[:, CLS["empty"]] = 1.0
    for sq, pc in b.piece_map().items():
        p[sq] = 0.0; p[sq][CLS["white" if pc.color else "black"]] = 1.0
    p[chess.D4] = 0.0; p[chess.D4][CLS["empty"]] = 1.0                     # knight gone, queen still on d1
    g.probs = lambda frames=1: p
    assert g.capture_leg_done(b, mv) is True
    p[chess.D4] = 0.0; p[chess.D4][CLS["black"]] = 1.0                     # knight still there: not done
    assert g.capture_leg_done(b, mv) is False
    assert g.capture_leg_done(b, chess.Move.from_uci("g1f3")) is False     # not a capture


def test_a_still_change_far_from_the_move_does_not_hold_the_robot(monkeypatch):
    """2026-11-29 18:15: something on a6 held Qxd4 (d1, d4) for 60 s and paused the game."""
    import chess_robot_hardware.untagged_game as ug
    monkeypatch.setattr(ug.time, "sleep", lambda s: None)
    c = np.zeros(64); c[chess.A6] = 30.0
    g = game(c); g._move_sq = frozenset({chess.D1, chess.D4})
    g.top_or_none = lambda: np.zeros((576, 576), np.uint8); g.top_grey = lambda: np.zeros((576, 576), np.uint8)
    g.pieces_as_expected = lambda sq, exp: False
    g.wait_board_clear(g._move_sq, expected=np.zeros(64, int))
    assert "far_change_ignored" in g.logs
    c[chess.A6] = 0.0; c[chess.D2] = 30.0; g.logs.clear()                  # next to the move: still waits
    monkeypatch.setattr(ug, "CLEAR_WAIT_S", 0.0)
    import pytest
    from chess_robot_hardware.safety import SafetyFault
    with pytest.raises(SafetyFault):
        g.wait_board_clear(g._move_sq, expected=np.zeros(64, int))


def test_successful_picks_teach_the_offset_near_their_square(monkeypatch):
    """2026-11-29 evening: c1 / d4 picks took 4 tries, each caught by the same sideways retry. The next pick near there
    starts with the offset that worked; far away nothing changes; a new calibration starts learning again."""
    from types import SimpleNamespace
    import chess_robot_hardware.robot_game as rg
    from chess_robot_hardware.piece_vision import square_xy as sxy
    monkeypatch.setattr(rg, "CFG_PATH", type("P", (), {"read_text": lambda self: "{}", "write_text": lambda self, s: None})())
    g = rg.Game.__new__(rg.Game); g.log = lambda *a, **k: None; g.cfg = {}
    g.arms = {"right": SimpleNamespace(c={"name": "COM6", "axis": [-14.5, -302.5], "yaw": 71.07})}
    assert g.learned_correction("right", sxy(chess.C1)) is None
    g.remember_pick("right", sxy(chess.C1), np.array([2.0, -3.4]))
    g.remember_pick("right", sxy(chess.B1), np.array([1.6, -3.0]))
    assert np.allclose(g.learned_correction("right", sxy(chess.C2)), [1.8, -3.2])          # near: steered
    assert g.learned_correction("right", sxy(chess.H4)) is None                            # far: untouched
    g.arms["right"].c["yaw"] = 75.0
    assert g.learned_correction("right", sxy(chess.C2)) is None                            # recalibrated: relearn


def test_the_offset_retries_keep_finding_is_used_everywhere(monkeypatch):
    """18:36: c1, d4 and f4 were all caught by the same ~4 mm sideways retry: a square with nothing learned nearby
    starts with that offset once two retries found it."""
    from types import SimpleNamespace
    import chess_robot_hardware.robot_game as rg
    from chess_robot_hardware.piece_vision import square_xy as sxy
    monkeypatch.setattr(rg, "CFG_PATH", type("P", (), {"read_text": lambda self: "{}", "write_text": lambda self, s: None})())
    g = rg.Game.__new__(rg.Game); g.log = lambda *a, **k: None; g.cfg = {}
    g.arms = {"right": SimpleNamespace(c={"name": "COM6", "axis": [-14.5, -302.5], "yaw": 71.07})}
    g.remember_pick("right", sxy(chess.C1), np.array([2.0, -3.4]), retried=True)
    assert g.learned_correction("right", sxy(chess.H4)) is None                 # one retry: not yet
    g.remember_pick("right", sxy(chess.F4), np.array([0.4, -4.0]), retried=True)
    assert np.allclose(g.learned_correction("right", sxy(chess.H1)), [1.2, -3.7])        # far from both


def test_extra_cameras_never_hold_up_the_game(tmp_path):
    """Optional laptop / phone / USB cameras: a missing one is skipped at once, thumbnails go down the right edge."""
    import time as _t
    from chess_robot_hardware.aux_cameras import AuxCameras, paste_thumbnails, THUMB_WH
    a = AuxCameras(tmp_path, indices=(), urls=("http://127.0.0.1:9/none",)); t0 = _t.time(); a.start()
    assert _t.time() - t0 < 1.0                                     # opening runs in its own thread: the game goes on
    a.stop_flag = True; a.join(30)
    assert a.names == [] and a.thumbnails() == []
    disp = np.zeros((972, 1296, 3), np.uint8); th = np.full((THUMB_WH[1], THUMB_WH[0], 3), 200, np.uint8)
    out = paste_thumbnails(disp, [th, th])
    assert out[60, 1200].sum() > 0 and out[60, 100].sum() == 0


def test_a_human_move_whose_target_hides_behind_leaning_pieces_is_taken():
    """30 Nov 18:46: g7-g6 was the best guess but g6 hid behind its leaning neighbours - the human waited a minute."""
    b = chess.Board(); b.push_uci("e2e4"); mv = chess.Move.from_uci("g7g6")
    info = {"status": "mismatch", "margin": 6.0, "disagree": ["g6"]}
    c = np.zeros(64); c[chess.G7] = 30.0; c[chess.G6] = 12.0
    g = game(c); g.hiding = lambda sq, expected, seen: (1.0 if sq == chess.G6 else 0.0, None)
    assert g.judge_human_move(b, mv, info) == mv
    g.hiding = lambda sq, expected, seen: (0.0, None)                      # not hidden: a real doubt, wait
    assert g.judge_human_move(b, mv, info) is None
    c2 = np.zeros(64); c2[chess.G6] = 12.0                                 # from-square unchanged: nothing moved
    g2 = game(c2); g2.hiding = lambda sq, expected, seen: (1.0, None)
    assert g2.judge_human_move(b, mv, info) is None
