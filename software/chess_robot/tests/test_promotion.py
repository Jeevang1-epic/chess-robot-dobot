"""Pawn promotion with real pieces: the robot swaps its pawn for the spare queen beside the board (two arms at the
8 cm placement); a human promotion is remembered as a queen (its height for later picks)."""
import copy
import json
import math

import chess

from chess_robot_hardware.end_effector import make_effector
from chess_robot_hardware.robot_demo import CFG_PATH, Arm, tag_identity
from chess_robot_hardware.robot_game import PROMOTED_TAGS, Game, start_tags
from chess_robot_hardware.untagged_game import UntaggedGame

CFG = json.loads(CFG_PATH.read_text())


def game(gap_mm=80.0, cls=UntaggedGame):
    """Game with both bases opposite, gap_mm from the base front face to the first row of squares."""
    d = 139.5 + 79.0 + gap_mm
    g = cls.__new__(cls); g.cfg = copy.deepcopy(CFG); g.effector = make_effector(g.cfg, None)
    g.arms = {}
    for side, (x, y) in (("right", (0.0, -d)), ("left", (0.0, d))):
        c = copy.deepcopy(CFG["arms"][side]); c["axis"] = [x, y]; c["yaw"] = math.degrees(math.atan2(-y, -x))
        c["tool"] = 70.0                                    # nominal suction offset (the live fit trades it against the axis)
        a = Arm(side, c, g.cfg); a.pick_z, a.reach_extra = g.effector.pick_z, g.effector.reach_extra; g.arms[side] = a
    g.setup_piece_heights(); g.captured = {"right": [], "left": []}; g.disabled = set(); g.log = lambda *a, **k: None
    return g


def board_with_pawn_on_7th():
    b = chess.Board("4k3/2P5/8/8/8/8/8/4K3 w - - 0 1")          # White pawn c7, kings e1 / e8
    tags = {chess.E1: 112, chess.E8: 128, chess.C7: 102}
    return b, tags


def test_promoted_queens_have_their_own_ids_and_queen_height():
    assert tag_identity(132) == (chess.WHITE, chess.QUEEN) and tag_identity(133) == (chess.BLACK, chess.QUEEN)
    g = game()
    assert g.tag_top[132] == g.tops[chess.QUEEN] and g.tag_top[133] == g.tops[chess.QUEEN]
    assert all(t not in start_tags().values() for t in PROMOTED_TAGS)


def test_promotion_replaces_the_pawn_id_by_a_queen_id():
    g = game(); b, tags = board_with_pawn_on_7th()
    t2 = g.apply_tags(b, chess.Move.from_uci("c7c8q"), tags)
    assert t2[chess.C8] == 132 and 102 not in t2.values()
    g.captured["left"].append(132)                              # that queen was captured later: next one is 134
    assert g.promoted_tag(t2, g.captured, chess.WHITE) == 134


def test_human_promotion_is_a_black_queen():
    g = game(); b = chess.Board("4k3/8/8/8/8/8/2p5/4K3 b - - 0 1"); tags = {chess.E1: 112, chess.E8: 128, chess.C2: 118}
    t2 = g.apply_tags(b, chess.Move.from_uci("c2c1q"), tags)
    assert tag_identity(t2[chess.C1]) == (chess.BLACK, chess.QUEEN)


def test_robot_promotion_takes_the_pawn_off_and_places_the_spare_queen():
    g = game(80.0); b, tags = board_with_pawn_on_7th()
    legs, why = g.plan_promotion(b, chess.Move.from_uci("c7c8q"), tags)
    assert why == "ok", why
    assert legs[-1][1] == "spare" and legs[-1][2] == chess.C8          # the queen goes on c8 last
    assert (legs[0][1], legs[0][2]) == (chess.C7, "slot")              # the pawn goes to a capture slot first
    assert g.arms[legs[-1][0]].reachable(*g.spare_xy(chess.WHITE))[0]


def test_capture_promotion_clears_the_target_first():
    g = game(80.0); b = chess.Board("1r2k3/2P5/8/8/8/8/8/4K3 w - - 0 1")
    tags = {chess.E1: 112, chess.E8: 128, chess.C7: 102, chess.B8: 124}
    legs, why = g.plan_promotion(b, chess.Move.from_uci("c7b8q"), tags)
    assert why == "ok", why
    assert [(x, y) for _, x, y in legs] == [(chess.B8, "slot"), (chess.C7, "slot"), ("spare", chess.B8)]


def test_only_one_spare_queen_per_colour():
    g = game(80.0); b, tags = board_with_pawn_on_7th(); tags[chess.A1] = 132     # a promoted white queen exists already
    legs, why = g.plan_promotion(b, chess.Move.from_uci("c7c8q"), tags)
    assert legs is None and "already used" in why


def test_underpromotion_and_the_tag_game_are_refused():
    g = game(80.0); b, tags = board_with_pawn_on_7th()
    assert g.plan_promotion(b, chess.Move.from_uci("c7c8n"), tags)[0] is None
    gt = game(80.0, cls=Game)
    assert gt.plan_promotion(b, chess.Move.from_uci("c7c8q"), tags)[0] is None


def test_bases_too_far_apart_cannot_promote():
    g = game(110.0); b, tags = board_with_pawn_on_7th()       # this morning's 11 cm gap: the spare is out of reach
    legs, why = g.plan_promotion(b, chess.Move.from_uci("c7c8q"), tags)
    assert legs is None, legs
