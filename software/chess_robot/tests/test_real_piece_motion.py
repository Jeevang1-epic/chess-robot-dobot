"""Real (untagged) pieces on the Dobots: every pick-and-place the game can ask for must plan inside the joint limits.

The game's own transfer() runs against the guarded-motion planner (no hardware, no serial port): every reachable
square of each arm, every piece type, captures to the slots and the missed-pick abort path. Two faults seen on the
robot on 2026-11-21 (J2 below -5 deg when rising at the park pose, and at the pick check point in front of the base)
fail this test if they come back. Plus the small helpers of the collect mode.
"""
import math
import shutil
from argparse import Namespace
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from chess_robot_hardware.dobot_adapter import DobotKinematics
from chess_robot_hardware.guarded_motion import controller_frame_limits, plan_program, program_profile
from chess_robot_hardware.robot_demo import square_xy, tag_identity
from chess_robot_hardware.robot_game import PIECE_NAMES, SLOTS, Game
from chess_robot_hardware.safety import SafetyFault
from chess_robot_hardware.untagged_game import UntaggedGame

PARK = {"right": (77.42, 11.71, 16.45, 13.42), "left": (78.30, 0.51, 11.24, 0.37)}   # park poses 2026-11-21 (x, y, z, r)
KIN = DobotKinematics(controller_frame_limits(0.0, 0.0))


def pose(x, y, z, r):
    j = KIN.ik_mm(x, y, z, r)
    return {"x_mm": x, "y_mm": y, "z_mm": z, "r_deg": r, "j1_deg": j[0], "j2_deg": j[1], "j3_deg": j[2], "j4_deg": j[3]}


@pytest.fixture(scope="module")
def sim():
    g = Game(Namespace(gripper_test=False, end_effector=None))
    g.events.close(); shutil.rmtree(g.run_dir)           # no run folder left behind in .runtime
    if g.tops is None:
        pytest.skip("config has no real-piece heights")
    g.log = lambda *a, **k: None
    st = {}

    def program(side, steps, *, execute, z_floor=None, name="move", fast=False):
        prog = {"steps": steps, **g.cfg["profile"], **(g.cfg.get("fast_profile", {}) if fast else {})}
        prof = program_profile(prog)
        plan = plan_program(st[side], steps, bias=[0, 0, 0], min_lift_for_rotation_mm=0.0, z_floor_mm=z_floor,
                            max_lateral_mm=prof["max_lateral_mm"], max_vertical_step_mm=prof["max_vertical_step_mm"])
        if plan:
            j = plan[-1]["expected_joints_deg"]; x, y, z, r = KIN.fk_mm(*j)
            st[side] = {"x_mm": x, "y_mm": y, "z_mm": z, "r_deg": r, "j1_deg": j[0], "j2_deg": j[1], "j3_deg": j[2], "j4_deg": j[3]}
        return {"start_pose": st[side], "plan": plan}

    g.program = program
    g.vision = SimpleNamespace(grab=lambda: None, project=lambda *a: (0, 0), cup=lambda *a, **k: None)
    g.miss = False
    g.piece_still_at = lambda tag, xy, dst_xy=None: g.miss
    g.remember_pick = g.remember_correction = lambda *a, **k: None   # never write the real calibration file
    for side in ("right", "left"):
        g.arms[side].home = pose(*PARK[side])

    def run(side, src_xy, dst_xy, tag, miss=False):
        st[side] = dict(g.arms[side].home); g.miss = miss
        try:
            g.transfer(side, src_xy, dst_xy, tag, "sim")
        except SafetyFault as exc:
            if not (miss and "pick failed" in str(exc)):
                raise
        h, e = g.arms[side].home, st[side]
        assert math.dist((e["x_mm"], e["y_mm"], e["z_mm"]), (h["x_mm"], h["y_mm"], h["z_mm"])) < 0.5, "arm not back home"
    g.run = run
    return g


@pytest.mark.parametrize("side", ["right", "left"])
def test_every_reachable_square_and_piece_plans_inside_the_limits(sim, side):
    color = chess.WHITE if side == "right" else chess.BLACK
    tags = {pt: next(t for t in range(100, 132) if tag_identity(t) == (color, pt)) for pt in PIECE_NAMES}
    reach = [q for q in chess.SQUARES if sim.can(side, q)]
    assert len(reach) >= 28
    for tag in tags.values():
        for a in reach:
            for b in (reach[0], reach[-1]):
                if a != b:
                    sim.run(side, square_xy(a), square_xy(b), tag)
            sim.run(side, square_xy(a), SLOTS[side][0], tag)                    # capture to the slot
            sim.run(side, square_xy(a), square_xy(reach[0]), tag, miss=True)    # missed twice -> put back, home
    for slot in [SLOTS[side][i] for i in sim.usable_slots(side)]:       # the slots a game uses
        sim.run(side, square_xy(reach[0]), slot, tags[chess.KING])


def test_far_picks_go_deeper_than_near_ones(sim):
    arm = sim.arms["right"]; queen = 111
    near = sim.reach_extra_depth(queen, float(np.linalg.norm(arm.b2f(*square_xy(chess.D1)))))
    far = sim.reach_extra_depth(queen, float(np.linalg.norm(arm.b2f(*square_xy(chess.D4)))))
    assert near < 0.5 and 1.0 < far <= sim.cfg["reach_depth"]["max_mm"]


def test_castling_rook_squares():
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert UntaggedGame.castling_rook(b, chess.Move.from_uci("e1g1")) == (chess.H1, chess.F1)
    assert UntaggedGame.castling_rook(b, chess.Move.from_uci("e1c1")) == (chess.A1, chess.D1)
    b.turn = chess.BLACK
    assert UntaggedGame.castling_rook(b, chess.Move.from_uci("e8g8")) == (chess.H8, chess.F8)
    assert UntaggedGame.castling_rook(b, chess.Move.from_uci("e8c8")) == (chess.A8, chess.D8)


def test_square_change_is_the_mean_grey_change_of_the_square_centre():
    g = UntaggedGame.__new__(UntaggedGame)
    before = np.full((576, 576), 40, np.uint8); after = before.copy()
    from chess_robot_hardware.piece_vision import square_centre_px
    u, v = (int(round(c)) for c in square_centre_px(chess.C7))
    after[v - 20:v + 20, u - 20:u + 20] = 46                    # black piece lifted off a dark square: small change
    assert g.square_changed(chess.C7, before, after) == pytest.approx(6.0)
    assert g.square_changed(chess.D7, before, after) == 0.0     # neighbour untouched


def test_extra_pick_depth_only_deepens_the_pick(sim):
    """pick_deeper_mm (2026-11-23: bishop / knight / queen picks reached the piece only just): the pick goes deeper,
    the carry height and the place depth keep the real piece height (clearance over the king unchanged)."""
    from chess_robot_hardware.robot_demo import tag_identity
    deeper = sim.cfg["pick_deeper_mm"]
    for name, d in deeper.items():
        if name.startswith("_"):
            continue
        tag = next(t for t in range(100, 132) if PIECE_NAMES[tag_identity(t)[1]] == name)
        assert sim.pick_deeper(tag) == d
        top = sim.tag_top[tag]
        assert sim.travel_z_for(top, 0.0) - sim.pick_z_for(top)[0] == pytest.approx(max(sim.tops.values()) + sim.cfg["piece_clearance_mm"])
    assert deeper["bishop"] >= 3.0 and deeper["pawn"] == 0.0
