"""Full two-Dobot Stockfish game: one command, runs without an assistant, resumes after a restart.

  python -m chess_robot_hardware.robot_game [--max-plies 200] [--white-skill 8] [--black-skill 3] [--plan-only]
                                            [--new-game] [--recalibrate] [--start-moves "e2e4 e7e5"]

Each start:
  1. read-only checks of both arms (identity, alarms, tool bias, parked near base);
  2. automatic camera J1 re-calibration of any arm whose controller rebooted (or both with --recalibrate);
     a hover correction > 8 mm during play stops the game (base moved while powered -> rerun with --recalibrate);
  3. camera reads the 32 piece tags; the position is matched to the saved game state (resume), to the start
     position (new game) or to --start-moves; anything else stops safely;
  4. two Stockfish players with independent skill choose moves; every move is planned for the arms:
     direct, relay through a square both arms reach, captures (captured piece to the remover arm's off-board slot),
     castling (king then rook) and en passant; promotion pauses the game (no spare queen);
  5. guarded pick-and-place with camera hover correction and pick confirmation; one arm moves at a time and returns
     home; the camera verifies the whole board after every move; the state is saved after every verified move.
A file named STOP in the run folder stops the game after the current move.
"""
from __future__ import annotations

import argparse, itertools, json, math, time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import chess, chess.engine, chess.pgn
import cv2
import numpy as np
import scipy.optimize as so

from .dual_game import find_stockfish
from .end_effector import EFFECTORS, GRIPPER_TEST_STEPS, make_effector
from .guarded_motion import run as run_program
from .piece_vision import rigid_fit_2d
from .robot_demo import (BOARD_IS_DEFAULT, BOARD_NAME, CFG_PATH, PORT, SQUARE_MM, PROMOTED_TAG_MIN, REPO, SIDE_OF, Arm, Demo, calibration_epoch,
                         square_xy, tag_identity)
from .safety import SafetyFault

OTHER = {"right": "left", "left": "right"}
HOME_TOL_MM = 0.5            # park pose check before a move (0.8 mm low hit the Z floor; a verified park is < 0.1)
CONFIRM_WORDS = ("ok", "yes", "y", "done")


def looks_typed(text):
    """Operator text that is not a game command but an answer: a move (e7e5, Nf6, O-O) or OK / DONE."""
    import re
    t = (text or "").strip()
    if t.lower() in CONFIRM_WORDS:
        return True
    return bool(re.fullmatch(r"[a-hA-H][1-8][a-hA-H][1-8][qrbnQRBN]?", t) or
                re.fullmatch(r"([oO0]-[oO0](-[oO0])?|[KQRBNkqrbn]?[a-h]?[1-8]?x?[a-h][1-8](=?[QRBNqrbn])?)[+#]?", t))


def parse_typed_move(board, text):
    """A legal move from operator text (UCI e7e5 or SAN Nf6 / exd5 / O-O, any letter case), or None. The camera may
    not read a move at a hard venue (glare, steep angle): typing it always works."""
    t = (text or "").strip()
    if not t:
        return None
    cands = [t, t.lower()]
    low = t.lower().replace("0", "o")
    if low in ("o-o", "o-o-o", "o-o+", "o-o-o+", "o-o#", "o-o-o#"):
        cands.insert(0, low.upper())
    if t[0] in "kqrnb":                      # lower-case piece letter (b = pawn on the b-file first, then bishop)
        cands.append(t[0].upper() + t[1:])
    for s in cands:
        for parse in (board.parse_uci, board.parse_san):
            try:
                mv = parse(s)
            except ValueError:
                continue
            if mv in board.legal_moves:
                return mv
    return None
STATE_PATH = REPO / ".runtime" / "robot_game_state.json"
SLOTS = {"right": [(-185.0, -140.0), (185.0, -140.0), (-185.0, -105.0), (185.0, -105.0), (-185.0, -70.0), (185.0, -70.0),
                   (-185.0, -175.0), (185.0, -175.0), (-220.0, -105.0), (220.0, -105.0), (-220.0, -70.0), (220.0, -70.0)],
         "left": [(-185.0, 140.0), (185.0, 140.0), (-185.0, 105.0), (185.0, 105.0), (-185.0, 70.0), (185.0, 70.0),
                  (-185.0, 175.0), (185.0, 175.0), (-220.0, 105.0), (220.0, 105.0), (-220.0, 70.0), (220.0, 70.0)]}
_BOARD_CFG = json.loads(CFG_PATH.read_text()) if CFG_PATH.exists() else {}
if _BOARD_CFG.get("capture_slots_mm"):                 # a board's own slots (small board), else the big-board slots above
    SLOTS = {side: [tuple(float(v) for v in xy) for xy in pts] for side, pts in _BOARD_CFG["capture_slots_mm"].items()}
SLOT_CLEAR_OF_MARKER_MM = 40.0   # a captured piece is never put this close to a table marker (2026-11-27: pieces on tags)
ON_BOARD_MM = 4 * SQUARE_MM + 10.5            # 150 mm on the big board
PROMOTED_TAGS = list(range(PROMOTED_TAG_MIN, PROMOTED_TAG_MIN + 16))   # promoted queens: even = White, odd = Black
# Spare queen the operator leaves beside the board for the robot's promotion (board mm; config spare_queen_xy_mm
# overrides): White's beside the h-file just past the middle, reached by COM5 that also reaches rank 8 (bases 8 cm
# from the squares); Black's mirrored for COM6. Clear of the capture slots.
SPARE_QUEEN_XY = {"white": (185.0, 35.0), "black": (-185.0, -35.0)}
CAL_RMS_MAX_MM = 3.0        # camera J1 sweep fit accepted up to this (COM6 0.19-0.27 mm; COM5 1.22 mm on 2026-11-27 at the
                            # image edge; a wrongly detected cup gives many mm) - picks tolerate a few mm
PICK_EXTRA_RETRY_MM = 2.0
PICK_WIDE_SHIFT_MM = 8.0     # last retries: a piece put down off-centre by hand
PICK_SHIFT_MM = 4.0          # retries also try this far to each side / in / out (cup missed the top plate)   # third pick try this much below the retry (2026-11-27: new place, first picks missed high)
CAL_MOTION_GREY = 25        # J1 sweep: a cup circle must lie where the photo changed this much against the other two
J1_ZERO_SEARCH_DEG = 90.0   # J1 zero after a power cycle: -10 deg (21 Nov), +33 (23 Nov), ~-57 (30 Nov)
CAPTURE_MARGIN_CP = 50     # take a reachable capture that full-strength analysis rates >= 0.5 pawn better


PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
               chess.QUEEN: "queen", chess.KING: "king"}


def piece_tops(cfg):
    """{piece type: height of the tag on top of that piece above the board, mm} for real pieces, or None when the
    tagged cubes are used (all values null). A partly filled table is refused."""
    t = cfg.get("piece_top_mm") or {}
    vals = {pt: t.get(name) for pt, name in PIECE_NAMES.items()}
    if all(v is None for v in vals.values()):
        return None
    missing = [PIECE_NAMES[pt] for pt, v in vals.items() if v is None]
    if missing:
        raise SafetyFault(f"piece_top_mm incomplete (missing {', '.join(missing)}): measure every piece type or set all to null")
    bad = [PIECE_NAMES[pt] for pt, v in vals.items() if not 10.0 <= float(v) <= 150.0]
    if bad:
        raise SafetyFault(f"piece_top_mm out of range 10-150 mm for {', '.join(bad)}")
    return {pt: float(v) for pt, v in vals.items()}


PARK_MIN_R_MM = 55.0       # parked closer than this, the Dobot's own planner can refuse the first move out
BOARD_RAISE_MAX_MM = 15.0
BOARD_RAISE_MIN_MM = -10.0     # negative: the robots stand higher than the board surface the heights were taught on (dock)


def board_raise_mm(cfg):
    """How much higher the playing surface is than the one the pick heights were taught on (config
    board_thickness_mm; the paper print they were taught on = 0). The Dobots stand on the table, so a board N mm thick
    lifts every piece N mm in robot z: picks, places and travel all go N mm higher. The camera registers on the board
    surface itself and needs no change."""
    v = cfg.get("board_thickness_mm") or 0.0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not BOARD_RAISE_MIN_MM <= float(v) <= BOARD_RAISE_MAX_MM:
        raise SafetyFault(f"board_thickness_mm must be {BOARD_RAISE_MIN_MM:.0f}..{BOARD_RAISE_MAX_MM:.0f} mm (board surface vs where "
                          f"the heights were taught), got {v!r}")
    return float(v)


def start_tags():
    board = chess.Board(); out = {}
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc:
            out[sq] = next(t for t in range(100, 132) if tag_identity(t) == (pc.color, pc.piece_type)
                           and t not in out.values() and (t - 100) % 8 == chess.square_file(sq))
    return out


def choose_move(engine, board, think_s, plan, log, analyst=None):
    """Engine move at its skill level, or the best one the arms can make (plan(board, move) -> (legs, why)).
    A reachable capture that is clearly better (CAPTURE_MARGIN_CP) is always taken: low Stockfish skill levels otherwise often leave free pieces.
    Scores come from the full-strength analyst engine (a skill-limited engine's multipv list is unreliable)."""
    lim = chess.engine.Limit(time=think_s)
    if analyst is not None and analyst is not engine:
        # two engine processes: search and analysis at the same time (2026-11-29 demo: the robot answered 1 s later)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_play = ex.submit(engine.play, board, lim); f_an = ex.submit(analyst.analyse, board, lim, multipv=12)
            first, infos = f_play.result().move, f_an.result()
    else:
        first = engine.play(board, lim).move; infos = (analyst or engine).analyse(board, lim, multipv=12)
    scored = sorted(((i["pv"][0], i["score"].pov(board.turn).score(mate_score=100000)) for i in infos if i.get("pv")),
                    key=lambda mv_val: -mv_val[1])
    legs, why = plan(board, first)
    pick = (first, legs) if legs else None; rejected = []
    if pick is None:
        rejected.append((first.uci(), why))
        for mv, _ in scored:
            if mv == first: continue
            legs, why = plan(board, mv)
            if legs: pick = (mv, legs); break
            rejected.append((mv.uci(), why))
        if pick is None:
            return None, None, rejected
    sc = dict(scored); s_pick = sc.get(pick[0], min(sc.values()) if sc else None)
    for mv, val in scored:                                           # best first
        if s_pick is None or val - s_pick < CAPTURE_MARGIN_CP: break
        if board.is_capture(mv) and mv != pick[0]:
            legs, _ = plan(board, mv)
            if legs:
                log("capture_preferred", move=board.san(mv), instead_of=board.san(pick[0]), gain_cp=val - s_pick)
                return mv, legs, rejected
    return pick[0], pick[1], rejected


class Game(Demo):
    RUN_PREFIX = "robot_game"
    disabled = frozenset()            # arms left out of this game (disable_helper); every arm takes part by default
    STATE_SUFFIX = ""                 # saved-game file suffix (the untagged game keeps its own)

    def __init__(self, args):
        super().__init__(args)
        self.relay_tag = None
        self.disabled = set()     # arms left parked for this game (helper arm the camera could not calibrate)
        single = self.cfg.get("single_arm")                   # a board played by one Dobot: the other arm takes no part
        if single in ("right", "left"):
            self.disabled = {s for s in ("right", "left") if s != single}
        self.captured = {"right": [], "left": []}     # tags in each arm's slots (slot index = list index)
        self.tops, self.tag_top = None, {}            # real-piece heights (setup_piece_heights)
        if not getattr(args, "gripper_test", False):  # the bench test only opens/closes the fingers
            self.effector = make_effector(self.cfg, getattr(args, "end_effector", None))
            for arm in self.arms.values():
                arm.pick_z, arm.reach_extra = self.effector.pick_z, self.effector.reach_extra
            self.setup_piece_heights()

    def setup_piece_heights(self):
        """Real pieces of different heights (config piece_top_mm): per-tag height for the camera, per-piece pick
        height and a travel height at which a carried piece clears the tallest piece on the board."""
        self.tops = piece_tops(self.cfg); self.tag_top = {}
        if self.tops is None:
            return
        if self.effector.name != "suction":
            raise SafetyFault("real pieces (piece_top_mm) are supported with the suction cup only")
        self.tag_top = {t: self.tops[tag_identity(t)[1]] for t in list(range(100, 132)) + PROMOTED_TAGS}
        extra = float((self.cfg.get("reach_depth") or {}).get("max_mm", 0.0))      # deepest reach correction (retry incl.)
        extra += max([0.0] + [float(v) for k, v in (self.cfg.get("pick_deeper_mm") or {}).items() if not k.startswith("_")])
        zs = [self.pick_z_for(h)[1] - extra for h in self.tops.values()] + [self.travel_z_for(h, 0.0) for h in self.tops.values()]
        for arm in self.arms.values():
            arm.extra_z = zs

    def reach_extra_depth(self, tag, flange_r_mm):
        """Real pieces: how much deeper than the taught pick z to go at this reach. The heights were taught near the
        base (back-rank pieces at flange r ~150 mm, pawns ~175 mm); further out the arm needs to go a little lower
        (config reach_depth: mm per mm of extra reach)."""
        rd = self.cfg.get("reach_depth") or {}
        if not self.tops or not rd:
            return 0.0
        is_pawn = tag is not None and tag_identity(tag)[1] == chess.PAWN
        ref = float(rd["ref_r_mm"]["pawn" if is_pawn else "other"])
        return min(float(rd.get("max_mm", 3.0)), max(0.0, float(rd["mm_per_mm"]) * (float(flange_r_mm) - ref)))

    def pick_deeper(self, tag):
        """Extra pick depth for this piece type (config pick_deeper_mm): pressing the cup a little further onto pieces
        whose taught top was found too high in games. Only the pick goes deeper; carrying and placing use the real
        height, so the carried piece keeps its full clearance and is not pressed into the board."""
        if not self.tops or tag is None:
            return 0.0
        return float((self.cfg.get("pick_deeper_mm") or {}).get(PIECE_NAMES[tag_identity(tag)[1]], 0.0))

    def pick_z_for(self, top_mm):
        """(pick z, retry z) for a piece whose tag top is top_mm above the board: the cup is pressed onto it as far as
        onto the 27 mm cubes the pick heights were taught on. A thicker board than the taught one lifts it all."""
        dz = float(top_mm) - float(self.cfg["cube_top_mm"]) + board_raise_mm(self.cfg)
        return self.effector.pick_z + dz, self.effector.retry_z + dz

    def travel_z_for(self, top_mm, base_tz):
        """Lowest travel height at which a carried piece (tag top top_mm) hangs >= piece_clearance_mm above the tallest
        piece on the board; never lower than base_tz."""
        if not self.tops:
            return base_tz
        # the piece bottom is at board level when the flange is at the pick z, so while carried at flange z it is
        # (z - pick z) above the board; it must clear the tallest piece by piece_clearance_mm
        need = max(self.tops.values()) + float(self.cfg.get("piece_clearance_mm", 10.0)) + self.pick_z_for(top_mm)[0]
        return max(float(base_tz), need)

    LIFT_RADIUS_MM = 115.0   # the arm rises to / comes down from the travel height out here: near the base (park pose)
                             # J2 would pass its -5 deg limit at the real-piece travel heights (up to z 34 for a king)

    def lift_point(self, arm):
        """Flange XY where the arm changes height between the park pose and the travel height (same direction as home)."""
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]], float); r = float(np.linalg.norm(home))
        return home * (self.LIFT_RADIUS_MM / r) if 1.0 < r < self.LIFT_RADIUS_MM else home.copy()

    def come_home(self, side, at, z, name, pre=()):
        """From flange XY `at` at height z (>= park height) back to the park pose: out to the lift point, down, in."""
        arm = self.arms[side]; home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        out = self.lift_point(arm)
        way = self.lateral_at(arm, at, out, z) if getattr(self, "cfg", None) else self.lateral(at, out)
        self.program(side, list(pre) + way + self.vertical(z, hz), execute=True, z_floor=min(hz, z), name=name, fast=True)
        if np.linalg.norm(out - home) > 0.05:
            self.program(side, self.lateral(out, home), execute=True, z_floor=hz, name=name + "_in", fast=True)

    @staticmethod
    def travel_z(arm):
        """Travel height: the configured transit height, or the home height if that is higher (never travel below home)."""
        return max(float(arm.c["transit_z_mm"]), float(arm.home["z_mm"]) if arm.home else -1e9)

    # ---------- readiness ----------
    def helper_side(self):
        """Human game (not set-up / calibration runs): the arm that only helps the robot's own arm (hand-overs, far
        squares) and may be left out when it is unusable; None when every arm is required."""
        a = getattr(self, "args", None)
        if getattr(a, "mode", "dual") != "human" or any(getattr(a, k, False) for k in ("setup", "calibrate_only", "calibrate_board", "recalibrate",
                                                                                     "reach_check", "teach", "pick_test")):
            return None
        return SIDE_OF[chess.BLACK if getattr(a, "human_color", "black") == "black" else chess.WHITE]

    def readonly_checks(self):
        helper = self.helper_side()
        for side, arm in self.arms.items():
            if side in self.disabled:                          # one-Dobot board: the other arm is not used at all
                continue
            try:
                res, alarm = None, None
                try:
                    res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose")
                except SafetyFault as exc:
                    if "outside rotation bounds" in str(exc):
                        # a stopped calibration left the wrist turned past the cup-rotation bound (17:51): turn it back
                        from .guarded_motion import unwind_rotation
                        unwind_rotation(side, self.run_dir / f"unwind_{side}", port=PORT[side])
                        self.log("wrist_unwound", arm=arm.c["name"]); print(f"{arm.c['name']}: wrist turned back", flush=True)
                        res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose")
                    elif "Active Dobot hardware alarms" in str(exc):
                        alarm = exc
                    else:
                        raise
                if res is None and alarm is not None:
                    # 2026-11-29 17:40: after switching on, COM6 came up with alarm 73 (parallelogram limit) and the
                    # game stopped at start - clear it (no motion); an alarm that stays = the arm is really at a limit
                    from .guarded_motion import clear_alarms
                    r = clear_alarms(side, port=PORT[side])
                    self.log("alarm_cleared", arm=arm.c["name"], before=r["before"], after=r["after"], pose=r["pose"])
                    if r["after"]:
                        raise SafetyFault(f"{arm.c['name']}: alarm {r['after_text']} stays after clearing - hold the unlock "
                                          "button on its forearm, move the cup about 12 cm in front of the base and a few "
                                          "cm up, let go, then start again") from alarm
                    print(f"{arm.c['name']}: Dobot alarm {r['before']} cleared", flush=True)
                    res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose")
            except Exception as exc:                       # e.g. its USB cable is out
                if side != helper:
                    raise
                self.disable_helper(side, exc); continue
            sp = res["start_pose"]; arm.home = sp; r = math.hypot(sp["x_mm"], sp["y_mm"])
            cal_run = any(getattr(getattr(self, "args", None), k, None) for k in ("reach_check", "teach", "pick_test"))
            if r < PARK_MIN_R_MM and (side == helper or cal_run):   # helper / a check of the other arm: go without it
                self.disable_helper(side, f"parked too close to its base (flange r={r:.0f} mm)"); continue
            if r < PARK_MIN_R_MM:
                # 2026-11-28: both arms parked at r ~50 mm; the first straight move out raised the Dobot's
                # 'Plan/interpolation singularity alarm' (COM6), which then needs the arm moved by hand
                raise SafetyFault(f"{arm.c['name']} is parked too close to its base (flange r={r:.0f} mm, needs >= "
                                  f"{PARK_MIN_R_MM:.0f}): hold the forearm unlock button and set the cup about 12 cm in front "
                                  "of the base, a few cm above the board, then restart")
            if r > 170 or sp["z_mm"] > arm.c["transit_z_mm"] + 20.0:
                raise SafetyFault(f"{arm.c['name']} is not parked near its base (flange r={r:.0f} mm, z={sp['z_mm']:.1f}): "
                                  "move it back by hand with 12 V off, then restart")
            self.log("arm_ok", arm=arm.c["name"], eeprom=res.get("eeprom_sn"), bias=res.get("controller_bias_mm"),
                     home=[round(sp[k], 2) for k in ("x_mm", "y_mm", "z_mm", "j1_deg")])
        ups = self.read_uptimes(skip=self.disabled); now = time.time(); self.t_uptime_read = now; stale = []
        self._uptimes = dict(ups)
        for side, up in ups.items():
            expected = self.cfg["controller_uptime_at_calibration_s"][side] + (now - calibration_epoch(self.cfg, side))
            if up < expected - 120:
                stale.append(side)
        self.log("reboot_check", uptimes=ups, needs_recalibration=[PORT[s] for s in stale])
        self.rebooted = set(stale)
        return stale, ups

    # ---------- automatic camera J1 re-calibration ----------
    def sweep_search(self, frames, tip_args, dmax, gate_px=30.0):
        """Cup positions in the three sweep photos: circles where the photo changed (the cup moved, pieces did not),
        matched to the arc the cup must trace for every J1 zero offset (+-dmax deg), base slide towards the board
        (+-60 mm) and sideways shift (+-40 mm). Returns (score, delta, slide, lateral, {dj: (px off, uv)}) or None."""
        j1, yaw0, ax0, fwd, tool, rf, H = tip_args
        soft = {dj: cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (9, 9), 3) for dj, fr in frames.items()}
        cands = {}
        for dj, fr in frames.items():
            g = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (7, 7), 2)
            cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=25, param1=60, param2=18, minRadius=36, maxRadius=56)
            allc = [] if cs is None else [(float(a), float(b)) for a, b, r in cs[0]]
            # only circles where this photo differs from both others: the cup moved between them, round pieces did not
            # (2026-11-27, bases 8 cm from the board: the parked cup hovers over the white pieces' circles)
            moved = np.minimum(*[cv2.absdiff(soft[dj], soft[o]) for o in soft if o != dj]) > CAL_MOTION_GREY
            moved = cv2.dilate(moved.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            cands[dj] = np.array([c for c in allc if moved[min(int(c[1]), moved.shape[0] - 1), min(int(c[0]), moved.shape[1] - 1)]],
                                 float).reshape(-1, 2)
            if len(cands[dj]) == 0:
                return None
        K = np.asarray(self.vision.K, float); dist = np.asarray(self.vision.dist, float).ravel(); T = np.asarray(self.vision.T, float)
        rvec = cv2.Rodrigues(T[:3, :3])[0]; tvec = T[:3, 3]

        def score(D, S, L):
            tot = np.zeros(D.size); picks = {}
            for dj in (15.0, 0.0, -15.0):
                a = np.radians(j1 + dj + yaw0 + D)
                pts = np.stack([ax0[0] + fwd[0] * S + L + (rf + tool) * np.cos(a), ax0[1] + fwd[1] * S + (rf + tool) * np.sin(a),
                                np.full(D.size, H)], 1) / 1000.0
                uv = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, tvec, K, dist)[0].reshape(-1, 2)
                d = np.linalg.norm(uv[:, None, :] - cands[dj][None, :, :], axis=2); k = d.argmin(1); dm = d[np.arange(D.size), k]
                tot += np.minimum(dm, 80.0); picks[dj] = (dm, k)
            return tot, picks
        grid = np.meshgrid(np.arange(-dmax, dmax + 1e-9, 1.0), np.arange(-60.0, 60.1, 5.0), np.arange(-40.0, 40.1, 5.0), indexing="ij")
        D, S, L = (g.ravel() for g in grid)
        tot, _ = score(D, S, L); i = int(tot.argmin())
        fine = np.meshgrid(D[i] + np.arange(-1.0, 1.01, 0.25), S[i] + np.arange(-5.0, 5.1, 1.0), L[i] + np.arange(-5.0, 5.1, 1.0), indexing="ij")
        D, S, L = (g.ravel() for g in fine)
        tot, picks = score(D, S, L); i = int(tot.argmin())
        pick = {dj: (float(picks[dj][0][i]), cands[dj][picks[dj][1][i]]) for dj in picks}
        if max(v[0] for v in pick.values()) > gate_px:
            # 2026-11-29 18:02: the cup matched at 0 and -15 deg (0.1 / 4.4 px) but the suction box hid it at +15 (a
            # wrong circle, 50 px) and the whole start stopped. Two tight matches on the predicted arc, without a big
            # base shift, are a sound calibration: the hidden photo is left out.
            worst = max(pick, key=lambda k: pick[k][0])
            rest = {k: v for k, v in pick.items() if k != worst}
            if max(v[0] for v in rest.values()) <= 8.0 and abs(S[i]) <= 20.0 and abs(L[i]) <= 20.0:
                return float(tot[i]), float(D[i]), float(S[i]), float(L[i]), rest
            return None
        return float(tot[i]), float(D[i]), float(S[i]), float(L[i]), pick

    def recalibrate(self, side, uptime_s, rebooted, force_radial=None, max_move_mm=25.0):
        """Camera J1 sweep of one arm; fits base position + yaw with the measured tool length held fixed.

        Search space: J1 zero offset (+-25 deg after a power cycle, +-4 deg otherwise) x straight base slide along
        the board axis (+-60 mm), so moved bases and lost J1 zeros are both recovered. Accept only rms <= 1.0 mm.
        The sweep (cup ~70 mm above the board) and the board-level fit see slightly different tool reaches, so the
        sweep is compared with the reference sweep taken with that board fit ("sweep_ref") and only the change
        (J1 zero after a power cycle, base shift) is applied to the board-level calibration.
        """
        arm = self.arms[side]; h = arm.home; cfg = self.cfg; H0 = cfg["cup_height_offset_mm"]
        z = h["z_mm"]; lift = max(0.0, -15.0 - z)                       # sweep with the cup >= ~55 mm above the board
        f0 = np.array([h["x_mm"], h["y_mm"]]); rf0 = float(np.linalg.norm(f0)); u0 = f0 / rf0
        ref = arm.c.get("sweep_ref") or {k: arm.c[k] for k in ("axis", "yaw", "tool")}
        dmax = J1_ZERO_SEARCH_DEG if rebooted else 4.0; tool = float(ref["tool"]); H = z + lift + H0
        ax0 = np.array(ref["axis"], float); yaw0 = float(ref["yaw"]); fwd = np.array([0.0, 1.0 if side == "right" else -1.0])

        def tip(dj, delta, slide, rf):
            a = math.radians(h["j1_deg"] + dj + yaw0 + delta); c = ax0 + fwd * slide
            return c + (rf + tool) * np.array([math.cos(a), math.sin(a)])

        radial = force_radial
        for dr in ([] if force_radial is not None else range(0, 55, 5)):                                       # smallest radial step that keeps the arc in view
            pts = [self.vision.project(*tip(dj, 0.0, 0.0, rf0 + dr), H) for dj in (-15, 0, 15)]
            if all(100 < u < 2490 and 200 < v < 1850 for u, v in pts): radial = float(dr); break
        if radial is None:
            radial = 0.0                       # not predicted in view: sweep anyway, the motion search finds the cup
            self.log("sweep_view_unknown", arm=arm.c["name"])
        rf = rf0 + radial; out = (u0 * radial).round(3)
        pre = self.vertical(z, z + lift) if lift > 0 else []
        j4 = float(h.get("j4_deg", 0.0))
        result = None
        rot = float(h.get("r_deg", j4))
        # the Dobot limits the cup rotation R = J1 + J4 to +-140 deg, and the sweep adds J1 +-15 (2026-11-29 17:51: COM6
        # set by hand to J1 17 deg, the +120 wrist try asked R = 152 and the start stopped): both limits respected
        for wview in [w for w in (0.0, 120.0, -120.0, 90.0, -90.0) if abs(j4 + w) <= 135.0 and abs(rot + w) + 15.0 <= 135.0]:
            # the suction box may hide the cup from this camera angle: turn it about the cup axis (J4) and sweep again
            wrist = [{"type": "wrist", "dj4": wview}] if wview else []
            frames = {}
            self.program(side, pre + ([{"type": "move", "dx": float(out[0]), "dy": float(out[1])}] if radial > 0 else [])
                         + wrist + [{"type": "j1", "dj1": 15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_a")
            frames[15.0] = self.vision.grab()
            self.program(side, [{"type": "j1", "dj1": -15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_b")
            frames[0.0] = self.vision.grab()
            self.program(side, [{"type": "j1", "dj1": -15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_c")
            frames[-15.0] = self.vision.grab()
            self.program(side, [{"type": "j1", "dj1": 15.0}] + ([{"type": "wrist", "dj4": -wview}] if wview else [])
                         + ([{"type": "move", "dx": float(-out[0]), "dy": float(-out[1])}] if radial > 0 else [])
                         + (self.vertical(z + lift, z) if lift > 0 else []), execute=True, z_floor=z, name="cal_back")
            for dj, fr in frames.items():
                cv2.imwrite(str(self.run_dir / "snapshots" / f"cal_{arm.c['name']}_w{wview:+.0f}_{dj:+.0f}.png"), fr)
            result = self.sweep_search(frames, (h["j1_deg"], yaw0, ax0, fwd, tool, rf, H), dmax)
            if result is not None and max_move_mm is not None and math.hypot(result[2], result[3]) > max_move_mm:
                # 30 Nov 13:34: a wrong cup match said COM5's base moved 40 mm; every pick then missed. In a game the
                # bases do not move: a big jump is a wrong match - try the next view (set-up allows real moves)
                self.log("sweep_jump_rejected", arm=arm.c["name"], wrist_deg=wview,
                         base_shift_mm=round(math.hypot(result[2], result[3]), 1))
                result = None
            self.log("sweep_try", arm=arm.c["name"], wrist_deg=wview, found=result is not None,
                     worst_px=None if result is None else round(float(max(v[0] for v in result[4].values())), 1))
            if result is not None:
                break
        if result is None:
            raise SafetyFault(f"{arm.c['name']}: cup not found consistently in the calibration frames (stored calibration kept)")
        _, delta, slide, lateral, pick = result
        self.calib_debug = {"radial": radial, "rf": rf, "H": H, "delta": float(delta), "slide": float(slide), "lateral": float(lateral),
                            "wrist_deg": wview, "picks_px": {str(k): [float(v[1][0]), float(v[1][1]), float(v[0])] for k, v in pick.items()}}
        (self.run_dir / f"calib_{arm.c['name']}.json").write_text(json.dumps(self.calib_debug, indent=1))
        P = {dj: self.vision.ray(tuple(v[1]), H) for dj, v in pick.items()}

        def res(p):
            cx, cy, psi = p; o = []
            for dj, q in P.items():
                a = math.radians(h["j1_deg"] + dj + psi); o += [cx + (rf + tool) * math.cos(a) - q[0], cy + (rf + tool) * math.sin(a) - q[1]]
            return np.array(o)
        c0 = ax0 + fwd * slide + np.array([1.0, 0.0]) * lateral
        sol = so.least_squares(res, [c0[0], c0[1], yaw0 + delta]); rms = float(np.sqrt(np.mean(sol.fun ** 2)))
        if rms > CAL_RMS_MAX_MM:
            raise SafetyFault(f"{arm.c['name']}: re-calibration rms {rms:.2f} mm > {CAL_RMS_MAX_MM} mm (stored calibration kept)")
        old = {k: arm.c[k] for k in ("axis", "yaw", "tool")}
        fit = {"axis": [float(sol.x[0]), float(sol.x[1])], "yaw": float(sol.x[2]), "tool": tool}
        arm.c.update({"axis": [old["axis"][i] + fit["axis"][i] - float(ref["axis"][i]) for i in (0, 1)],
                      "yaw": old["yaw"] + fit["yaw"] - float(ref["yaw"]), "sweep_rms_mm": rms, "sweep_ref": fit})
        cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"), "arm": arm.c["name"], "old": old,
                                              "new": {k: arm.c[k] for k in ("axis", "yaw", "tool")}, "rms_mm": rms, "rebooted": rebooted})
        cfg["controller_uptime_at_calibration_s"][side] = uptime_s + (time.time() - self.t_uptime_read)
        cfg.setdefault("calibration_epoch_by_arm", {})[side] = time.time()
        CFG_PATH.write_text(json.dumps(cfg, indent=2))
        self.log("recalibrated", arm=arm.c["name"], axis=[round(v, 1) for v in arm.c["axis"]], yaw=round(arm.c["yaw"], 2),
                 rms_mm=round(rms, 2), axis_moved_mm=round(math.dist(old["axis"], arm.c["axis"]), 1),
                 j1_offset_deg=round(arm.c["yaw"] - old["yaw"], 2), sweep_radial_mm=radial)

    # ---------- camera drift ----------
    def correct_camera(self, frames=6, wait_s=12.0, full_pose=False):
        """Register the camera on the printed board at every start (camera stand drift, new venue). The table markers
        40-43 give the first estimate and confirm the result (a checkerboard repeats every two squares, so the board
        alone cannot exclude a match whole squares off); the inner board corners give the exact pose
        (board_registration). Returns the registration report; stops when the camera cannot be trusted.
        full_pose: the camera may have been re-mounted (set-up with the empty board)."""
        from .board_registration import COARSE_MAX_MM, _spread_mm2, detect_anchors, pose_from_anchor_centres, register
        from .piece_vision import BoardCamera
        ref = {str(k): v for k, v in (self.cfg.get("board_anchors_mm") or {}).items()}
        intr = json.loads((REPO / self.cfg["intrinsics_path"]).read_text())
        t_end = time.time() + wait_s; waited = False
        while True:
            grabbed = [self.vision.grab() for _ in range(frames)]
            seen = {}
            for fr in grabbed[:3]:
                for tag, uv in detect_anchors(fr, self.vision.det).items():
                    if str(tag) in ref:
                        seen.setdefault(tag, []).append(uv)
            anchor_px = {k: np.median(np.array(v), axis=0) for k, v in seen.items() if len(v) >= 2}
            if anchor_px or time.time() > t_end:
                break
            if not waited:
                print("Waiting for a table marker 40-43 to be visible (hands / cables / arms off the markers)...", flush=True)
                self.log("camera_markers_not_seen"); waited = True
            time.sleep(1.0)
        wh = (grabbed[0].shape[1], grabbed[0].shape[0])
        cam = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], self.vision.T, wh,
                          tuple(intr.get("resolution_wh", (2592, 1944))))
        # first estimate: a small move of the stand keeps the precisely calibrated tilt (only the drift is corrected);
        # a re-mounted camera takes its pose from >= 3 markers (hand-placed: a few mm, refined on the board below)
        coarse_max = COARSE_MAX_MM
        if not anchor_px:
            # no table marker readable (covered, or other markers put down): the set-up finds the empty board by
            # itself; a game trusts the stored pose and lets the board corners correct only a few mm (no
            # whole-square mix-up possible that close)
            th, t = 0.0, np.zeros(2)
            if not full_pose:
                print("WARNING: none of the table markers 40-43 is readable - checking the camera on the board alone", flush=True)
                self.log("camera_no_markers")
        else:
            if len(anchor_px) >= 4:
                # 30 Nov 18:31: a spare printed marker 42 on a paper beside the board was read instead of the real one:
                # "camera moved 157 mm", every start stopped. The marker that disagrees with the other three is dropped.
                keys = list(anchor_px)
                def resid(ks):
                    a, b = [cam.ray(anchor_px[k], 0.0) for k in ks], [np.asarray(ref[str(k)], float) for k in ks]
                    th0, t0 = rigid_fit_2d(a, b); R = np.array([[math.cos(th0), -math.sin(th0)], [math.sin(th0), math.cos(th0)]])
                    return [float(np.linalg.norm(R @ np.asarray(p) + t0 - q)) for p, q in zip(a, b)]
                r_all = resid(keys)
                if max(r_all) > 15.0:
                    best = min(keys, key=lambda k: max(resid([q for q in keys if q != k])))
                    if max(resid([q for q in keys if q != best])) <= 8.0:
                        self.log("camera_marker_ignored", marker=int(best), note="disagrees with the other markers")
                        print(f"Table marker {best} ignored (it does not agree with the others - a spare marker in view?)", flush=True)
                        anchor_px = {k: v for k, v in anchor_px.items() if k != best}
            th, t = rigid_fit_2d([cam.ray(uv, 0.0) for uv in anchor_px.values()], [ref[str(k)] for k in anchor_px])
        if not anchor_px and full_pose:
            how = None
        elif not anchor_px:
            how = "stored pose, board only (no marker readable)"; coarse_max = 12.0
        elif np.linalg.norm(t) <= 40.0 and abs(math.degrees(th)) <= 3.0:
            cam.correct_drift(th, t); how = f"stored pose re-anchored on markers {sorted(anchor_px)}"
            coarse_max = 12.0          # the stored tilt + marker drift is good to a few mm: no whole-square aliasing
        elif len(anchor_px) >= 3 and _spread_mm2([ref[str(k)] for k in anchor_px]) > 150.0 ** 2:
            cam.T = pose_from_anchor_centres(cam.K, cam.dist, anchor_px, ref, cam.T); cam._maps = None
            how = f"pose from markers {sorted(anchor_px)} (camera moved {np.linalg.norm(t):.0f} mm)"
            from .board_registration import anchor_errors_mm
            if max(anchor_errors_mm(cam, anchor_px, ref).values()) <= 5.0:
                # the markers fix the pose to a few mm: a wide pattern search with pieces on the board can slide a whole
                # square diagonally (2026-11-27, camera moved to the side: +-30 mm search matched (-30, +30))
                coarse_max = 12.0
        elif full_pose:
            how = None                 # set-up: the empty board itself gives the first estimate (below)
        else:
            raise SafetyFault(f"camera moved {np.linalg.norm(t):.0f} mm / {math.degrees(th):.1f} deg and only markers "
                              f"{sorted(anchor_px)} are visible: make all 4 markers 40-43 visible and run the set-up")
        T_markers = cam.T.copy()
        rep = {"ok": False, "reason": "no first estimate from the markers"}
        if how is not None:
            rep = register(grabbed, cam, anchor_px=anchor_px, anchors_mm=ref, full_pose_allowed=True, coarse_max_mm=coarse_max,
                           markers_may_move=full_pose)
            rep["first_estimate"] = how
        if not rep["ok"] and not full_pose and getattr(getattr(self, "args", None), "new_game", False):
            # a new game stands on the board: its empty middle gives the pose without any marker (camera anywhere)
            from .board_registration import pose_from_start_position
            T_start = pose_from_start_position(grabbed[0], cam.K, cam.dist)
            if T_start is not None:
                cam.T = T_start; cam._maps = None
                rep2 = register(grabbed, cam, anchor_px=anchor_px, anchors_mm=ref, full_pose_allowed=True, coarse_max_mm=6.0,
                                markers_may_move=True)
                if not rep2["ok"] and rep2.get("kind") == "inconsistent":
                    rep2 = register(grabbed, cam, full_pose_allowed=True, coarse_max_mm=6.0)    # markers moved: board only
                rep2["first_estimate"] = "start position (middle of the board)"
                if rep2["ok"]:
                    rep = rep2; self.remeasure_markers(grabbed[0], cam)
        if full_pose and not rep["ok"]:
            # set-up at a new place (board, camera and markers all moved): find the empty board without the markers
            from .board_registration import colours_swapped, pose_from_empty_board
            T_board = pose_from_empty_board(grabbed[0], cam.K, cam.dist, self.vision.T, wh=wh)
            if T_board is not None:
                cam.T = T_board; cam._maps = None
                if colours_swapped(cam, grabbed[0]):
                    self.log("camera_registration", ok=False, problem="board_turned")
                    raise SafetyFault("the board is turned a quarter turn: each player must have a LIGHT square in the "
                                      "right-hand corner (h1 next to COM6's right, a8 at COM5's right) - turn the board 90 "
                                      "degrees where it lies, keep it empty, then try again")
                rep = register(grabbed, cam, anchor_px=anchor_px, anchors_mm=ref, full_pose_allowed=True, coarse_max_mm=12.0,
                               markers_may_move=True)
                rep["first_estimate"] = "empty board (chessboard detector)"
        # "kind" (why a registration failed) would clash with log()'s own first argument
        self.log("camera_registration", **{("problem" if k == "kind" else k): v for k, v in rep.items()})
        if rep["ok"]:
            T = cam.T
            well_fixed = rep.get("mode") == "full pose" or str(rep.get("first_estimate", how)).startswith(("pose from markers", "empty board", "start position"))
            if well_fixed and rep.get("rms_mm", 9.9) <= 0.5:
                # also a pose from >= 3 markers refined on the board (camera moved): the next start then begins here and
                # copes with covered markers (2026-11-27: only 2 visible after the camera move -> start refused)
                # keep a well-determined pose (board + >= 3 markers): the next start then needs only in-plane drift
                # (2026-11-23: with marker 40 hidden by a piece, the old stored tilt failed the 2-marker start check)
                self.cfg["camera_T_board"] = [[float(v) for v in row] for row in T]
                self.cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"),
                                                           "camera_T_board": "game start: full pose saved",
                                                           "rms_mm": rep["rms_mm"], "change_mm": rep.get("change_mm")})
                CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        elif rep.get("kind") == "no_board" and not full_pose and anchor_px:
            # the board could not be read (pieces / an arm / a hand over it): the markers alone, as before, if the
            # camera only drifted a little
            c0 = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], self.vision.T, wh, tuple(intr.get("resolution_wh", (2592, 1944))))
            th, t = rigid_fit_2d([c0.ray(uv, 0.0) for uv in anchor_px.values()], [ref[str(k)] for k in anchor_px])
            if np.linalg.norm(t) > 40.0 or abs(math.degrees(th)) > 3.0:
                raise SafetyFault(f"the board could not be read ({rep['reason']}) and the camera moved {np.linalg.norm(t):.0f} mm: "
                                  "clear the view of the board and start again (or run the set-up)")
            T = T_markers
            print(f"WARNING: board not read for the camera check ({rep['reason']}); using the table markers only", flush=True)
        else:
            raise SafetyFault(f"camera check failed: {rep['reason']}")
        self.vision.T = T; self.cam.geometry.T = T
        return rep

    # ---------- board state ----------
    def scan(self):
        fr = self.vision.grab(); seen = self.vision.pieces(fr); on = {}
        for tag, xy in seen.items():
            if abs(xy[0]) <= ON_BOARD_MM and abs(xy[1]) <= ON_BOARD_MM:
                sq = min(chess.SQUARES, key=lambda s: math.dist(square_xy(s), xy)); on[tag] = (sq, xy, math.dist(square_xy(sq), xy))
        return fr, on

    def check(self, board, tags, label, wait_clear_s=20.0):
        """Camera board check. If tags are only hidden (hand/arm in view), wait for a clear view before judging."""
        t_end = time.time() + wait_clear_s
        while True:
            errors, on = self._check_once(board, tags, label)
            if not errors or not all("not seen" in e for e in errors) or time.time() > t_end:
                return errors, on
            self.log("waiting_for_clear_view", hidden=len(errors)); time.sleep(2.0)

    def _check_once(self, board, tags, label):
        fr, on = self.scan(); cv2.imwrite(str(self.run_dir / "snapshots" / f"{label}.jpg"), cv2.resize(fr, (1296, 972)))
        errors = []
        for sq, tag in tags.items():
            if tag not in on: errors.append(f"{chess.square_name(sq)}: tag {tag} not seen"); continue
            if on[tag][0] != sq: errors.append(f"tag {tag} expected {chess.square_name(sq)}, seen {chess.square_name(on[tag][0])}")
            elif on[tag][2] > 13.0: errors.append(f"tag {tag} on {chess.square_name(sq)} off-centre {on[tag][2]:.1f} mm")
        expected_tags = set(tags.values())
        for tag, (sq, xy, d) in on.items():
            if tag not in expected_tags: errors.append(f"unexpected tag {tag} on {chess.square_name(sq)}")
        return errors, on

    def scan_union(self, frames=4):
        """Pieces seen in any of a few frames (a tag briefly hidden by an arm or a hand is still found)."""
        on = {}
        for _ in range(frames):
            _, o = self.scan(); on.update(o)
        return {sq: tag for tag, (sq, xy, d) in on.items()}

    @staticmethod
    def compare(placement, expected, max_hidden=4):
        """(ok, wrong_squares, hidden_count): ok if no piece is on a wrong square and at most max_hidden tags are unseen."""
        seen = set(placement.values())
        wrong = sorted(chess.square_name(sq) for sq, t in placement.items() if expected.get(sq) != t)
        wrong += sorted(chess.square_name(sq) for sq, t in expected.items() if t in seen and placement.get(sq) != t
                        and chess.square_name(sq) not in wrong)
        hidden = sum(1 for t in expected.values() if t not in seen)
        return (not wrong and hidden <= max_hidden), wrong, hidden

    def board_from_placement(self, placement, turn):
        """A playable position built from the camera (tags identify every piece). Castling only if king/rook unmoved."""
        b = chess.Board(None); b.turn = turn
        for sq, tag in placement.items():
            ident = tag_identity(tag)
            if ident: b.set_piece_at(sq, chess.Piece(ident[1], ident[0]))
        b.set_castling_fen("KQkq"); b.castling_rights = b.clean_castling_rights()
        return b

    def load_position(self):
        a = self.args
        if a.start_moves:
            board = chess.Board(); tags = start_tags()
            for u in a.start_moves.split():
                tags = self.apply_tags(board, chess.Move.from_uci(u), tags); board.push_uci(u)
            self.log("position", source="start-moves", fen=board.fen()); return board, tags
        if a.new_game:                                  # always a fresh game from the start position
            self.show(title="NEW GAME - set up the start position", lines=["checking all 32 pieces..."])
            last = None; t0 = time.time(); tuned = False; same_wrong, same_since = None, time.time()
            while True:
                placement = self.scan_union()
                if hasattr(self, "fill_hidden"):
                    # 30 Nov: f1 / g1 behind the leaning e1 king and knights asked for OK at every new game - squares the
                    # pieces lean over (from this camera side) count as their start piece, as at a resume
                    placement, _ = self.fill_hidden(placement, start_tags())
                ok, wrong, hidden = self.compare(placement, start_tags())
                if ok:
                    break
                if wrong != same_wrong:                 # still being set up: the wrong squares change
                    same_wrong, same_since = wrong, time.time()
                if not tuned and time.time() - same_since > 8.0 and hasattr(self, "probs") and 3 <= len(wrong) <= 16:
                    # only when the board is left as it is (2026-11-29 17:32: the exposure was retuned while the
                    # operator was still putting pieces back) and several squares doubted (1-2 = a misplaced piece)
                    # the start position is known: find the exposure that reads it (a new place / camera angle;
                    # 2026-11-27: black on the new board's very dark squares needed 18 ms instead of 7.8)
                    tuned = True; print(f"Camera unsure about {' '.join(wrong)}: trying other exposures...", flush=True)
                    self.tune_exposure_by_pieces(); continue
                if (tuned or len(wrong) <= 4) and hasattr(self, "probs") and time.time() - t0 > 10.0 and len(wrong) <= 16:
                    # 30 Nov: f1 / g1 flickered (pieces leaning over them), the exposure retune never ran and the start
                    # waited forever - a few doubted squares are offered to the operator after 10 s
                    # a new board / camera angle the classifier does not know yet: the operator confirms the start
                    # position (2026-11-27 small board: 8-13 squares of Black's back ranks doubted from the side)
                    ans = input(f"Camera unsure about {len(wrong)} squares ({' '.join(wrong[:12])}). Is the board in the "
                                "start position? Type OK + Enter to start, Enter to keep checking: ").strip().lower()
                    if ans in ("ok", "y", "yes", "start", "go"):          # 30 Nov: GO typed here was ignored
                        self.log("operator_confirmed_start", squares=wrong); break
                    t0 = time.time()
                msg = (f"Put these pieces on their start squares: {' '.join(wrong)}" if wrong
                       else f"{hidden} pieces not visible - clear the view of the board")
                if msg != last:
                    print(msg, flush=True); last = msg
                self.show(banner="Set up the start position", banner_color=(0, 140, 255), lines=[msg[:58]])
                time.sleep(1.5)
            self.show(banner=None); self.captured = {"right": [], "left": []}
            board, tags = chess.Board(), start_tags(); self.save_state(board, tags)
            self.log("position", source="new game from start position", fen=board.fen()); return board, tags
        placement = self.scan_union()
        st = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else None
        if st:
            import copy
            for _ in range(5):                          # one misread look (hand leaving, shadow) must not stop a resume
                if self.resume_match(copy.deepcopy(st), placement) is not None:   # (2026-11-29: b1 once, game stopped)
                    break
                time.sleep(1.0); placement = self.scan_union()
            m = self.resume_match(st, placement)
            if m is None:                               # tolerate a few hidden tags on the saved position
                b_st = chess.Board(); [b_st.push_uci(u) for u in st["moves"]]
                t_st = {int(k): v for k, v in st["tags"].items()}
                if self.compare(placement, t_st)[0]:
                    self.captured = st["captured"]; m = (b_st, t_st, "resumed saved game")
            if m:
                board, tags, source = m
                self.log("position", source=source, fen=board.fen()); return board, tags
        if self.compare(placement, start_tags())[0]:
            board, tags = chess.Board(), start_tags(); self.captured = {"right": [], "left": []}
            self.save_state(board, tags)
            self.log("position", source="new game from start position", fen=board.fen()); return board, tags
        turn = chess.WHITE if a.turn == "white" else chess.BLACK
        board = self.board_from_placement(placement, turn)
        if not board.is_valid():
            board.turn = not turn
        if not board.is_valid():
            raise SafetyFault("the pieces on the board are not a legal chess position (missing king?); fix the board "
                              "or run with -NewGame")
        self.captured = {"right": [], "left": []}
        self.log("position", source=f"position read from the camera ({'White' if board.turn else 'Black'} to move)", fen=board.fen())
        print(f"Playing from the position on the board, {'White' if board.turn else 'Black'} to move.", flush=True)
        return board, dict(placement)

    def resume_match(self, st, placement):
        """Saved game, or saved game + one completed-but-unsaved move, that matches the camera placement."""
        board = chess.Board(); [board.push_uci(u) for u in st["moves"]]
        tags = {int(k): v for k, v in st["tags"].items()}; self.captured = st["captured"]
        if tags == placement:
            return board, tags, "resumed saved game"
        for mv in board.legal_moves:
            t2 = self.apply_tags(board, mv, tags)
            if t2 == placement:
                cap = [t for t in tags.values() if t not in t2.values()]
                if cap:   # the interrupted move captured: the piece is in the placer's slots
                    self.captured[SIDE_OF[board.turn]].extend(cap)
                b2 = board.copy(); b2.push(mv)
                return b2, t2, f"resumed saved game + completed move {mv.uci()}"
        return None

    def save_state(self, board, tags, pending=None):
        STATE_PATH.write_text(json.dumps({"moves": [m.uci() for m in board.move_stack], "fen": board.fen(),
                                          "tags": {str(k): v for k, v in tags.items()}, "captured": self.captured,
                                          "pending": pending.uci() if pending is not None else None,
                                          "saved": datetime.now().isoformat(timespec="seconds")}, indent=1))

    # ---------- move planning ----------
    def can(self, side, sq, piece=None):
        """Can this arm pick / place on that square - for this piece when given and the board allows the near-base low
        way out (one Dobot, near_base_lift_out): a king can be picked right in front of the base where a pawn cannot."""
        if side in self.disabled:
            return False
        arm = self.arms[side]
        if (piece is not None and (getattr(self, "cfg", None) or {}).get("near_base_lift_out") and getattr(self, "tops", None)
                and arm.home):
            top = self.tops[piece.piece_type]; pick = self.pick_z_for(top)[0] - 5.0       # deepest try incl. retries
            return arm.reachable_piece(*square_xy(sq), pick, self.travel_z_for(top, self.travel_z(arm)))[0]
        return arm.reachable(*square_xy(sq))[0]

    def usable_slots(self, side):
        """Capture slots of this arm it can reach and that keep clear of the table markers (a piece standing on a marker
        hides it from the camera). The n-th captured piece goes to the n-th of them."""
        marks = [np.asarray(v, float) for v in ((getattr(self, "cfg", None) or {}).get("board_anchors_mm") or {}).values()]
        return [i for i, xy in enumerate(SLOTS[side]) if self.arms[side].reachable(*xy)[0]
                and all(np.hypot(*(np.asarray(xy) - m)) >= SLOT_CLEAR_OF_MARKER_MM for m in marks)]

    def free_slot(self, side, extra=0):
        if side in self.disabled:
            return None
        n = len(self.captured[side]) + extra; usable = self.usable_slots(side)
        return usable[n] if n < len(usable) else None

    SPARE_QUEENS = False      # the untagged game places a spare queen for a promotion; the tag game cannot see one

    def spare_xy(self, color):
        name = "white" if color == chess.WHITE else "black"
        xy = (self.cfg.get("spare_queen_xy_mm") or {}).get(name, SPARE_QUEEN_XY[name])
        return (float(xy[0]), float(xy[1]))

    @staticmethod
    def promoted_tag(tags, captured, color):
        """Id for the queen a pawn of this colour becomes: the first promoted id of that colour not on the board and
        not among the captured pieces (one per promotion, so its queen height follows it)."""
        used = set(tags.values()) | {t for v in captured.values() for t in v}
        return next(t for t in PROMOTED_TAGS if t not in used and tag_identity(t)[0] == color)

    def spare_available(self, tags, color):
        """The robot's one spare queen of this colour is still beside the board (no queen of that colour promoted
        yet; in a human game only the robot's colour is ever promoted by a robot)."""
        used = set(tags.values()) | {t for v in self.captured.values() for t in v}
        return not any(t in used and tag_identity(t)[0] == color for t in PROMOTED_TAGS)

    def plan_promotion(self, board, move, tags=None):
        """Robot promotion: (capture removed,) the pawn taken off to a slot, the spare queen put on the promotion square
        by an arm that reaches both. Only to a queen; one spare queen per colour."""
        if not self.SPARE_QUEENS:
            return None, "promotion needs a spare queen (pauses the game)"
        if move.promotion != chess.QUEEN:
            return None, "promotion only to a queen (the spare queen)"
        if tags is not None and not self.spare_available(tags, board.turn):
            return None, "promotion: the spare queen was already used"
        mover = SIDE_OF[board.turn]; s, t = move.from_square, move.to_square
        spot = self.spare_xy(board.turn); legs = []; use = {"right": 0, "left": 0}
        for sq in ([t] if board.piece_at(t) else []) + [s]:     # captured piece, then the pawn itself
            side = next((sd for sd in (mover, OTHER[mover]) if self.can(sd, sq) and self.free_slot(sd, use[sd]) is not None), None)
            if side is None:
                return None, f"promotion: no arm/slot to clear {chess.square_name(sq)}"
            legs.append((side, sq, "slot")); use[side] += 1
        placer = next((sd for sd in (mover, OTHER[mover]) if sd not in self.disabled and self.arms[sd].reachable(*spot)[0]
                       and self.can(sd, t)), None)
        if placer is None:
            return None, "promotion: no arm reaches both the spare queen and the promotion square"
        legs.append((placer, "spare", t))
        return legs, "ok"

    def plan_move(self, board, move):
        if move.promotion:
            return self.plan_promotion(board, move, getattr(self, "_tags_now", None))
        mover = SIDE_OF[board.turn]; other = OTHER[mover]; s, t = move.from_square, move.to_square
        occupied = {sq for sq in chess.SQUARES if board.piece_at(sq)}
        pc = board.piece_at(s)
        can = lambda sd, q, p=pc: self.can(sd, q, p)                    # noqa: E731 - reach for the moving piece
        mid = np.add(square_xy(s), square_xy(t)) / 2
        path = set(chess.SquareSet(chess.between(s, t)))
        colour = (chess.square_file(s) + chess.square_rank(s)) % 2

        def looks_legal(q):
            # 30 Nov: a bishop was handed over on a square of the other colour - legal-looking hand-over squares first:
            # on the move's own line, then (bishop) its own colour, then the rest; nearest to the middle within each
            if q in path:
                return 0
            diag = abs(chess.square_file(s) - chess.square_file(t)) == abs(chess.square_rank(s) - chess.square_rank(t))
            same_colour = (chess.square_file(q) + chess.square_rank(q)) % 2 == colour
            if pc is not None and same_colour and (pc.piece_type == chess.BISHOP or (pc.piece_type == chess.QUEEN and diag)):
                return 1
            return 2
        relays = sorted((sq for sq in chess.SQUARES if sq not in occupied and sq not in (s, t)
                         and can(mover, sq) and can(other, sq)), key=lambda q: (looks_legal(q), math.dist(square_xy(q), mid)))
        if can(mover, s) and can(mover, t):
            main = [(mover, s, t)]
        elif can(mover, s) and can(other, t) and relays:
            main = [(mover, s, relays[0]), (other, relays[0], t)]
        elif can(other, s) and can(mover, t) and relays:
            main = [(other, s, relays[0]), (mover, relays[0], t)]
        elif can(other, s) and can(other, t):
            main = [(other, s, t)]
        else:
            return None, f"{chess.square_name(s)}->{chess.square_name(t)} not reachable (no shared relay square)"
        legs = []
        cap_sq = (t - 8 if board.turn == chess.WHITE else t + 8) if board.is_en_passant(move) else (t if board.piece_at(t) else None)
        if cap_sq is not None:
            placer = main[-1][0]
            cp = board.piece_at(cap_sq)
            remover = placer if can(placer, cap_sq, cp) else (OTHER[placer] if can(OTHER[placer], cap_sq, cp) else None)
            if remover is None or self.free_slot(remover) is None:
                return None, f"capture on {chess.square_name(cap_sq)}: no arm/slot available"
            legs.append((remover, cap_sq, "slot"))
        legs += main
        if board.is_castling(move):
            rank = 0 if board.turn == chess.WHITE else 7
            rf, rt = (chess.square(7, rank), chess.square(5, rank)) if chess.square_file(t) == 6 else (chess.square(0, rank), chess.square(3, rank))
            rp = board.piece_at(rf)
            if not (can(mover, rf, rp) and can(mover, rt, rp)):
                return None, "castling rook not reachable"
            legs.append((mover, rf, rt))
        why = self.low_way_blocked(board, legs)
        if why:
            return None, why
        return legs, "ok"

    def apply_tags(self, board, move, tags):
        tags = dict(tags); t = move.to_square
        if board.is_en_passant(move): tags.pop(t - 8 if board.turn == chess.WHITE else t + 8, None)
        else: tags.pop(t, None)
        tags[t] = tags.pop(move.from_square)
        if move.promotion:                                  # the pawn is off the board: a queen stands there now
            tags[t] = self.promoted_tag(tags, getattr(self, "captured", None) or {}, board.turn)
        if board.is_castling(move):
            rank = 0 if board.turn == chess.WHITE else 7
            rf, rt = (chess.square(7, rank), chess.square(5, rank)) if chess.square_file(t) == 6 else (chess.square(0, rank), chess.square(3, rank))
            tags[rt] = tags.pop(rf)
        return tags

    def choose(self, engine, board, think_s, analyst=None):
        return choose_move(engine, board, think_s, self.plan_move, self.log, analyst)

    # ---------- execution ----------
    def transfer(self, side, src_xy, dst_xy, tag, label):
        self.ready_arm(side)                          # parked exactly where every relative move starts, no alarm
        eff = self.effector; arm = self.arms[side]
        top = self.tag_top.get(tag, float(self.cfg["cube_top_mm"]))
        tz = self.travel_z_for(top, self.travel_z(arm)); H = tz + eff.height_offset
        pick_z, retry_z = self.pick_z_for(top) if self.tops else (eff.pick_z, eff.retry_z)
        place_z = pick_z - self.reach_extra_depth(tag, float(np.linalg.norm(arm.b2f(*dst_xy))))
        deeper = self.reach_extra_depth(tag, float(np.linalg.norm(arm.b2f(*src_xy)))) + self.pick_deeper(tag)
        pick_z, retry_z = pick_z - deeper, retry_z - deeper
        eff.check_travel(tz, self.cfg["cube_top_mm"])
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        src = arm.b2f(*src_xy); dst = arm.b2f(*dst_xy)
        out = self.lift_point(arm)
        low = bool(self.cfg.get("near_base_lift_out"))
        vs = arm.low_via(src, tz, pick_z - PICK_EXTRA_RETRY_MM - 2.0) if low else None    # near-base squares: low way in
        vd = arm.low_via(dst, tz, place_z - 1.0) if low else None
        if vs:
            self.check_low_clearance(src_xy, arm.f2b(*vs[0]), vs[1] - pick_z, top, label)
        if vd:
            self.check_low_clearance(dst_xy, arm.f2b(*vd[0]), vd[1] - place_z, top, label)

        def to_source(name):
            steps = self.lateral(home, out) + self.vertical(hz, tz) + self.lateral_at(arm, out, vs[0] if vs else src, tz) + [{"type": "wait", "s": 0.3}]   # cup still for the camera (was 0.5)
            if vs:
                steps += self.vertical(tz, vs[1])
            self.program(side, steps, execute=True, z_floor=min(hz, vs[1]) if vs else None, name=name, fast=True)
        to_source(f"{label}_to_src")
        corr = np.zeros(2)
        cup = self.vision.cup(self.vision.grab(), self.vision.project(*arm.f2b(*src), H)) if eff.hover_correction and not vs else None
        if cup is not None:
            e = np.array(src_xy) - self.vision.ray(cup, H); ps = math.radians(arm.c["yaw"])
            corr = np.array([e @ [math.cos(ps), math.sin(ps)], e @ [-math.sin(ps), math.cos(ps)]])
            if np.linalg.norm(corr) > self.cfg["limits"]["max_hover_correction_mm"]:
                self.log("hover_correction_ignored", arm=arm.c["name"], mm=round(float(np.linalg.norm(corr)), 1),
                         note="larger than the limit: treated as a wrong detection; run -CalibrateBoard if this repeats")
                corr = np.zeros(2); cup = None
        corr, vision_corr = self.steady_correction(side, corr if cup is not None else None, eff.hover_correction and not vs)
        if vision_corr is None:                            # no trusted camera reading: what worked near here before
            learned = self.learned_correction(side, src_xy)
            if learned is not None:
                corr = learned; self.log("pick_learned_correction", arm=arm.c["name"], mm=corr.round(2).tolist())
        if vision_corr is None and np.any(corr):          # the usual correction must not take the arm past a limit
            zs = (tz, pick_z, retry_z - PICK_EXTRA_RETRY_MM, place_z)
            if not all(arm._ik_ok(p, zz) for p in (src + corr, dst + corr) for zz in zs):
                self.log("hover_correction_usual_skipped", arm=arm.c["name"], note="corrected point near a joint limit")
                corr = np.zeros(2)
        src_c, dst_c = src + corr, dst + corr
        # pick and place in one go (no pull-back to look at the source); the pick is checked from the home pose, where
        # the arm hides nothing. A missed pick left the piece on its square and the cup released nothing: go again deeper.
        u_r = src / max(float(np.linalg.norm(src)), 1.0); u_t = np.array([-u_r[1], u_r[0]])
        # 2026-11-29: every miss today was caught by the 4 mm SIDEWAYS retry, which came 4th (~30 s of fumbling): the
        # sideways tries come right after the first miss; 8 mm sideways at the end for a piece put down off-centre by
        # hand; a retry that would take the arm past a joint limit is left out
        W = PICK_WIDE_SHIFT_MM
        tries = [(pick_z, np.zeros(2)), (retry_z, -u_t * PICK_SHIFT_MM), (retry_z, u_t * PICK_SHIFT_MM), (retry_z, np.zeros(2)),
                 (retry_z, -u_r * PICK_SHIFT_MM), (retry_z - PICK_EXTRA_RETRY_MM, u_r * PICK_SHIFT_MM),
                 (retry_z, -u_t * W), (retry_z, u_t * W)]
        def safe(pt, zz):                        # inside the joint limits with a margin (30 Nov: f1 inward retry, J2 -5.03)
            try:
                j = arm.kin.ik_mm(float(pt[0]), float(pt[1]), float(zz), 0.0)
            except Exception:
                return False
            return j[1] >= -4.0 and j[1] <= 84.0 and -59.0 <= j[2] - j[1] <= 84.0
        tries = tries[:1] + [(zz, sh) for zz, sh in tries[1:]
                             if all(safe(src + corr + sh, h) for h in (zz, tz)) and safe(dst + corr + sh, tz)]
        # 2026-11-28: knight on d4 (28 cm out) missed 3x at the right height - the cup came down beside its top plate;
        # the retries now also look a few mm to each side and in / out (each checked by the camera)
        dst0 = dst_c.copy()
        for attempt, (z, shift) in enumerate(tries):
            src_c = src + corr + shift
            # the arm is off by about -shift around here: place with the same shift (at most 4 mm - a wider one is a
            # piece that stood off-centre, not the arm)
            dst_c = dst0 + shift * min(1.0, PICK_SHIFT_MM / max(float(np.linalg.norm(shift)), 1e-6))
            pz = place_z if self.tops else z
            if attempt > 0:
                if vs:
                    to_source(f"{label}_to_src{attempt + 1}")
                else:
                    # the same base-avoiding way as the first try (30 Nov: a straight line to f1 bent J2 past -5 deg)
                    self.program(side, self.lateral(home, out) + self.vertical(hz, tz) + self.lateral_at(arm, out, src_c, tz),
                                 execute=True, name=f"{label}_to_src{attempt + 1}", fast=True)
            if vs:                     # in low, pick, out low, up (the program starts at the low height)
                S = vs[1]
                steps = self.lateral(vs[0], src_c) + eff.before_descend() + self.vertical(S, z) + eff.grasp() \
                    + self.vertical(z, S) + self.lateral(src_c, vs[0]) + self.vertical(S, tz); at = vs[0]
            else:
                steps = (self.lateral(src, src_c) if attempt == 0 else []) + eff.before_descend() + self.vertical(tz, z) \
                    + eff.grasp() + self.vertical(z, tz); at = src_c
            if vd:                     # down outside, then a second program in low, place, out low, up
                steps += self.lateral_at(arm, at, vd[0], tz) + self.vertical(tz, vd[1])
                self.program(side, steps, execute=True, z_floor=min(z, vd[1]), name=f"{label}_pick_place{attempt + 1}")
                D = vd[1]
                self.program(side, self.lateral(vd[0], dst_c) + self.vertical(D, pz) + eff.release() + self.vertical(pz, D)
                             + self.lateral(dst_c, vd[0]) + self.vertical(D, tz) + eff.after_release(),
                             execute=True, z_floor=pz, name=f"{label}_place_low{attempt + 1}")
                end = vd[0]
            else:
                steps += self.lateral_at(arm, at, dst_c, tz) + self.vertical(tz, pz) + eff.release() + self.vertical(pz, tz) + eff.after_release()
                self.program(side, steps, execute=True, z_floor=min(z, pz), name=f"{label}_pick_place{attempt + 1}")
                end = dst_c
            self.come_home(side, end, tz, f"{label}_home{attempt + 1}")
            if not self.piece_still_at(tag, src_xy, dst_xy=dst_xy):
                break
        else:
            raise SafetyFault(f"pick failed ({label}, tag {tag}) after {len(tries)} tries (deeper, {PICK_SHIFT_MM:.0f} and "
                              f"{PICK_WIDE_SHIFT_MM:.0f} mm to each side): the piece is still on its square - centre it, then C")
        place_z = pz
        if attempt == 0 and vision_corr is not None:
            self.remember_correction(side, vision_corr)       # a first-try pick with it: a good camera correction
        self.remember_pick(side, src_xy, corr + shift, retried=attempt > 0)   # where the cup really had to go here
        self.log("transfer", arm=arm.c["name"], tag=tag, hover_correction_mm=corr.round(2).tolist(), pick_z=round(z, 2),
                 pick_shift_mm=[round(float(v), 1) for v in shift], tries=attempt + 1,
                 place_z=round(place_z, 2),
                 effector=eff.name)

    def low_way_blocked(self, board, legs):
        """One-Dobot boards: a leg that must take the low way past the base (near_base_lift_out) is planned only when
        the carried piece clears what stands on that way (2026-11-28 sim: O-O refused half-way, 41 mm vs 49 mm)."""
        if not (getattr(self, "cfg", None) or {}).get("near_base_lift_out") or not getattr(self, "tops", None):
            return None
        prev, self._board_now = getattr(self, "_board_now", None), board
        try:
            for side, a, b in legs:
                if not isinstance(a, int) or b == "slot" or not isinstance(b, int):
                    continue
                pc = board.piece_at(a)
                if pc is None or not self.arms[side].home:
                    continue
                arm = self.arms[side]; top = self.tops[pc.piece_type]; tz = self.travel_z_for(top, self.travel_z(arm))
                pick = self.pick_z_for(top)[0]
                for sq, z in ((a, pick), (b, pick)):
                    f = arm.b2f(*square_xy(sq)); via = arm.low_via(f, tz, z - PICK_EXTRA_RETRY_MM - 2.0)
                    if via:
                        self.check_low_clearance(square_xy(sq), arm.f2b(*via[0]), via[1] - z, top, chess.square_name(sq))
        except SafetyFault as exc:
            return f"low way past the base blocked: {exc}"
        finally:
            self._board_now = prev
        return None

    @staticmethod
    def joints_ok(arm, pt, z):
        """Point reachable at height z with a margin to the Dobot joint limits (J2 -5..85, J3-J2 -60..85)."""
        try:
            j = arm.kin.ik_mm(float(pt[0]), float(pt[1]), float(z), 0.0)
        except Exception:
            return False
        return -4.5 <= j[1] <= 84.5 and -59.5 <= j[2] - j[1] <= 84.5

    def lateral_at(self, arm, a, b, z, depth=0):
        """Lateral steps a -> b at height z; near the base a straight line between two reachable points can pass where
        the arm cannot stay that high (2026-11-28 sim: castling e1 -> g1 at travel height, J2 -5.01 deg), so the way is
        bent outward through a midpoint where it can (one-Dobot boards only, near_base_lift_out)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if all(self.joints_ok(arm, a + (b - a) * k / 20.0, z) for k in range(21)):
            return self.lateral(a, b)
        # 30 Nov (big board): a pick retry from the park pose to f1 bent J2 to -5.03 deg - bent ways on both boards
        if depth >= 3:
            raise SafetyFault(f"no way at height {z:.0f} mm from {np.round(a)} to {np.round(b)} (too close to the base)")
        m = (a + b) / 2.0; r = float(np.linalg.norm(m))
        for extra in np.arange(10.0, 160.0, 10.0):
            mo = m * (r + extra) / max(r, 1.0)
            if self.joints_ok(arm, mo, z):
                return self.lateral_at(arm, a, mo, z, depth + 1) + self.lateral_at(arm, mo, b, z, depth + 1)
        raise SafetyFault(f"no way at height {z:.0f} mm from {np.round(a)} to {np.round(b)} (too close to the base)")

    def check_low_clearance(self, sq_xy, via_xy, lift_mm, carried_top, label):
        """Near-base low way: what is carried (piece bottom lift_mm above the board; nothing but the cup when
        carried_top is None) must clear every piece standing between the square and the way-out point."""
        board = getattr(self, "_board_now", None)
        if carried_top is None or not self.tops:
            return
        own = min(chess.SQUARES, key=lambda q: math.dist(square_xy(q), sq_xy))
        path = [np.asarray(sq_xy) + (np.asarray(via_xy) - np.asarray(sq_xy)) * k / 10 for k in range(11)]
        tops = [self.tops[pc.piece_type] for q, pc in (board.piece_map().items() if board is not None else [])
                if q != own and min(math.dist(square_xy(q), pt) for pt in path) < 22.0]
        need = (max(tops) if tops else (0.0 if board is not None else max(self.tops.values()))) + 3.0
        if lift_mm < need:
            raise SafetyFault(f"{label}: near the base the piece can only be carried {lift_mm:.0f} mm high, the way out needs "
                              f"{need:.0f} mm")

    # ---------- steady hover correction ----------
    HOVER_OUTLIER_MM = 5.0       # a camera correction this far from the arm's usual one is a wrong cup detection
    HOVER_HISTORY = 9
    HOVER_FRESH_MAX_MM = 3.0     # without a usual correction: camera corrections above this are not trusted
                                 # (dark-knight misreads 4-8 mm; good ones after a fresh calibration < 3 mm)

    def _hover_store(self, side):
        """The arm's recent good corrections (config "hover_typical"), valid only for its current calibration."""
        c = self.arms[side].c; key = [round(float(v), 1) for v in c["axis"]] + [round(float(c["yaw"]), 2)]
        st = self.cfg.setdefault("hover_typical", {}).get(side)
        if not st or st.get("calibration") != key:
            st = {"calibration": key, "mm": []}; self.cfg["hover_typical"][side] = st
        return st

    def steady_correction(self, side, vision, enabled=True):
        """(correction to use, camera correction to remember or None). 2026-11-29 game: COM6's corrections were
        +2/-6 mm on every pick, then the cup finder took the dark knight body on d4 for the cup (-1.8/+7.8): the pick
        went 14 mm beside the knight, 6 times. A camera correction far from the usual one, or none at all, gives
        way to the usual one (median of the last first-try picks)."""
        if not enabled:
            return (np.zeros(2) if vision is None else np.asarray(vision, float)), None
        hist = [np.asarray(v, float) for v in self._hover_store(side)["mm"]]
        typical = np.median(np.array(hist), axis=0) if len(hist) >= 3 else None
        name = self.arms[side].c["name"]
        vision = None if vision is None else np.asarray(vision, float)
        if typical is None and vision is not None and np.linalg.norm(vision) > self.HOVER_FRESH_MAX_MM:
            # no usual correction yet (fresh calibration, history void): a big camera correction is more likely the cup
            # finder on a dark piece than a calibration error (2026-11-29 17:34: just recalibrated COM6 to 0.36 mm,
            # the camera said -2.5/+7.8 - the same misread as at d4 - and the e2 pawn was missed)
            self.log("hover_correction_untrusted", arm=name, seen=vision.round(2).tolist(), note="no usual correction yet")
            return np.zeros(2), None
        if vision is None:
            if typical is not None:
                self.log("hover_correction_usual", arm=name, mm=typical.round(2).tolist(), note="cup not found")
                return typical, None
            return np.zeros(2), None
        vision = np.asarray(vision, float)
        if typical is not None and np.linalg.norm(vision - typical) > self.HOVER_OUTLIER_MM:
            self.log("hover_correction_outlier", arm=name, seen=vision.round(2).tolist(), used=typical.round(2).tolist())
            return typical, None
        return vision, vision

    PICK_LEARN_RADIUS_MM = 80.0          # successful picks this close to a square steer its first try
    PICK_LEARN_KEEP = 40

    def _pick_store(self, side):
        c = self.arms[side].c; key = [round(float(v), 1) for v in c["axis"]] + [round(float(c["yaw"]), 2)]
        st = self.cfg.setdefault("pick_learned", {}).get(side)
        if not st or st.get("calibration") != key:                # a new calibration: start learning again
            st = {"calibration": key, "pts": []}; self.cfg["pick_learned"][side] = st
        return st

    def learned_correction(self, side, xy):
        """Median of the flange offsets that picked successfully within PICK_LEARN_RADIUS_MM of this square, or None.
        2026-11-29 evening: after a 2-of-3 sweep COM6 was ~4 mm off on its a-file side; c1 / d4 took 4 tries each,
        always caught by the same sideways retry - the next pick there starts with that offset."""
        allp = self._pick_store(side)["pts"]
        pts = [q for q in allp if math.hypot(q[0] - xy[0], q[1] - xy[1]) <= self.PICK_LEARN_RADIUS_MM]
        if not pts:
            # nothing learned near here: the offset the retries keep finding everywhere (18:36: c1, d4, f4 all caught
            # by the same ~4 mm sideways retry - the calibration is off, not one square)
            pts = [q for q in allp if len(q) > 4 and q[4]]
            if len(pts) < 2:
                return None
        return np.median(np.array([[q[2], q[3]] for q in pts], float), axis=0)

    def remember_pick(self, side, xy, offset, retried=False):
        st = self._pick_store(side)
        st["pts"] = (st["pts"] + [[round(float(xy[0]), 1), round(float(xy[1]), 1), round(float(offset[0]), 2),
                                   round(float(offset[1]), 2), int(bool(retried))]])[-self.PICK_LEARN_KEEP:]
        try:
            disk = json.loads(CFG_PATH.read_text()); disk.setdefault("pick_learned", {})[side] = st
            CFG_PATH.write_text(json.dumps(disk, indent=2))
        except Exception as exc:                                  # never stop a game for this
            self.log("pick_learned_not_saved", reason=str(exc))

    def remember_correction(self, side, corr):
        st = self._hover_store(side)
        st["mm"] = (st["mm"] + [[round(float(v), 2) for v in corr]])[-self.HOVER_HISTORY:]
        try:
            disk = json.loads(CFG_PATH.read_text()); disk.setdefault("hover_typical", {})[side] = st
            CFG_PATH.write_text(json.dumps(disk, indent=2))
        except Exception as exc:                                  # never stop a game for this
            self.log("hover_typical_not_saved", reason=str(exc))

    def piece_still_at(self, tag, src_xy, dst_xy=None):
        """After a pick: is the piece still standing at its source (pick missed)?"""
        seen = self.vision.pieces(self.vision.grab())
        return tag in seen and math.dist(seen[tag], src_xy) < 10.0

    def execute(self, board, move, legs, tags, ply):
        self._board_now = board                                # the near-base clearance check needs the position
        for i, (side, a, b) in enumerate(legs):
            _, on = self.scan()
            tag = tags.get(a) if a in tags else None
            if b != "slot" and i > 0 and legs[i - 1][2] == a:          # relay second leg: piece now on the relay square
                tag = self.relay_tag
            if tag is None or tag not in on: raise SafetyFault(f"leg {i + 1}: piece on {chess.square_name(a)} not seen")
            src_xy = on[tag][1]
            if b == "slot":
                k = self.free_slot(side); dst_xy = SLOTS[side][k]
                self.transfer(side, src_xy, dst_xy, tag, f"ply{ply:02d}_capture")
                self.captured[side].append(tag); tags = {sq: t for sq, t in tags.items() if t != tag}
            else:
                self.transfer(side, src_xy, square_xy(b), tag, f"ply{ply:02d}_leg{i + 1}")
                self.relay_tag = tag
        return tags

    # ---------- live display ----------
    def show(self, **kw):
        cam = getattr(self, "cam", None)
        if cam is not None:
            cam.set(**kw)

    def status_lines(self, board, extra=()):
        hist, b = [], chess.Board()
        for m in board.move_stack:
            hist.append(b.san(m)); b.push(m)
        moves = " ".join(f"{i // 2 + 1}.{h}" if i % 2 == 0 else h for i, h in enumerate(hist))[-56:]
        return [f"Move {board.fullmove_number}  -  {'White' if board.turn else 'Black'} to play", f"Moves: {moves}"] + list(extra)

    # ---------- human move detection ----------
    def wait_human_move(self, board, tags, engines):
        """Wait until the human makes a legal move on the board; flag illegal moves until they are undone."""
        side = "White" if board.turn else "Black"
        guide = []
        if self.args.guide:
            best = engines["guide"].analyse(board, chess.engine.Limit(time=0.5))["pv"][0]
            guide = [f"GUIDE: suggested move {board.san(best)}  ({board.legal_moves.count()} legal moves)"]
            self.show(highlight=[(best.from_square, (0, 255, 0)), (best.to_square, (0, 255, 0))])
        else:
            self.show(highlight=[])
        self.show(title=f"YOUR MOVE ({side})", lines=self.status_lines(board, guide), banner=None)
        self.log("human_turn", side=side, guide=bool(guide))
        prev, since, illegal = None, time.time(), False
        while True:
            c = self.poll_commands() if hasattr(self, "cmds") else None
            if c:
                self.cmds.put(c); return None             # let the game loop handle end / restart
            _, on = self.scan()
            placement = {sq: tag for tag, (sq, xy, d) in on.items()}
            key = frozenset(placement.items())
            if key != prev:
                prev, since = key, time.time()
                continue
            if time.time() - since < 1.5:          # wait until the board is still (hand away, piece put down)
                time.sleep(0.2); continue
            if placement == tags:
                if illegal:
                    illegal = False
                    self.show(banner="Position restored - your move", banner_color=(0, 140, 0)); self.log("illegal_undone")
                time.sleep(0.3); continue
            matches = [m for m in board.legal_moves if self.apply_tags(board, m, tags) == placement]
            if matches:
                self.show(banner=None)
                return next((m for m in matches if m.promotion in (None, chess.QUEEN)), matches[0])
            moved = [t for sq, t in placement.items() if tags.get(sq) != t]
            hidden = [t for t in tags.values() if t not in placement.values()]
            if not moved and len(hidden) <= 2:
                time.sleep(0.2); continue            # a piece is in the hand: still moving
            if len(hidden) > 3:
                time.sleep(0.2); continue            # board partly covered: wait
            if not illegal:
                illegal = True
                self.show(banner="ILLEGAL MOVE - put the piece back", banner_color=(0, 0, 255))
                self.log("illegal_move", moved_tags=moved, hidden_tags=hidden)
                print("ILLEGAL MOVE - put the piece back where it was", flush=True)
            time.sleep(0.3)

    # ---------- board calibration (hover over squares, camera measures the cup) ----------
    CAL_SQUARES = {"right": ["b2", "d2", "f2", "h2", "c3", "e3", "g3", "a3", "c4", "e4"],
                   "left": ["b7", "d7", "f7", "h7", "c6", "e6", "g6", "a6", "d5", "f5"]}

    def calibrate_board(self, side):
        """Fit base position, yaw and tool reach from the cup seen over squares across the arm's half (no suction).

        The tool is rotated about the cup axis (J4) so the servo box does not hide the cup from the camera."""
        arm = self.arms[side]; tz = self.travel_z(arm); H = tz + self.cfg["cup_height_offset_mm"]
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        squares = [chess.parse_square(s) for s in (self.cfg.get("cal_squares") or self.CAL_SQUARES)[side]]
        squares = [q for q in squares if arm.reachable(*square_xy(q))[0]]
        self.show(title=f"Calibrating {arm.c['name']} over {len(squares)} squares (no suction)", banner="ROBOT MOVING - hands off the board")
        pts, cur, view = [], home, None
        gate = int(self.cfg.get("bcal_gate_px", 70))    # wider: find the cup when the turn left the arm squares off (ROSCon 4 Dec)
        self.program(side, self.vertical(hz, tz), execute=True, name="bcal_up")
        for k, q in enumerate(squares):
            f = arm.b2f(*square_xy(q))
            self.program(side, self.lateral(cur, f) + [{"type": "wait", "s": 0.4}], execute=True, name=f"bcal_{chess.square_name(q)}", fast=True)
            cur = f
            if view is None:                                     # find a wrist angle where the camera sees the cup
                j4 = float(self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="bcal_j4")["start_pose"]["j4_deg"])
                for dr in [d for d in (0.0, 120.0, -120.0, 90.0, -90.0) if abs(j4 + d) <= 135.0]:   # stay inside J4 +-140
                    if dr: self.program(side, [{"type": "wrist", "dj4": dr}, {"type": "wait", "s": 0.4}], execute=True, name="bcal_wrist")
                    if self.vision.cup(self.vision.grab(), self.vision.project(*arm.f2b(*f), H), gate_px=gate) is not None:
                        view = dr; break
                    if dr: self.program(side, [{"type": "wrist", "dj4": -dr}], execute=True, name="bcal_wrist_back")
                if view is None:
                    view = 0.0; self.log("board_cal_cup_hidden", arm=arm.c["name"])
            fr = self.vision.grab(); cup = self.vision.cup(fr, self.vision.project(*arm.f2b(*f), H), gate_px=gate)
            cv2.imwrite(str(self.run_dir / "snapshots" / f"bcal_{arm.c['name']}_{chess.square_name(q)}.jpg"), cv2.resize(fr, (1296, 972)))
            if cup is not None:
                pts.append((f.copy(), self.vision.ray(cup, H)))
        back = ([{"type": "wrist", "dj4": -view}] if view else [])
        self.program(side, back + self.lateral(cur, home) + self.vertical(tz, hz), execute=True, z_floor=hz, name="bcal_home", fast=True)
        if len(pts) < 5:
            raise SafetyFault(f"{arm.c['name']}: board calibration saw the cup at only {len(pts)} squares (need 5)")

        def fit(P):
            def res(p):
                cx, cy, psi, tool = p; o = []
                for f, m in P:
                    a = math.atan2(f[1], f[0]) + math.radians(psi); r = float(np.hypot(*f)) + tool
                    o += [cx + r * math.cos(a) - m[0], cy + r * math.sin(a) - m[1]]
                return np.array(o)
            sol = so.least_squares(res, [arm.c["axis"][0], arm.c["axis"][1], arm.c["yaw"], arm.c["tool"]])
            r = sol.fun.reshape(-1, 2); return sol, np.hypot(r[:, 0], r[:, 1])
        sol, err = fit(pts)
        while len(pts) > 5 and err.max() > 3.0:                  # drop wrong detections
            pts.pop(int(err.argmax())); sol, err = fit(pts)
        rms = float(np.sqrt(np.mean(err ** 2)))
        self.log("board_fit_points", arm=arm.c["name"], point_errors_mm=[round(float(e), 2) for e in err])
        if rms > 2.0 or not (50 < sol.x[3] < 80):
            raise SafetyFault(f"{arm.c['name']}: board calibration rejected (rms {rms:.2f} mm, tool {sol.x[3]:.1f} mm); stored calibration kept")
        old = {k: arm.c[k] for k in ("axis", "yaw", "tool")}
        arm.c.update({"axis": [float(sol.x[0]), float(sol.x[1])], "yaw": float(sol.x[2]), "tool": float(sol.x[3]),
                      "board_fit_rms_mm": rms, "board_fit_points": len(pts), "view_wrist_deg": view})
        self.cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"), "arm": arm.c["name"], "method": "board_fit",
                                                   "old": old, "new": {k: arm.c[k] for k in ("axis", "yaw", "tool")}, "rms_mm": rms, "points": len(pts)})
        up = getattr(self, "_uptimes", {}).get(side)
        if up is not None and hasattr(self, "t_uptime_read"):
            self.cfg.setdefault("controller_uptime_at_calibration_s", {})[side] = up + (time.time() - self.t_uptime_read)
            self.cfg.setdefault("calibration_epoch_by_arm", {})[side] = time.time()
        CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        self.log("board_calibrated", arm=arm.c["name"], points=len(pts), rms_mm=round(rms, 2), axis=[round(v, 1) for v in arm.c["axis"]],
                 yaw=round(arm.c["yaw"], 2), tool=round(arm.c["tool"], 1), max_point_error_mm=round(float(err.max()), 2)
                 )

    # ---------- reach check (one-Dobot board) ----------
    def reach_check(self, side):
        """EMPTY board: the cup visits every square at the lowest pick height (a pawn's top, so it stays well above the
        empty board) and the camera checks it is over the square. Per square: reached or the limit that stops it, joint
        angles J1-J3 read back from the arm, cup distance from the base axis, camera error. Saved in the run folder
        (reach_check_<arm>.json) and as config "reach_check"; nothing else in the calibration changes."""
        arm = self.arms[side]; name = arm.c["name"]; tz = self.travel_z(arm); hz = arm.home["z_mm"]
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]])
        top = min(self.tops.values()) if self.tops else float(self.cfg["cube_top_mm"])
        pz = self.pick_z_for(top)[0]; H = pz + float(self.cfg["cup_height_offset_mm"])
        order = [chess.square(f if r % 2 == 0 else 7 - f, r) for r in range(8) for f in range(8)]     # rank by rank, snake
        only = [q.strip() for q in (getattr(getattr(self, "args", None), "reach_squares", "") or "").split(",") if q.strip()]
        if only:                                       # only these squares (e.g. the empty middle with pieces set up)
            order = [chess.parse_square(q) for q in only]
        view = float(arm.c.get("view_wrist_deg") or 0.0)
        self.show(title=f"Reach check {name}: every square, cup {top:.0f} mm above the empty board", banner="ROBOT MOVING - hands off the board")
        rows, cur = [], home
        self.program(side, self.vertical(hz, tz), execute=True, name="rc_up")
        if view:
            self.program(side, [{"type": "wrist", "dj4": view}], execute=True, name="rc_wrist")
        try:
            for q in order:
                x, y = square_xy(q); f = arm.b2f(x, y); n = chess.square_name(q)
                row = {"square": n, "cup_radius_mm": round(float(np.hypot(x - arm.c["axis"][0], y - arm.c["axis"][1])), 1),
                       "flange_radius_mm": round(float(np.hypot(*f)), 1)}
                ok, why = arm.reachable(x, y)
                if not ok:
                    row.update(reached=False, limit=why); rows.append(row); self.log("reach_square", **row); continue
                try:
                    self.program(side, self.lateral(cur, f), execute=True, name=f"rc_{n}_over", fast=True); cur = f
                    self.program(side, self.vertical(tz, pz) + [{"type": "wait", "s": 0.4}], execute=True, z_floor=pz - 0.5,
                                 name=f"rc_{n}_down")
                except SafetyFault as exc:
                    row.update(reached=False, limit=str(exc)[:160]); rows.append(row); self.log("reach_square", **row)
                    continue
                sp = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name=f"rc_{n}_pose")["start_pose"]
                fr = self.vision.grab(); cup = self.vision.cup(fr, self.vision.project(*arm.f2b(*f), H), gate_px=70)
                cv2.imwrite(str(self.run_dir / "snapshots" / f"reach_{n}.jpg"), cv2.resize(fr, (1296, 972)))
                seen_xy = None if cup is None else self.vision.ray(cup, H)
                err = None if cup is None else round(float(np.hypot(*(seen_xy - np.array([x, y])))), 1)
                row.update(reached=True, j1_deg=round(float(sp["j1_deg"]), 2), j2_deg=round(float(sp["j2_deg"]), 2),
                           j3_deg=round(float(sp["j3_deg"]), 2), z_mm=round(float(sp["z_mm"]), 1), camera_error_mm=err,
                           flange_xy=[round(float(sp["x_mm"]), 2), round(float(sp["y_mm"]), 2)],
                           cup_seen_xy_mm=None if seen_xy is None else [round(float(v), 2) for v in seen_xy])
                rows.append(row); self.log("reach_square", **row)
                self.program(side, self.vertical(pz, tz), execute=True, z_floor=pz - 0.5, name=f"rc_{n}_up")
        finally:
            back = [{"type": "wrist", "dj4": -view}] if view else []
            self.program(side, back + self.lateral(cur, home) + self.vertical(tz, hz), execute=True, z_floor=hz, name="rc_home", fast=True)
        self.refit_from_reach(side, rows)
        reached = [r["square"] for r in rows if r.get("reached")]; missed = [r for r in rows if not r.get("reached")]
        errs = [r["camera_error_mm"] for r in rows if r.get("camera_error_mm") is not None]
        (self.run_dir / f"reach_check_{name}.json").write_text(json.dumps(rows, indent=1))
        self.cfg["reach_check"] = {"time": datetime.now().isoformat(timespec="seconds"), "arm": name, "reached": len(reached),
                                   "missed": {r["square"]: r["limit"] for r in missed},
                                   "camera_error_mm_max": max(errs) if errs else None}
        CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        print(f"\nReach check {name}: {len(reached)}/64 squares reached at pick height"
              + (f"; camera error mean {np.mean(errs):.1f} mm, max {max(errs):.1f} mm" if errs else ""), flush=True)
        print("  square  cup r mm   J1     J2     J3   cam err", flush=True)
        for r in rows:
            if r.get("reached"):
                print(f"  {r['square']:4s}   {r['cup_radius_mm']:6.1f}  {r['j1_deg']:6.1f} {r['j2_deg']:6.1f} {r['j3_deg']:6.1f}   "
                      f"{'-' if r['camera_error_mm'] is None else r['camera_error_mm']}", flush=True)
            else:
                print(f"  {r['square']:4s}   {r['cup_radius_mm']:6.1f}   NOT reached: {r['limit']}", flush=True)
        self.log("reach_check_done", arm=name, reached=len(reached), missed=[r["square"] for r in missed])
        return rows

    def refit_from_reach(self, side, rows, max_rms_mm=2.0):
        """Whole-board calibration from the reach check: base axis, yaw and cup offset fitted to where the camera saw
        the cup over every square (flange position read back from the arm), as calibrate_board does with 10 squares.
        Saved only when it fits clearly better than the current calibration."""
        arm = self.arms[side]; name = arm.c["name"]
        P = [(np.array(r["flange_xy"], float), np.array(r["cup_seen_xy_mm"], float)) for r in rows
             if r.get("reached") and r.get("cup_seen_xy_mm") and r.get("flange_xy")]
        if len(P) < 6:
            print(f"  {name}: cup seen at only {len(P)} squares - calibration not refitted", flush=True); return None

        def resid(p, pts):
            cx, cy, psi, tool = p; o = []
            for f, m in pts:
                a = math.atan2(f[1], f[0]) + math.radians(psi); r = float(np.hypot(*f)) + tool
                o += [cx + r * math.cos(a) - m[0], cy + r * math.sin(a) - m[1]]
            return np.array(o)
        tool = float(arm.c["tool"]) if 50.0 < float(arm.c["tool"]) < 75.0 else 60.0    # the cup offset is fixed hardware
        p0 = [arm.c["axis"][0], arm.c["axis"][1], arm.c["yaw"], tool]
        e0 = np.hypot(*resid(p0, P).reshape(-1, 2).T)

        def r3(q, pts):                                          # base position + turn only, robust to wrong detections
            return resid([q[0], q[1], q[2], tool], pts)
        pts = list(P)
        sol = so.least_squares(r3, p0[:3], args=(pts,), loss="soft_l1", f_scale=3.0)
        err = np.hypot(*r3(sol.x, pts).reshape(-1, 2).T)
        keep = err <= max(4.0, 2.5 * float(np.median(err)))       # drop wrong cup detections, refit on the rest
        pts = [q for q, k in zip(pts, keep) if k]
        sol = so.least_squares(r3, sol.x, args=(pts,)); err = np.hypot(*r3(sol.x, pts).reshape(-1, 2).T)
        sol.x = np.array([*sol.x, tool])
        rms0, rms = float(np.sqrt(np.mean(e0 ** 2))), float(np.sqrt(np.mean(err ** 2)))
        self.log("reach_refit", arm=name, points=len(pts), rms_before_mm=round(rms0, 2), rms_after_mm=round(rms, 2),
                 axis=[round(float(v), 1) for v in sol.x[:2]], yaw=round(float(sol.x[2]), 2), tool=round(float(sol.x[3]), 1))
        print(f"  {name}: whole-board fit from {len(pts)} squares: error {rms0:.1f} mm -> {rms:.1f} mm "
              f"(axis {sol.x[0]:.1f}, {sol.x[1]:.1f}; yaw {sol.x[2]:.2f}; cup offset {sol.x[3]:.1f} mm)", flush=True)
        if rms <= max_rms_mm and rms < rms0 and len(pts) >= 6:
            old = {k: arm.c[k] for k in ("axis", "yaw", "tool")}
            arm.c.update({"axis": [float(sol.x[0]), float(sol.x[1])], "yaw": float(sol.x[2]), "tool": float(sol.x[3]),
                          "board_fit_rms_mm": rms, "board_fit_points": len(pts)})
            self.cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"), "arm": name,
                                                       "method": "reach_check_fit", "old": old, "rms_mm": rms, "points": len(pts)})
            CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
            print(f"  {name}: calibration saved from the whole-board fit", flush=True)
            return sol.x
        print(f"  {name}: whole-board fit not used (rms {rms:.1f} mm)", flush=True)
        return None

    def calibration_runs(self, a, stale, ups):
        """Set-up, hand-taught calibration, pick test, reach check: runs that use the arms and camera without a game."""
        if getattr(a, "setup", False):
            self.venue_setup(stale, ups); return
        self.correct_camera()
        if getattr(a, "teach", None) or getattr(a, "pick_test", None):
            side = self.cfg.get("single_arm") or getattr(a, "pick_side", None) or "right"
            if a.teach:
                self.teach_calibration(side, [q.strip() for q in a.teach.split(",") if q.strip()], ups)
            if a.pick_test:
                if input("Pick test: the start position must be on the board; the arm moves pieces and puts them back. "
                         "Type GO and press Enter: ").strip().upper() != "GO":
                    self.log("stopped_by_operator"); return
                self.pick_test(side, [tuple(x.strip() for x in pr.split(":")) for pr in a.pick_test.split(",") if ":" in pr])
            return
        if getattr(a, "reach_check", False):
            if input("Reach check: the board must be EMPTY - the cup visits every square, about 3 cm above it. "
                     "Type GO and press Enter: ").strip().upper() != "GO":
                self.log("stopped_by_operator"); return
            for side in [s for s in ("right", "left") if s not in self.disabled]:
                if side in stale or a.recalibrate:
                    self.recalibrate(side, ups[side], rebooted=True)
                if a.calibrate_board:                       # fine-tune over the squares first (empty board: safe)
                    try:
                        self.calibrate_board(side)
                    except SafetyFault as exc:
                        print(f"  fine-tune over the squares skipped ({exc}); the calibration turn is used", flush=True)
                self.reach_check(side)
            return

    # ---------- hand-taught calibration + pick test (any camera angle) ----------
    def teach_calibration(self, side, squares, ups):
        """The operator holds the unlock button on the Dobot's forearm, puts the cup on the centre of each square (on
        the piece standing there, or just above an empty square) and lets go; the arm's own position is read each
        time. Base axis and yaw (and the cup offset with 4+ squares) are fitted to the square centres - no camera
        needed (2026-11-27 small board: from the side camera the servo box hides the cup, the camera turn was 36 mm
        off). Saved in the board's file."""
        arm = self.arms[side]; name = arm.c["name"]; pts = []; last = None
        def pose():
            return self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="teach_read")["start_pose"]
        prev = pose()
        for n in squares:
            print(f"TEACH {n}: hold the unlock button on {name}'s forearm, put the CUP centred on {n} (on the piece top, or just "
                  "above the empty square), let go and keep hands off for 2 s - it is taken automatically", flush=True)
            self.show(banner=f"TEACH: cup on {n}, then hands off", banner_color=(0, 140, 255))
            t_end = time.time() + 180.0; still_since = None; last = prev
            while True:                                  # moved >= 15 mm from the last point, then still for 2 s
                sp = pose(); xy = np.array([sp["x_mm"], sp["y_mm"], sp["z_mm"]], float)
                moved = float(np.linalg.norm(xy[:2] - np.array([prev["x_mm"], prev["y_mm"]])))
                step = float(np.linalg.norm(xy - np.array([last["x_mm"], last["y_mm"], last["z_mm"]]))); last = sp
                if moved >= 15.0 and step < 0.7:
                    still_since = still_since or time.time()
                    if time.time() - still_since >= 2.0:
                        break
                else:
                    still_since = None
                if time.time() > t_end:
                    raise SafetyFault(f"teach {n}: the arm was not moved to the square within 3 minutes")
                time.sleep(0.3)
            prev = sp; print(f"  {n}: taken (flange {sp['x_mm']:.1f}, {sp['y_mm']:.1f}, z {sp['z_mm']:.1f})", flush=True)
            f = np.array([float(sp["x_mm"]), float(sp["y_mm"])]); last = (f, float(sp["z_mm"]))
            pts.append((f, np.array(square_xy(chess.parse_square(n)), float)))
            self.log("teach_point", arm=name, square=n, flange_xy=[round(v, 2) for v in f.tolist()], z_mm=round(float(sp["z_mm"]), 1),
                     j=[round(float(sp[k]), 2) for k in ("j1_deg", "j2_deg", "j3_deg")])

        def resid(q, tool):
            o = []
            for f, m in pts:
                a = math.atan2(f[1], f[0]) + math.radians(q[2]); r = float(np.hypot(*f)) + tool
                o += [q[0] + r * math.cos(a) - m[0], q[1] + r * math.sin(a) - m[1]]
            return np.array(o)
        tool0 = float(arm.c["tool"]) if 50.0 < float(arm.c["tool"]) < 75.0 else 60.0
        q0 = [arm.c["axis"][0], arm.c["axis"][1], arm.c["yaw"]]
        sol = so.least_squares(lambda q: resid(q, tool0), q0); tool = tool0
        if len(pts) >= 4:
            sol4 = so.least_squares(lambda q: resid(q[:3], q[3]), [*sol.x, tool0])
            if 50.0 < sol4.x[3] < 75.0:
                sol = so.least_squares(lambda q: resid(q, sol4.x[3]), sol4.x[:3]); tool = float(sol4.x[3])
        err = np.hypot(*resid(sol.x, tool).reshape(-1, 2).T); rms = float(np.sqrt(np.mean(err ** 2)))
        old = {k: arm.c[k] for k in ("axis", "yaw", "tool")}
        print(f"  {name}: taught at {len(pts)} squares - base axis ({sol.x[0]:.1f}, {sol.x[1]:.1f}) mm, yaw {sol.x[2]:.2f} deg, "
              f"cup offset {tool:.1f} mm, fit error {rms:.1f} mm (per square {np.round(err, 1).tolist()})", flush=True)
        self.log("teach_fit", arm=name, axis=[round(float(v), 2) for v in sol.x[:2]], yaw=round(float(sol.x[2]), 3), tool=round(tool, 2),
                 rms_mm=round(rms, 2), errors=[round(float(e), 2) for e in err], old=old)
        if rms <= 4.0:
            arm.c.update({"axis": [float(sol.x[0]), float(sol.x[1])], "yaw": float(sol.x[2]), "tool": tool, "board_fit_rms_mm": rms,
                          "board_fit_points": len(pts)})
            now = time.time()
            self.cfg.setdefault("controller_uptime_at_calibration_s", {})[side] = float(ups[side]) + (now - self.t_uptime_read)
            self.cfg.setdefault("calibration_epoch_by_arm", {})[side] = now
            self.cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"), "arm": name,
                                                       "method": "hand_taught", "old": old, "new": {k: arm.c[k] for k in ("axis", "yaw", "tool")},
                                                       "rms_mm": rms, "squares": list(squares)})
            CFG_PATH.write_text(json.dumps(self.cfg, indent=2)); print(f"  {name}: calibration saved", flush=True)
        else:
            print(f"  {name}: NOT saved (fit error {rms:.1f} mm > 4 mm - a cup was not centred; teach again)", flush=True)
        # back home: straight up from the last taught point, across, down to the parked height
        f, z = last; tz = self.travel_z(arm); home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        up = max(tz, z)
        self.program(side, self.vertical(z, up) + self.lateral(f, home) + self.vertical(up, hz), execute=True,
                     z_floor=min(z, hz) - 0.5, name="teach_home", fast=True)
        return rms

    def pick_test(self, side, pairs):
        """Start position on the board: each piece goes to an empty square and back (pick, carry, place, camera
        check), e.g. e1:e3 g1:f3 d2:d4. A missed pick is reported and the next pair tried."""
        tags = start_tags(); ok = 0
        for pr in pairs:
            a, b, once = pr[0], pr[1], len(pr) > 2 and pr[2] == "once"      # e.g. d1:d4:once = only there, not back
            sa, sb = chess.parse_square(a), chess.parse_square(b); tag = tags.get(sa)
            if tag is None:
                print(f"  {a}: no piece there in the start position - skipped", flush=True); continue
            for src, dst in (((sa, sb),) if once else ((sa, sb), (sb, sa))):
                pc = chess.Board().piece_at(sa) or chess.Piece(chess.QUEEN, chess.WHITE)
                if not self.can(side, src, pc) or not self.can(side, dst, pc):
                    print(f"  {chess.square_name(src)}->{chess.square_name(dst)}: out of reach for the arm - skipped", flush=True)
                    break
                try:
                    self._before = self.top_or_none() if hasattr(self, "top_or_none") else None
                    self.transfer(side, square_xy(src), square_xy(dst), tag, f"pt_{chess.square_name(src)}{chess.square_name(dst)}")
                    ok += 1; print(f"  {chess.square_name(src)} -> {chess.square_name(dst)}: done", flush=True)
                except SafetyFault as exc:
                    print(f"  {chess.square_name(src)} -> {chess.square_name(dst)}: FAILED - {exc}", flush=True)
                    self.log("pick_test_failed", move=f"{chess.square_name(src)}{chess.square_name(dst)}", reason=str(exc)); break
        self.log("pick_test_done", transfers_ok=ok)
        print(f"Pick test: {ok} transfers done", flush=True)

    # ---------- venue set-up ----------
    BASE_DIST_MM = (295.0, 309.0)      # base axis distance from the board centre: all 64 squares, >= 7 shared (sim)
    BASE_LATERAL_MM = 15.0

    def coverage(self):
        """{'right': set, 'left': set, 'shared': set, 'unreachable': set} of squares for the current calibration."""
        r = {s: {q for q in chess.SQUARES if self.can(s, q)} for s in ("right", "left")}
        return {**r, "shared": r["right"] & r["left"], "unreachable": set(chess.SQUARES) - r["right"] - r["left"]}

    def placement_advice(self):
        """Lines telling the operator how to move a Dobot base so both arms cover the board with hand-over squares."""
        out = []
        if self.cfg.get("single_arm"):                   # one Dobot: the reach check reports what it covers
            return out
        for side in ("right", "left"):
            ax = self.arms[side].c["axis"]; name = self.arms[side].c["name"]
            dist = -ax[1] if side == "right" else ax[1]; lo, hi = self.BASE_DIST_MM
            if dist < lo:
                out.append(f"{name}: base is {dist - 4 * SQUARE_MM:.0f} mm from the board edge - move it {lo + 7 - dist:.0f} mm AWAY from the board")
            elif dist > hi:
                out.append(f"{name}: base is {dist - 4 * SQUARE_MM:.0f} mm from the board edge - move it {dist - (hi - 7):.0f} mm CLOSER to the board")
            if abs(ax[0]) > self.BASE_LATERAL_MM:
                toward = "h-file" if ax[0] < 0 else "a-file"
                out.append(f"{name}: base is {abs(ax[0]):.0f} mm off the board centre line - slide it {abs(ax[0]):.0f} mm toward the {toward} side")
        return out

    def light_report(self, frame, squares=None):
        """Median grey of the light and dark squares of the board (warp at board level) and a verdict. `squares`:
        only these (e.g. the empty ones during a game - pieces would change the median)."""
        from .piece_vision import BoardCamera
        intr = json.loads((REPO / self.cfg["intrinsics_path"]).read_text())
        bc = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], self.vision.T, (frame.shape[1], frame.shape[0]),
                         tuple(intr.get("resolution_wh", (2592, 1944))))
        w = cv2.cvtColor(bc.warp(frame), cv2.COLOR_BGR2GRAY).astype(float); P, m = 64, 32; light, dark = [], []
        for f in range(8):
            for r in range(8):
                if squares is not None and chess.square(f, r) not in squares:
                    continue
                c = w[m + (7 - r) * P + 16:m + (8 - r) * P - 16, m + f * P + 16:m + (f + 1) * P - 16]
                from .board_registration import is_dark
                (dark if is_dark(f, r) else light).append(float(np.median(c)))
        if not light or not dark:
            return {"light": 0.0, "dark": 0.0, "verdict": "no empty squares to measure"}
        L, D = float(np.median(light)), float(np.median(dark))
        if L < 60:
            verdict = "TOO DARK: more light on the board"
        elif L > 235:
            verdict = "TOO BRIGHT / glare: less direct light"
        elif L - D < 40:
            verdict = "LOW CONTRAST: avoid glare and shadows on the board"
        else:
            verdict = "OK"
        return {"light": L, "dark": D, "verdict": verdict}

    LIGHT_TARGET = 90.0                # light squares, grey 0-255, as in the training images (lab, 10 ms exposure)
    LIGHT_OK = (70.0, 115.0)

    def set_exposure(self, us):
        """Exposure of the running camera (Hikrobot MVS); True when the camera accepted it."""
        handle = getattr(getattr(self.cam, "cap", None), "_cam", None)
        if handle is None:
            return False
        try:
            return handle.MV_CC_SetFloatValue("ExposureTime", float(us)) == 0
        except Exception:
            return False

    def adjust_exposure(self):
        """Bring the board to the brightness the classifier was trained on (venue light differs from the lab)."""
        us = float(self.cfg.get("camera_exposure_us", 10000.0))
        light = self.light_report(self.vision.grab())
        for _ in range(4):
            if self.LIGHT_OK[0] <= light["light"] <= self.LIGHT_OK[1] or light["light"] < 1:
                break
            new = float(np.clip(us * self.LIGHT_TARGET / light["light"], 1000.0, 60000.0))
            if abs(new - us) < 100 or not self.set_exposure(new):
                break
            us = new; time.sleep(1.0); light = self.light_report(self.vision.grab())
        if us != float(self.cfg.get("camera_exposure_us", 10000.0)):
            self.cfg["camera_exposure_us"] = round(us); self.log("exposure_set", exposure_us=round(us), light=round(light["light"]))
        return us, light

    def venue_setup(self, stale, ups):
        """Camera registration on the empty board, robot calibration, coverage report (run once after setting up)."""
        def ask(text):
            print("\n" + text, flush=True)
            self.show(title="SET-UP", lines=[text[:58]])
            return input("Press Enter (or type q to stop): ").strip().lower()

        print("=== Chess robot set-up ===", flush=True)
        a1 = ask("1/4  Take ALL pieces off the board (empty board). Make the 4 markers 40-43 visible, hands away.\n"
                 "     (only a Dobot base was moved and the camera was not touched? type s to skip this step)")
        if a1 == "q":
            return
        if a1 == "s":
            self.correct_camera()                          # the saved camera pose, checked on the board as at every start
            return self.venue_setup_robots(ups)
        while True:
            try:
                rep = self.correct_camera(full_pose=True)
                break
            except SafetyFault as exc:
                print(f"Camera check failed: {exc}", flush=True)
                if ask("Fix it (markers visible, board empty, nothing over the board), then try again.") == "q":
                    return
        print(f"Camera registered on the board: {rep.get('mode')}, {rep.get('corners')} corners, fit {rep.get('rms_mm')} mm, "
              f"changed {rep.get('change_mm')} mm", flush=True)
        if rep.get("mode") != "full pose":
            print("  (not all of the board was visible: for a re-mounted camera run the set-up with the board EMPTY)", flush=True)
        self.warn_camera_over_arm()
        from .board_registration import ANCHOR_IDS, detect_anchors
        fr = self.vision.grab(); seen = detect_anchors(fr, self.vision.det)
        geo = self.cam.geometry; anchors = {str(k): v for k, v in (self.cfg.get("board_anchors_mm") or {}).items()}
        for tag, uv in seen.items():
            if tag in ANCHOR_IDS:              # every table marker seen is measured (2026-11-27: new ones were skipped)
                anchors[str(tag)] = [round(float(v), 2) for v in geo.ray(uv, 0.0)]
        missing = sorted(set(anchors) - {str(t) for t in seen})
        if str(rep.get("first_estimate", "")).startswith("empty board") and missing:
            # a new place: markers not seen now are not where they were - forget them (a game then checks the camera
            # on the board alone until the set-up has measured them)
            anchors = {k: v for k, v in anchors.items() if k not in missing}
            print(f"  markers {missing} not seen at the new place: forgotten (put tags 40-43 down and run the set-up "
                  "again to use them)", flush=True); missing = []
        self.cfg.setdefault("history", []).append({
            "time": datetime.now().isoformat(timespec="seconds"), "method": "venue_setup_camera",
            "old_camera_T_board": self.cfg["camera_T_board"], "old_board_anchors_mm": self.cfg.get("board_anchors_mm"),
            "registration": {k: v for k, v in rep.items()}})
        self.cfg["camera_T_board"] = np.asarray(self.vision.T).tolist(); self.cfg["board_anchors_mm"] = anchors
        CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        print(f"Saved the camera pose and the positions of markers {sorted(str(t) for t in seen)}"
              + (f" (not seen, kept as before: {missing})" if missing else ""), flush=True)
        us, light = self.adjust_exposure()
        CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        print(f"Lighting: light squares {light['light']:.0f}, dark squares {light['dark']:.0f} (grey 0-255, target ~{self.LIGHT_TARGET:.0f}) "
              f"at exposure {us / 1000:.1f} ms: {light['verdict']}", flush=True)
        if not self.LIGHT_OK[0] <= light["light"] <= self.LIGHT_OK[1]:
            print("  The light could not be matched to the training images: avoid direct spotlights / glare on the board; the "
                  "camera may misread pieces - record a few positions (-Collect) and run venue-train", flush=True)
        if ask("2/4  Put all 32 pieces on their start squares (White on the COM6 side). Hands away.") == "q":
            return
        self.orient_by_pieces()
        self.report_marker_corners()
        self.tune_exposure_by_pieces()
        return self.venue_setup_robots(ups)

    EXPOSURE_FACTORS = (0.8, 1.0, 1.3, 1.6, 2.0, 2.4, 2.8, 3.4)

    def tune_exposure_by_pieces(self):
        """Set-up with the start position on the board: the exposure at which the classifier reads all 64 squares most
        surely is kept (camera_exposure_us). 2026-11-27, new board: matching the light squares to the training images
        (7.8 ms) left black pieces on its very dark squares unread; 15-26 ms read all 64, 18 ms most surely."""
        if not hasattr(self, "probs"):
            return
        from .piece_vision import label_vector, occupancy
        exp = label_vector(occupancy(chess.Board())); base = float(self.cfg.get("camera_exposure_us", 10000.0))
        best, tried = None, []
        for f in self.EXPOSURE_FACTORS:
            us = float(np.clip(base * f, 3000.0, 60000.0))
            if not self.set_exposure(us):
                continue
            time.sleep(0.8); pt = self.probs(2)[np.arange(64), exp]
            wrong, weakest = int((pt < 0.5).sum()), float(pt.min()); tried.append([round(us), wrong, round(weakest, 3)])
            if best is None or (wrong, -weakest) < best[0]:
                best = ((wrong, -weakest), us)
        if best is None:
            return
        cur = next((t for t in tried if abs(t[0] - base) < 1.0), None)
        if cur is not None and best[0][0] > cur[1] - 2:      # a clear gain only (one square = noise / a hand)
            # no exposure reads more squares right than the current one: a piece really is misplaced (2026-11-29: the
            # knight left on f3 moved the tested 6.7 ms to 13.4 ms) - keep the current exposure, change nothing
            self.set_exposure(base); time.sleep(0.8)
            self.log("exposure_by_pieces", tried=tried, chosen=round(base), note="kept: no exposure reads better")
            print(f"  Exposure kept at {base / 1000:.1f} ms (no other exposure reads the board better)", flush=True)
            return
        us = best[1]; self.set_exposure(us); time.sleep(0.8)
        self.cfg["camera_exposure_us"] = round(us); CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        self.log("exposure_by_pieces", tried=tried, chosen=round(us))
        print(f"  Exposure {us / 1000:.1f} ms: the camera reads the start position with {best[0][0]} wrong squares "
              f"(weakest {-best[0][1]:.2f}); tried {[(t[0] // 100 / 10, t[1]) for t in tried]}", flush=True)

    CAMERA_OVER_ARM_MM = 180.0

    def remeasure_markers(self, frame, cam):
        """After the camera was fixed on the board itself: put the table markers seen at their measured places (they or
        the board may have been moved), so the next start trusts them again."""
        from .board_registration import ANCHOR_IDS, detect_anchors
        seen = detect_anchors(frame, self.vision.det); anchors = dict(self.cfg.get("board_anchors_mm") or {})
        for tag, uv in seen.items():
            if tag in ANCHOR_IDS:
                anchors[str(tag)] = [round(float(v), 2) for v in cam.ray(uv, 0.0)]
        self.cfg["board_anchors_mm"] = anchors; self.log("markers_remeasured", markers=sorted(str(t) for t in seen))

    def warn_camera_over_arm(self):
        """A camera straight above a Dobot sees its suction box on top of the cup and cannot steer the picks or calibrate
        the arm (2026-11-27: camera 2 cm from above COM6 -> picks missed / landed off-square; this morning, 45 cm beside
        the a-file at 1.3 m, every pick worked). Says so at set-up."""
        T = np.asarray(self.vision.T, float); c = -T[:3, :3].T @ T[:3, 3] * 1000.0
        for side, arm in self.arms.items():
            d = float(np.hypot(c[0] - arm.c["axis"][0], c[1] - arm.c["axis"][1]))
            if d < self.CAMERA_OVER_ARM_MM:
                print(f"  WARNING: the camera is almost straight above {arm.c['name']} ({d:.0f} mm): it cannot see that arm's "
                      "suction cup. Put the camera BESIDE the board (a- or h-file side, ~45 cm out, ~1.3 m high), then run "
                      "the set-up again", flush=True)
                self.log("camera_over_arm", arm=arm.c["name"], distance_mm=round(d), camera_mm=[round(v) for v in c])

    MARKER_CORNER = {"40": "h8", "41": "a8", "42": "a1", "43": "h1"}

    def report_marker_corners(self):
        """Set-up: which board corner each measured table marker lies at (after White's end is known). All of them one
        corner round = the board lies a quarter turn off against the robots."""
        anchors = self.cfg.get("board_anchors_mm") or {}
        off = []
        for k, (x, y) in sorted(anchors.items()):
            corner = ("a" if x < 0 else "h") + ("1" if y < 0 else "8"); want = self.MARKER_CORNER.get(k)
            print(f"  marker {k} lies next to {corner}" + ("" if corner == want else f" (planned {want}: fine, it was measured)"), flush=True)
            off.append(corner != want)
        self.log("marker_corners", markers={k: [round(v[0]), round(v[1])] for k, v in anchors.items()})
        if anchors and all(off) and len(anchors) >= 3:
            print("  NOTE: every marker is one corner round from the plan - if you laid them out by the robots, the board "
                  "lies a quarter turn off (stand behind COM6: the right-hand corner square must be light)", flush=True)

    def orient_by_pieces(self):
        """Set-up with the start position on the board: the white pieces (next to COM6) show which end is rank 1, so
        the camera may look at the board from any side (the board alone cannot tell its two ends apart). When they
        stand at the far end the stored board frame is turned 180 degrees."""
        if not hasattr(self, "probs"):
            return
        from .piece_vision import CLS
        w = self.probs(4)[:, CLS["white"]]
        def band(qs): return float(sum(w[q] for q in qs))
        near = band([q for q in chess.SQUARES if chess.square_rank(q) <= 1]); far = band([q for q in chess.SQUARES if chess.square_rank(q) >= 6])
        side = max(band([q for q in chess.SQUARES if chess.square_file(q) <= 1]), band([q for q in chess.SQUARES if chess.square_file(q) >= 6]))
        self.log("orient_by_pieces", white_near=round(near, 1), white_far=round(far, 1), white_side=round(side, 1))
        if near >= far and near >= side:
            return
        if side > max(near, far):
            raise SafetyFault("the white pieces stand along the a- or h-file: the board lies a quarter turn off - turn the "
                              "board 90 degrees (light square in the right-hand corner of each robot's side) and run the set-up again")
        F = np.diag([-1.0, -1.0, 1.0, 1.0])                     # the far end is rank 1: board frame turned 180 degrees
        T = np.asarray(self.vision.T) @ F
        self.vision.T = T; self.cam.geometry.T = T
        self.cfg["camera_T_board"] = T.tolist()
        self.cfg["board_anchors_mm"] = {k: [-v[0], -v[1]] for k, v in (self.cfg.get("board_anchors_mm") or {}).items()}
        CFG_PATH.write_text(json.dumps(self.cfg, indent=2))
        print("  White is at the other end of the board in the camera picture: board frame turned round (camera any way up is fine)", flush=True)

    def venue_setup_robots(self, ups):
        """Set-up steps 3-4: both arms calibrated against the camera, coverage report, start position read."""
        if input("3/4  Both arms will now move (calibration, about 2 minutes). Type GO and press Enter: ").strip().upper() != "GO":
            return
        only = self.cfg.get("setup_only_arm")       # "left": re-measure COM5 alone, COM6 kept (ROSCon 4 Dec)
        for side in [s for s in ("right", "left") if s not in self.disabled and (not only or s == only)]:
            self.show(title=f"Calibrating {self.arms[side].c['name']} (camera sweep)")
            try:
                self.recalibrate(side, ups[side], rebooted=True, max_move_mm=self.cfg.get("setup_max_move_mm"))
            except SafetyFault as exc:
                if side == "right":
                    raise                                   # the robot's own arm (White) is required
                print(f"  {self.arms[side].c['name']} NOT calibrated: {exc}\n  -> the camera must see its parked suction cup "
                      "(move the camera / arm), then run the set-up again. Continuing with COM6.", flush=True)
                self.disabled = set(self.disabled) | {side}; self.log("setup_arm_failed", arm=self.arms[side].c["name"], reason=str(exc))
        for side in [s for s in ("right", "left") if s not in self.disabled and (not only or s == only)]:
            try:
                self.calibrate_board(side)
            except SafetyFault as exc:      # only a refinement: the J1 sweep calibration stands (2026-11-27: cup hidden)
                print(f"  {self.arms[side].c['name']}: fine-tune over the squares skipped ({exc}); the calibration turn is "
                      "used", flush=True)
                self.log("board_cal_skipped", arm=self.arms[side].c["name"], reason=str(exc))
        cov = self.coverage()
        print("\n4/4  Result", flush=True)
        for side in [s for s in ("right", "left") if s not in self.disabled]:
            a = self.arms[side].c; dist = -a["axis"][1] if side == "right" else a["axis"][1]
            print(f"  {a['name']}: base {dist - 4 * SQUARE_MM:.0f} mm from the board edge, {a['axis'][0]:+.0f} mm sideways; "
                  f"reaches {len(cov[side])} squares; board fit {a.get('board_fit_rms_mm', 0):.1f} mm", flush=True)
        print(f"  shared squares (hand-over): {len(cov['shared'])}; unreachable: {len(cov['unreachable'])} "
              f"{' '.join(sorted(chess.square_name(q) for q in cov['unreachable']))}", flush=True)
        advice = self.placement_advice()
        for line in advice:
            print("  MOVE: " + line, flush=True)
        if self.cfg.get("single_arm"):
            print("  One Dobot: next, with the board EMPTY, the reach check (every square at pick height):", flush=True)
            print("     powershell -ExecutionPolicy Bypass -File .\\run-chess.ps1 reach-check -Board small", flush=True)
        elif advice or cov["unreachable"] or not cov["shared"]:
            print("  -> move the base(s) as above (the 12 V can stay on), then run the set-up again.", flush=True)
        else:
            print("  Placement OK.", flush=True)
        if hasattr(self, "probs"):
            errors, _ = self.check(chess.Board(), start_tags(), "setup_start")
            if errors:
                print(f"  Camera reads the start position: {len(errors)} squares wrong ({', '.join(e.split(':')[0] for e in errors[:10])}): "
                      "record a few positions with  play -Guide -Collect  and retrain (venue-train)", flush=True)
            else:
                print("  Camera reads the start position: OK (all 64 squares)", flush=True)
        self.log("setup_done", coverage={k: len(v) for k, v in cov.items()}, advice=advice)
        print("\nSet-up finished. Start a game with:   .\\run-chess.ps1 play -Guide -NewGame", flush=True)

    # ---------- two-finger gripper bench test (no arm motion) ----------
    def gripper_test(self):
        print("Gripper test: each arm opens, closes, opens and switches the gripper off. The arms do not move.", flush=True)
        if input("Type GO and press Enter to start (anything else = stop): ").strip().upper() != "GO":
            self.log("stopped_by_operator"); return
        for side in ("right", "left"):
            arm = self.arms[side]
            print(f"  {arm.c['name']}: watch the fingers (open -> close -> open)", flush=True)
            res = self.program(side, GRIPPER_TEST_STEPS, execute=True, name="gripper_test")
            self.log("gripper_test_done", arm=arm.c["name"], commands=res.get("gripper_commands", 0))
        print("Gripper test finished. If a gripper closed when it should open, tell the developer (command polarity).", flush=True)

    # ---------- recovery ----------
    def go_home(self, side):
        """Bring one arm home safely from wherever a fault left it: end effector off, up, across, down."""
        arm = self.arms[side]; tz = self.travel_z(arm)
        res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="recover_read")
        p = res["start_pose"]; cur = np.array([p["x_mm"], p["y_mm"]]); z = p["z_mm"]
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        if np.linalg.norm(cur - home) < HOME_TOL_MM and abs(z - hz) < HOME_TOL_MM:
            return
        self.program(side, self.effector.off() + (self.vertical(z, tz) if z < tz else []), execute=True, name="recover_lift", fast=True)
        self.come_home(side, cur, max(z, tz), "recover_home")
        self.log("arm_recovered_home", arm=arm.c["name"], was=[round(float(v), 1) for v in (*cur, z)])

    def check_midgame_reboot(self, only=None):
        """True when an arm restarted during the game and was recalibrated. 2026-11-29 17:13: COM6 restarted mid-game
        (uptime 540 s against 5.5 h): its J1 zero moved 13.6 deg, alarm 73 latched, the recovery drove it to the OLD
        park coordinates and every pick missed. Now: alarm cleared, the arm's present place taken as its park pose (it
        did not move, its angle zero did), camera J1 sweep as at a start after a power cycle."""
        last = getattr(self, "_uptimes", None)
        if not last:
            return False
        sides = [s for s in ((only,) if only else ("right", "left")) if s not in self.disabled and s in last]
        try:
            ups = self.read_uptimes(skip=[s for s in ("right", "left") if s not in sides])
        except Exception as exc:                                   # never stop a move for this check
            self.log("uptime_read_failed", reason=str(exc)); return False
        done = False
        for side, up in ups.items():
            prev = last.get(side); self._uptimes[side] = up
            if prev is None or up >= prev - 5.0:
                continue
            from .guarded_motion import clear_alarms
            name = self.arms[side].c["name"]
            print(f"\n{name} RESTARTED during the game (power or USB glitch): clearing its alarm and re-calibrating it "
                  "with the camera (it turns a little at its park place) - hands off", flush=True)
            self.log("midgame_reboot", arm=name, uptime_s=round(up), before_s=round(prev))
            self.show(title=f"{name} restarted - re-calibrating", banner="ROBOT MOVING - hands off the board",
                      banner_color=(0, 120, 255))
            r = clear_alarms(side, port=PORT[side])
            self.log("alarm_cleared", arm=name, before=r["before"], after=r["after"], pose=r["pose"])
            if r["after"]:
                raise SafetyFault(f"{name} restarted and its alarm {r['after_text']} stays: hold the unlock button on its "
                                  "forearm, move it to its park pose (cup about 12 cm in front of the base), then type C")
            res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose_after_restart")
            self.arms[side].home = res["start_pose"]                 # same place, new angle zero
            self.rebooted = set(getattr(self, "rebooted", set())) | {side}
            self.recalibrate(side, up, rebooted=True)
            print(f"{name} re-calibrated - continuing", flush=True)
            done = True
        return done

    def start_aux_cameras(self):
        """Extra cameras (laptop / phone / USB): shown + recorded only, never waited for. Started after the start-up
        calibration (30 Nov: while they were opening they starved the pole camera - identical sweep photos, COM6 not
        calibrated) in their own thread, after the pole camera so they can never take it."""
        a = self.args
        if getattr(a, "no_aux_cams", False) or getattr(self.cam, "aux", None) is not None:
            return
        try:
            from .aux_cameras import AuxCameras
            ac = self.cfg.get("aux_cameras") or {}
            self.cam.aux = AuxCameras(self.run_dir, indices=ac.get("indices", (0, 1, 2, 3)), urls=ac.get("urls", ()),
                                      fps=float(ac.get("fps", 5.0)), log=self.log)
            self.cam.aux.start()
        except Exception as exc:                              # never stop a game for an extra camera
            self.log("aux_cameras_failed", reason=str(exc))

    def ready_arm(self, side):
        """Before an arm moves: no latched alarm, and it stands exactly at its park pose - every program is relative to
        it. 2026-11-29 17:13: COM6 was pushed by hand while parked (J1 13.6 deg): alarm 73 (parallelogram limit) stayed
        latched and every resume paused again; after it cleared, the move started 0.8 mm low and hit the Z floor."""
        try:
            self.go_home(side)
            return
        except SafetyFault as exc:
            if "Active Dobot hardware alarms" not in str(exc):
                raise
        from .guarded_motion import clear_alarms
        name = self.arms[side].c["name"]
        if self.check_midgame_reboot(only=side):          # restarted: alarm cleared, new park pose, recalibrated
            return
        r = clear_alarms(side, port=PORT[side])
        self.log("alarm_cleared", arm=name, before=r["before"], after=r["after"], pose=r["pose"])
        if r["after"]:
            raise SafetyFault(f"{name} alarm {r['after_text']} comes straight back: the arm is pressed against a limit. Hold "
                              f"the unlock button on its forearm, move it back to its park pose (cup about 12 cm in front of "
                              f"the base, a few cm up), let go, then type C")
        print(f"  {name}: alarm {r['before']} cleared by itself - the arm goes back to its park pose", flush=True)
        self.go_home(side)

    # ---------- operator commands (terminal) ----------
    def start_console(self):
        import queue, threading
        self.cmds = queue.Queue()

        def reader():
            while True:
                try:
                    line = input()
                except EOFError:
                    return
                self.cmds.put(line.strip())             # case kept: typed SAN moves (Nf6 vs b-pawn moves)
        threading.Thread(target=reader, daemon=True).start()
        print(self.MENU, flush=True)

    COMMANDS = {"p": "pause", "pause": "pause", "c": "resume", "continue": "resume", "resume": "resume", "go": "resume",
                "e": "end", "end": "end", "stop": "end", "quit": "end", "q": "end",
                "n": "restart", "new": "restart", "restart": "restart", "new game": "restart"}
    MENU = "Controls: P = pause   C = continue   N = new game   E = end   (type the letter + Enter, or press it in the camera window)"

    BRIGHT_KEYS = {"bright+": 1, "+": 1, "b+": 1, "bright-": -1, "-": -1, "b-": -1}
    BRIGHT_STEP = 1.25                  # one Up / Down key press: exposure x 1.25 or / 1.25

    def apply_exposure(self, us, why):
        """Set the camera exposure during a game (Up / Down keys, or the automatic light check), keep it for the next
        start, and take the picture as the new reference so the brightness change is not read as moved pieces."""
        us = float(np.clip(us, 1500.0, 60000.0))
        if not self.set_exposure(us):
            print("(camera brightness could not be changed)", flush=True); return False
        self.cfg["camera_exposure_us"] = round(us)
        try:
            disk = json.loads(CFG_PATH.read_text()); disk["camera_exposure_us"] = round(us)
            CFG_PATH.write_text(json.dumps(disk, indent=2))
        except Exception as exc:                                   # never stop a game for this
            self.log("exposure_not_saved", reason=str(exc))
        time.sleep(0.6)                                            # frames with the new exposure
        if hasattr(self, "set_reference"):
            self.set_reference()
        self.log("exposure_changed", exposure_us=round(us), why=why)
        print(f"Camera brightness: exposure {us / 1000:.1f} ms ({why})", flush=True)
        self.show(banner=f"Brightness {us / 1000:.1f} ms ({why})", banner_color=(0, 140, 0))
        return True

    AUTO_LIGHT_OK = (62.0, 125.0)       # light empty squares, grey 0-255 (trained ~90): outside -> exposure corrected

    def auto_brightness(self, board):
        """At the human's turn: the room light changed (evening, a lamp, the sun) so much that the empty light squares
        left the trained range -> exposure scaled back to ~90 grey, once per turn. 2026-11-29 evening: afternoon
        exposure kept in the dark, the camera misread 9 squares."""
        try:
            empty = {sq for sq in chess.SQUARES if board.piece_at(sq) is None}
            rep = self.light_report(self.vision.grab(), squares=empty)
        except Exception as exc:                                   # never stop a game for this
            self.log("auto_brightness_failed", reason=str(exc)); return
        L = rep["light"]
        if L < 1 or self.AUTO_LIGHT_OK[0] <= L <= self.AUTO_LIGHT_OK[1]:
            return
        us = float(self.cfg.get("camera_exposure_us", 10000.0)); new = us * self.LIGHT_TARGET / L
        if abs(new / us - 1.0) >= 0.2:
            self.apply_exposure(new, f"auto: the light changed, empty light squares {L:.0f} grey")

    def take_typed(self):
        """The operator's last typed move / OK / DONE (once), or None."""
        t = getattr(self, "typed", None); self.typed = None
        return t

    def poll_commands(self):
        """Process terminal / window commands; blocks while paused. Returns None, 'end' or 'restart'."""
        import queue
        while True:
            c = None
            try:
                c = self.cmds.get(timeout=0.05 if not self.paused else 0.3)
            except queue.Empty:
                pass
            if c is None:
                try:
                    c = self.cam.key_cmds.get_nowait()
                except (queue.Empty, AttributeError):
                    pass
            if self.cam.quit_requested:
                c = "end"
            if c and c.strip().lower() in self.BRIGHT_KEYS:
                f = self.BRIGHT_STEP if self.BRIGHT_KEYS[c.strip().lower()] > 0 else 1.0 / self.BRIGHT_STEP
                # keys stay within 3-80 ms (30 Nov: Up held to 60 ms washed the board out in the lab; 4 Dec ROSCon:
                # the dark hall needs 45 ms, and the old 25 ms cap made Up darken the picture)
                us = float(np.clip(float(self.cfg.get("camera_exposure_us", 10000.0)) * f, 3000.0, 80000.0))
                self.apply_exposure(us, "operator key")
                continue
            cmd = self.COMMANDS.get((c or "").strip().lower())
            if c and not cmd:
                if looks_typed(c):              # a move / OK / DONE: kept for the step that waits for it
                    self.typed = c.strip(); self.log("operator_typed", text=self.typed)
                    if self.paused and self.typed.lower() in CONFIRM_WORDS:
                        cmd = "resume"          # OK / DONE after a problem also continues the game
                else:
                    print(f"Unknown command '{c}'. {self.MENU}  (or type a move like e7e5, or OK / DONE)", flush=True)
            if cmd == "end":
                self.log("operator_end"); print("ENDING the game (saved; run without -NewGame to continue it later).", flush=True)
                return "end"
            if cmd == "restart":
                self.log("operator_restart"); self.paused = False; return "restart"
            if cmd == "pause" and not self.paused:
                self.paused = True; self.log("operator_pause")
                self.show(banner="PAUSED - C continue / N new game / E end", banner_color=(0, 140, 255))
                print("PAUSED (the robots finish nothing new). Type C to continue, N for a new game, E to end.", flush=True)
            if cmd == "resume" and self.paused:
                self.paused = False; self.log("operator_resume"); self.show(banner=None); print("CONTINUING", flush=True)
            if not self.paused:
                return None

    def disable_helper(self, side, why):
        """Human game: the helper arm (it only hands pieces over / reaches the far side) could not be calibrated, e.g.
        the camera does not see its park area. The game goes on with the robot's own arm; the helper stays parked and
        is never moved (its base angle zero is unknown after a power cycle). Moves only it could make are skipped."""
        self.disabled = set(self.disabled) | {side}; name = self.arms[side].c["name"]
        self.log("arm_disabled", arm=name, reason=str(why))
        print(f"WARNING: {name} is not usable ({why}).\n  The game continues with "
              f"{self.arms[OTHER[side]].c['name']} only; {name} stays parked and does not move. Moves only {name} could "
              f"reach are not played. To use {name} again: connect it, the camera must see its parked cup, then restart.", flush=True)

    def pause_on_fault(self, exc, where):
        self.log("fault_paused", where=where, reason=str(exc))
        print(f"\nPAUSED after a problem ({where}): {exc}\nFix it if needed, then type C to continue (N new game, E end)", flush=True)
        self.show(banner="PAUSED - see terminal; C to continue", banner_color=(0, 0, 255))
        for side in [s for s in ("right", "left") if s not in self.disabled]:
            try:
                self.ready_arm(side)
            except Exception as e2:
                self.log("recover_failed", arm=self.arms[side].c["name"], reason=str(e2))
                print(f"  {self.arms[side].c['name']}: {e2}", flush=True)
        self.paused = True

    def camera_ok(self):
        """Re-open the camera if it stopped (USB glitch). False = still broken (game stays paused)."""
        if self.cam.error is None and self.cam.is_alive():
            return True
        reason = self.cam.error or "camera thread stopped"
        from .live_view import LiveCamera
        old = self.cam
        try:
            old.release()
            n = getattr(self, "_cam_restarts", 0) + 1
            cam = LiveCamera(self.cfg, self.run_dir, show_window=old.show_window, record=old.video_path is not None)
            if cam.video_path is not None:                     # keep the earlier video; continue in a new file
                cam.video_path = self.run_dir / f"game_video_{n + 1}.mp4"
            cam.status = dict(old.status); cam.start()
        except Exception as exc:
            self.log("camera_restart_failed", reason=str(exc))
            print(f"Camera could not be re-opened ({exc}). Re-plug the camera USB / close the MVS viewer, then type C",
                  flush=True)
            self.paused = True
            return False
        cam.geometry.T = self.vision.T                          # keep the drift-corrected camera pose
        self.cam = cam; self.vision.cam = cam; self.vision.cap = cam; self._cam_restarts = n
        self.log("camera_restarted", reason=str(reason), count=n)
        print("Camera re-opened", flush=True)
        return True

    def early_human_move(self, board_after, tags_after):
        """Human mode: the legal human reply already on the board (placement = position after it), or None."""
        placement = self.scan_union()
        for m in board_after.legal_moves:
            if self.compare(placement, self.apply_tags(board_after, m, tags_after), max_hidden=2)[0]:
                return m
        return None

    def resync(self, board, tags, pending):
        """After a fault: find whether the interrupted move happened, using the camera. Returns (board, tags, ok)."""
        _, on = self.scan()
        placement = {sq: tag for tag, (sq, xy, d) in on.items()}
        was_wrong, self._mismatch = getattr(self, "_mismatch", None), None
        if placement == tags:
            return board, tags, True
        if pending is not None:
            t2 = self.apply_tags(board, pending, tags)
            if placement == t2:
                b2 = board.copy(); b2.push(pending); self.log("resync_move_completed", move=pending.uci()); return b2, t2, True
            if getattr(getattr(self, "args", None), "mode", "dual") == "human":
                b2 = board.copy(); b2.push(pending)
                early = self.early_human_move(b2, t2)
                if early is not None:
                    t3 = self.apply_tags(b2, early, t2); hs = b2.san(early); b2.push(early)
                    self.log("resync_move_completed", move=pending.uci())
                    self.log("human_move", move=hs, uci=early.uci(), note="made while the robot was checking")
                    return b2, t3, True
        diff = sorted({chess.square_name(sq) for sq in set(placement) ^ set(tags)} |
                      {chess.square_name(sq) for sq in placement if sq in tags and placement[sq] != tags[sq]})
        if diff != was_wrong:                                   # print once per new mismatch, not every re-check
            print(f"Board does not match the game: check squares {' '.join(diff)} "
                  "(it continues by itself once they are right; P pause, N new game, E end)", flush=True)
            self.log("board_mismatch", squares=diff)
        self._mismatch = diff
        self.show(banner="Board mismatch - fix " + " ".join(diff[:6]), banner_color=(0, 0, 255))
        return board, tags, False

    # ---------- main ----------
    def play(self):
        global STATE_PATH
        a = self.args
        human_color = None if a.mode == "dual" else (chess.BLACK if a.human_color == "black" else chess.WHITE)
        board = "" if BOARD_IS_DEFAULT else f"_{BOARD_NAME}"                # each board keeps its own saved game
        STATE_PATH = REPO / ".runtime" / f"robot_game_state_{a.mode}{self.STATE_SUFFIX}{board}.json"
        self.paused = False
        self.log("start", run_dir=str(self.run_dir), mode=a.mode, plan_only=a.plan_only,
                 human=None if human_color is None else a.human_color, white_skill=a.white_skill,
                 black_skill=a.black_skill, robot_skill=a.robot_skill, guide=a.guide)
        stale, ups = self.readonly_checks()
        if a.gripper_test:
            self.gripper_test(); return
        self.log("end_effector", name=self.effector.name, pick_z=round(self.effector.pick_z, 2), retry_z=round(self.effector.retry_z, 2))
        if self.tops:
            self.log("real_pieces", **{PIECE_NAMES[pt]: {"top_mm": h, "pick_z": round(self.pick_z_for(h)[0], 1),
                                                         "travel_z": round(self.travel_z_for(h, 0.0), 1)}
                                       for pt, h in self.tops.items()}, board_thickness_mm=board_raise_mm(self.cfg))
        if not self.effector.camera_calibration and not a.plan_only and (stale or a.recalibrate or a.calibrate_board):
            raise SafetyFault(f"camera calibration needs the suction cup ({'power cycle of ' + ', '.join(PORT[s] for s in stale) if stale else 'calibration requested'}): "
                              "mount the suction cup, run 'robot-game -CalibrateOnly', then swap to the gripper without switching the arms off")
        from .live_view import LiveCamera, LiveVision
        self.cam = LiveCamera(self.cfg, self.run_dir, show_window=not a.no_window, record=not a.plan_only)
        self.cam.start()
        self.vision = LiveVision(self.cfg, self.cam)
        self.vision.tag_h = dict(self.tag_top)          # real pieces: each tag at its piece's height (empty for cubes)
        self.show(title="Chess Robot - starting", lines=["checking arms and board..."])
        if any(getattr(a, k, None) for k in ("setup", "teach", "pick_test", "reach_check")):
            # set-up / calibration runs end here: the camera is released (and its video finished) however they end
            # (2026-11-27: reach-check videos had no index - unreadable - because the camera was never released)
            try:
                self.calibration_runs(a, stale, ups)
            finally:
                self.log("end", video=str(self.cam.video_path) if self.cam.video_path else None)
                time.sleep(1.0); self.cam.release()
            return
        self.correct_camera()
        sf = a.stockfish or find_stockfish()
        engines = {}
        if a.mode == "dual":
            for color, skill in ((chess.WHITE, a.white_skill), (chess.BLACK, a.black_skill)):
                engines[color] = chess.engine.SimpleEngine.popen_uci(sf); engines[color].configure({"Skill Level": skill})
            names = {chess.WHITE: f"Stockfish skill {a.white_skill} (COM6)", chess.BLACK: f"Stockfish skill {a.black_skill} (COM5)"}
        else:
            robot = not human_color
            engines[robot] = chess.engine.SimpleEngine.popen_uci(sf); engines[robot].configure({"Skill Level": a.robot_skill})
            if a.guide:
                engines["guide"] = chess.engine.SimpleEngine.popen_uci(sf)
            names = {robot: f"Robot {self.arms[SIDE_OF[robot]].c['name']} (Stockfish skill {a.robot_skill})", human_color: "Human"}
        engines["analysis"] = chess.engine.SimpleEngine.popen_uci(sf)      # full strength: move scores for choose()
        board = chess.Board(); game = chess.pgn.Game()
        try:
            if not (a.calibrate_board or a.calibrate_only):
                board, tags = self.load_position()
            if stale and a.plan_only:
                self.log("needs_recalibration", arms=[PORT[s] for s in stale], note="plan-only uses the stored calibration")
            if not a.plan_only:
                self.show(title="Type GO in the terminal to start", lines=self.status_lines(board))
                if input("Type GO and press Enter to start (anything else = stop): ").strip().upper() != "GO":
                    self.log("stopped_by_operator"); return
                for side in [s for s in (["right", "left"] if a.recalibrate or a.calibrate_board else stale) if s not in self.disabled]:
                    self.show(title=f"Calibrating {self.arms[side].c['name']} (camera sweep)")
                    helper = human_color is not None and side != SIDE_OF[not human_color]
                    try:
                        self.recalibrate(side, ups[side], rebooted=side in self.rebooted)
                    except SafetyFault as exc:
                        if a.calibrate_only or a.calibrate_board:
                            # a calibration run: report it and still calibrate the other arm
                            self.log("calibration_arm_failed", arm=self.arms[side].c["name"], reason=str(exc))
                            if a.calibrate_board:
                                # the fine-tune over the squares starts from the last calibration (at travel height, above
                                # every piece) and refits base, yaw and cup offset - also after a power cycle, when the
                                # camera cannot see the parked cup (2026-11-28: COM5 out of view from the new camera place)
                                print(f"{self.arms[side].c['name']}: calibration turn not accepted ({exc}); fine-tuning over the "
                                      "squares from its last calibration", flush=True)
                                continue
                            print(f"{self.arms[side].c['name']} not calibrated: {exc} - continuing with the other arm", flush=True)
                            self.disabled = set(self.disabled) | {side}
                            continue
                        if not helper:
                            raise
                        self.disable_helper(side, exc)
                if a.calibrate_board:
                    for side in [s for s in ("right", "left") if s not in self.disabled]:
                        self.calibrate_board(side)
                if a.calibrate_only or a.calibrate_board:
                    self.log("calibration_done"); return
                self.start_console()
                self.start_aux_cameras()                           # only now: the calibration photos are taken
            while True:                                            # one pass per game (restart starts a new pass)
                game = chess.pgn.Game(); game.setup(chess.Board()); node = game
                for m in board.move_stack:
                    node = node.add_variation(m)
                game.headers.update({"Event": f"Robot chess ({a.mode})", "White": names[chess.WHITE], "Black": names[chess.BLACK],
                                     "Date": datetime.now().strftime("%Y.%m.%d")})
                errors, _ = self.check(board, tags, f"start_{len(board.move_stack):02d}")
                if errors:
                    raise SafetyFault("board check failed: " + "; ".join(errors[:6]))
                self.log("board_ok", fen=board.fen())
                outcome = self.run_game(board, tags, game, node, engines, names, human_color)
                if outcome != "restart":
                    break
                print("NEW GAME: put all 32 pieces on their start squares (the robots wait for it; type OK if the board "
                      "is set up but not recognised)", flush=True)
                self.show(title="RESTART - set up the start position", banner="Set up the start position", banner_color=(0, 140, 255))
                import queue as _queue
                while True:
                    if self.compare(self.scan_union(), start_tags())[0]:
                        break
                    try:
                        c = self.cmds.get_nowait()
                    except _queue.Empty:
                        c = None
                    if c and c.strip().lower() in ("ok", "y", "yes"):
                        self.log("operator_confirmed_start_position"); break      # the start check below still runs
                    if c:
                        self.cmds.put(c)
                    if self.poll_commands() == "end":
                        return
                    time.sleep(1.0)
                board, tags = chess.Board(), start_tags(); self.captured = {"right": [], "left": []}
                self.save_state(board, tags); self.log("new_game_started")
        finally:
            for e in engines.values():
                e.quit()
            game.headers["Result"] = board.result() if board.is_game_over() else "*"
            try:
                pgn_text = str(game) + "\n"
            except Exception:  # noqa: BLE001 - rebuild from board.move_stack so camera/video cleanup always runs
                fb = chess.pgn.Game(); fb.headers.update(game.headers); fb_n = fb
                for m in board.move_stack:
                    fb_n = fb_n.add_variation(m)
                pgn_text = str(fb) + "\n"
            (self.run_dir / "game.pgn").write_text(pgn_text, encoding="utf-8")
            self.log("end", fen=board.fen(), pgn=str(self.run_dir / "game.pgn"),
                     video=str(self.cam.video_path) if getattr(self, "cam", None) and self.cam.video_path else None)
            time.sleep(1.5)
            if getattr(self, "cam", None):
                self.cam.release()
            try:
                import runpy
                tool = Path(__file__).resolve().parents[1] / "tools" / "collect_game_results.py"
                n = runpy.run_path(str(tool), run_name="collect")["collect"]()
                print(f"Results saved: {n} runs in .runtime/test_results/RESULTS.md", flush=True)
            except Exception as exc:
                print(f"(results summary not updated: {exc})", flush=True)

    def run_game(self, board, tags, game, node, engines, names, human_color):
        """Play until the game ends or the operator types end/restart. Problems pause the game, never end it."""
        a = self.args; pending = None; waiting = False
        while True:
            if not a.plan_only:
                cmd = self.poll_commands()
                if cmd:
                    return cmd
                if not self.camera_ok():
                    continue
            if pending is not None:                                 # resuming after a fault
                try:
                    board_new, tags_new, ok = self.resync(board, tags, pending)
                except SafetyFault as exc:
                    self.pause_on_fault(exc, "board re-check"); continue
                if not ok and hasattr(self, "capture_leg_done") and self.capture_leg_done(board, pending):
                    # 2026-11-29 18:15: the captured knight was already in the slot when the game paused - the robot
                    # finishes the move itself (its own piece still to go) instead of waiting
                    self.log("capture_leg_done", move=pending.uci()); self._force_move = pending
                    print(f"The captured piece is already off the board: finishing {board.san(pending)}", flush=True)
                    board_new, tags_new, ok = board, tags, True
                if not ok:                                          # the operator may settle it by typing (camera unsure)
                    t = (self.take_typed() or "").strip().lower()
                    if t in ("ok", "yes", "y"):
                        board_new, tags_new, ok = board, tags, True
                        self.log("operator_confirmed_board", note="as before the interrupted move", move=pending.uci())
                        print(f"OK: board taken as before {pending.uci()} - the robot chooses its move again", flush=True)
                    elif t == "done":
                        board_new, tags_new, ok = self._after(board, pending), self.apply_tags(board, pending, tags), True
                        self.log("operator_confirmed_move", move=pending.uci())
                        print(f"DONE: {board.san(pending)} taken as made on the board", flush=True)
                    elif t:
                        print(f"'{t}' not used here: type OK (board as before {board.san(pending)}) or DONE "
                              f"({board.san(pending)} completed by hand)", flush=True)
                    if ok and hasattr(self, "set_reference"):
                        self.set_reference()
                if not ok:
                    if not waiting:
                        print(f"  Camera cannot confirm the board. Fix the pieces, or type  DONE  if {board.san(pending)} "
                              f"is now complete on the board, or  OK  if the board is as before it (piece put back).",
                              flush=True)
                    waiting = True; time.sleep(2.0); continue       # re-check until the pieces are fixed
                if waiting:
                    waiting = False; self.show(banner=None); print("Board matches now - continuing", flush=True)
                for m in board_new.move_stack[len(board.move_stack):]:
                    node = node.add_variation(m)
                board, tags, pending = board_new, tags_new, None
                self.save_state(board, tags)
            if board.is_game_over():
                out = board.outcome(); res = board.result()
                text = f"GAME OVER {res}: {out.termination.name.replace('_', ' ').lower()}"
                self.show(title=text, banner=text, banner_color=(0, 140, 0), lines=self.status_lines(board))
                self.log("game_over", result=res, reason=out.termination.name)
                if a.plan_only:
                    return "end"
                print(f"{text} - type N for a new game or E to end", flush=True)
                self.paused = True; continue
            if len(board.move_stack) >= a.max_plies:
                return "end"
            ply = len(board.move_stack) + 1
            try:
                if human_color is not None and board.turn == human_color:
                    if a.plan_only:
                        self.log("plan_only_stops_at_human_turn"); return "end"
                    mv = self.wait_human_move(board, tags, engines)
                    if mv is None:
                        continue                                    # a command arrived while waiting
                    san = board.san(mv); tags = self.apply_tags(board, mv, tags)
                    board.push(mv); node = node.add_variation(mv)
                    self.log("human_move", ply=ply, move=san, uci=mv.uci())
                    self.show(highlight=[(mv.from_square, (255, 200, 0)), (mv.to_square, (255, 200, 0))])
                    self.save_state(board, tags); (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                    continue
                if not a.plan_only:
                    self.check_midgame_reboot()                     # an arm restarted while the human played?
                full = [s for s in ("right", "left") if s not in self.disabled and self.free_slot(s) is None]
                if full and not a.plan_only:
                    who = " and ".join(self.arms[s].c["name"] for s in full)
                    print(f"Capture area of {who} is full: take the captured pieces away from beside the board, then type C", flush=True)
                    self.show(banner="Capture area full - clear it, then C", banner_color=(0, 140, 255)); self.log("slots_full", arms=who)
                    self.paused = True; cmd = self.poll_commands()
                    if cmd:
                        return cmd
                    for s in full:
                        self.captured[s] = []
                    self.save_state(board, tags); self.log("slots_cleared", arms=who); continue
                side = "White" if board.turn else "Black"
                self.show(title=f"{names[board.turn]} thinking...", banner=None,
                          lines=self.status_lines(board, [f"{board.legal_moves.count()} legal moves"]))
                self._tags_now = tags                               # plan_move: is the spare queen still there?
                force = getattr(self, "_force_move", None); self._force_move = None; mv = legs = None; rejected = []
                if force is not None and force in board.legal_moves:      # a capture whose first leg is already done
                    legs = [lg for lg in (self.plan_move(board, force)[0] or [])
                            if not (lg[2] == "slot" and lg[1] == force.to_square)]
                    mv = force if legs else None
                if mv is None:
                    mv, legs, rejected = self.choose(engines[board.turn], board, a.think_s, engines.get("analysis"))
                if mv is None:
                    self.show(banner="No reachable move - N new game / E end", banner_color=(0, 0, 255))
                    self.log("no_executable_move", rejected=rejected[:6])
                    if a.plan_only:
                        return "end"
                    print("No legal move is reachable by the arms (bases too far apart for this position). "
                          "Type N for a new game or E to end.", flush=True)
                    self.paused = True; continue
                desc = [(self.arms[s].c["name"], x if isinstance(x, str) else chess.square_name(x),
                         b if isinstance(b, str) else chess.square_name(b)) for s, x, b in legs]
                san = board.san(mv)
                self.log("move_chosen", ply=ply, side=side, move=san, legs=desc, skipped=len(rejected), out_of_reach=rejected[:3])
                if rejected:
                    print(f"  (preferred {', '.join(board.san(chess.Move.from_uci(u)) for u, _ in rejected[:3])} "
                          "not reachable by the arms - played the best reachable move)", flush=True)
                cap = " (capture: piece removed first)" if any(b == "slot" for _, _, b in legs) else ""
                self.show(title=f"{side}: {san}{cap}", banner="ROBOT MOVING - hands off the board", banner_color=(0, 120, 255),
                          lines=self.status_lines(board, [f"{board.legal_moves.count()} legal moves - {names[board.turn]} chose {san}"]),
                          highlight=[(mv.from_square, (0, 200, 255)), (mv.to_square, (0, 200, 255))])
                new_tags = self.apply_tags(board, mv, tags)
                if a.plan_only:
                    board.push(mv); tags = new_tags; continue
                t0 = time.time(); pending = mv; self.typed = None   # an answer typed earlier is not for this move
                self.save_state(board, tags, pending=mv)            # a resume may find only THIS move completed
                self.execute(board, mv, legs, tags, ply)
                errors, on = self.check(self._after(board, mv), new_tags, f"ply{ply:02d}_{mv.uci()}")
                if errors and human_color is not None:
                    early = self.early_human_move(self._after(board, mv), new_tags)
                    if early is not None:                     # robot move done AND the human already replied
                        board.push(mv); tags = new_tags; node = node.add_variation(mv); pending = None
                        self.log("move_verified", move=mv.uci(), placement_offset_mm=None, seconds=round(time.time() - t0, 1))
                        hs = board.san(early); tags = self.apply_tags(board, early, tags); board.push(early)
                        node = node.add_variation(early)
                        self.log("human_move", ply=ply + 1, move=hs, uci=early.uci(), note="made while the robot was checking")
                        if hasattr(self, "set_reference"):     # ROSCon 4 Dec: else both moves' squares count as "hands
                            self.set_reference()               # on the board" and the robot waits before its next move
                        self.show(banner=None); self.save_state(board, tags)
                        (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                        continue
                if errors:
                    raise SafetyFault("board check after the move: " + "; ".join(errors[:4]))
                board.push(mv); tags = new_tags; node = node.add_variation(mv); pending = None
                tag = tags[mv.to_square]; off = on.get(tag, (None, None, None))[2]
                self.log("move_verified", move=mv.uci(), placement_offset_mm=None if off is None else round(off, 1),
                         seconds=round(time.time() - t0, 1))
                self.show(banner=None)
                (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                self.save_state(board, tags)
            except SafetyFault as exc:
                if a.plan_only:
                    raise
                self.pause_on_fault(exc, f"ply {ply}")

    @staticmethod
    def _after(board, mv):
        b = board.copy(); b.push(mv); return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("dual", "human"), default="dual",
                    help="dual: COM6 (White) vs COM5 (Black), both Stockfish (default); human: you play against the robot")
    ap.add_argument("--human-color", choices=("black", "white"), default="black",
                    help="human mode: your colour (default black; the robot COM6 plays White)")
    ap.add_argument("--robot-skill", type=int, default=8, help="human mode: robot Stockfish skill 0-20")
    ap.add_argument("--guide", action="store_true", help="human mode: show the suggested move for the human (off by default)")
    ap.add_argument("--no-window", action="store_true", help="no live camera window (video is still recorded)")
    ap.add_argument("--no-aux-cams", action="store_true", help="do not look for extra cameras (laptop / phone / USB)")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--white-skill", type=int, default=8)
    ap.add_argument("--black-skill", type=int, default=3)
    ap.add_argument("--think-s", type=float, default=0.3)    # 2026-11-29 demo: answer fast (search + analysis run together)
    ap.add_argument("--start-moves", default="")
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--board", choices=("big", "small"), default=BOARD_NAME,
                    help="Board: big (279 mm, default) or small (240 mm, one Dobot) - read at start-up (board_profile)")
    ap.add_argument("--new-game", action="store_true", help="Fresh game from the start position (ignores any saved game)")
    ap.add_argument("--turn", choices=("white", "black"), default="white",
                    help="Side to move when playing from an arbitrary position read by the camera")
    ap.add_argument("--recalibrate", action="store_true", help="Force the camera J1 re-calibration of both arms (automatic after a power cycle)")
    ap.add_argument("--calibrate-only", action="store_true", help="Run the checks and the camera re-calibration, then stop")
    ap.add_argument("--calibrate-board", action="store_true",
                    help="Hover each arm over squares of its half (no suction), measure the cup with the camera, refit, then stop")
    ap.add_argument("--end-effector", choices=EFFECTORS, default=None,
                    help="Mounted tool (default: 'end_effector' in the config, normally suction)")
    ap.add_argument("--gripper-test", action="store_true",
                    help="No arm motion: open, close, open and switch off the two-finger gripper on both arms, then stop")
    ap.add_argument("--no-tags", action="store_true",
                    help="Pieces without AprilTags: the camera classifies every square (empty / white / black) and the game "
                         "tracks which piece is where from the moves (table anchor tags 40-43 are still used)")
    ap.add_argument("--classifier", default=None, help="--no-tags: square classifier (default .runtime/piece_model/latest.pt)")
    ap.add_argument("--teach", default="",
                    help="Hand-taught calibration: squares the operator puts the cup on, e.g. b2,g2,c5,f5")
    ap.add_argument("--pick-side", choices=("right", "left"), default=None, help="arm for --pick-test / --teach (default COM6)")
    ap.add_argument("--pick-test", default="",
                    help="Start position: each piece to an empty square and back, e.g. e1:e3,g1:f3,d2:d4")
    ap.add_argument("--reach-squares", default="", help="reach check on these squares only, e.g. d4,e4,c5 (empty ones)")
    ap.add_argument("--reach-check", action="store_true",
                    help="EMPTY board: the cup visits every square at pick height; reports reach, joint angles, distances")
    ap.add_argument("--setup", action="store_true",
                    help="Venue set-up: camera registration on the empty board, both arms calibrated, coverage report")
    ap.add_argument("--collect", action="store_true",
                    help="--no-tags dual game that records labelled real-piece frames for the classifier (classifier only "
                         "logged; picks confirmed by the camera image change; stops at the first problem)")
    args = ap.parse_args()
    try:
        if args.no_tags:
            from .untagged_game import UntaggedGame
            UntaggedGame(args).play()
        else:
            Game(args).play()
    except SafetyFault as exc:
        print(f"\nSTOPPED SAFELY: {exc}", flush=True)
        return 2
    except KeyboardInterrupt:
        print("\nSTOPPED with Ctrl+C: arm motion stopped, pump off, game saved "
              "(run again without -NewGame to continue).", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
