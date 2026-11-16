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
from .guarded_motion import run as run_program
from .robot_demo import CFG_PATH, PORT, REPO, SIDE_OF, Arm, Demo, calibration_epoch, square_xy, tag_identity
from .safety import SafetyFault

OTHER = {"right": "left", "left": "right"}
STATE_PATH = REPO / ".runtime" / "robot_game_state.json"
SLOTS = {"right": [(-185.0, -140.0), (185.0, -140.0), (-185.0, -105.0), (185.0, -105.0), (-185.0, -70.0), (185.0, -70.0)],
         "left": [(-185.0, 140.0), (185.0, 140.0), (-185.0, 105.0), (185.0, 105.0), (-185.0, 70.0), (185.0, 70.0)]}
ON_BOARD_MM = 150.0


def start_tags():
    board = chess.Board(); out = {}
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc:
            out[sq] = next(t for t in range(100, 132) if tag_identity(t) == (pc.color, pc.piece_type)
                           and t not in out.values() and (t - 100) % 8 == chess.square_file(sq))
    return out


class Game(Demo):
    RUN_PREFIX = "robot_game"

    def __init__(self, args):
        super().__init__(args)
        self.relay_tag = None
        self.captured = {"right": [], "left": []}     # tags in each arm's slots (slot index = list index)

    # ---------- readiness ----------
    def readonly_checks(self):
        for side, arm in self.arms.items():
            res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose")
            sp = res["start_pose"]; arm.home = sp; r = math.hypot(sp["x_mm"], sp["y_mm"])
            if r > 170 or sp["z_mm"] > arm.c["transit_z_mm"] + 0.5:
                raise SafetyFault(f"{arm.c['name']} is not parked near its base (flange r={r:.0f} mm, z={sp['z_mm']:.1f}): "
                                  "move it back by hand with 12 V off, then restart")
            self.log("arm_ok", arm=arm.c["name"], eeprom=res.get("eeprom_sn"), bias=res.get("controller_bias_mm"),
                     home=[round(sp[k], 2) for k in ("x_mm", "y_mm", "z_mm", "j1_deg")])
        ups = self.read_uptimes(); now = time.time(); self.t_uptime_read = now; stale = []
        for side, up in ups.items():
            expected = self.cfg["controller_uptime_at_calibration_s"][side] + (now - calibration_epoch(self.cfg, side))
            if up < expected - 120:
                stale.append(side)
        self.log("reboot_check", uptimes=ups, needs_recalibration=[PORT[s] for s in stale])
        self.rebooted = set(stale)
        return stale, ups

    # ---------- automatic camera J1 re-calibration ----------
    def recalibrate(self, side, uptime_s, rebooted, force_radial=None):
        """Camera J1 sweep of one arm; fits base position + yaw with the measured tool length held fixed.

        Search space: J1 zero offset (+-25 deg after a power cycle, +-4 deg otherwise) x straight base slide along
        the board axis (+-60 mm), so moved bases and lost J1 zeros are both recovered. Accept only rms <= 0.5 mm.
        """
        arm = self.arms[side]; h = arm.home; cfg = self.cfg; H0 = cfg["cup_height_offset_mm"]
        z = h["z_mm"]; lift = max(0.0, -15.0 - z)                       # sweep with the cup >= ~55 mm above the board
        f0 = np.array([h["x_mm"], h["y_mm"]]); rf0 = float(np.linalg.norm(f0)); u0 = f0 / rf0
        dmax = 25.0 if rebooted else 4.0; tool = float(arm.c["tool"]); H = z + lift + H0
        ax0 = np.array(arm.c["axis"], float); yaw0 = float(arm.c["yaw"]); fwd = np.array([0.0, 1.0 if side == "right" else -1.0])

        def tip(dj, delta, slide, rf):
            a = math.radians(h["j1_deg"] + dj + yaw0 + delta); c = ax0 + fwd * slide
            return c + (rf + tool) * np.array([math.cos(a), math.sin(a)])

        radial = force_radial
        for dr in ([] if force_radial is not None else range(0, 55, 5)):                                       # smallest radial step that keeps the arc in view
            pts = [self.vision.project(*tip(dj, 0.0, 0.0, rf0 + dr), H) for dj in (-15, 0, 15)]
            if all(100 < u < 2490 and 200 < v < 1850 for u, v in pts): radial = float(dr); break
        if radial is None:
            raise SafetyFault(f"{arm.c['name']}: no sweep pose keeps the cup in camera view; move the arm nearer its base")
        rf = rf0 + radial; out = (u0 * radial).round(3); frames = {}
        pre = self.vertical(z, z + lift) if lift > 0 else []
        self.program(side, pre + ([{"type": "move", "dx": float(out[0]), "dy": float(out[1])}] if radial > 0 else [])
                     + [{"type": "j1", "dj1": 15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_a")
        frames[15.0] = self.vision.grab()
        self.program(side, [{"type": "j1", "dj1": -15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_b")
        frames[0.0] = self.vision.grab()
        self.program(side, [{"type": "j1", "dj1": -15.0}, {"type": "wait", "s": 0.5}], execute=True, name="cal_c")
        frames[-15.0] = self.vision.grab()
        self.program(side, [{"type": "j1", "dj1": 15.0}] + ([{"type": "move", "dx": float(-out[0]), "dy": float(-out[1])}] if radial > 0 else [])
                     + (self.vertical(z + lift, z) if lift > 0 else []), execute=True, z_floor=z, name="cal_back")
        for dj, fr in frames.items():
            cv2.imwrite(str(self.run_dir / "snapshots" / f"cal_{arm.c['name']}_{dj:+.0f}.png"), fr)
        # candidate cup circles inside the band the arc can occupy
        band = np.array([self.vision.project(*tip(dj, d, sl, rf), H) for dj in (-15, 0, 15)
                         for d in np.linspace(-dmax, dmax, 9) for sl in (-60.0, 0.0, 60.0)])
        x0, y0 = int(max(0, band[:, 0].min() - 90)), int(max(0, band[:, 1].min() - 90))
        x1, y1 = int(min(2592, band[:, 0].max() + 90)), int(min(1944, band[:, 1].max() + 90))
        cands = {}
        for dj, fr in frames.items():
            g = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1], (7, 7), 2)
            cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=25, param1=60, param2=18, minRadius=36, maxRadius=56)
            cands[dj] = np.zeros((0, 2)) if cs is None else np.array([(float(a) + x0, float(b) + y0) for a, b, r in cs[0]])
        best = None
        for delta in np.arange(-dmax, dmax + 1e-9, 0.25):
            for slide in np.arange(-60.0, 60.1, 2.5):
                tot, pick = 0.0, {}
                for dj in (15.0, 0.0, -15.0):
                    if len(cands[dj]) == 0: tot = 1e9; break
                    pu = self.vision.project(*tip(dj, delta, slide, rf), H)
                    d = np.linalg.norm(cands[dj] - pu, axis=1); k = int(np.argmin(d)); tot += min(d[k], 80.0); pick[dj] = (d[k], cands[dj][k])
                if best is None or tot < best[0]: best = (tot, delta, slide, pick)
        if best is None or best[0] >= 1e9 or max(v[0] for v in best[3].values()) > 30.0:
            raise SafetyFault(f"{arm.c['name']}: cup not found consistently in the calibration frames (stored calibration kept)")
        _, delta, slide, pick = best
        self.calib_debug = {"radial": radial, "rf": rf, "H": H, "delta": float(delta), "slide": float(slide),
                            "picks_px": {str(k): [float(v[1][0]), float(v[1][1]), float(v[0])] for k, v in pick.items()},
                            "n_candidates": {str(k): int(len(v)) for k, v in cands.items()}}
        (self.run_dir / f"calib_{arm.c['name']}.json").write_text(json.dumps(self.calib_debug, indent=1))
        P = {dj: self.vision.ray(tuple(v[1]), H) for dj, v in pick.items()}

        def res(p):
            cx, cy, psi = p; o = []
            for dj, q in P.items():
                a = math.radians(h["j1_deg"] + dj + psi); o += [cx + (rf + tool) * math.cos(a) - q[0], cy + (rf + tool) * math.sin(a) - q[1]]
            return np.array(o)
        c0 = ax0 + fwd * slide
        sol = so.least_squares(res, [c0[0], c0[1], yaw0 + delta]); rms = float(np.sqrt(np.mean(sol.fun ** 2)))
        if rms > 1.0:
            raise SafetyFault(f"{arm.c['name']}: re-calibration rms {rms:.2f} mm > 1.0 mm (stored calibration kept)")
        old = {k: arm.c[k] for k in ("axis", "yaw", "tool")}
        arm.c.update({"axis": [float(sol.x[0]), float(sol.x[1])], "yaw": float(sol.x[2]), "sweep_rms_mm": rms})
        cfg.setdefault("history", []).append({"time": datetime.now().isoformat(timespec="seconds"), "arm": arm.c["name"], "old": old,
                                              "new": {k: arm.c[k] for k in ("axis", "yaw", "tool")}, "rms_mm": rms, "rebooted": rebooted})
        cfg["controller_uptime_at_calibration_s"][side] = uptime_s + (time.time() - self.t_uptime_read)
        cfg.setdefault("calibration_epoch_by_arm", {})[side] = time.time()
        CFG_PATH.write_text(json.dumps(cfg, indent=2))
        self.log("recalibrated", arm=arm.c["name"], axis=[round(v, 1) for v in arm.c["axis"]], yaw=round(arm.c["yaw"], 2),
                 rms_mm=round(rms, 2), axis_moved_mm=round(math.dist(old["axis"], arm.c["axis"]), 1),
                 j1_offset_deg=round(arm.c["yaw"] - old["yaw"], 2), sweep_radial_mm=radial)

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

    def load_position(self):
        _, on = self.scan()
        placement = {sq: tag for tag, (sq, xy, d) in on.items()}
        st = None if self.args.new_game or not STATE_PATH.exists() else json.loads(STATE_PATH.read_text())
        if self.args.start_moves:
            board = chess.Board(); tags = start_tags()
            for u in self.args.start_moves.split():
                tags = self.apply_tags(board, chess.Move.from_uci(u), tags); board.push_uci(u)
            source = "start-moves"
        elif st and (m := self.resume_match(st, placement)):
            board, tags, source = m
        elif placement == start_tags():
            board = chess.Board(); tags = start_tags(); source = "new game from start position"
        else:
            raise SafetyFault("the pieces match neither the saved game nor the start position: set up the start position "
                              "(or the saved game's position), or pass --start-moves")
        self.log("position", source=source, fen=board.fen(), moves=" ".join(m.uci() for m in board.move_stack))
        return board, tags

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

    def save_state(self, board, tags):
        STATE_PATH.write_text(json.dumps({"moves": [m.uci() for m in board.move_stack], "fen": board.fen(),
                                          "tags": {str(k): v for k, v in tags.items()}, "captured": self.captured,
                                          "saved": datetime.now().isoformat(timespec="seconds")}, indent=1))

    # ---------- move planning ----------
    def can(self, side, sq):
        return self.arms[side].reachable(*square_xy(sq))[0]

    def free_slot(self, side, extra=0):
        n = len(self.captured[side]) + extra
        for i, xy in enumerate(SLOTS[side]):
            if i >= n and self.arms[side].reachable(*xy)[0]:
                return i
        return None

    def plan_move(self, board, move):
        if move.promotion:
            return None, "promotion needs a spare queen (pauses the game)"
        mover = SIDE_OF[board.turn]; other = OTHER[mover]; s, t = move.from_square, move.to_square
        occupied = {sq for sq in chess.SQUARES if board.piece_at(sq)}
        mid = np.add(square_xy(s), square_xy(t)) / 2
        relays = sorted((sq for sq in chess.SQUARES if sq not in occupied and sq not in (s, t)
                         and self.can(mover, sq) and self.can(other, sq)), key=lambda q: math.dist(square_xy(q), mid))
        if self.can(mover, s) and self.can(mover, t):
            main = [(mover, s, t)]
        elif self.can(mover, s) and self.can(other, t) and relays:
            main = [(mover, s, relays[0]), (other, relays[0], t)]
        elif self.can(other, s) and self.can(mover, t) and relays:
            main = [(other, s, relays[0]), (mover, relays[0], t)]
        elif self.can(other, s) and self.can(other, t):
            main = [(other, s, t)]
        else:
            return None, f"{chess.square_name(s)}->{chess.square_name(t)} not reachable (no shared relay square)"
        legs = []
        cap_sq = (t - 8 if board.turn == chess.WHITE else t + 8) if board.is_en_passant(move) else (t if board.piece_at(t) else None)
        if cap_sq is not None:
            placer = main[-1][0]
            remover = placer if self.can(placer, cap_sq) else (OTHER[placer] if self.can(OTHER[placer], cap_sq) else None)
            if remover is None or self.free_slot(remover) is None:
                return None, f"capture on {chess.square_name(cap_sq)}: no arm/slot available"
            legs.append((remover, cap_sq, "slot"))
        legs += main
        if board.is_castling(move):
            rank = 0 if board.turn == chess.WHITE else 7
            rf, rt = (chess.square(7, rank), chess.square(5, rank)) if chess.square_file(t) == 6 else (chess.square(0, rank), chess.square(3, rank))
            if not (self.can(mover, rf) and self.can(mover, rt)):
                return None, "castling rook not reachable"
            legs.append((mover, rf, rt))
        return legs, "ok"

    def apply_tags(self, board, move, tags):
        tags = dict(tags); t = move.to_square
        if board.is_en_passant(move): tags.pop(t - 8 if board.turn == chess.WHITE else t + 8, None)
        else: tags.pop(t, None)
        tags[t] = tags.pop(move.from_square)
        if board.is_castling(move):
            rank = 0 if board.turn == chess.WHITE else 7
            rf, rt = (chess.square(7, rank), chess.square(5, rank)) if chess.square_file(t) == 6 else (chess.square(0, rank), chess.square(3, rank))
            tags[rt] = tags.pop(rf)
        return tags

    def choose(self, engine, board, think_s):
        first = engine.play(board, chess.engine.Limit(time=think_s)).move
        legs, why = self.plan_move(board, first)
        if legs: return first, legs, []
        rejected = [(first.uci(), why)]
        for info in engine.analyse(board, chess.engine.Limit(time=think_s), multipv=12):
            mv = info["pv"][0]; legs, why = self.plan_move(board, mv)
            if legs: return mv, legs, rejected
            rejected.append((mv.uci(), why))
        return None, None, rejected

    # ---------- execution ----------
    def transfer(self, side, src_xy, dst_xy, tag, label):
        arm = self.arms[side]; tz = arm.c["transit_z_mm"]; pz = self.cfg["pick_z_mm"]; H = tz + self.cfg["cup_height_offset_mm"]
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        src = arm.b2f(*src_xy); dst = arm.b2f(*dst_xy)
        self.program(side, self.vertical(hz, tz) + self.lateral(home, src) + [{"type": "wait", "s": 0.5}], execute=True, name=f"{label}_to_src", fast=True)
        fr = self.vision.grab(); cup = self.vision.cup(fr, self.vision.project(*arm.f2b(*src), H)); corr = np.zeros(2)
        if cup is not None:
            e = np.array(src_xy) - self.vision.ray(cup, H); ps = math.radians(arm.c["yaw"])
            corr = np.array([e @ [math.cos(ps), math.sin(ps)], e @ [-math.sin(ps), math.cos(ps)]])
            if np.linalg.norm(corr) > self.cfg["limits"]["max_hover_correction_mm"]:
                raise SafetyFault(f"{arm.c['name']}: cup {np.linalg.norm(corr):.1f} mm from the target at hover - calibration is stale "
                                  "(base moved?): rerun with -Recalibrate")
        src_c, dst_c = src + corr, dst + corr; mid = src_c + (dst_c - src_c) * 0.5
        for attempt, z in enumerate((pz, self.cfg["retry_pick_z_mm"])):
            steps = (self.lateral(src, src_c) if attempt == 0 else []) + [{"type": "suction", "on": True}] + self.vertical(tz, z) \
                + [{"type": "wait", "s": self.cfg["suction_dwell_s"]}] + self.vertical(z, tz) + self.lateral(src_c, mid) + [{"type": "wait", "s": 0.6}]
            self.program(side, steps, execute=True, z_floor=z, name=f"{label}_pick{attempt + 1}")
            seen = self.vision.pieces(self.vision.grab())
            if not (tag in seen and math.dist(seen[tag], src_xy) < 10.0): break
            self.program(side, self.lateral(mid, src_c), execute=True, name=f"{label}_back")
        else:
            self.program(side, [{"type": "suction", "on": False}] + self.lateral(src_c, home) + self.vertical(tz, hz), execute=True, name=f"{label}_abort")
            raise SafetyFault(f"pick failed ({label}, tag {tag}) after retry")
        self.program(side, self.lateral(mid, dst_c) + self.vertical(tz, z) + [{"type": "suction", "on": False}, {"type": "wait", "s": 0.6}]
                     + self.vertical(z, tz), execute=True, z_floor=z, name=f"{label}_place")
        self.program(side, self.lateral(dst_c, home) + self.vertical(tz, hz), execute=True, z_floor=hz, name=f"{label}_home", fast=True)
        self.log("transfer", arm=arm.c["name"], tag=tag, hover_correction_mm=corr.round(2).tolist(), pick_z=z)

    def execute(self, board, move, legs, tags, ply):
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

    # ---------- main ----------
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
            if self.cam.quit_requested or (self.run_dir / "STOP").exists():
                raise SafetyFault("stopped by the operator (window closed / STOP file)")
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

    # ---------- main ----------
    def play(self):
        global STATE_PATH
        a = self.args
        human_color = None if a.mode == "dual" else (chess.BLACK if a.human_color == "black" else chess.WHITE)
        STATE_PATH = REPO / ".runtime" / f"robot_game_state_{a.mode}.json"
        self.log("start", run_dir=str(self.run_dir), mode=a.mode, plan_only=a.plan_only,
                 human=None if human_color is None else a.human_color, white_skill=a.white_skill,
                 black_skill=a.black_skill, robot_skill=a.robot_skill, guide=a.guide)
        stale, ups = self.readonly_checks()
        from .live_view import LiveCamera, LiveVision
        self.cam = LiveCamera(self.cfg, self.run_dir, show_window=not a.no_window, record=not a.plan_only)
        self.cam.start()
        self.vision = LiveVision(self.cfg, self.cam)
        self.show(title="Chess Robot - starting", lines=["checking arms and board..."])
        board, tags = self.load_position()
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
        game = chess.pgn.Game(); game.setup(chess.Board()); node = game
        for m in board.move_stack:
            node = node.add_variation(m)
        game.headers.update({"Event": f"Robot chess ({a.mode})", "White": names[chess.WHITE], "Black": names[chess.BLACK],
                             "Date": datetime.now().strftime("%Y.%m.%d")})
        try:
            if stale and a.plan_only:
                self.log("needs_recalibration", arms=[PORT[s] for s in stale], note="plan-only uses the stored calibration")
            if not a.plan_only:
                self.show(title="Type GO in the terminal to start", lines=self.status_lines(board))
                if input("Type GO to let the robots move (anything else = stop): ").strip() != "GO":
                    self.log("stopped_by_operator"); return
                for side in (["right", "left"] if a.recalibrate else stale):
                    self.show(title=f"Calibrating {self.arms[side].c['name']} (camera sweep)")
                    self.recalibrate(side, ups[side], rebooted=side in self.rebooted)
                if a.calibrate_only:
                    self.log("calibration_done"); return
            errors, _ = self.check(board, tags, "ply00_start")
            if errors:
                raise SafetyFault("board check failed: " + "; ".join(errors[:6]))
            self.log("board_ok", fen=board.fen())
            for _ in range(a.max_plies):
                if (self.run_dir / "STOP").exists() or self.cam.quit_requested:
                    self.log("stopped_by_operator"); break
                if board.is_game_over():
                    out = board.outcome(); res = board.result()
                    text = f"GAME OVER {res}: {out.termination.name.replace('_', ' ').lower()}"
                    self.show(title=text, banner=text, banner_color=(0, 140, 0), lines=self.status_lines(board))
                    self.log("game_over", result=res, reason=out.termination.name); break
                ply = len(board.move_stack) + 1
                if human_color is not None and board.turn == human_color:
                    if a.plan_only:
                        self.log("plan_only_stops_at_human_turn"); break
                    mv = self.wait_human_move(board, tags, engines)
                    san = board.san(mv); new_tags = self.apply_tags(board, mv, tags)
                    board.push(mv); tags = new_tags; node = node.add_variation(mv)
                    self.log("human_move", ply=ply, move=san, uci=mv.uci())
                    self.show(highlight=[(mv.from_square, (255, 200, 0)), (mv.to_square, (255, 200, 0))])
                    self.save_state(board, tags)
                    (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                    continue
                side = "White" if board.turn else "Black"
                self.show(title=f"{names[board.turn]} thinking...", banner=None,
                          lines=self.status_lines(board, [f"{board.legal_moves.count()} legal moves"]))
                mv, legs, rejected = self.choose(engines[board.turn], board, a.think_s)
                if mv is None:
                    self.show(banner="No move the arms can execute - game paused", banner_color=(0, 0, 255))
                    self.log("no_executable_move", rejected=rejected[:6]); break
                desc = [(self.arms[s].c["name"], chess.square_name(x), b if b == "slot" else chess.square_name(b)) for s, x, b in legs]
                san = board.san(mv)
                self.log("move_chosen", ply=ply, side=side, move=san, legs=desc, skipped=len(rejected))
                cap = " (capture: piece removed first)" if any(b == "slot" for _, _, b in legs) else ""
                self.show(title=f"{side}: {san}{cap}", banner="ROBOT MOVING - hands off the board", banner_color=(0, 120, 255),
                          lines=self.status_lines(board, [f"{board.legal_moves.count()} legal moves - {names[board.turn]} chose {san}"]),
                          highlight=[(mv.from_square, (0, 200, 255)), (mv.to_square, (0, 200, 255))])
                new_tags = self.apply_tags(board, mv, tags)
                if a.plan_only:
                    board.push(mv); tags = new_tags; continue
                t0 = time.time()
                self.execute(board, mv, legs, tags, ply)
                board.push(mv); tags = new_tags; node = node.add_variation(mv)
                self.show(banner=None)
                errors, on = self.check(board, tags, f"ply{len(board.move_stack):02d}_{mv.uci()}")
                tag = tags[mv.to_square]; off = on.get(tag, (None, None, None))[2]
                self.log("move_verified" if not errors else "verification_failed", move=mv.uci(),
                         placement_offset_mm=None if off is None else round(off, 1), seconds=round(time.time() - t0, 1), errors=errors[:4])
                (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                if errors:
                    self.show(banner="Board check failed - game paused", banner_color=(0, 0, 255)); break
                self.save_state(board, tags)
        finally:
            for e in engines.values():
                e.quit()
            game.headers["Result"] = board.result() if board.is_game_over() else "*"
            (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
            self.log("end", fen=board.fen(), pgn=str(self.run_dir / "game.pgn"),
                     video=str(self.cam.video_path) if getattr(self, "cam", None) and self.cam.video_path else None)
            time.sleep(1.5)
            if getattr(self, "cam", None):
                self.cam.release()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("dual", "human"), default="dual",
                    help="dual: COM6 (White) vs COM5 (Black), both Stockfish (default); human: you play against the robot")
    ap.add_argument("--human-color", choices=("black", "white"), default="black",
                    help="human mode: your colour (default black; the robot COM6 plays White)")
    ap.add_argument("--robot-skill", type=int, default=8, help="human mode: robot Stockfish skill 0-20")
    ap.add_argument("--guide", action="store_true", help="human mode: show the suggested move for the human (off by default)")
    ap.add_argument("--no-window", action="store_true", help="no live camera window (video is still recorded)")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--white-skill", type=int, default=8)
    ap.add_argument("--black-skill", type=int, default=3)
    ap.add_argument("--think-s", type=float, default=0.5)
    ap.add_argument("--start-moves", default="")
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--new-game", action="store_true", help="Ignore the saved game state")
    ap.add_argument("--recalibrate", action="store_true", help="Force the camera J1 re-calibration of both arms (automatic after a power cycle)")
    ap.add_argument("--calibrate-only", action="store_true", help="Run the checks and the camera re-calibration, then stop")
    args = ap.parse_args()
    try:
        Game(args).play()
    except SafetyFault as exc:
        print(f"\nSTOPPED SAFELY: {exc}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
