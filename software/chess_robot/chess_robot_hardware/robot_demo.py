"""Two-Dobot Stockfish demo: camera -> board -> two Stockfish players -> guarded pick-and-place -> camera check.

DEMO SCOPE (honest limits): each side plays the best Stockfish move (MultiPV) that its OWN arm can execute
directly: non-capture, no castling / en passant / promotion, source and destination inside that arm's measured
reach. If no such move exists the game stops cleanly. Captures, relays and special moves are not implemented yet.

Usage (from the repository root, normally via run-chess.ps1 robot-demo):
  python -m chess_robot_hardware.robot_demo --max-plies 6 --white-skill 8 --black-skill 3 [--start-moves "e2e4 e7e5"]
  python -m chess_robot_hardware.robot_demo --plan-only ...   # read-only: checks, board, engine choices; NO motion

Safety: refuses on a controller reboot since calibration, identity/alarm/tool-bias mismatch, board mismatch, an
arm not parked near its base, or an unreachable move. One arm moves at a time; the other stays at its home pose.
Every motion step is FK/IK-planned and verified by guarded_motion. Operator types GO before the first motion;
create a file named STOP in the run folder to stop after the current move.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import chess, chess.engine, chess.pgn
import cv2
import numpy as np

from .camera_pipeline import MvsIndustrialCameraCapture
from .dobot_adapter import DobotKinematics
from .dual_game import find_stockfish
from .guarded_motion import controller_frame_limits, run as run_program
from .safety import SafetyFault

REPO = Path(__file__).resolve().parents[3]
from .board_profile import CFG_PATH, IS_DEFAULT as BOARD_IS_DEFAULT, NAME as BOARD_NAME, SQUARE_MM  # noqa: E402
# CFG_PATH: config/robot_demo_calibration.json (big board, default) or robot_demo_calibration_small.json
SIDE_OF = {chess.WHITE: "right", chess.BLACK: "left"}
PORT = {"right": "COM6", "left": "COM5"}
BACK = [chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.QUEEN, chess.KING, chess.BISHOP, chess.KNIGHT, chess.ROOK]


def tag_identity(tag: int):
    if 100 <= tag <= 107: return chess.WHITE, chess.PAWN
    if 108 <= tag <= 115: return chess.WHITE, BACK[tag - 108]
    if 116 <= tag <= 123: return chess.BLACK, chess.PAWN
    if 124 <= tag <= 131: return chess.BLACK, BACK[tag - 124]
    if PROMOTED_TAG_MIN <= tag < PROMOTED_TAG_MIN + 16:   # queens pawns were promoted to (no printed tag): even White
        return (chess.WHITE if tag % 2 == 0 else chess.BLACK), chess.QUEEN
    return None


PROMOTED_TAG_MIN = 132


def calibration_epoch(cfg, side):
    """Wall-clock time of the side's last calibration (per-arm when available)."""
    return cfg.get("calibration_epoch_by_arm", {}).get(side, cfg["calibrated_at_epoch"])


def square_xy(sq: int):
    return (-3.5 * SQUARE_MM + chess.square_file(sq) * SQUARE_MM, -3.5 * SQUARE_MM + chess.square_rank(sq) * SQUARE_MM)


def open_camera_with_retry(cfg, attempts=10):
    """Open the Hikrobot camera; the previous camera process may still be releasing the device."""
    last = None
    for attempt in range(attempts):
        try:
            cap = MvsIndustrialCameraCapture(serial_number=cfg["camera_serial"],
                                             exposure_time_us=float(cfg.get("camera_exposure_us", 10000.0)))
            ok, _ = cap.read()
            if ok:
                cam = getattr(cap, "_cam", None)
                if cam is not None and hasattr(cam, "MV_CC_SetGrabStrategy"):
                    cam.MV_CC_SetGrabStrategy(1)  # latest image only: frames are live, not buffered
                return cap
            cap.release()
        except Exception as exc:
            last = exc
        time.sleep(1.0)
    raise SafetyFault(f"camera could not be opened ({last}); re-plug the camera USB cable / close the MVS viewer")


class Vision:
    def __init__(self, cfg, open_camera=True):
        intr = json.loads((REPO / cfg["intrinsics_path"]).read_text())
        self.K = np.array(intr["camera_matrix_K"], float); self.dist = np.array(intr["distortion_coeffs"], float).ravel()
        self.T = np.array(cfg["camera_T_board"], float); self.hc = float(cfg["cube_top_mm"])
        self.tag_h = {}                 # tag id -> height of that tag above the board (real pieces); default cube_top_mm
        p = cv2.aruco.DetectorParameters(); p.adaptiveThreshWinSizeMax = 53; p.minMarkerPerimeterRate = 0.01
        p.polygonalApproxAccuracyRate = 0.08; p.errorCorrectionRate = 1.0
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
        if open_camera:
            self.cap = open_camera_with_retry(cfg)

    def grab(self):
        fr = None
        for attempt in range(12):           # tolerate transient empty reads (USB3 camera)
            ok, f = self.cap.read()
            if ok and f is not None:
                fr = f
                if attempt >= 1: break      # take the second good frame: newest image after any queued one
            else:
                time.sleep(0.1)
        if fr is None: raise SafetyFault("camera returned no frame (check the cable / close the MVS viewer)")
        return fr

    def ray(self, uv, h_mm):
        p = cv2.undistortPoints(np.array([[uv]], float), self.K, self.dist).reshape(2)
        Rbc = self.T[:3, :3].T; o = -Rbc @ self.T[:3, 3]; d = Rbc @ np.array([p[0], p[1], 1.0])
        s = (h_mm / 1000 - o[2]) / d[2]; return (o + s * d)[:2] * 1000

    def project(self, x, y, z):
        p, _ = cv2.projectPoints(np.array([[x / 1000, y / 1000, z / 1000]]), cv2.Rodrigues(self.T[:3, :3])[0], self.T[:3, 3], self.K, self.dist)
        return p.reshape(2)

    def pieces(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); found = {}
        for im in (g, cv2.createCLAHE(3.0, (8, 8)).apply(g)):
            c, ids, _ = self.det.detectMarkers(im)
            if ids is not None:
                for cc, i in zip(c, ids.ravel()):
                    if 100 <= int(i) <= 131:
                        found.setdefault(int(i), self.ray(cc[0].mean(0), self.tag_h.get(int(i), self.hc)))
        return found

    def cup(self, frame, pred_uv, gate_px=35):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); u, v = int(pred_uv[0]), int(pred_uv[1])
        x0, y0 = max(0, u - 120), max(0, v - 120)
        roi = cv2.GaussianBlur(g[y0:y0 + 240, x0:x0 + 240], (7, 7), 2)
        cs = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=60, param2=20, minRadius=28, maxRadius=52)
        if cs is None: return None
        near = [(float(a) + x0, float(b) + y0) for a, b, r in cs[0] if math.hypot(float(a) + x0 - u, float(b) + y0 - v) <= gate_px]
        return min(near, key=lambda q: math.hypot(q[0] - u, q[1] - v)) if near else None


class Arm:
    def __init__(self, side, c, cfg):
        self.side, self.c, self.cfg = side, c, cfg
        self.kin = DobotKinematics(controller_frame_limits(0.0, 0.0))
        self.home = None
        self.pick_z = float(cfg["pick_z_mm"])    # set by the game for the mounted end effector
        self.reach_extra = 0.0                   # end effector reach beyond the calibrated (suction cup) tool
        self.extra_z = []                        # further flange heights every square must reach (real-piece picks / travel)

    @property
    def tool(self):
        return self.c["tool"] + self.reach_extra

    def b2f(self, x, y):
        v = np.array([x - self.c["axis"][0], y - self.c["axis"][1]]); ps = math.radians(self.c["yaw"])
        bx = v @ [math.cos(ps), math.sin(ps)]; by = v @ [-math.sin(ps), math.cos(ps)]
        rt = math.hypot(bx, by); j1 = math.atan2(by, bx); rf = rt - self.tool
        return np.array([rf * math.cos(j1), rf * math.sin(j1)])

    def f2b(self, fx, fy):
        j1 = math.atan2(fy, fx); rt = math.hypot(fx, fy) + self.tool; a = j1 + math.radians(self.c["yaw"])
        return np.array([self.c["axis"][0] + rt * math.cos(a), self.c["axis"][1] + rt * math.sin(a)])

    def _ik_ok(self, xy, z):
        try:
            self.kin.ik_mm(float(xy[0]), float(xy[1]), float(z), 0.0); return True
        except Exception:
            return False

    def low_via(self, f, tz, z_min):
        """Square near the base (one-Dobot board): the arm cannot rise to the travel height tz above flange point f -
        the rear arm would lean back past its limit. Returns None when it can (straight up/down as usual), else
        (via, z_low): z_low = the highest height it reaches above f, via = the nearest point further out (same
        direction) where it reaches both z_low and tz with every point in between reachable at z_low. Raises
        SafetyFault when there is no such way in."""
        f = np.asarray(f, float)
        if self._ik_ok(f, tz):
            return None
        z_low = next((float(z) for z in np.arange(float(tz), float(z_min) - 0.01, -1.0) if self._ik_ok(f, z) and self._ik_ok(f, z - 1.0)), None)
        r = float(np.linalg.norm(f))
        if z_low is None or r < 1.0:
            raise SafetyFault(f"near-base point r {r:.0f} mm: no height between {z_min:.0f} and {tz:.0f} mm is reachable")
        u = f / r; z_low -= 3.0                 # margin: the motion checker samples the straight lines finely
        if not all(self._ik_ok(f, z) for z in np.linspace(z_low, z_min, 11)):
            raise SafetyFault(f"near-base point r {r:.0f} mm: cannot go straight down from {z_low:.0f} to {z_min:.0f} mm")
        for rr in np.arange(r + 2.0, r + 150.0, 2.0):
            v = u * rr
            if (all(self._ik_ok(v, z) for z in np.linspace(z_low, tz, 11))
                    and all(self._ik_ok(u * q, z_low) for q in np.linspace(r, rr, 21))):
                return v, z_low
        raise SafetyFault(f"near-base point r {r:.0f} mm: no way out to the travel height {tz:.0f} mm")

    def reachable_piece(self, x, y, pick_z, tz):
        """Like reachable(), for one piece: its pick height there (deepest try) and either straight up to the travel
        height or the low way out (low_via, one-Dobot boards with near_base_lift_out)."""
        f = self.b2f(x, y); r = float(np.linalg.norm(f))
        if r > self.cfg["limits"]["max_flange_radius_mm"]:
            return False, f"flange radius {r:.0f} mm"
        try:
            j = self.kin.ik_mm(float(f[0]), float(f[1]), float(pick_z), 0.0)
            if j[1] > self.cfg["limits"]["max_j2_deg_at_pick"]:
                return False, f"J2 {j[1]:.1f} deg at pick height"
            via = self.low_via(f, tz, pick_z)
        except Exception as exc:
            return False, str(exc)
        return True, ("low way out" if via else f"flange r {r:.0f} mm")

    def reachable(self, x, y):
        f = self.b2f(x, y); r = float(np.linalg.norm(f))
        if r > self.cfg["limits"]["max_flange_radius_mm"]: return False, f"flange radius {r:.0f} mm"
        try:
            for z in (self.pick_z, self.c["transit_z_mm"], *self.extra_z):
                j = self.kin.ik_mm(float(f[0]), float(f[1]), z, 0.0)
            j = self.kin.ik_mm(float(f[0]), float(f[1]), min([self.pick_z, *self.extra_z]), 0.0)
            if j[1] > self.cfg["limits"]["max_j2_deg_at_pick"]: return False, f"J2 {j[1]:.1f} deg at pick height"
        except Exception as exc:
            return False, str(exc)
        return True, f"flange r {r:.0f} mm"


class Demo:
    def __init__(self, args):
        self.args = args
        self.cfg = json.loads(CFG_PATH.read_text())
        board = "" if BOARD_IS_DEFAULT else f"_{BOARD_NAME}"            # small-board runs are named apart
        self.run_dir = REPO / ".runtime" / f"{getattr(self, 'RUN_PREFIX', 'robot_demo')}{board}_{datetime.now():%Y%m%d_%H%M%S}"
        (self.run_dir / "snapshots").mkdir(parents=True)
        self.events = open(self.run_dir / "events.jsonl", "a", encoding="utf-8")
        self.arms = {s: Arm(s, self.cfg["arms"][s], self.cfg) for s in ("right", "left")}
        self.n_prog = 0

    def log(self, kind, **kw):
        rec = {"t": datetime.now().isoformat(timespec="seconds"), "event": kind, **kw}
        self.events.write(json.dumps(rec, default=str) + "\n"); self.events.flush()
        print(f"[{rec['t'][11:]}] {kind}: " + ", ".join(f"{k}={v}" for k, v in kw.items() if k not in ("detail",)), flush=True)

    def program(self, side, steps, *, execute, z_floor=None, name="move", fast=False):
        self.n_prog += 1
        prog = {"description": name, "steps": steps, **self.cfg["profile"], **(self.cfg.get("fast_profile", {}) if fast else {})}
        if z_floor is not None: prog["z_floor_mm"] = z_floor
        pf = self.run_dir / f"prog_{self.n_prog:03d}_{side}_{name}.json"; pf.write_text(json.dumps(prog, indent=1))
        ns = Namespace(arm_side=side, port=PORT[side], program=str(pf), output=str(self.run_dir / f"exec_{self.n_prog:03d}_{side}_{name}"),
                       snap_dir=None, expected_bias=[0.0, 0.0, 0.0], min_lift_for_rotation_mm=0.0,
                       execute=execute, confirm_go="GO" if execute else "")
        try:
            return run_program(ns)
        except SafetyFault:
            raise
        except (OSError, ValueError) as exc:
            # 2026-11-30: both Dobots dropped off USB mid-move (serial "Access is denied") and the game CRASHED. A lost
            # port pauses the game instead: replug, then C (a Dobot that restarted is recalibrated by itself)
            raise SafetyFault(f"{PORT[side]} USB connection lost ({type(exc).__name__}: {str(exc)[:80]}) - check its USB "
                              "cable / hub and power, replug, then type C") from exc

    # ---------- checks ----------
    def preflight(self):
        now = time.time()
        for side, arm in self.arms.items():
            res = self.program(side, [{"type": "wait", "s": 0.1}], execute=False, name="readpose")
            sp = res["start_pose"]; arm.home = sp
            r = math.hypot(sp["x_mm"], sp["y_mm"])
            if r > 170 or sp["z_mm"] > arm.c["transit_z_mm"] + 0.5:
                raise SafetyFault(f"{arm.c['name']} is not parked near its base (flange r={r:.0f} mm, z={sp['z_mm']:.1f})")
            self.log("arm_ok", arm=arm.c["name"], eeprom=res.get("eeprom_sn"), bias=res.get("controller_bias_mm"), home=sp)
        uptimes = self.read_uptimes()
        for side, up in uptimes.items():
            expected = self.cfg["controller_uptime_at_calibration_s"][side] + (now - calibration_epoch(self.cfg, side))
            if up < expected - 120:
                raise SafetyFault(f"{PORT[side]} rebooted since calibration (uptime {up:.0f} s, expected ~{expected:.0f} s): "
                                  "run the camera J1 re-calibration first (base angle is not kept across power cycles)")
        self.log("calibration_valid", uptimes=uptimes)

    def read_uptimes(self, skip=()):
        from .dobot_adapter import (CMD_GET_DEVICE_TIME, DOBOT_ARM_USB_SERIALS, DobotUSBTransport, ReadOnlySerialGuard,
                                    open_dobot_serial_no_reset, verify_dobot_port_serial)
        import struct
        out = {}
        for side in [s for s in ("right", "left") if s not in skip]:
            verify_dobot_port_serial(PORT[side], expected_serial=DOBOT_ARM_USB_SERIALS[side])
            raw = open_dobot_serial_no_reset(PORT[side])
            try:
                tr = DobotUSBTransport(ReadOnlySerialGuard(raw), controller_frame_limits(0, 0), allow_writes=False, mode="readonly_check")
                _, _, rawt = tr._transact(CMD_GET_DEVICE_TIME, rw=False, is_queued=False)
                out[side] = struct.unpack("<I", rawt[:4])[0] / 1000.0
            finally:
                raw.close()
        return out

    def observe(self, board, tag_of_square, label):
        fr = self.vision.grab(); cv2.imwrite(str(self.run_dir / "snapshots" / f"{label}.jpg"), cv2.resize(fr, (1296, 972)))
        seen = self.vision.pieces(fr); errors = []; positions = {}
        for tag, xy in seen.items():
            sq = min(chess.SQUARES, key=lambda s: math.dist(square_xy(s), xy)); d = math.dist(square_xy(sq), xy)
            positions[tag] = (sq, xy, d)
        for sq in chess.SQUARES:
            pc = board.piece_at(sq); tag = tag_of_square.get(sq)
            if pc is None: continue
            if tag is None or tag not in positions: errors.append(f"{chess.square_name(sq)}: piece tag not seen"); continue
            got_sq, xy, d = positions[tag]
            if got_sq != sq: errors.append(f"tag {tag} expected on {chess.square_name(sq)} but on {chess.square_name(got_sq)}")
            elif d > 12.0: errors.append(f"tag {tag} on {chess.square_name(sq)} off-centre {d:.1f} mm")
        occupied = {positions[t][0] for t in positions}
        for sq in occupied:
            if board.piece_at(sq) is None: errors.append(f"unexpected piece on {chess.square_name(sq)}")
        return errors, positions

    # ---------- motion ----------
    def vertical(self, a, b):
        s, z = [], a; mx = self.cfg["profile"]["max_vertical_step_mm"]
        while abs(b - z) > 1e-6:
            d = max(-mx, min(mx, b - z)); s.append({"type": "lift" if d > 0 else "descend", "dz": round(abs(d), 4)}); z += d
        return s

    def lateral(self, a, b):
        d = np.array(b, float) - np.array(a, float); n = max(1, math.ceil(np.linalg.norm(d) / (self.cfg["profile"]["max_lateral_mm"] - 1)))
        return [{"type": "move", "dx": round(float(d[0] / n), 4), "dy": round(float(d[1] / n), 4)} for _ in range(n)] if np.linalg.norm(d) > 0.05 else []

    def execute_move(self, board, move, tag_of_square, positions):
        side = SIDE_OF[board.turn]; arm = self.arms[side]; tz = arm.c["transit_z_mm"]; pz = self.cfg["pick_z_mm"]
        tag = tag_of_square[move.from_square]; src_b = positions[tag][1]; dst_b = np.array(square_xy(move.to_square))
        home = np.array([arm.home["x_mm"], arm.home["y_mm"]]); hz = arm.home["z_mm"]
        src = arm.b2f(*src_b); dst = arm.b2f(*dst_b)
        # 1) home -> above source at transit height
        self.program(side, self.vertical(hz, tz) + self.lateral(home, src) + [{"type": "wait", "s": 0.6}], execute=True, name="to_source")
        # 2) camera hover correction
        fr = self.vision.grab(); H = tz + self.cfg["cup_height_offset_mm"]
        pred = self.vision.project(*arm.f2b(*src), H); cup = self.vision.cup(fr, pred); corr = np.zeros(2)
        if cup is not None:
            err_b = np.array(src_b) - self.vision.ray(cup, H); ps = math.radians(arm.c["yaw"])
            corr = np.array([err_b @ [math.cos(ps), math.sin(ps)], err_b @ [-math.sin(ps), math.cos(ps)]])
            if np.linalg.norm(corr) > self.cfg["limits"]["max_hover_correction_mm"]:
                self.log("hover_correction_too_large", corr=corr.round(2).tolist()); corr = np.zeros(2)
        self.log("hover_check", cup_found=cup is not None, correction_mm=corr.round(2).tolist())
        src_c, dst_c = src + corr, dst + corr
        # 3) pick and carry half-way, then camera-confirm the source square is empty
        dwell = self.cfg["suction_dwell_s"]; mid = src_c + (dst_c - src_c) * 0.5
        for attempt, z in enumerate((pz, self.cfg["retry_pick_z_mm"])):
            steps = (self.lateral(src, src_c) if attempt == 0 else []) + [{"type": "suction", "on": True}] + self.vertical(tz, z) \
                + [{"type": "wait", "s": dwell}] + self.vertical(z, tz) + self.lateral(src_c, mid) + [{"type": "wait", "s": 0.6}]
            self.program(side, steps, execute=True, z_floor=z, name=f"pick_try{attempt + 1}")
            seen = self.vision.pieces(self.vision.grab())
            still = tag in seen and math.dist(seen[tag], src_b) < 10.0
            self.log("pick_check", attempt=attempt + 1, z=z, picked=not still)
            if not still: break
            self.program(side, self.lateral(mid, src_c), execute=True, name="back_over_source")   # suction stays on
        else:
            self.program(side, [{"type": "suction", "on": False}] + self.lateral(src_c, home) + self.vertical(tz, hz), execute=True, name="abort_home")
            raise SafetyFault(f"pick failed for {move.uci()} after retry")
        # 4) place, release, home
        z_used = z
        self.program(side, self.lateral(mid, dst_c) + self.vertical(tz, z_used) + [{"type": "suction", "on": False}, {"type": "wait", "s": 0.8}]
                     + self.vertical(z_used, tz) + self.lateral(dst_c, home) + self.vertical(tz, hz), execute=True, z_floor=z_used, name="place_home")

    # ---------- game ----------
    def executable(self, board, move):
        if board.is_capture(move) or board.is_castling(move) or move.promotion or board.is_en_passant(move):
            return False, "capture/castling/promotion/en-passant not in demo scope"
        arm = self.arms[SIDE_OF[board.turn]]
        for sq in (move.from_square, move.to_square):
            ok, why = arm.reachable(*square_xy(sq))
            if not ok: return False, f"{chess.square_name(sq)} unreachable for {arm.c['name']}: {why}"
        return True, "ok"

    def choose(self, engine, board, think_s):
        first = engine.play(board, chess.engine.Limit(time=think_s)).move   # skill-limited choice
        ok, why = self.executable(board, first)
        if ok: return first, []
        rejected = [(first.uci(), why)]
        infos = engine.analyse(board, chess.engine.Limit(time=think_s), multipv=10)
        for info in infos:
            mv = info["pv"][0]; ok, why = self.executable(board, mv)
            if ok: return mv, rejected
            rejected.append((mv.uci(), why))
        return None, rejected

    def play(self):
        a = self.args
        self.log("start", run_dir=str(self.run_dir), plan_only=a.plan_only, white_skill=a.white_skill, black_skill=a.black_skill)
        self.preflight()
        self.vision = Vision(self.cfg)
        board = chess.Board(); tag_of_square = {}
        for sq in chess.SQUARES:
            pc = board.piece_at(sq)
            if pc: tag_of_square[sq] = next(t for t in range(100, 132) if tag_identity(t) == (pc.color, pc.piece_type)
                                            and t not in tag_of_square.values() and (t - 100) % 8 == chess.square_file(sq))
        for u in (a.start_moves or "").split():
            mv = chess.Move.from_uci(u); tag_of_square[mv.to_square] = tag_of_square.pop(mv.from_square); board.push(mv)
        errors, positions = self.observe(board, tag_of_square, "ply00_start")
        if errors: raise SafetyFault("board does not match the expected position: " + "; ".join(errors[:6]))
        self.log("board_ok", fen=board.fen())
        sf = a.stockfish or find_stockfish()
        engines = {chess.WHITE: chess.engine.SimpleEngine.popen_uci(sf), chess.BLACK: chess.engine.SimpleEngine.popen_uci(sf)}
        engines[chess.WHITE].configure({"Skill Level": a.white_skill}); engines[chess.BLACK].configure({"Skill Level": a.black_skill})
        game = chess.pgn.Game(); game.setup(board); node = game
        game.headers.update({"Event": "Two-Dobot Stockfish demo", "White": f"Stockfish skill {a.white_skill} (COM6)",
                             "Black": f"Stockfish skill {a.black_skill} (COM5)", "Date": datetime.now().strftime("%Y.%m.%d")})
        try:
            if not a.plan_only and input("Type GO to let the robots move (anything else = stop): ").strip() != "GO":
                self.log("stopped_by_operator"); return
            for ply in range(1, a.max_plies + 1):
                if (self.run_dir / "STOP").exists(): self.log("stop_file"); break
                if board.is_game_over(): self.log("game_over", result=board.result()); break
                mv, rejected = self.choose(engines[board.turn], board, a.think_s)
                if mv is None:
                    self.log("no_executable_move", rejected=rejected[:5]); break
                side = "White" if board.turn else "Black"
                self.log("move_chosen", ply=ply, side=side, move=board.san(mv), uci=mv.uci(), skipped=len(rejected))
                if a.plan_only:
                    tag_of_square[mv.to_square] = tag_of_square.pop(mv.from_square); board.push(mv); continue
                t0 = time.time()
                self.execute_move(board, mv, tag_of_square, positions)
                tag_of_square[mv.to_square] = tag_of_square.pop(mv.from_square); node = node.add_variation(mv); board.push(mv)
                errors, positions = self.observe(board, tag_of_square, f"ply{ply:02d}_{mv.uci()}")
                tag = tag_of_square[mv.to_square]; off = positions.get(tag, (None, None, None))[2]
                self.log("move_verified" if not errors else "verification_failed", ply=ply, move=mv.uci(),
                         placement_offset_mm=None if off is None else round(off, 1), seconds=round(time.time() - t0, 1), errors=errors[:4])
                (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
                if errors: break
        finally:
            for e in engines.values(): e.quit()
            self.vision.cap.release()
            (self.run_dir / "game.pgn").write_text(str(game) + "\n", encoding="utf-8")
            self.log("end", fen=board.fen(), pgn=str(self.run_dir / "game.pgn"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-plies", type=int, default=6)
    ap.add_argument("--white-skill", type=int, default=8)
    ap.add_argument("--black-skill", type=int, default=3)
    ap.add_argument("--think-s", type=float, default=0.5)
    ap.add_argument("--start-moves", default="", help='Moves already on the board, e.g. "e2e4 e7e5"')
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--plan-only", action="store_true", help="Read-only: checks, camera board check and engine choices; no motion")
    args = ap.parse_args()
    try:
        Demo(args).play()
    except SafetyFault as exc:
        print(f"\nSTOPPED SAFELY: {exc}", flush=True); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
