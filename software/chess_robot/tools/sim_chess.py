"""Play chess in MuJoCo with the REAL game code: plan_move, transfer (pick heights, travel height, retries, capture
slots), the motion planner's joint-limit / reach checks - only the Dobot and the camera are simulated.

  set CHESS_BOARD=small
  .runtime\\sim-venv\\Scripts\\python.exe software\\chess_robot\\tools\\sim_chess.py --plies 40 --video demo
  ... --error 5,0,1.5        believed calibration off by dx 5 mm, dy 0, yaw 1.5 deg (tolerance study)
  ... --study                pick success over a grid of calibration errors (no video)

Every move is checked against where the pieces really stand afterwards (placement error, pieces knocked or tipped,
picks that did not seal). Results: .runtime/sim/<run>/ (summary.json, events, videos).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import chess
import chess.engine
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.dual_game import find_stockfish  # noqa: E402
from chess_robot_hardware.end_effector import make_effector  # noqa: E402
from chess_robot_hardware.robot_demo import CFG_PATH, REPO, Arm, square_xy  # noqa: E402
from chess_robot_hardware.robot_game import SLOTS, start_tags  # noqa: E402
from chess_robot_hardware.safety import SafetyFault  # noqa: E402
from chess_robot_hardware.sim_dobot import Recorder, SimWorld  # noqa: E402
from chess_robot_hardware.untagged_game import UntaggedGame  # noqa: E402


class SimVision:
    """No camera in the loop for the motion: no hover correction (the camera's view of the cup is what failed on the
    small board), the pick check is done on the simulated pieces."""
    T = np.eye(4)

    def grab(self):
        return None

    def project(self, *a):
        return (0.0, 0.0)

    def cup(self, *a, **k):
        return None


class SimGame(UntaggedGame):
    def __init__(self, cfg, world, side="right"):                 # no hardware, no run folder needed
        self.cfg = cfg; self.world = world; self.side = side; self.collect = False
        self.args = SimpleNamespace(mode="dual", human_color="black")
        self.arms = {s: Arm(s, cfg["arms"][s], cfg) for s in ("right", "left")}
        self.effector = make_effector(cfg, None)
        for arm in self.arms.values():
            arm.pick_z, arm.reach_extra = self.effector.pick_z, self.effector.reach_extra
        self.tops, self.tag_top = None, {}; self.setup_piece_heights()
        self.disabled = {s for s in ("right", "left") if s != side}; self.captured = {"right": [], "left": []}
        self.vision = SimVision(); self.relay_tag = None; self.log_rows = []
        self.arms[side].home = world.pose_dict(side)

    def log(self, kind, **kw):
        self.log_rows.append({"t": round(self.world.t_sim, 2), "event": kind, **kw})

    def program(self, side, steps, *, execute=True, z_floor=None, name="move", fast=False):
        prof = {**self.cfg["profile"], **(self.cfg.get("fast_profile", {}) if fast else {})}
        return self.world.run(side, steps, z_floor=z_floor, profile=prof, speed_mm_s=float(prof["coord_speed_mm_s"]))

    def piece_still_at(self, tag, src_xy, dst_xy=None):
        return self.world.name_at(src_xy, 10.0) is not None

    def remember_pick(self, *a, **k):          # the simulator never writes the real calibration file
        pass

    def remember_correction(self, *a, **k):
        pass

    def ready_arm(self, side):                 # no Dobot alarms / restarts in the simulator
        pass


def believed_cfg(cfg, side, err):
    """The calibration the game uses: the true one shifted by err = (dx mm, dy mm, dyaw deg)."""
    c = copy.deepcopy(cfg); a = c["arms"][side]
    a["axis"] = [a["axis"][0] + err[0], a["axis"][1] + err[1]]; a["yaw"] = a["yaw"] + err[2]
    return c


def play(cfg, true_pose, err=(0.0, 0.0, 0.0), plies=40, seed=0, video_dir=None, engine_path=None, think=0.05, quiet=False, script=()):
    side = cfg.get("single_arm") or "right"
    world = SimWorld(cfg, true_pose=true_pose, slots_xy=SLOTS[side])
    home = cfg.get("_home_flange", (78.02, -9.23, -5.25)); world.park(side, *home)
    game = SimGame(believed_cfg(cfg, side, err), world, side)
    recs = []
    if video_dir:
        cap = "Chess robot - Dobot Magician (MuJoCo, real game code)"
        recs = [Recorder(world, Path(video_dir) / "sim_hero.mp4", "hero", caption=cap),
                Recorder(world, Path(video_dir) / "sim_camera_view.mp4", "real", size=(1296, 972), caption=cap)]
        world.recorders = recs
    rng = random.Random(seed); eng = chess.engine.SimpleEngine.popen_uci(engine_path or find_stockfish())
    eng.configure({"Skill Level": 8})
    board = chess.Board(); tags = start_tags(); stats = {"moves": 0, "transfers": 0, "pick_retries": 0, "failed": 0,
                                                         "unreachable_skipped": 0, "max_place_err_mm": 0.0, "knocked": 0}
    moves_log = []
    try:
        for ply in range(plies):
            if board.is_game_over():
                break
            try:
                ranked = [mv for mv in (i["pv"][0] for i in eng.analyse(board, chess.engine.Limit(time=think), multipv=8) if i.get("pv"))]
            except chess.engine.EngineError:           # the engine died (seen once on Windows): restart it
                eng = chess.engine.SimpleEngine.popen_uci(engine_path or find_stockfish()); eng.configure({"Skill Level": 8})
                ranked = [mv for mv in (i["pv"][0] for i in eng.analyse(board, chess.engine.Limit(time=think), multipv=8) if i.get("pv"))]
            if ply < len(script) and chess.Move.from_uci(script[ply]) in board.legal_moves:   # scripted opening (legal only)
                ranked = [chess.Move.from_uci(script[ply])]
            rest = [m for m in board.legal_moves if m not in ranked]; rng.shuffle(rest)
            mv, legs = None, None
            for cand in ranked + rest:
                if cand.promotion or cand not in board.legal_moves:
                    continue
                legs_c, why = game.plan_move(board, cand)
                if legs_c:
                    mv, legs = cand, legs_c; break
                stats["unreachable_skipped"] += 1
            if mv is None:
                moves_log.append({"ply": ply + 1, "result": "no executable move"}); print(f"  {ply + 1:3d} no executable move", flush=True); break
            san = board.san(mv)
            for r in recs:
                r.text = f"{'White' if board.turn else 'Black'}: {san}"
            before = {n: world.piece_pose(n)[0].copy() for n in world.pieces}
            t_move = world.t_sim; ok = True; err_txt = None
            game._board_now = board
            try:
                for (sd, a, b) in legs:
                    tag = tags.get(a); src = square_xy(a)
                    if b == "slot":
                        k = game.free_slot(sd); dst = SLOTS[sd][k]
                        game.transfer(sd, src, dst, tag, f"ply{ply + 1:02d}_capture"); game.captured[sd].append(tag)
                        tags = {q: t for q, t in tags.items() if t != tag}
                    else:
                        game.transfer(sd, src, square_xy(b), tag, f"ply{ply + 1:02d}")
                    stats["transfers"] += 1
            except SafetyFault as exc:
                ok = False; err_txt = str(exc)[:200]; stats["failed"] += 1
            tags = game.apply_tags(board, mv, tags); board.push(mv); stats["moves"] += 1
            world.settle(0.3)
            seen, off = world.board_state()
            expected = board.piece_map(); wrong = sorted(chess.square_name(q) for q in set(seen) | set(expected)
                                                         if (seen.get(q) is None) != (expected.get(q) is None)
                                                         or (q in seen and q in expected and seen[q] != expected[q]))
            dst_err = None
            n_dst = world.name_at(square_xy(mv.to_square), 14.0)
            if n_dst:
                dst_err = round(float(math.dist(world.piece_pose(n_dst)[0][:2], square_xy(mv.to_square))), 2)
                stats["max_place_err_mm"] = max(stats["max_place_err_mm"], dst_err)
            moved = [n for n in world.pieces if n != n_dst and float(np.linalg.norm(world.piece_pose(n)[0][:2] - before[n][:2])) > 2.0
                     and not any(n == e[2] for e in world.events if e[0] == "release")]
            knocked = [n for n in moved if math.dist(world.piece_pose(n)[0][:2], before[n][:2]) > 2.0 and n_dst != n]
            retries = sum(1 for r in game.log_rows if r["event"] == "transfer" and r["t"] >= t_move)
            row = {"ply": ply + 1, "move": san, "legs": [(s, chess.square_name(a), b if b == "slot" else chess.square_name(b)) for s, a, b in legs],
                   "ok": ok, "error": err_txt, "placement_err_mm": dst_err, "board_wrong": wrong[:8], "off_board": off[:4],
                   "sim_s": round(world.t_sim - t_move, 1)}
            moves_log.append(row)
            if not quiet:
                print(f"  {ply + 1:3d} {san:7s} {'ok ' if ok and not wrong else 'BAD'} place err {dst_err} mm, wrong {wrong[:6]}"
                      + (f"  {err_txt}" if err_txt else ""), flush=True)
            if wrong or not ok:
                stats["knocked"] += len(wrong)
                if not ok:
                    break
                world_fix(world, board)                       # put the board right (the operator would) and go on
    finally:
        try:
            eng.quit()
        except Exception:                                # noqa: BLE001
            pass
        for r in recs:
            r.close()
    misses = sum(1 for e in world.events if e[0] == "suction_missed")
    stats.update(suction_misses=misses, sim_seconds=round(world.t_sim, 1))
    return stats, moves_log, world.events


def world_fix(world, board):
    """Put the simulated pieces right (upright on their squares), as the operator straightens the board after a fault."""
    used = set(); m = world.mj
    for sq, pc in board.piece_map().items():
        cands = [(math.dist(world.piece_pose(n)[0][:2], square_xy(sq)), n) for n, (s0, p0) in world.pieces.items()
                 if n not in used and p0 == pc]
        if not cands:
            continue
        d, n = min(cands); used.add(n)
        jid = world.model.body(n).jntadr[0]; qa = world.model.jnt_qposadr[jid]; va = world.model.jnt_dofadr[jid]
        x, y = square_xy(sq); world.data.qpos[qa:qa + 7] = [x / 1000, y / 1000, 0.0005, 1, 0, 0, 0]; world.data.qvel[va:va + 6] = 0
    m.mj_forward(world.model, world.data); world.settle(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plies", type=int, default=40)
    ap.add_argument("--error", default="0,0,0", help="believed calibration error dx_mm,dy_mm,dyaw_deg")
    ap.add_argument("--true-axis", default="", help="true base axis x,y,yaw (default: the board's file)")
    ap.add_argument("--video", default="", help="name of the video folder under .runtime/sim/<run>/")
    ap.add_argument("--study", action="store_true", help="pick success over a grid of calibration errors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", default="", help="scripted moves first (uci, space separated)")
    a = ap.parse_args()
    cfg = json.loads(CFG_PATH.read_text()); intr = json.loads((REPO / cfg["intrinsics_path"]).read_text()); cfg["_K"] = intr["camera_matrix_K"]
    side = cfg.get("single_arm") or "right"; ac = cfg["arms"][side]
    tp = [float(v) for v in a.true_axis.split(",")] if a.true_axis else [ac["axis"][0], ac["axis"][1], ac["yaw"]]
    true_pose = {side: (tp[0], tp[1], tp[2], ac["tool"])}
    tag = "study" if a.study else (a.video or "game")
    out = REPO / ".runtime" / "sim" / f"{CFG_PATH.stem}_{tag}_{datetime.now():%Y%m%d_%H%M%S}"; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.study:
        rows = []
        for dx in (0, 3, 6, 10):
            for dyaw in (0.0, 1.0, 2.0, 3.0):
                st, ml, _ = play(cfg, true_pose, (dx, 0.0, dyaw), plies=12, seed=a.seed, quiet=True)
                rows.append({"dx_mm": dx, "dyaw_deg": dyaw, **st}); print(rows[-1], flush=True)
        (out / "study.json").write_text(json.dumps(rows, indent=1)); print(f"study saved: {out / 'study.json'}"); return
    err = tuple(float(v) for v in a.error.split(","))
    st, ml, ev = play(cfg, true_pose, err, plies=a.plies, seed=a.seed, video_dir=out if a.video else None, script=a.moves.split())
    (out / "summary.json").write_text(json.dumps({"stats": st, "true_pose": true_pose, "error": err, "moves": ml}, indent=1, default=str))
    (out / "events.json").write_text(json.dumps(ev, indent=1, default=str))
    print(f"\n{st}\nwall {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
