"""Labelled real-piece frames from untagged robot games, in the hand-recording format (no manual labelling).

Every game photograph taken right after a move the game verified (snapshots/plyNN_<uci>.jpg, arms at home) and the
start photo of a new game is labelled with the position the game confirmed there. A move whose post-move check
paused the game but which a later resume confirmed ("resumed saved game + completed move <uci>") is included too:
those are the hard pictures (e.g. 2026-11-27: bishop placed on c5 hid the white pawn on d5 from the side camera).

  python software/chess_robot/tools/recording_from_games.py --since 20261127_170000 --name games_side_20261127

Output: .runtime/piece_recordings/<name>/ (frames + recording.json), then run build_piece_dataset.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import chess

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
RT = REPO / ".runtime"
CFG = json.loads((REPO / "software/chess_robot/config/robot_demo_calibration.json").read_text())


def events(run):
    out = []
    for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def labelled_snapshots(run, completed_later=frozenset()):
    """[(snapshot path, fen)] of one game run."""
    ev = events(run); snaps = run / "snapshots"; out = []
    if not snaps.exists():
        return out
    board = None; chosen = {}
    for e in ev:
        if e["event"] == "position" and e.get("fen"):
            board = chess.Board(e["fen"])
            st = snaps / "start_00.jpg"
            if st.exists() and "new game" in str(e.get("source", "")):
                out.append((st, board.fen()))
        elif e["event"] == "move_chosen" and board is not None:
            chosen = {"ply": int(e["ply"]), "san": e["move"]}
        elif e["event"] == "move_verified" and board is not None and chosen:
            mv = chess.Move.from_uci(e["move"][:4] + (e["move"][4:] if len(e["move"]) > 4 else ""))
            if mv not in board.legal_moves:                      # promotion written without the piece letter
                mv = board.parse_san(chosen["san"])
            board.push(mv)
            p = snaps / f"ply{chosen['ply']:02d}_{mv.uci()[:4]}.jpg"
            if p.exists():
                out.append((p, board.fen()))
            chosen = {}
        elif e["event"] == "fault_paused" and board is not None and chosen:
            mv = board.parse_san(chosen["san"])
            if mv.uci() in completed_later:
                b2 = board.copy(); b2.push(mv); p = snaps / f"ply{chosen['ply']:02d}_{mv.uci()[:4]}.jpg"
                if p.exists():
                    out.append((p, b2.fen()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="first run time stamp, e.g. 20261127_170000")
    ap.add_argument("--until", default="99999999_999999")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    runs = sorted(p for p in RT.glob("robot_game_notags_*") if a.since <= p.name[-15:] <= a.until)
    completed = set()
    for r in runs:
        for e in events(r):
            s = str(e.get("source", ""))
            if e["event"] == "position" and "completed move" in s:
                completed.add(s.split("completed move")[-1].strip())
    out = RT / "piece_recordings" / a.name; out.mkdir(parents=True, exist_ok=True)
    meta = {"camera": "hik", "intrinsics_path": CFG["intrinsics_path"], "camera_T_board": CFG["camera_T_board"],  # pose now
            "pose_source": "robot games (side camera), camera re-registered every start", "game_runs": [r.name for r in runs],
            "frames": []}
    fens = {}
    for r in runs:
        for p, fen in labelled_snapshots(r, completed):
            name = f"{r.name[-15:]}_{p.name}"; shutil.copy2(p, out / name)
            pos = fens.setdefault(fen, len(fens))
            meta["frames"].append({"file": name, "fen": fen, "position": pos})
    (out / "recording.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta['frames'])} labelled frames, {len(fens)} positions, from {len(runs)} runs -> {out}")


if __name__ == "__main__":
    sys.exit(main())
