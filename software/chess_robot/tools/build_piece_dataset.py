"""Build the square-classifier dataset (empty / white / black) from recorded games. No manual labelling.

Two sources:
  * tagged-cube robot games (.runtime/robot_game_*): every sampled video frame and snapshot whose piece-tag
    occupancy equals a position of that game's PGN exactly is labelled with that position (frames with a hand, an
    arm over the board or a piece in the gripper never match and are skipped);
  * real-piece recordings (.runtime/piece_recordings/*, from tools/record_piece_frames.py): every frame carries
    the FEN the operator set up.

Each frame is warped to a top-down board image and cut into 64 square crops (96 x 96 px, 1.5 squares wide).
Output: one compressed .npz per source run in --out, plus preview.jpg.

  python software/chess_robot/tools/build_piece_dataset.py                       # all runs found
  python software/chess_robot/tools/build_piece_dataset.py --runs robot_game_20261117_143507
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import chess
import chess.pgn
import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.piece_vision import (BoardCamera, CLASSES, detect_tags, label_vector, make_detector, rigid_fit_2d,  # noqa: E402
                                               occupancy, occupancy_key, square_crops, tag_occupancy)

REPO = HERE.parents[3]
RT = REPO / ".runtime"
CFG = json.loads((REPO / "software/chess_robot/config/robot_demo_calibration.json").read_text())
FRAME_WH = (1296, 972)          # game videos and snapshots are half the calibration resolution


def game_positions(pgn_path: Path):
    """{occupancy key: (position index, board)} for every position of the game (first occurrence)."""
    with open(pgn_path, encoding="utf-8") as fh:
        game = chess.pgn.read_game(fh)
    if game is None:
        return {}
    b = game.board(); out = {occupancy_key(occupancy(b)): (0, b.copy())}
    for i, mv in enumerate(game.mainline_moves(), 1):
        b.push(mv); out.setdefault(occupancy_key(occupancy(b)), (i, b.copy()))
    return out


def iter_frames(run: Path, every: int):
    """(name, frame) for sampled video frames and all snapshots, resized to FRAME_WH."""
    for vid in sorted(run.glob("game_video*.mp4")):
        cap = cv2.VideoCapture(str(vid)); i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, f = cap.retrieve()
                if ok:
                    yield f"{vid.stem}:{i}", cv2.resize(f, FRAME_WH) if (f.shape[1], f.shape[0]) != FRAME_WH else f
            i += 1
        cap.release()
    for snap in sorted((run / "snapshots").glob("*")):
        if snap.suffix.lower() in (".jpg", ".png") and not snap.name.startswith(("cal_", "bcal_")):
            f = cv2.imread(str(snap))
            if f is not None:
                yield f"snap:{snap.name}", cv2.resize(f, FRAME_WH)


def anchored_camera(frames, det):
    """Config camera pose, re-anchored on the table markers seen in these frames (camera stand drift)."""
    cam = BoardCamera.from_config(CFG, FRAME_WH); ref = CFG["board_anchors_mm"]; seen = {}
    for f in frames:
        for tag, uv in detect_tags(det, f).items():
            if str(tag) in ref:
                seen.setdefault(str(tag), []).append(cam.ray(uv, 0.0))
    use = sorted(k for k, v in seen.items() if len(v) >= 3)
    if use:
        th, t = rigid_fit_2d([np.median(np.array(seen[k]), axis=0) for k in use], [ref[k] for k in use])
        if np.linalg.norm(t) < 40 and abs(math.degrees(th)) < 3:
            cam.correct_drift(th, t)
            return cam, {"anchors": [int(k) for k in use], "shift_mm": np.round(t, 2).tolist(), "rot_deg": round(math.degrees(th), 3)}
    return cam, {"anchors": [], "note": "stored camera pose used"}


def build_game_run(run: Path, out: Path, every: int, max_per_pos: int, det):
    pos = game_positions(run / "game.pgn") if (run / "game.pgn").exists() else {}
    if not pos:
        return None
    first = []
    for _, f in iter_frames(run, every * 4):
        first.append(f)
        if len(first) >= 20:
            break
    if not first:
        return None
    cam, pose_info = anchored_camera(first, det)
    X, Y, P, T, names = [], [], [], [], []; per_pos = {}; seen_frames = matched = 0
    for name, f in iter_frames(run, every):
        seen_frames += 1
        occ = tag_occupancy(cam, detect_tags(det, f), CFG["cube_top_mm"])
        if occ is None or occupancy_key(occ) not in pos:
            continue
        idx, board = pos[occupancy_key(occ)]
        if per_pos.get(idx, 0) >= max_per_pos and not name.startswith("snap:"):
            continue
        per_pos[idx] = per_pos.get(idx, 0) + 1; matched += 1
        X.append(square_crops(cam.warp(f))); Y.append(label_vector(occ))
        types = np.zeros(64, np.uint8)
        for sq, pc in board.piece_map().items():
            types[sq] = pc.piece_type
        P.append(np.full(64, idx, np.uint16)); T.append(types); names.append(name)
    if not X:
        return {"run": run.name, "frames": seen_frames, "matched": 0}
    save(out / f"{run.name}.npz", X, Y, P, T, names, run.name, "tagged_cubes", pose_info)
    return {"run": run.name, "frames": seen_frames, "matched": matched, "positions": len(per_pos), **pose_info}


def build_recording(rec: Path, out: Path):
    meta = json.loads((rec / "recording.json").read_text())
    intr = json.loads((REPO / meta.get("intrinsics_path", CFG["intrinsics_path"])).read_text())
    X, Y, P, T, names = [], [], [], [], []
    for i, item in enumerate(meta["frames"]):
        f = cv2.imread(str(rec / item["file"]))
        if f is None:
            continue
        cam = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], meta["camera_T_board"], (f.shape[1], f.shape[0]),
                          tuple(intr.get("resolution_wh", (2592, 1944))))
        board = chess.Board(item["fen"]) if item["fen"] != "empty" else chess.Board(None)
        types = np.zeros(64, np.uint8)
        for sq, pc in board.piece_map().items():
            types[sq] = pc.piece_type
        X.append(square_crops(cam.warp(f))); Y.append(label_vector(occupancy(board)))
        P.append(np.full(64, item.get("position", i), np.uint16)); T.append(types); names.append(item["file"])
    if X:
        save(out / f"{rec.name}.npz", X, Y, P, T, names, rec.name, "real_pieces", {})
    return {"run": rec.name, "frames": len(meta["frames"]), "matched": len(X)}


def save(path, X, Y, P, T, names, run, source, pose_info):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=np.concatenate(X), y=np.concatenate(Y), pos=np.concatenate(P), ptype=np.concatenate(T),
                        frame=np.repeat(np.arange(len(X)), 64), sq=np.tile(np.arange(64, dtype=np.uint8), len(X)),
                        names=np.array(names), run=run, source=source, pose=json.dumps(pose_info), classes=np.array(CLASSES))


def preview(out: Path):
    """A grid of random crops per class, to check the labels by eye."""
    rows = []
    rng = np.random.default_rng(0)
    data = [np.load(p) for p in sorted(out.glob("*.npz"))]
    if not data:
        return
    x = np.concatenate([d["x"] for d in data]); y = np.concatenate([d["y"] for d in data])
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(y == c)
        pick = rng.choice(idx, size=min(12, len(idx)), replace=False) if len(idx) else []
        tiles = [x[i] for i in pick] + [np.zeros_like(x[0])] * (12 - len(pick))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, CLASSES[c], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(row)
    cv2.imwrite(str(out / "preview.jpg"), np.concatenate(rows, 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RT / "piece_dataset"))
    ap.add_argument("--runs", nargs="*", help="run folder names in .runtime (default: all robot games and recordings)")
    ap.add_argument("--every", type=int, default=4, help="use every N-th video frame (videos are 8 fps)")
    ap.add_argument("--max-per-position", type=int, default=12, help="video frames kept per game position and run")
    a = ap.parse_args()
    out = Path(a.out); det = make_detector(); summary = []
    runs = [RT / r for r in a.runs] if a.runs else sorted(RT.glob("robot_game_2*")) + sorted((RT / "piece_recordings").glob("*"))
    for run in runs:
        if not run.is_dir():
            continue
        res = build_recording(run, out) if (run / "recording.json").exists() else build_game_run(run, out, a.every, a.max_per_position, det)
        if res:
            summary.append(res); print(json.dumps(res), flush=True)
    preview(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    n = sum(r.get("matched", 0) for r in summary)
    print(f"\n{n} labelled frames ({n * 64} square crops) from {sum(1 for r in summary if r.get('matched'))} runs -> {out}")


if __name__ == "__main__":
    main()
