"""Follow a recorded game with the square classifier only (no tags) and check every detected move against the PGN.

Each sampled video frame -> top-down board -> 64 square classes -> infer_move (a move must be seen in two reads
in a row, exactly as in so101_game). Output: annotated MP4 (camera | top-down board with the classes) and a
summary with how many moves were followed correctly.

  python software/chess_robot/tools/piece_tracking_demo.py .runtime/robot_game_20261117_143507 --model .runtime/piece_model/latest.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import chess.pgn
import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
from build_piece_dataset import anchored_camera, iter_frames  # noqa: E402
from chess_robot_hardware.piece_classifier import PieceClassifier  # noqa: E402
from chess_robot_hardware.piece_vision import CLASSES, infer_move, make_detector, square_centre_px, square_crops  # noqa: E402

COLORS = {0: None, 1: (255, 255, 255), 2: (0, 0, 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--model", required=True)
    ap.add_argument("--every", type=int, default=4, help="every N-th video frame (8 fps video)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run); out = Path(a.out) if a.out else run.parent / "piece_tracking_demo" / run.name; out.mkdir(parents=True, exist_ok=True)
    with open(run / "game.pgn", encoding="utf-8") as fh:
        pgn = chess.pgn.read_game(fh)
    truth = list(pgn.mainline_moves()); board = pgn.board()
    clf = PieceClassifier(a.model); det = make_detector()
    first = [f for _, f in zip(range(20), (f for _, f in iter_frames(run, a.every * 4)))]
    cam, pose = anchored_camera(first, det)
    writer = None; prev = None; found = []; events = []; n = 0
    for name, f in iter_frames(run, a.every):
        if name.startswith("snap:"):
            continue
        n += 1; top = cam.warp(f); probs = clf.probs_from_crops(square_crops(top))
        mv, info = infer_move(board, probs)
        if info["status"] == "ok" and mv is not None:
            if mv == prev:
                i = len(board.move_stack); ok = i < len(truth) and truth[i] == mv
                san = board.san(mv); found.append((i + 1, san, ok)); events.append({"frame": name, "ply": i + 1, "move": san, "correct": ok})
                board.push(mv); prev = None
                if not ok:
                    print(f"ply {i + 1}: detected {mv.uci()}, the game had {truth[i].uci() if i < len(truth) else 'no move'}")
            else:
                prev = mv
        else:
            prev = None
        # ---- frame ----
        vis = top.copy(); y = probs.argmax(1)
        for sq in chess.SQUARES:
            u, v = (int(round(c)) for c in square_centre_px(sq))
            if COLORS[y[sq]] is not None:
                cv2.circle(vis, (u, v), 12, COLORS[y[sq]], -1); cv2.circle(vis, (u, v), 12, (0, 200, 255), 2)
        left = cv2.resize(f, (int(f.shape[1] * vis.shape[0] / f.shape[0]), vis.shape[0]))
        img = np.concatenate([left, vis], 1); bar = np.zeros((70, img.shape[1], 3), np.uint8)
        last = " ".join(f"{p}.{s}" for p, s, _ in found[-6:])
        good = sum(ok for *_, ok in found)
        cv2.putText(bar, f"camera only (no tags used): {good}/{len(found)} moves followed correctly   status: {info['status']}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(bar, f"last: {last}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        img = np.concatenate([img, bar], 0)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "tracking_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8.0 / a.every * 2,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
    if writer is not None:
        writer.release()
    correct = sum(ok for *_, ok in found)
    summary = {"run": run.name, "model": str(a.model), "frames": n, "game_plies": len(truth), "moves_detected": len(found),
               "moves_correct": correct, "complete": len(found) == len(truth) and correct == len(truth), "camera_pose": pose,
               "classes": CLASSES, "events": events}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{correct}/{len(truth)} moves of the game followed correctly from the camera alone ({len(found)} detected) -> {out}")


if __name__ == "__main__":
    main()
