"""Record labelled camera frames of REAL chess pieces for the square classifier (no hand labelling).

You set up a position on the board, the tool photographs it and labels every square from the position it
knows (start position, then the moves you type). Keep hands out of view when you press Enter.

  python software/chess_robot/tools/record_piece_frames.py                    # Hikrobot camera from the config
  python software/chess_robot/tools/record_piece_frames.py --camera 0 --intrinsics my_webcam_intrinsics.json

Commands (type, then Enter):
  <Enter>        photograph the current position (--burst frames)
  e2e4 / Nf3     make this move in the tool, then make it on the board and press Enter
  random         the tool picks a random legal move for you (captures give more empty squares)
  start          start position          empty     empty board          fen <FEN>   any position
  undo           take back the last move  q         save and quit
Vary the lighting, move the pieces off-centre a little and record ~30-50 positions (5-10 minutes).
Output: .runtime/piece_recordings/<time>/ (JPEG frames + recording.json), read by build_piece_dataset.py.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import chess
import cv2

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.camera_stream import CameraStream  # noqa: E402
from chess_robot_hardware.piece_vision import (board_camera_from_frame, make_detector, occupancy,  # noqa: E402
                                               square_centre_px)

REPO = HERE.parents[3]
CFG = json.loads((REPO / "software/chess_robot/config/robot_demo_calibration.json").read_text())


class Overlay:
    """Shows the camera and the top-down board with the expected pieces marked (runs on the camera thread)."""

    def __init__(self):
        self.cam = None; self.board = chess.Board()

    def __call__(self, f):
        if self.cam is not None:
            top = self.cam.warp(f)
            for sq, c in occupancy(self.board).items():
                u, v = square_centre_px(sq)
                cv2.circle(top, (int(u), int(v)), 9, (255, 255, 255) if c == 1 else (0, 0, 0), -1)
                cv2.circle(top, (int(u), int(v)), 9, (0, 0, 255), 2)
            cv2.imshow("expected position (dots) on the top-down board", top)
        cv2.imshow("camera", cv2.resize(f, (960, int(960 * f.shape[0] / f.shape[1]))))
        cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="hik", help="'hik' (Hikrobot from the config) or an OpenCV camera index")
    ap.add_argument("--intrinsics", default=CFG["intrinsics_path"], help="camera intrinsics JSON (repo-relative or absolute)")
    ap.add_argument("--burst", type=int, default=6, help="frames per position (0.4 s apart)")
    a = ap.parse_args()
    ipath = Path(a.intrinsics); ipath = ipath if ipath.is_absolute() else REPO / ipath
    intr = json.loads(ipath.read_text()); det = make_detector()
    out = REPO / ".runtime" / "piece_recordings" / datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    view = Overlay(); cam = CameraStream(a.camera, CFG, show=view); cam.start()
    f = cam.grab(); bc, how = board_camera_from_frame(f, intr, CFG["camera_T_board"], CFG["board_anchors_mm"], det)
    view.cam = bc; T = bc.T
    print(f"camera pose: {how}. Check the top-down window: the grid must sit on the squares.")
    meta = {"camera": a.camera, "intrinsics_path": str(ipath.relative_to(REPO)) if ipath.is_relative_to(REPO) else str(ipath),
            "camera_T_board": T.tolist(), "pose_source": how, "frames": []}
    board = chess.Board(); positions = 0
    print("Set up the START position, then press Enter to photograph it.")
    try:
        while True:
            view.board = board
            cmd = input(f"[{'empty' if not board.piece_map() else board.fen().split()[0]}] > ").strip()
            if cmd in ("q", "quit"):
                break
            if cmd == "":
                time.sleep(0.8)                                            # hands away from the board
                for k in range(a.burst):
                    fr = cam.grab(); name = f"p{positions:03d}_{k}.jpg"
                    cv2.imwrite(str(out / name), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    meta["frames"].append({"file": name, "fen": board.fen() if board.piece_map() else "empty", "position": positions})
                    time.sleep(0.4)
                positions += 1
                (out / "recording.json").write_text(json.dumps(meta, indent=1))
                print(f"  saved {a.burst} frames (position {positions}). Next: a move, 'random', or q")
                continue
            try:
                if cmd == "start":
                    board = chess.Board()
                elif cmd == "empty":
                    board = chess.Board(None)
                elif cmd.startswith("fen "):
                    board = chess.Board(cmd[4:])
                elif cmd == "undo":
                    board.pop()
                elif cmd == "random":
                    mv = random.choice(list(board.legal_moves)); print(f"  move: {board.san(mv)} ({mv.uci()})"); board.push(mv)
                else:
                    try:
                        mv = board.parse_uci(cmd)
                    except ValueError:
                        mv = board.parse_san(cmd)
                    board.push(mv)
                print("  now set the board like that, then press Enter")
            except (ValueError, IndexError) as exc:
                print(f"  not understood: {exc}")
    finally:
        cam.release(); cv2.destroyAllWindows()
        (out / "recording.json").write_text(json.dumps(meta, indent=1))
        print(f"{len(meta['frames'])} frames from {positions} positions -> {out}")


if __name__ == "__main__":
    main()
