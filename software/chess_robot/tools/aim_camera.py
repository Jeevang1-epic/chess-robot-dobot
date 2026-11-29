"""Live camera aiming window (read-only, no robot command): where the camera hangs relative to the board and the Dobot(s),
from the table markers 40-43 (3 or more seen) or - without measured markers, e.g. a new board - from the board itself
(start position set up, or the empty board).

  .runtime\\so101-venv\\Scripts\\python.exe software/chess_robot/tools/aim_camera.py               (big board)
  set CHESS_BOARD=small  then the same command                                                    (small board)
  (q or Esc in the window = quit)

Good: verdict "OK" in green - whole board in the picture, the parked suction cup of every arm in use in the picture, and
the camera not straight above a Dobot (it would see the suction box on top of the cup: that arm cannot be calibrated or
steered, and its parked arm covers the squares in front of it). The window says which way to move the camera otherwise.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.board_registration import (detect_anchors, pose_from_anchor_centres, pose_from_empty_board,  # noqa: E402
                                                      pose_from_start_position)
from chess_robot_hardware.piece_vision import SQ_MM  # noqa: E402
from chess_robot_hardware.robot_demo import BOARD_NAME, CFG_PATH, open_camera_with_retry  # noqa: E402

OVER_ARM_MM = 180.0
CUP_SIDE_MIN_MM = 300.0         # camera this far sideways from each parked cup: it sees the cup beside the servo box
                                # (2026-11-28: straight above the arms the box hid the cups - calibration went 40 mm off)
BOARD_BORDER_MM = 18.0          # printed border round the squares (both folding boards ~18 mm)
PARKED_CUP_R_MM = 124.0         # parked cup: ~124 mm from the base axis towards the board, ~90 mm above it
PARKED_CUP_Z_MM = 90.0
SNAPSHOT = None                 # --snapshot PATH: the window picture saved every 3 s (remote help)
BOARD_SEARCH_S = 1.5            # the board-only pose (chessboard detector) is slower: at most every 1.5 s


def main():
    cfg = json.loads(CFG_PATH.read_text()); intr = json.loads((HERE.parents[3] / cfg["intrinsics_path"]).read_text())
    K = np.array(intr["camera_matrix_K"], float); dist = np.array(intr["distortion_coeffs"], float).ravel()
    anchors = {str(k): v for k, v in (cfg.get("board_anchors_mm") or {}).items()}
    used = [cfg["single_arm"]] if cfg.get("single_arm") in ("right", "left") else ["right", "left"]
    arms = {cfg["arms"][s]["name"]: np.array(cfg["arms"][s]["axis"], float) for s in used}
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    cap = open_camera_with_retry(cfg)
    win = f"AIM CAMERA ({BOARD_NAME} board) - q = quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1296, 972)
    T = np.array(cfg["camera_T_board"], float); last_print = 0.0; last_search = 0.0; source = None
    e = 4 * SQ_MM + BOARD_BORDER_MM
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                time.sleep(0.05); continue
            seen = detect_anchors(f, det)
            show = f.copy()
            for k, uv in seen.items():
                cv2.circle(show, (int(uv[0]), int(uv[1])), 60, (0, 255, 0), 6)
                cv2.putText(show, str(k), (int(uv[0]) + 65, int(uv[1])), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 5)
            lines = [f"{BOARD_NAME} board, {SQ_MM:.1f} mm squares - markers seen: {sorted(seen)}"]
            usable = {k: v for k, v in seen.items() if str(k) in anchors}
            colour = (0, 200, 255); pose = None
            if len(usable) >= 3:
                try:
                    pose = pose_from_anchor_centres(K, dist, usable, anchors, T); source = "markers"
                except Exception as ex:                                       # noqa: BLE001
                    lines.append(f"marker pose failed ({ex})")
            elif time.time() - last_search >= BOARD_SEARCH_S:
                last_search = time.time()
                pose = pose_from_start_position(f, K, dist); source = "start position" if pose is not None else None
                if pose is None:
                    pose = pose_from_empty_board(f, K, dist, T, wh=(f.shape[1], f.shape[0]))
                    source = "empty board (White's side from the last pose: set up the pieces to be sure)" if pose is not None else None
            elif source and not source.startswith("markers"):
                pose = T                                                      # last board pose between searches
            if pose is not None:
                T = pose
                c = -T[:3, :3].T @ T[:3, 3] * 1000.0
                lines.append(f"camera at x {c[0]:+.0f} mm, y {c[1]:+.0f} mm, height {c[2]:.0f} mm (board centre = 0) - from {source}")
                R, t = T[:3, :3], T[:3, 3]
                rvec = cv2.Rodrigues(R)[0]

                def px(pts):
                    return cv2.projectPoints(np.array(pts, float) / 1000.0, rvec, t, K, dist)[0].reshape(-1, 2)
                corners = px([[-e, -e, 0], [e, -e, 0], [e, e, 0], [-e, e, 0]])
                cv2.polylines(show, [corners.astype(np.int32)], True, (0, 255, 0), 6)
                a1 = px([[-3.5 * SQ_MM, -3.5 * SQ_MM, 0]])[0]
                cv2.putText(show, "a1", (int(a1[0]), int(a1[1])), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)
                W, Hh = f.shape[1], f.shape[0]
                inside = lambda p: 30 <= p[0] <= W - 30 and 30 <= p[1] <= Hh - 30    # noqa: E731
                problems = []
                if not all(inside(p) for p in corners):
                    problems.append("board corner outside the picture: move / raise the camera")
                for n, a in arms.items():
                    toward = -a / max(np.linalg.norm(a), 1e-6)
                    cup = px([[*(a + toward * PARKED_CUP_R_MM), PARKED_CUP_Z_MM]])[0]
                    cv2.circle(show, (int(cup[0]), int(cup[1])), 45, (255, 0, 255), 6)
                    if not inside(cup):
                        problems.append(f"{n}'s parked cup outside the picture: turn / move the camera towards {n}")
                    d = float(np.hypot(*(c[:2] - a)))
                    cup_xy = a + toward * PARKED_CUP_R_MM; dc = float(np.hypot(*(c[:2] - cup_xy)))
                    if d < OVER_ARM_MM:
                        problems.append(f"TOO CLOSE above {n} ({d:.0f} mm): move the camera towards a board side")
                    elif dc < CUP_SIDE_MIN_MM:
                        problems.append(f"{n}'s cup seen from above ({dc:.0f} mm sideways, need {CUP_SIDE_MIN_MM:.0f}): "
                                        "move the camera towards the a-file or h-file side of the board")
                if c[2] < 900:
                    problems.append("camera low: raise it (~1.2-1.3 m)")
                if problems:
                    lines += problems[:3]; colour = (0, 0, 255)
                else:
                    lines.append("OK: whole board in view, both parked cups seen from the side - keep the camera here"); colour = (0, 200, 0)
            else:
                lines.append("board not found: show 3 markers, or the empty board / start position fully in view")
            for i, tx in enumerate(lines):
                cv2.rectangle(show, (0, 10 + i * 70), (f.shape[1], 75 + i * 70), (0, 0, 0), -1)
                cv2.putText(show, tx, (20, 60 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, colour if i else (255, 255, 255), 4)
            cv2.imshow(win, cv2.resize(show, (1296, 972)))
            if time.time() - last_print > 3.0:
                print(" | ".join(lines), flush=True); last_print = time.time()
                if SNAPSHOT:
                    cv2.imwrite(SNAPSHOT, cv2.resize(show, (1037, 778)))
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--snapshot" in sys.argv:
        SNAPSHOT = sys.argv[sys.argv.index("--snapshot") + 1]
    main()
