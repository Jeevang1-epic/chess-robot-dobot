"""Live camera aiming window (read-only, no robot command): the overhead camera picture with the table markers 40-43
marked, and - once 3 or more markers are seen - where the camera hangs relative to the board and the two Dobots.

  .runtime\\so101-venv\\Scripts\\python.exe software/chess_robot/tools/aim_camera.py        (q or Esc in the window = quit)

Good: all 4 markers green, whole board and both Dobots' parked suction cups in the picture, verdict "OK". A camera
straight above a Dobot sees its suction box on top of the cup (that arm cannot be calibrated or steered) and its parked
arm covers the squares in front of it: the window then says which arm and which way to move the camera.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.board_registration import detect_anchors, pose_from_anchor_centres  # noqa: E402
from chess_robot_hardware.robot_demo import CFG_PATH, open_camera_with_retry  # noqa: E402

OVER_ARM_MM = 180.0


def main():
    cfg = json.loads(CFG_PATH.read_text()); intr = json.loads((HERE.parents[3] / cfg["intrinsics_path"]).read_text())
    K = np.array(intr["camera_matrix_K"], float); dist = np.array(intr["distortion_coeffs"], float).ravel()
    anchors = {str(k): v for k, v in (cfg.get("board_anchors_mm") or {}).items()}
    arms = {a["name"]: np.array(a["axis"], float) for a in cfg["arms"].values()}
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    cap = open_camera_with_retry(cfg)
    win = "AIM CAMERA - q = quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1296, 972)
    T = np.array(cfg["camera_T_board"], float); last = 0.0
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
            lines = [f"markers seen: {sorted(seen)} of [40, 41, 42, 43]"]
            usable = {k: v for k, v in seen.items() if str(k) in anchors}
            colour = (0, 200, 255)
            if len(usable) >= 3:
                try:
                    T = pose_from_anchor_centres(K, dist, usable, anchors, T)
                    c = -T[:3, :3].T @ T[:3, 3] * 1000.0
                    lines.append(f"camera at x {c[0]:+.0f} mm, y {c[1]:+.0f} mm, height {c[2]:.0f} mm (board centre = 0)")
                    near = [(n, float(np.hypot(*(c[:2] - a)))) for n, a in arms.items()]
                    bad = [(n, d) for n, d in near if d < OVER_ARM_MM]
                    if bad:
                        n, d = bad[0]; a = arms[n]; away = c[:2] - a
                        lines.append(f"TOO CLOSE above {n} ({d:.0f} mm): move the camera towards the board side (a- or h-file)")
                        colour = (0, 0, 255)
                    elif c[2] < 900:
                        lines.append("camera low: raise it (~1.2-1.3 m) so both Dobots fit in the picture"); colour = (0, 140, 255)
                    else:
                        lines.append("OK: camera beside / above the board, clear of both Dobots - keep it here"); colour = (0, 200, 0)
                except Exception as e:                              # noqa: BLE001
                    lines.append(f"camera position not computed ({e})")
            elif len(seen) < 3:
                lines.append("show at least 3 of the 4 markers")
            for i, t in enumerate(lines):
                cv2.rectangle(show, (0, 10 + i * 70), (2592, 75 + i * 70), (0, 0, 0), -1)
                cv2.putText(show, t, (20, 60 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.7, colour if i else (255, 255, 255), 4)
            cv2.imshow(win, cv2.resize(show, (1296, 972)))
            if time.time() - last > 3.0:
                print(" | ".join(lines), flush=True); last = time.time()
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
