"""Record a hand-guided demonstration on a Dobot (read-only: no command is sent to the arm).

The operator holds the forearm unlock button and moves the cup over / onto squares, pausing ~2 s at each. The arm's
joint angles and x/y/z are logged ~5 times a second; every pause (still for 1.5 s, after moving >= 15 mm) is a
"stop" with a camera photo. Output: .runtime/hand_demo_<time>/ (poses.jsonl, stops.json, stop_NN.jpg).

  .runtime\\so101-venv\\Scripts\\python.exe software/chess_robot/tools/record_hand_demo.py --port COM6 --minutes 5
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.dobot_adapter import (DobotUSBTransport, ReadOnlySerialGuard, open_dobot_serial_no_reset,  # noqa: E402
                                                verify_dobot_port_serial)
from chess_robot_hardware.guarded_motion import controller_frame_limits  # noqa: E402
from chess_robot_hardware.robot_demo import CFG_PATH, REPO, open_camera_with_retry  # noqa: E402

SERIALS = {"COM6": "58E9040942"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--minutes", type=float, default=5.0)
    a = ap.parse_args()
    out = REPO / ".runtime" / f"hand_demo_{datetime.now():%Y%m%d_%H%M%S}"; out.mkdir(parents=True)
    cfg = json.loads(CFG_PATH.read_text())
    verify_dobot_port_serial(a.port, expected_serial=SERIALS.get(a.port))
    raw = open_dobot_serial_no_reset(a.port)
    t = DobotUSBTransport(ReadOnlySerialGuard(raw), controller_frame_limits(0.0, 0.0), allow_writes=False, mode="readonly_check")
    cap = open_camera_with_retry(cfg)
    stops, prev_stop, still_since, last = [], None, None, None
    t_end = time.time() + a.minutes * 60.0
    print(f"recording {a.minutes:.0f} min -> {out}", flush=True)
    try:
        with open(out / "poses.jsonl", "w") as log:
            while time.time() < t_end:
                ok, frame = cap.read()
                p = t.read_pose_raw()
                rec = {"t": round(time.time(), 2), **{k: round(float(getattr(p, k)), 3) for k in
                                                     ("x_mm", "y_mm", "z_mm", "r_deg", "j1_deg", "j2_deg", "j3_deg", "j4_deg")}}
                log.write(json.dumps(rec) + "\n"); log.flush()
                xyz = np.array([rec["x_mm"], rec["y_mm"], rec["z_mm"]])
                ref = prev_stop if prev_stop is not None else xyz
                moved = float(np.linalg.norm(xyz[:2] - ref[:2])) if prev_stop is not None else 99.0
                step = 99.0 if last is None else float(np.linalg.norm(xyz - last)); last = xyz
                if step < 0.6 and moved >= 15.0:
                    still_since = still_since or time.time()
                    if time.time() - still_since >= 1.5:
                        n = len(stops) + 1; stops.append({"stop": n, **rec})
                        if ok:
                            cv2.imwrite(str(out / f"stop_{n:02d}.jpg"), cv2.resize(frame, (1296, 972)))
                        (out / "stops.json").write_text(json.dumps(stops, indent=1))
                        print(f"STOP {n}: x {rec['x_mm']:.1f} y {rec['y_mm']:.1f} z {rec['z_mm']:.1f}  "
                              f"J1 {rec['j1_deg']:.1f} J2 {rec['j2_deg']:.1f} J3 {rec['j3_deg']:.1f} "
                              f"(r {math.hypot(rec['x_mm'], rec['y_mm']):.0f} mm)", flush=True)
                        prev_stop, still_since = xyz, None
                else:
                    still_since = None
                time.sleep(0.15)
    finally:
        cap.release(); raw.close()
    print(f"{len(stops)} stops recorded -> {out}", flush=True)


if __name__ == "__main__":
    main()
