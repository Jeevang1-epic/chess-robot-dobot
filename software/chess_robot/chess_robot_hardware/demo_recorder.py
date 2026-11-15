"""Record the Hikrobot camera to MP4 until a STOP file appears (demo evidence for supervised motion).

Usage: python -m chess_robot_hardware.demo_recorder <out_dir> [--max-s 600] [--serial 00DA8639425]
Writes: out_dir/demo.mp4 (half resolution, timestamp overlay), first_frame.png, last_frame.png,
snap_<name>.png whenever out_dir/REQ_<name> is created, recorder.json. Create out_dir/STOP to end.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from .camera_pipeline import MvsIndustrialCameraCapture


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--max-s", type=float, default=600.0)
    ap.add_argument("--serial", default="00DA8639425")
    ap.add_argument("--exposure-us", type=float, default=10000.0)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cap = MvsIndustrialCameraCapture(serial_number=args.serial, exposure_time_us=args.exposure_us)
    writer = None
    frames = 0
    t0 = time.monotonic()
    last = None
    try:
        while time.monotonic() - t0 < args.max_s and not (out / "STOP").exists():
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if frames == 0:
                # Hand out only the newest frame (no buffered backlog): snapshots must show the live scene.
                cam = getattr(cap, "_cam", None)
                if cam is not None and hasattr(cam, "MV_CC_SetGrabStrategy"):
                    cam.MV_CC_SetGrabStrategy(1)  # MV_GrabStrategy_LatestImagesOnly
                cv2.imwrite(str(out / "first_frame.png"), frame)
                (out / "READY").write_text(datetime.now().isoformat(), encoding="utf-8")
            for req in [q for q in out.iterdir() if q.name.startswith("REQ_")]:
                cv2.imwrite(str(out / f"snap_{req.name[4:]}.png"), frame)
                req.unlink()
            small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
            cv2.putText(small, datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6.0,
                                         (small.shape[1], small.shape[0]))
            writer.write(small)
            last = frame
            frames += 1
    finally:
        if last is not None:
            cv2.imwrite(str(out / "last_frame.png"), last)
        if writer is not None:
            writer.release()
        cap.release()
        (out / "recorder.json").write_text(json.dumps({
            "frames": frames, "duration_s": round(time.monotonic() - t0, 2),
            "fps_written": 6.0, "stopped_by_file": (out / "STOP").exists(),
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
