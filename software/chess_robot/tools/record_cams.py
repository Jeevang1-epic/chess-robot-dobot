"""Record USB cameras (laptop webcam side view, SO-101 wrist camera) to MP4 while the robot works - for posts and as
a record of every session, next to the game's own logs.

  python tools/record_cams.py                         # laptop (index 1) + wrist (index 0), until Ctrl+C or the stop file
  python tools/record_cams.py --cams laptop=1 --out .runtime/so101_session_x
Stop from another program: create the file STOP in the output folder. Each video has the time stamped in the corner.
"""
from __future__ import annotations

import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[3]


def open_cam(index, size=(1280, 720)):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    return cap


def record(name, index, out, stop, fps=20.0, cap=None):
    cap = cap if cap is not None else open_cam(index)
    ok, f = cap.read()
    if not ok:
        print(f"{name} (index {index}): no picture - skipped", flush=True); return
    h, w = f.shape[:2]
    vw = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"{name} (index {index}): recording {w}x{h} -> {out / (name + '.mp4')}", flush=True)
    n, t_next, t_snap = 0, time.time(), 0.0
    while not stop.is_set():
        ok, f = cap.read()
        if not ok:
            time.sleep(0.05); continue
        if time.time() >= t_snap:                         # latest picture for other programs (once a second)
            cv2.imwrite(str(out / f"latest_{name}.tmp.jpg"), f)
            Path(out / f"latest_{name}.tmp.jpg").replace(out / f"latest_{name}.jpg"); t_snap = time.time() + 1.0
        if time.time() >= t_next:                         # constant frame rate in the file
            cv2.putText(f, datetime.now().strftime("%H:%M:%S"), (12, h - 16), 0, 0.8, (255, 255, 255), 2)
            vw.write(f); n += 1; t_next += 1.0 / fps
    vw.release(); cap.release()
    print(f"{name}: {n} frames ({n / fps:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cams", nargs="+", default=["laptop=1", "wrist=0"], help="name=DirectShow index")
    ap.add_argument("--out", default=str(REPO / ".runtime" / f"so101_session_{datetime.now():%Y%m%d_%H%M%S}"))
    ap.add_argument("--fps", type=float, default=20.0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event(); threads = []
    caps = []
    for spec in a.cams:                                   # open one after another: DirectShow fails on parallel opens
        name, idx = spec.split("="); caps.append((name, int(idx), open_cam(int(idx)))); time.sleep(0.5)
    for name, idx, cap in caps:
        t = threading.Thread(target=record, args=(name, idx, out, stop, a.fps, cap)); t.start(); threads.append(t)
    try:
        while not (out / "STOP").exists() and any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    stop.set()
    for t in threads:
        t.join(timeout=10)
    print(f"videos in {out}", flush=True)


if __name__ == "__main__":
    main()
