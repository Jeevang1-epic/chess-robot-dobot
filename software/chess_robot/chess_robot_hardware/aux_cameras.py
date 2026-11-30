"""Optional extra cameras during a game: the laptop webcam, a phone used as a USB / IP webcam, any USB camera.

They are never required and never decide anything: every camera found is shown as a small picture in the game window
and recorded next to the game video (close-up of the suction cup for the audience and for finding problems later).
A camera that is missing, slow to open or stops giving frames is simply left out - the game never waits for one.
The main (pole) camera stays the only one the game reads the board from.

config "aux_cameras": {"indices": [0, 1, 2, 3], "urls": ["http://192.168.1.20:8080/video"], "fps": 5}
(urls: phone IP-webcam apps); the game's --no-aux-cams switches them off.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

THUMB_WH = (256, 192)
REC_WH = (640, 480)
MAX_FAILS = 25                       # consecutive bad reads before a camera is dropped


class AuxCameras(threading.Thread):
    def __init__(self, run_dir: Path, indices=(0, 1, 2, 3), urls=(), fps=5.0, record=True, log=None):
        super().__init__(daemon=True)
        self.run_dir = Path(run_dir); self.indices = list(indices); self.urls = list(urls)
        self.fps = float(fps); self.record = record; self.log = log or (lambda *a, **k: None)
        self.lock = threading.Lock(); self.thumbs = {}; self.stop_flag = False; self.names = []

    # ---------- opening (in this thread: DirectShow can take seconds) ----------
    @staticmethod
    def _try_open(src):
        try:
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
            if not cap.isOpened():
                cap.release(); return None
            if isinstance(src, int):
                # small compressed video: a webcam's default (1080p uncompressed) shares the USB with the pole camera
                # and starved it (30 Nov: identical calibration photos, COM6 not calibrated with a 3rd camera)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, REC_WH[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REC_WH[1])
                cap.set(cv2.CAP_PROP_FPS, 10)
            for _ in range(15):                                  # first frames are often empty or black
                ok, f = cap.read()
                if not ok or f is None or not f.size:
                    time.sleep(0.1); continue
                if float(f.mean()) < 12.0:                       # still black (camera warming up): judge a later one
                    time.sleep(0.1); continue
                if f.ndim == 3 and float(np.abs(f[..., 0].astype(np.int16) - f[..., 2].astype(np.int16)).mean()) < 3.0:
                    break                                        # grey only: a laptop's IR face-login camera - no use
                return cap
            cap.release()
        except Exception:                                        # noqa: BLE001 - an extra camera never stops the game
            pass
        return None

    def run(self):
        caps, writers, fails = {}, {}, {}
        try:
            for src in self.indices + self.urls:
                if self.stop_flag:
                    return
                cap = self._try_open(src)
                if cap is None:
                    continue
                name = f"cam{src}" if isinstance(src, int) else f"ip{len(caps)}"
                caps[name] = cap; fails[name] = 0
                if self.record:
                    writers[name] = cv2.VideoWriter(str(self.run_dir / f"aux_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    self.fps, REC_WH)
            self.names = list(caps)
            self.log("aux_cameras", found=self.names)
            if caps:
                print(f"Extra cameras: {', '.join(self.names)} (shown in the window and recorded; the pole camera reads "
                      "the board)", flush=True)
            period = 1.0 / max(self.fps, 0.5)
            while not self.stop_flag and caps:
                t0 = time.time()
                for name in list(caps):
                    try:
                        ok, f = caps[name].read()
                    except Exception:                            # noqa: BLE001
                        ok, f = False, None
                    if not ok or f is None or not f.size:
                        fails[name] += 1
                        if fails[name] >= MAX_FAILS:             # unplugged / app closed: drop it, keep the others
                            self.log("aux_camera_dropped", camera=name)
                            caps.pop(name).release(); w = writers.pop(name, None)
                            if w is not None:
                                w.release()
                            with self.lock:
                                self.thumbs.pop(name, None)
                        continue
                    fails[name] = 0
                    rec = cv2.resize(f, REC_WH)
                    if name in writers:
                        writers[name].write(rec)
                    th = cv2.resize(f, THUMB_WH)
                    cv2.putText(th, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                    with self.lock:
                        self.thumbs[name] = th
                time.sleep(max(0.0, period - (time.time() - t0)))
        except Exception as exc:                                 # noqa: BLE001
            self.log("aux_cameras_failed", reason=str(exc))
        finally:
            for c in caps.values():
                try:
                    c.release()
                except Exception:                                # noqa: BLE001
                    pass
            for w in writers.values():
                w.release()

    def thumbnails(self):
        with self.lock:
            return [self.thumbs[k] for k in sorted(self.thumbs)]

    def stop(self):
        self.stop_flag = True
        self.join(timeout=3.0)


def paste_thumbnails(disp, thumbs, margin=8):
    """Small pictures of the extra cameras down the right edge of the game window (below the clock)."""
    if not thumbs:
        return disp
    H, W = disp.shape[:2]; tw, th = THUMB_WH; y = 44
    for t in thumbs:
        if y + th > H - 40:
            break
        disp[y:y + th, W - tw - margin:W - margin] = t
        cv2.rectangle(disp, (W - tw - margin, y), (W - margin, y + th), (0, 255, 255), 1)
        y += th + margin
    return disp


def blank_thumbnail():
    return np.zeros((THUMB_WH[1], THUMB_WH[0], 3), np.uint8)
