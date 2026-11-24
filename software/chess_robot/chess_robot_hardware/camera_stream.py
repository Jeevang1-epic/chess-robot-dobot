"""Background camera reader (Hikrobot from the calibration config, or any OpenCV camera index).

Keeps only the newest frame; grab() returns a frame captured after the call (never a stale buffered image).
"""
from __future__ import annotations

import threading
import time

import cv2

from .safety import SafetyFault


class CameraStream(threading.Thread):
    def __init__(self, source="hik", cfg=None, show=None):
        super().__init__(daemon=True)
        if str(source) == "hik":
            from .robot_demo import open_camera_with_retry
            self.cap = open_camera_with_retry(cfg)
        else:
            self.cap = cv2.VideoCapture(int(source))
            if not self.cap.isOpened():
                raise SafetyFault(f"camera {source} could not be opened")
        self.show = show                      # optional callback(frame) on the camera thread (windows)
        self.frame, self.n, self.lock, self.stop_flag, self.error = None, 0, threading.Lock(), False, None

    def run(self):
        try:
            while not self.stop_flag:
                ok, f = self.cap.read()
                if not ok or f is None:
                    time.sleep(0.03); continue
                with self.lock:
                    self.frame = f; self.n += 1
                if self.show is not None:
                    self.show(f)
        except Exception as exc:              # noqa: BLE001 - reported by grab()
            self.error = exc
        finally:
            self.cap.release()

    def grab(self, timeout_s=5.0):
        with self.lock:
            n0 = self.n
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            if self.error is not None:
                raise SafetyFault(f"camera stopped: {self.error}")
            with self.lock:
                if self.n >= n0 + 2 and self.frame is not None:
                    return self.frame.copy()
            time.sleep(0.02)
        raise SafetyFault("camera returned no frame (check the cable / close other camera programs)")

    def latest(self):
        """Newest frame without waiting (None before the first one)."""
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.stop_flag = True
        self.join(timeout=5.0)
