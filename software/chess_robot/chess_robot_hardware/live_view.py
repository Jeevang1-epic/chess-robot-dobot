"""Live camera window + video recording for the robot chess game.

One background thread owns the Hikrobot camera: it keeps grabbing frames, draws the game status on them,
shows them in a window and writes them to an MP4 in the run folder (local only, never committed).
The game logic asks this thread for fresh frames, so the camera is opened exactly once per game.
Keys in the window: P pause, C continue, N new game, E (or Q / Esc) end, Up / Down arrow (or + / -) brighter / darker.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import chess
import cv2
import numpy as np

from .piece_vision import SQ_MM
from .robot_demo import Vision, open_camera_with_retry, square_xy
from .safety import SafetyFault

WINDOW = "Chess Robot - live"
DISPLAY_W, DISPLAY_H = 1296, 972


class LiveCamera(threading.Thread):
    def __init__(self, cfg, run_dir: Path, *, show_window=True, record=True, fps=8.0):
        super().__init__(daemon=True)
        self.cfg = cfg; self.reopens = 0
        self.cap = open_camera_with_retry(cfg)
        self.lock = threading.Lock()
        self.frame = None
        self.count = 0
        self.stop_flag = False
        self.quit_requested = False
        import queue
        self.key_cmds = queue.Queue()   # P / C / N / E pressed in the window
        self.show_window = show_window
        self.video_path = run_dir / "game_video.mp4" if record else None
        self.fps = fps
        self.writer = None
        self.status = {"title": "", "lines": [], "banner": None, "banner_color": (0, 0, 255), "highlight": []}
        self.geometry = Vision(cfg, open_camera=False)   # projection only
        self.error = None
        self.aux = None                                  # optional extra cameras (aux_cameras.py)

    # ---------- thread ----------
    def _grab_loop(self):
        """Dedicated camera reader: drains frames at native camera FPS, never blocked by MP4 encoding or GUI."""
        try:
            last_ok = time.time()
            while not self.stop_flag:
                ok, f = self.cap.read()
                if not ok or f is None:
                    if time.time() - last_ok > 3.0:
                        # no frame for 3 s (2026-11-28: the camera stopped mid-move): reopen it instead of stopping the game
                        print("camera gave no frame for 3 s - reopening it", flush=True)
                        try:
                            self.cap.release()
                        except Exception:                      # noqa: BLE001
                            pass
                        try:
                            self.cap = open_camera_with_retry(self.cfg); self.reopens += 1
                            print(f"camera reopened ({self.reopens})", flush=True)
                        except Exception as exc:               # noqa: BLE001 - keep trying while the game waits
                            print(f"camera reopen failed: {exc}", flush=True); time.sleep(2.0)
                        last_ok = time.time()
                    time.sleep(0.01)
                    continue
                last_ok = time.time()
                with self.lock:
                    self.frame = f
                    self.count += 1
        except Exception as exc:  # keep the reason for the game loop
            self.error = exc

    def run(self):
        grabber = threading.Thread(target=self._grab_loop, daemon=True)
        grabber.start()
        try:
            last_shown = 0
            next_write = 0.0
            write_period = 1.0 / max(float(self.fps), 1.0)
            while not self.stop_flag:
                with self.lock:
                    c, f = self.count, self.frame
                if f is None or c == last_shown:
                    time.sleep(0.01)
                    continue
                last_shown = c
                disp = self.render(f)
                now = time.monotonic()
                if self.video_path is not None and now >= next_write:
                    if self.writer is None:
                        self.writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                                      (disp.shape[1], disp.shape[0]))
                    self.writer.write(disp)
                    next_write = now + write_period
                if self.show_window:
                    try:
                        cv2.imshow(WINDOW, disp)
                    except cv2.error as exc:           # OpenCV without GUI (headless build): keep playing, video only
                        print(f"(no camera window: {str(exc).splitlines()[-1][:120]}; the game video is still recorded)", flush=True)
                        self.show_window = False
                        continue
                    kx = cv2.waitKeyEx(1)
                    if kx in (2490368, 65362, ord("+"), ord("=")):       # Up arrow (Windows / Linux) or +: brighter
                        self.key_cmds.put("bright+"); continue
                    if kx in (2621440, 65364, ord("-"), ord("_")):       # Down arrow or -: darker
                        self.key_cmds.put("bright-"); continue
                    k = kx & 0xFF if 0 <= kx < 0x10000 else 255
                    if k in (ord("q"), ord("Q"), 27):
                        self.quit_requested = True
                    elif k in (ord("p"), ord("P")):
                        self.key_cmds.put("p")
                    elif k in (ord("c"), ord("C")):
                        self.key_cmds.put("c")
                    elif k in (ord("n"), ord("N")):
                        self.key_cmds.put("n")
                    elif k in (ord("e"), ord("E")):
                        self.key_cmds.put("e")
        except Exception as exc:  # keep the reason for the game loop
            self.error = exc
        finally:
            self.stop_flag = True
            grabber.join(timeout=3.0)
            if self.writer is not None:
                self.writer.release()
            self.cap.release()
            if self.show_window:
                cv2.destroyAllWindows()

    def grab(self, timeout_s=25.0):
        """A full-resolution frame captured after this call (never a stale buffered image)."""
        with self.lock:
            c0 = self.count
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            if self.error is not None:
                raise SafetyFault(f"camera stopped: {self.error}")
            with self.lock:
                if self.count >= c0 + 2 and self.frame is not None:
                    return self.frame.copy()
            time.sleep(0.02)
        raise SafetyFault("camera returned no frame (re-plug the camera USB cable / close the MVS viewer)")

    def release(self):
        aux = getattr(self, "aux", None)
        if aux is not None:
            aux.stop()
        self.stop_flag = True
        self.join(timeout=5.0)

    # ---------- overlay ----------
    def set(self, **kw):
        with self.lock:
            self.status.update(kw)

    def render(self, frame):
        disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
        with self.lock:
            st = {k: (list(v) if isinstance(v, list) else v) for k, v in self.status.items()}
        for sq, color in st.get("highlight", []):
            x, y = square_xy(sq); h = SQ_MM / 2
            pts = np.array([self.geometry.project(x + dx, y + dy, 0.0) for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))]) / 2.0
            cv2.polylines(disp, [pts.astype(np.int32)], True, color, 3)
        lines = [st.get("title", "")] + st.get("lines", [])
        panel_h = 24 + 26 * len(lines)
        over = disp.copy()
        cv2.rectangle(over, (8, 8), (560, 8 + panel_h), (0, 0, 0), -1)
        disp = cv2.addWeighted(over, 0.55, disp, 0.45, 0)
        for i, text in enumerate(lines):
            cv2.putText(disp, str(text)[:58], (18, 34 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62 if i else 0.7,
                        (255, 255, 255) if i else (0, 255, 255), 1 if i else 2, cv2.LINE_AA)
        if st.get("banner"):
            (tw, th), _ = cv2.getTextSize(st["banner"], cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            x0 = (DISPLAY_W - tw) // 2
            cv2.rectangle(disp, (x0 - 16, DISPLAY_H - 90), (x0 + tw + 16, DISPLAY_H - 90 + th + 30), st.get("banner_color", (0, 0, 255)), -1)
            cv2.putText(disp, st["banner"], (x0, DISPLAY_H - 90 + th + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(disp, time.strftime("%H:%M:%S"), (DISPLAY_W - 130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        aux = getattr(self, "aux", None)
        if aux is not None:
            try:
                from .aux_cameras import paste_thumbnails
                disp = paste_thumbnails(disp, aux.thumbnails())
            except Exception:                                   # noqa: BLE001 - never stop the window for these
                pass
        cv2.putText(disp, "P pause  C continue  N new  E end  Up/Down brightness", (DISPLAY_W - 560, DISPLAY_H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return disp


class LiveVision(Vision):
    """Vision helpers whose frames come from the LiveCamera thread."""

    def __init__(self, cfg, cam: LiveCamera):
        super().__init__(cfg, open_camera=False)
        self.cam = cam
        self.cap = cam          # .release() stops the camera thread

    def grab(self):
        return self.cam.grab()


def square_name_list(squares):
    return " ".join(chess.square_name(s) for s in squares)
