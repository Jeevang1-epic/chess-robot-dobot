"""Camera geometry for learned piece recognition: top-down board warp, square crops, labels and move inference.

Real chess pieces carry no tags, so the camera only has to answer, per square: empty, white piece or black piece.
The game already knows which piece stands where (start position + every move), so that is enough to follow a game:
the observed move is the legal move whose resulting occupancy best explains the classifier's per-square
probabilities (captures change a square's colour, castling and en passant change four / three squares).

Training labels come for free from the tagged-cube games: in every frame whose tag detections match a position of
that game exactly, each square's label is known (see tools/build_piece_dataset.py). No torch import here.
"""
from __future__ import annotations

import math

import chess
import cv2
import numpy as np

CLASSES = ("empty", "white", "black")
CLS = {name: i for i, name in enumerate(CLASSES)}
from .board_profile import SQUARE_MM as SQ_MM   # 34.875 big board (default), 30 small board
PX_PER_SQ = 64                  # top-down warp resolution
MARGIN_SQ = 0.5                 # warp margin around the board (squares)
CROP_PX = 96                    # square crop = 1.5 squares, so tall pieces leaning outward stay inside
CALIB_WH = (2592, 1944)         # resolution of the stored camera intrinsics


def square_xy(sq: int):
    return (-3.5 * SQ_MM + chess.square_file(sq) * SQ_MM, -3.5 * SQ_MM + chess.square_rank(sq) * SQ_MM)


def rigid_fit_2d(measured, true):
    """(theta_rad, t) with true ~= R(theta) @ measured + t; one point gives a pure translation."""
    m = np.array(measured, float); q = np.array(true, float)
    if len(m) == 1:
        return 0.0, q[0] - m[0]
    mc, qc = m.mean(0), q.mean(0); A, B = m - mc, q - qc
    th = math.atan2(float(np.sum(A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0])), float(np.sum(A[:, 0] * B[:, 0] + A[:, 1] * B[:, 1])))
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return th, qc - R @ mc


def occupancy(board: chess.Board) -> dict[int, int]:
    """{square: class index} for the occupied squares of a position (empty squares are omitted)."""
    return {sq: CLS["white"] if pc.color == chess.WHITE else CLS["black"] for sq, pc in board.piece_map().items()}


def occupancy_key(occ: dict[int, int]) -> frozenset:
    return frozenset(occ.items())


def label_vector(occ: dict[int, int]) -> np.ndarray:
    y = np.zeros(64, np.uint8)
    for sq, c in occ.items():
        y[sq] = c
    return y


class BoardCamera:
    """Pinhole + distortion camera looking at the board plane. T = board->camera (metres), board frame in mm."""

    def __init__(self, K, dist, T, frame_wh, calib_wh=CALIB_WH):
        s = frame_wh[0] / calib_wh[0]
        if abs(frame_wh[1] / calib_wh[1] - s) > 1e-3:
            raise ValueError(f"frame {frame_wh} is not a scaled copy of the calibration resolution {calib_wh}")
        self.K = np.array(K, float).copy(); self.K[:2] *= s
        self.dist = np.array(dist, float).ravel(); self.T = np.array(T, float); self.wh = tuple(frame_wh)
        self._maps = None

    @classmethod
    def from_config(cls, cfg, frame_wh, intrinsics=None):
        import json
        from pathlib import Path
        if intrinsics is None:
            repo = Path(__file__).resolve().parents[3]
            intrinsics = json.loads((repo / cfg["intrinsics_path"]).read_text())
        return cls(intrinsics["camera_matrix_K"], intrinsics["distortion_coeffs"], cfg["camera_T_board"], frame_wh,
                   tuple(intrinsics.get("resolution_wh", CALIB_WH)))

    def project(self, pts_mm):
        p = np.asarray(pts_mm, float).reshape(-1, 3) / 1000.0
        uv, _ = cv2.projectPoints(p, cv2.Rodrigues(self.T[:3, :3])[0], self.T[:3, 3], self.K, self.dist)
        return uv.reshape(-1, 2)

    def ray(self, uv, h_mm):
        """Board (x, y) in mm of image point uv on the horizontal plane at height h_mm."""
        p = cv2.undistortPoints(np.array([[uv]], float), self.K, self.dist).reshape(2)
        Rbc = self.T[:3, :3].T; o = -Rbc @ self.T[:3, 3]; d = Rbc @ np.array([p[0], p[1], 1.0])
        s = (h_mm / 1000 - o[2]) / d[2]
        return (o + s * d)[:2] * 1000

    def correct_drift(self, theta, t_mm):
        """Apply a planar correction measured on the table anchors (true = R(theta) measured + t)."""
        C = np.eye(4); C[:2, :2] = [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
        C[:2, 3] = np.asarray(t_mm, float) / 1000.0
        self.T = self.T @ np.linalg.inv(C); self._maps = None

    # ---------- top-down warp ----------
    @property
    def warp_size(self):
        return int(round((8 + 2 * MARGIN_SQ) * PX_PER_SQ))

    def _warp_maps(self):
        if self._maps is None:
            n = self.warp_size; half = (4 + MARGIN_SQ) * SQ_MM; s = PX_PER_SQ / SQ_MM
            u, v = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
            x = -half + u / s; y = half - v / s                         # image up = rank 8 (+y)
            uv = self.project(np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)).reshape(n, n, 2).astype(np.float32)
            self._maps = (uv[..., 0].copy(), uv[..., 1].copy())
        return self._maps

    def warp(self, frame):
        """Top-down image of the board plane (rank 8 at the top, file a on the left)."""
        mx, my = self._warp_maps()
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def square_centre_px(sq: int):
    half = (4 + MARGIN_SQ) * SQ_MM; s = PX_PER_SQ / SQ_MM; x, y = square_xy(sq)
    return (x + half) * s, (half - y) * s


def square_crops(top) -> np.ndarray:
    """(64, CROP_PX, CROP_PX, 3) crops centred on the squares a1..h8 (python-chess square order)."""
    out = np.zeros((64, CROP_PX, CROP_PX, 3), np.uint8); h = CROP_PX // 2
    for sq in chess.SQUARES:
        u, v = square_centre_px(sq); u0, v0 = int(round(u)) - h, int(round(v)) - h
        out[sq] = top[v0:v0 + CROP_PX, u0:u0 + CROP_PX]
    return out


# ---------- tags (training labels and table anchors) ----------
def make_detector():
    p = cv2.aruco.DetectorParameters(); p.adaptiveThreshWinSizeMax = 53; p.minMarkerPerimeterRate = 0.01
    p.polygonalApproxAccuracyRate = 0.08; p.errorCorrectionRate = 1.0
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)


def detect_tags(det, frame) -> dict[int, np.ndarray]:
    """{tag id: centre pixel}, from the grey image and a contrast-enhanced copy."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame; found = {}
    for im in (g, cv2.createCLAHE(3.0, (8, 8)).apply(g)):
        c, ids, _ = det.detectMarkers(im)
        if ids is not None:
            for cc, i in zip(c, ids.ravel()):
                found.setdefault(int(i), cc[0].mean(0))
    return found


def tag_occupancy(cam: BoardCamera, tags: dict[int, np.ndarray], cube_top_mm: float, max_off_mm=12.0):
    """{square: class} from piece tags 100-131 (100-115 white, 116-131 black); None if two tags share a square
    or a tag on the board is far from any square centre (piece lying between squares / wrong detection)."""
    occ = {}
    for tag, uv in tags.items():
        if not 100 <= tag <= 131:
            continue
        xy = cam.ray(uv, cube_top_mm)
        if max(abs(xy[0]), abs(xy[1])) > 4 * SQ_MM + 10:            # off the board (capture slots)
            continue
        sq = min(chess.SQUARES, key=lambda s: math.dist(square_xy(s), xy))
        if math.dist(square_xy(sq), xy) > max_off_mm or sq in occ:
            return None
        occ[sq] = CLS["white"] if tag <= 115 else CLS["black"]
    return occ


def pose_from_anchors(K, dist, anchor_px: dict, anchors_mm: dict):
    """Board->camera pose (4x4, metres) from >= 4 table anchors seen in the image (for a new camera set-up)."""
    ids = [k for k in anchors_mm if k in anchor_px]
    if len(ids) < 4:
        raise ValueError(f"need 4 table anchors in view, saw {len(ids)}")
    obj = np.array([[anchors_mm[k][0] / 1000, anchors_mm[k][1] / 1000, 0.0] for k in ids])
    img = np.array([anchor_px[k] for k in ids], float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, np.asarray(K, float), np.asarray(dist, float), flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("pose from anchors failed")
    ok, rvec, tvec = cv2.solvePnP(obj, img, np.asarray(K, float), np.asarray(dist, float), rvec, tvec, True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
    return T


def board_camera_from_frame(frame, intr, stored_T, anchors_mm, det):
    """Camera for this frame: pose solved from the four table anchors when all are visible (new camera or venue),
    else the stored pose re-anchored on the visible ones (camera stand drift). Returns (BoardCamera, how)."""
    wh = (frame.shape[1], frame.shape[0]); calib = tuple(intr.get("resolution_wh", CALIB_WH))
    cam = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], stored_T if stored_T is not None else np.eye(4), wh, calib)
    tags = detect_tags(det, frame); px = {k: tags[int(k)] for k in anchors_mm if int(k) in tags}
    if len(px) >= 4:
        cam.T = pose_from_anchors(cam.K, cam.dist, px, anchors_mm); cam._maps = None
        return cam, "pose from the 4 table anchors"
    if stored_T is None:
        raise ValueError(f"only {len(px)} of the 4 table anchors are visible and there is no stored camera pose")
    if px:
        th, t = rigid_fit_2d([cam.ray(uv, 0.0) for uv in px.values()], [anchors_mm[k] for k in px])
        if np.linalg.norm(t) > 40 or abs(math.degrees(th)) > 3:
            raise ValueError(f"camera moved {np.linalg.norm(t):.0f} mm / {math.degrees(th):.1f} deg since the stored pose")
        cam.correct_drift(th, t)
        return cam, f"stored pose re-anchored on {len(px)} anchor(s)"
    return cam, "stored pose (no anchor visible)"


# ---------- move inference from per-square class probabilities ----------
def position_log_likelihood(occ: dict[int, int], logp: np.ndarray) -> float:
    """Sum over squares of log p(observed class); logp is (64, 3)."""
    y = label_vector(occ)
    return float(logp[np.arange(64), y].sum())


def infer_move(board: chess.Board, probs: np.ndarray, min_margin=2.0, min_square_p=0.5):
    """Which legal move (or None = no move yet) best explains the camera probabilities (64, 3).

    Returns (move or None, info). info["status"] is "ok", "ambiguous" (two explanations too close) or
    "mismatch" (even the best explanation leaves a square the classifier disagrees with: piece knocked over,
    removed by hand, hand in view). The caller pauses on anything but "ok".
    """
    logp = np.log(np.clip(np.asarray(probs, float), 1e-6, 1.0))
    cands = {occupancy_key(occupancy(board)): (None, occupancy(board))}
    for mv in board.legal_moves:                     # promotions to different pieces look the same: keep the queen
        b = board.copy(stack=False); b.push(mv); o = occupancy(b); k = occupancy_key(o)
        if k not in cands or (mv.promotion == chess.QUEEN and cands[k][0] is not None):
            cands[k] = (mv, o)
    scored = sorted(((position_log_likelihood(o, logp), mv, o) for mv, o in cands.values()), key=lambda t: -t[0])
    best_ll, best_mv, best_occ = scored[0]
    y = label_vector(best_occ); p_true = np.asarray(probs, float)[np.arange(64), y]
    bad = [chess.square_name(sq) for sq in chess.SQUARES if p_true[sq] < min_square_p]
    margin = best_ll - scored[1][0] if len(scored) > 1 else float("inf")
    status = "mismatch" if bad else ("ambiguous" if margin < min_margin else "ok")
    return best_mv, {"status": status, "margin": round(margin, 2), "disagree": bad,
                     "runner_up": None if len(scored) < 2 or scored[1][1] is None else scored[1][1].uci()}
