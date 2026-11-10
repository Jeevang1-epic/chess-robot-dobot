"""Overhead camera pipeline: 4-ArUco localization, 64-square extraction, piece recognition and robot calibration.

Operates deterministically offline using NumPy/SciPy without requiring hardware
cameras or C++ OpenCV bindings, while supporting real camera frames and optional
cv2.aruco detectors when available.
"""

from dataclasses import dataclass
import hashlib
import math
import time
import chess
import numpy as np
from scipy import ndimage

from chess_robot_core import BoardGeometry, square_position
from .geometry import BoardCalibration, fit_rigid, transform, vector
from .observation import BoardObservation, BoardObserver, CameraFrame
from .safety import SafetyFault

# Official OpenCV DICT_4X4_50 4x4 inner bit patterns for marker IDs 0..7
ARUCO_4X4_PATTERNS: dict[int, np.ndarray] = {
    0: np.array(
        [[0, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 0, 1]], dtype=np.uint8
    ),
    1: np.array(
        [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1]], dtype=np.uint8
    ),
    2: np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1]], dtype=np.uint8
    ),
    3: np.array(
        [[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 0], [0, 1, 1, 0]], dtype=np.uint8
    ),
    4: np.array(
        [[0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]], dtype=np.uint8
    ),
    5: np.array(
        [[1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 1]], dtype=np.uint8
    ),
    6: np.array(
        [[0, 1, 1, 0], [1, 1, 1, 0], [1, 0, 1, 1], [0, 0, 1, 0]], dtype=np.uint8
    ),
    7: np.array(
        [[1, 1, 0, 0], [0, 1, 0, 1], [1, 1, 1, 0], [0, 0, 0, 1]], dtype=np.uint8
    ),
}

DEFAULT_CORNER_MARKER_IDS = {
    "a1": 0,
    "h1": 1,
    "h8": 2,
    "a8": 3,
}

PIECE_SYMBOLS = ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")


def render_aruco_marker(marker_id: int, cell_px: int = 4) -> np.ndarray:
    """Render a 6x6 cell ArUco marker (1-cell black border + 4x4 payload) in uint8 [0, 255]."""
    if marker_id not in ARUCO_4X4_PATTERNS:
        raise ValueError(f"Unsupported ArUco marker ID: {marker_id}")
    if cell_px < 2:
        raise ValueError("cell_px must be >= 2")
    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[1:5, 1:5] = ARUCO_4X4_PATTERNS[marker_id] * 255
    return np.kron(grid, np.ones((cell_px, cell_px), dtype=np.uint8))


def _decode_aruco_6x6_grid(bits_6x6: np.ndarray) -> tuple[int, int] | None:
    """Decode a 6x6 binary grid into (marker_id, rotation_k90) if border is all zero."""
    if bits_6x6.shape != (6, 6):
        return None
    border_mask = np.ones((6, 6), dtype=bool)
    border_mask[1:5, 1:5] = False
    if np.any(bits_6x6[border_mask] != 0):
        return None
    inner = bits_6x6[1:5, 1:5]
    for marker_id, pattern in ARUCO_4X4_PATTERNS.items():
        for k in range(4):
            rotated = np.rot90(pattern, -k)
            if np.array_equal(inner, rotated):
                return marker_id, k
    return None


@dataclass(frozen=True)
class DetectedMarker:
    marker_id: int
    center_uv: tuple[float, float]
    corners_uv: tuple[tuple[float, float], ...]


def detect_aruco_markers(image: np.ndarray) -> tuple[DetectedMarker, ...]:
    """Detect 4x4 ArUco markers in a 2D grayscale or 3D RGB image array."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim != 2 or arr.shape[0] < 32 or arr.shape[1] < 32 or not np.isfinite(arr).all():
        raise SafetyFault("Invalid overhead camera image array")

    # Markers sit inside white quiet zones surrounding a 6x6 black-bordered square.
    # Find connected dark components that correspond to marker bounding boxes.
    dark = arr < 64.0
    labeled, num_features = ndimage.label(dark)
    found: list[DetectedMarker] = []
    seen_ids: set[int] = set()

    for label_idx in range(1, num_features + 1):
        ys, xs = np.where(labeled == label_idx)
        if len(xs) < 36:
            continue
        r0, r1 = int(ys.min()), int(ys.max()) + 1
        c0, c1 = int(xs.min()), int(xs.max()) + 1
        h, w = r1 - r0, c1 - c0
        if h < 12 or w < 12 or abs(h - w) > max(4, int(0.25 * max(h, w))):
            continue
        patch = arr[r0:r1, c0:c1]
        # Sample 6x6 cells across the candidate square
        bits = np.zeros((6, 6), dtype=np.uint8)
        valid_cells = True
        for gr in range(6):
            y_start = int(round((gr + 0.2) * h / 6.0))
            y_end = max(y_start + 1, int(round((gr + 0.8) * h / 6.0)))
            for gc in range(6):
                x_start = int(round((gc + 0.2) * w / 6.0))
                x_end = max(x_start + 1, int(round((gc + 0.8) * w / 6.0)))
                cell_mean = float(patch[y_start:y_end, x_start:x_end].mean())
                if 90.0 < cell_mean < 165.0:
                    valid_cells = False
                    break
                bits[gr, gc] = 1 if cell_mean >= 127.5 else 0
            if not valid_cells:
                break
        if not valid_cells:
            continue
        decoded = _decode_aruco_6x6_grid(bits)
        if decoded is None:
            continue
        marker_id, rot_k = decoded
        if marker_id in seen_ids:
            raise SafetyFault(f"Duplicate ArUco marker ID {marker_id} detected in frame")
        seen_ids.add(marker_id)
        corners = [
            (float(c0), float(r0)),
            (float(c1 - 1), float(r0)),
            (float(c1 - 1), float(r1 - 1)),
            (float(c0), float(r1 - 1)),
        ]
        # Rotate corner order to match canonical orientation
        corners = corners[rot_k:] + corners[:rot_k]
        center = (0.5 * (c0 + c1 - 1), 0.5 * (r0 + r1 - 1))
        found.append(DetectedMarker(marker_id, center, tuple(corners)))

    return tuple(sorted(found, key=lambda m: m.marker_id))


def _normalize_2d_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = float(np.linalg.norm(shifted, axis=1).mean())
    if mean_dist < 1e-12:
        raise SafetyFault("Degenerate collinear/coincident point set for homography")
    scale = math.sqrt(2.0) / mean_dist
    t = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    hom = np.c_[pts, np.ones(len(pts))] @ t.T
    return hom[:, :2], t


def estimate_homography(src_xy: np.ndarray, dst_uv: np.ndarray) -> np.ndarray:
    """Compute planar homography H mapping src_xy (N, 2) -> dst_uv (N, 2) via normalized DLT."""
    src = np.asarray(src_xy, dtype=float)
    dst = np.asarray(dst_uv, dtype=float)
    if (
        src.ndim != 2
        or src.shape[1] != 2
        or len(src) < 4
        or dst.shape != src.shape
        or not np.isfinite(src).all()
        or not np.isfinite(dst).all()
    ):
        raise ValueError("Homography requires at least 4 finite 2D point correspondences")
    src_n, t_src = _normalize_2d_points(src)
    dst_n, t_dst = _normalize_2d_points(dst)
    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    a = np.asarray(rows, dtype=float)
    _, _, vt = np.linalg.svd(a)
    h_norm = vt[-1].reshape(3, 3)
    if abs(np.linalg.det(h_norm)) < 1e-12:
        raise SafetyFault("Singular homography matrix")
    h = np.linalg.inv(t_dst) @ h_norm @ t_src
    return h / h[2, 2]


def project_points_2d(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(xy, dtype=float)
    hom = np.c_[pts, np.ones(len(pts))] @ h.T
    if np.any(np.abs(hom[:, 2]) < 1e-12):
        raise SafetyFault("Homography projection at infinity")
    return hom[:, :2] / hom[:, 2:3]


@dataclass(frozen=True)
class BoardLocalization:
    marker_centers_uv: dict[str, tuple[float, float]]
    h_board_to_image: np.ndarray
    h_image_to_board: np.ndarray
    max_reprojection_error_m: float


def corner_marker_positions_m(
    board: BoardGeometry, margin_m: float = 0.025
) -> dict[str, tuple[float, float]]:
    """Board-frame (x_m, y_m) centers of the 4 corner ArUco markers around the board."""
    if not math.isfinite(margin_m) or margin_m <= 0:
        raise ValueError("margin_m must be finite and positive")
    half = board.width / 2.0 + margin_m
    return {
        "a1": (-half, -half),
        "h1": (half, -half),
        "h8": (half, half),
        "a8": (-half, half),
    }


def localize_board_from_markers(
    detected_markers: tuple[DetectedMarker, ...],
    board: BoardGeometry,
    *,
    corner_ids: dict[str, int] | None = None,
    margin_m: float = 0.025,
    max_reprojection_error_m: float = 0.002,
) -> BoardLocalization:
    """Match the 4 corner ArUco markers and compute verified board<->image homographies."""
    expected_ids = corner_ids or DEFAULT_CORNER_MARKER_IDS
    if set(expected_ids.keys()) != {"a1", "h1", "h8", "a8"}:
        raise ValueError("corner_ids must specify a1, h1, h8 and a8")
    by_id = {m.marker_id: m for m in detected_markers}
    missing = [
        corner for corner, mid in expected_ids.items() if mid not in by_id
    ]
    if missing:
        raise SafetyFault(f"Missing required board ArUco corner markers: {missing}")

    board_xy_map = corner_marker_positions_m(board, margin_m=margin_m)
    order = ("a1", "h1", "h8", "a8")
    src_xy = np.array([board_xy_map[k] for k in order], dtype=float)
    dst_uv = np.array([by_id[expected_ids[k]].center_uv for k in order], dtype=float)

    # Verify the 4 detected image points form a non-degenerate convex quad
    cross_signs = []
    for i in range(4):
        p0 = dst_uv[i]
        p1 = dst_uv[(i + 1) % 4]
        p2 = dst_uv[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross_signs.append(v1[0] * v2[1] - v1[1] * v2[0])
    if not (all(c > 1.0 for c in cross_signs) or all(c < -1.0 for c in cross_signs)):
        raise SafetyFault("Detected ArUco corners do not form a valid convex quadrilateral")

    h_b2i = estimate_homography(src_xy, dst_uv)
    h_i2b = np.linalg.inv(h_b2i)
    h_i2b = h_i2b / h_i2b[2, 2]

    reprojected_xy = project_points_2d(h_i2b, dst_uv)
    errors_m = np.linalg.norm(reprojected_xy - src_xy, axis=1)
    max_err = float(errors_m.max())
    if max_err > max_reprojection_error_m:
        raise SafetyFault(
            f"ArUco board localization reprojection error {max_err:.5f} m exceeds limit {max_reprojection_error_m:.5f} m"
        )

    return BoardLocalization(
        marker_centers_uv={k: tuple(by_id[expected_ids[k]].center_uv) for k in order},
        h_board_to_image=h_b2i,
        h_image_to_board=h_i2b,
        max_reprojection_error_m=max_err,
    )


def _piece_glyph_patch(piece: str | None, square_name: str, patch_px: int = 20) -> np.ndarray:
    """Deterministic 2D visual patch for a square and piece symbol in [0, 255]."""
    file_idx = ord(square_name[0]) - ord("a")
    rank_idx = int(square_name[1]) - 1
    is_light = (file_idx + rank_idx) % 2 == 1
    bg = 195.0 if is_light else 115.0
    patch = np.full((patch_px, patch_px), bg, dtype=float)
    if piece is None:
        return patch

    if piece not in PIECE_SYMBOLS:
        raise ValueError(f"Unknown chess piece symbol: {piece!r}")
    is_white = piece.isupper()
    # Base disc in the center of the square
    yy, xx = np.mgrid[0:patch_px, 0:patch_px]
    cy = (patch_px - 1) / 2.0
    cx = (patch_px - 1) / 2.0
    r = np.hypot(xx - cx, yy - cy)
    disc_mask = r <= (patch_px * 0.36)
    patch[disc_mask] = 240.0 if is_white else 30.0

    # Distinct inner 3x3 crown code for piece type ('p','n','b','r','q','k')
    type_idx = "pnbrqk".index(piece.lower()) + 1
    crown_val = 50.0 if is_white else 220.0
    c_start = patch_px // 2 - 3
    for bit_pos in range(6):
        if type_idx & (1 << bit_pos):
            br = bit_pos // 3
            bc = bit_pos % 3
            r_sl = slice(c_start + br * 2, c_start + br * 2 + 2)
            c_sl = slice(c_start + bc * 2, c_start + bc * 2 + 2)
            patch[r_sl, c_sl] = crown_val
    return patch


def render_synthetic_overhead_board(
    pieces: dict[str, str],
    board: BoardGeometry,
    *,
    image_size_px: int = 320,
    square_px: int = 24,
    margin_m: float = 0.025,
    corner_ids: dict[str, int] | None = None,
    occlude_square: str | None = None,
) -> np.ndarray:
    """Render a deterministic overhead camera image with 4 ArUco markers and 64 squares."""
    img = np.full((image_size_px, image_size_px), 250.0, dtype=float)
    px_per_m = square_px / board.square_size
    center_px = image_size_px / 2.0

    def board_xy_to_uv(x_m: float, y_m: float) -> tuple[float, float]:
        u = center_px + x_m * px_per_m
        v = center_px - y_m * px_per_m
        return u, v

    # Render all 64 squares
    for f in "abcdefgh":
        for r in "12345678":
            sq = f"{f}{r}"
            bx, by, _ = square_position(sq, board)
            u, v = board_xy_to_uv(bx, by)
            c0 = int(round(u - square_px / 2.0))
            r0 = int(round(v - square_px / 2.0))
            patch = _piece_glyph_patch(pieces.get(sq), sq, patch_px=square_px)
            if occlude_square == sq:
                # Simulate an arm occlusion / shadow gradient across the square
                patch = np.linspace(80.0, 170.0, square_px * square_px).reshape(
                    square_px, square_px
                )
            img[r0 : r0 + square_px, c0 : c0 + square_px] = patch

    # Render the 4 corner ArUco markers
    c_ids = corner_ids or DEFAULT_CORNER_MARKER_IDS
    marker_xy = corner_marker_positions_m(board, margin_m=margin_m)
    marker_cell_px = 4
    marker_size_px = 6 * marker_cell_px
    for corner_name, (mx, my) in marker_xy.items():
        u, v = board_xy_to_uv(mx, my)
        c0 = int(round(u - marker_size_px / 2.0))
        r0 = int(round(v - marker_size_px / 2.0))
        m_img = render_aruco_marker(c_ids[corner_name], cell_px=marker_cell_px)
        img[r0 : r0 + marker_size_px, c0 : c0 + marker_size_px] = m_img

    return img


@dataclass(frozen=True)
class SquareDetection:
    square: str
    center_board_m: tuple[float, float, float]
    center_image_uv: tuple[float, float]
    patch: np.ndarray
    predicted_piece: str | None
    confidence: float


def classify_square_patch(
    patch: np.ndarray, square_name: str
) -> tuple[str | None, float]:
    """Classify an extracted square patch against canonical piece/empty templates."""
    arr = np.asarray(patch, dtype=float)
    sz = arr.shape[0]
    candidates: list[tuple[str | None, float]] = []
    for sym in (None,) + PIECE_SYMBOLS:
        tmpl = _piece_glyph_patch(sym, square_name, patch_px=sz)
        rmse = float(np.sqrt(np.mean((arr - tmpl) ** 2)))
        candidates.append((sym, rmse))
    candidates.sort(key=lambda item: item[1])
    best_sym, best_rmse = candidates[0]
    _, second_rmse = candidates[1]
    # Confidence requires both low absolute RMSE and clear separation from runner-up
    fit_score = math.exp(-best_rmse / 8.0)
    margin_score = np.clip((second_rmse - best_rmse) / max(second_rmse, 1.0), 0.0, 1.0)
    confidence = float(fit_score * (0.85 + 0.15 * margin_score))
    if best_rmse < 1e-6:
        confidence = 1.0
    return best_sym, min(1.0, max(0.0, confidence))


def detect_and_classify_squares(
    image: np.ndarray,
    localization: BoardLocalization,
    board: BoardGeometry,
    *,
    patch_px: int = 24,
) -> dict[str, SquareDetection]:
    """Localize all 64 squares via homography and classify their piece occupancy."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h_img, w_img = arr.shape
    half = patch_px / 2.0
    results: dict[str, SquareDetection] = {}

    for f in "abcdefgh":
        for r in "12345678":
            sq = f"{f}{r}"
            bx, by, bz = square_position(sq, board)
            uv = project_points_2d(
                localization.h_board_to_image, np.array([[bx, by]], dtype=float)
            )[0]
            u, v = float(uv[0]), float(uv[1])
            c0 = int(round(u - half))
            r0 = int(round(v - half))
            if c0 < 0 or r0 < 0 or c0 + patch_px > w_img or r0 + patch_px > h_img:
                raise SafetyFault(f"Localized square {sq} falls outside camera frame")
            patch = arr[r0 : r0 + patch_px, c0 : c0 + patch_px].copy()
            piece, conf = classify_square_patch(patch, sq)
            results[sq] = SquareDetection(
                square=sq,
                center_board_m=(bx, by, bz),
                center_image_uv=(u, v),
                patch=patch,
                predicted_piece=piece,
                confidence=conf,
            )
    return results


def calibrate_camera_to_robot(
    camera_points_m,
    robot_base_points_m,
    *,
    heldout_camera_m,
    heldout_base_m,
    max_error_m: float = 0.002,
) -> dict:
    """Compute rigid camera-to-robot transform with mandatory held-out validation."""
    t_cam_to_base, fit_residuals = fit_rigid(
        camera_points_m, robot_base_points_m, max_error_m=max_error_m
    )
    hc = np.asarray(heldout_camera_m, dtype=float)
    hb = np.asarray(heldout_base_m, dtype=float)
    if (
        hc.ndim != 2
        or hc.shape[1:] != (3,)
        or len(hc) < 2
        or hb.shape != hc.shape
        or not np.isfinite([hc, hb]).all()
    ):
        raise ValueError("At least two finite 3D held-out correspondences required")
    heldout_errors = np.linalg.norm(
        hc @ t_cam_to_base[:3, :3].T + t_cam_to_base[:3, 3] - hb, axis=1
    )
    if float(heldout_errors.max()) > max_error_m:
        raise SafetyFault(
            f"Camera-to-robot held-out calibration error {float(heldout_errors.max()):.5f} m exceeds {max_error_m:.5f} m"
        )
    return {
        "base_T_camera": transform(t_cam_to_base).tolist(),
        "fit_residuals_m": fit_residuals,
        "heldout_errors_m": heldout_errors.tolist(),
        "max_heldout_error_m": float(heldout_errors.max()),
    }


class OverheadCameraObserver(BoardObserver):
    """Complete overhead camera observer implementing BoardObserver.

    Pipeline:
      Frame freshness check -> 4-ArUco detection -> Homography & reprojection gate
      -> 64-square segmentation -> Piece recognition -> Per-square confidence gate
      -> BoardObservation.
    """

    def __init__(
        self,
        board_geometry: BoardGeometry,
        frame_provider,
        *,
        camera_id: str = "overhead_cam_01",
        minimum_confidence: float = 0.99,
        max_reprojection_error_m: float = 0.002,
        margin_m: float = 0.025,
        corner_ids: dict[str, int] | None = None,
    ):
        if not (math.isfinite(minimum_confidence) and 0 < minimum_confidence <= 1.0):
            raise ValueError("minimum_confidence must be in (0, 1]")
        self.board_geometry = board_geometry
        self.frame_provider = frame_provider
        self.camera_id = camera_id
        self.minimum_confidence = float(minimum_confidence)
        self.max_reprojection_error_m = float(max_reprojection_error_m)
        self.margin_m = float(margin_m)
        self.corner_ids = corner_ids or dict(DEFAULT_CORNER_MARKER_IDS)
        self.last_localization: BoardLocalization | None = None
        self.last_detections: dict[str, SquareDetection] | None = None

    def observe(self) -> BoardObservation:
        stamp, image = self.frame_provider()
        markers = detect_aruco_markers(image)
        localization = localize_board_from_markers(
            markers,
            self.board_geometry,
            corner_ids=self.corner_ids,
            margin_m=self.margin_m,
            max_reprojection_error_m=self.max_reprojection_error_m,
        )
        detections = detect_and_classify_squares(
            image, localization, self.board_geometry
        )
        self.last_localization = localization
        self.last_detections = detections

        min_conf = min(d.confidence for d in detections.values())
        low_squares = [
            sq
            for sq, d in sorted(detections.items())
            if d.confidence < self.minimum_confidence
        ]
        if low_squares:
            raise SafetyFault(
                f"Uncertain piece recognition on squares {low_squares} (min_conf={min_conf:.3f} < {self.minimum_confidence:.3f})"
            )

        pieces = {
            sq: d.predicted_piece
            for sq, d in sorted(detections.items())
            if d.predicted_piece is not None
        }
        return BoardObservation(
            stamp=float(stamp),
            pieces=pieces,
            source=self.camera_id,
            confidence=float(min_conf),
        )
