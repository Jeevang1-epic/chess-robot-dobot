"""Overhead camera pipeline: AprilTag tag36h11 / ArUco localization, 64-square extraction, piece recognition and robot calibration.

Uses cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11) when OpenCV
is available, and includes the exact DICT_APRILTAG_36h11 6x6 bit dictionary plus a
pure-Python/NumPy PNG & grid decoder so offline environments without C++ cv2
produce identical tag36h11 decoding across all rotations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib
import numpy as np

from chess_robot_core import BoardGeometry, square_position
from .geometry import BoardCalibration, fit_rigid, transform, vector
from .observation import BoardObservation, BoardObserver, CameraFrame
from .safety import SafetyFault

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


def _label_connected_dark(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 2D boolean mask using cv2.connectedComponents when available, else scipy.ndimage."""
    if cv2 is not None and hasattr(cv2, "connectedComponents"):
        num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
        return labels, int(num_labels - 1)
    from scipy import ndimage

    labeled, num_features = ndimage.label(mask)
    return labeled, int(num_features)


def _iter_dark_component_bboxes(
    mask: np.ndarray,
    *,
    min_area: int,
    min_side: int,
    max_aspect_diff_floor: int,
) -> list[tuple[int, int, int, int]]:
    """Extract square-ish `(r0, r1, c0, c1)` bounding boxes of dark connected components in O(pixels)."""
    bboxes: list[tuple[int, int, int, int]] = []
    if cv2 is not None and hasattr(cv2, "connectedComponentsWithStats"):
        num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        for label_idx in range(1, int(num_labels)):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            c0 = int(stats[label_idx, cv2.CC_STAT_LEFT])
            r0 = int(stats[label_idx, cv2.CC_STAT_TOP])
            w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            if h < min_side or w < min_side or abs(h - w) > max(
                max_aspect_diff_floor, int(0.25 * max(h, w))
            ):
                continue
            bboxes.append((r0, r0 + h, c0, c0 + w))
        return bboxes

    from scipy import ndimage

    labeled, num_features = _label_connected_dark(mask)
    slices = ndimage.find_objects(labeled)
    for label_idx in range(1, num_features + 1):
        slc = slices[label_idx - 1]
        if slc is None:
            continue
        r_slice, c_slice = slc
        r0, r1 = int(r_slice.start), int(r_slice.stop)
        c0, c1 = int(c_slice.start), int(c_slice.stop)
        h, w = r1 - r0, c1 - c0
        if h < min_side or w < min_side or abs(h - w) > max(
            max_aspect_diff_floor, int(0.25 * max(h, w))
        ):
            continue
        if int(np.count_nonzero(labeled[r_slice, c_slice] == label_idx)) < min_area:
            continue
        bboxes.append((r0, r1, c0, c1))
    return bboxes

# Known supplied AprilTag tag36h11 marker IDs for the Dobot chess setup
SUPPLIED_APRILTAG_36H11_IDS: tuple[int, ...] = (
    173,
    174,
    175,
    176,
    177,
    178,
    179,
    180,
    196,
    197,
    198,
    199,
    200,
)

# Exact 36-bit (6x6 row-major) inner codes extracted from
# cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
APRILTAG_36H11_CODES_36BIT: dict[int, int] = {
    0: 0x21A146BAB,
    1: 0x92D18FE9B,
    2: 0x7089014BB,
    3: 0x193979E27,
    4: 0x44153D3D7,
    5: 0x35CD5B8CF,
    6: 0xA10BA56A0,
    7: 0x2B874A608,
    8: 0xB57FB8D44,
    9: 0x4E20B5A64,
    10: 0x61D897F2C,
    11: 0xAB3469FFC,
    12: 0x594CA45C2,
    13: 0xFA1C2D2E2,
    14: 0x97C24B972,
    15: 0x75928624A,
    16: 0x1CAAFE99A,
    17: 0x3236DDC16,
    18: 0x884E527D6,
    19: 0x5771A8C7E,
    20: 0xF52925B81,
    21: 0x2E59CC1A1,
    22: 0x7FA58AB31,
    23: 0xEB43384F9,
    24: 0x3913D5345,
    25: 0xD79B1A3B5,
    26: 0x0DFBE768D,
    27: 0x5CD7A031D,
    28: 0xB9C8F7A4B,
    29: 0x46987E06B,
    30: 0x6E0C5D527,
    31: 0x5BC567BB4,
    32: 0x1E6302BC2,
    33: 0x8AC7D046A,
    34: 0xA65FE2326,
    35: 0x5400EB616,
    170: 0x2F101A22B,
    171: 0xC6AD16B14,
    172: 0xD2ECA4B20,
    173: 0xA6FA603D4,
    174: 0x3057C3B69,
    175: 0xE817B54D2,
    176: 0x40ABFC3E0,
    177: 0xF53AD16E7,
    178: 0x36F3A06E8,
    179: 0x27782E418,
    180: 0x3E9062146,
    181: 0x01FD7AD4E,
    182: 0xC8765BC64,
    183: 0xAD3D8215F,
    184: 0x96317A27E,
    185: 0x05F813CA6,
    186: 0x0E7ADC22E,
    187: 0xBF52C4A50,
    188: 0x724F6AE2E,
    189: 0x540FD7EA8,
    190: 0x9C962F741,
    191: 0x264042B01,
    192: 0x197CB7754,
    193: 0x1F2BB850D,
    194: 0xC87D6C2AD,
    195: 0xDC8D2DEDE,
    196: 0xCB6B01738,
    197: 0xBE4210368,
    198: 0xBB4622A77,
    199: 0x733226EF8,
    200: 0x4933ADE39,
    201: 0x1F1C896C7,
    202: 0x897665ABA,
    203: 0x92F46BA12,
    204: 0x297981767,
    205: 0xAD702CF8D,
    206: 0x473198B90,
    207: 0xEC2E8E06B,
    208: 0x36A1D6980,
    209: 0xA5CE8650F,
    210: 0x637870348,
    211: 0xF3AB41D46,
    212: 0xE6032A8B5,
    213: 0x4C11EEC73,
    214: 0x261DE50D6,
    215: 0x296616E32,
}


def _code36_to_matrix(code36: int) -> np.ndarray:
    bits = [(code36 >> (35 - i)) & 1 for i in range(36)]
    return np.array(bits, dtype=np.uint8).reshape(6, 6)


def _matrix_to_code36(mat6x6: np.ndarray) -> int:
    flat = np.asarray(mat6x6, dtype=np.uint8).ravel()
    val = 0
    for b in flat:
        val = (val << 1) | int(b & 1)
    return val


APRILTAG_36H11_PATTERNS: dict[int, np.ndarray] = {
    tid: _code36_to_matrix(code) for tid, code in APRILTAG_36H11_CODES_36BIT.items()
}

if cv2 is not None and hasattr(cv2, "aruco"):
    try:
        _aruco_d36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        _gen_fn = getattr(
            cv2.aruco, "generateImageMarker", getattr(cv2.aruco, "drawMarker", None)
        )
        if _gen_fn is not None and hasattr(_aruco_d36, "bytesList"):
            for _tid in range(len(_aruco_d36.bytesList)):
                if _tid not in APRILTAG_36H11_PATTERNS:
                    _m8 = _gen_fn(_aruco_d36, _tid, 8)
                    APRILTAG_36H11_PATTERNS[_tid] = (_m8[1:7, 1:7] > 127).astype(
                        np.uint8
                    )
                    APRILTAG_36H11_CODES_36BIT[_tid] = _matrix_to_code36(
                        APRILTAG_36H11_PATTERNS[_tid]
                    )
    except Exception:
        pass

_APRILTAG_36H11_ROTATED_LOOKUP: dict[int, tuple[int, int]] = {}
for _tid, _pat in APRILTAG_36H11_PATTERNS.items():
    for _rot_k in range(4):
        _rot_code = _matrix_to_code36(np.rot90(_pat, -_rot_k))
        _APRILTAG_36H11_ROTATED_LOOKUP.setdefault(_rot_code, (_tid, _rot_k))

DEFAULT_APRILTAG_CORNER_IDS = {
    "a1": 173,
    "h1": 174,
    "h8": 175,
    "a8": 176,
}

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


def load_png_grayscale(path: str | Path) -> np.ndarray:
    """Load an 8-bit PNG image as a 2D grayscale uint8 array (via cv2 or pure-Python RFC-2083)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PNG file not found: {p}")
    if cv2 is not None:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return np.asarray(img, dtype=np.uint8)
    data = p.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"File is not a valid PNG: {p}")
    pos = 8
    idat = bytearray()
    w = h = bit_depth = color_type = 0
    while pos < len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (0, 2, 4, 6):
        raise ValueError(f"Unsupported PNG bit_depth={bit_depth} color_type={color_type}")
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    raw = zlib.decompress(bytes(idat))
    row_bytes = w * bpp
    stride = row_bytes + 1
    out = np.zeros((h, row_bytes), dtype=np.uint8)
    prev = np.zeros(row_bytes, dtype=np.int32)
    for r in range(h):
        base = r * stride
        ftype = raw[base]
        scan = np.frombuffer(raw, dtype=np.uint8, count=row_bytes, offset=base + 1).astype(
            np.int32
        )
        if ftype == 0:
            recon = scan
        elif ftype == 1:
            recon = scan.copy()
            for i in range(bpp, row_bytes):
                recon[i] = (recon[i] + recon[i - bpp]) & 0xFF
        elif ftype == 2:
            recon = (scan + prev) & 0xFF
        elif ftype == 3:
            recon = scan.copy()
            for i in range(row_bytes):
                a = recon[i - bpp] if i >= bpp else 0
                b = prev[i]
                recon[i] = (recon[i] + ((a + b) >> 1)) & 0xFF
        elif ftype == 4:
            recon = scan.copy()
            for i in range(row_bytes):
                a = recon[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p_est = a + b - c
                pa, pb, pc = abs(p_est - a), abs(p_est - b), abs(p_est - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {ftype}")
        out[r] = recon.astype(np.uint8)
        prev = recon
    pixels = out.reshape(h, w, bpp)
    if bpp == 1:
        return pixels[:, :, 0]
    if bpp == 2:
        return pixels[:, :, 0]
    # RGB / RGBA -> luminance
    return np.round(
        0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]
    ).astype(np.uint8)


def render_apriltag_36h11(
    marker_id: int, cell_px: int = 4, *, include_outer_frame: bool = False
) -> np.ndarray:
    """Render an AprilTag tag36h11 marker in uint8 [0, 255].

    When include_outer_frame=False (default), renders the standard 8x8 tag
    (1-cell black border + 6x6 data payload).
    When include_outer_frame=True, renders the 12x12 printable sheet format
    (1-cell outer black frame + 1-cell white quiet zone + 8x8 standard tag).
    """
    if marker_id not in APRILTAG_36H11_PATTERNS:
        raise ValueError(f"Unsupported AprilTag tag36h11 ID: {marker_id}")
    if cell_px < 2:
        raise ValueError("cell_px must be >= 2")
    tag8 = np.zeros((8, 8), dtype=np.uint8)
    tag8[1:7, 1:7] = APRILTAG_36H11_PATTERNS[marker_id] * 255
    if not include_outer_frame:
        return np.kron(tag8, np.ones((cell_px, cell_px), dtype=np.uint8))
    sheet12 = np.zeros((12, 12), dtype=np.uint8)
    sheet12[1:11, 1:11] = 255
    sheet12[2:10, 2:10] = tag8
    return np.kron(sheet12, np.ones((cell_px, cell_px), dtype=np.uint8))


def _decode_apriltag_36h11_8x8_grid(
    bits_8x8: np.ndarray, *, allow_inverted: bool = False
) -> tuple[int, int] | None:
    """Decode an 8x8 binary grid into (marker_id, rotation_k90) if 1-cell border is uniform."""
    if bits_8x8.shape != (8, 8):
        return None
    border_mask = np.ones((8, 8), dtype=bool)
    border_mask[1:7, 1:7] = False
    if np.all(bits_8x8[border_mask] == 0):
        inner = bits_8x8[1:7, 1:7]
        hit = _APRILTAG_36H11_ROTATED_LOOKUP.get(_matrix_to_code36(inner))
        if hit is not None:
            return hit
    elif allow_inverted and np.all(bits_8x8[border_mask] == 1):
        inner_inv = 1 - bits_8x8[1:7, 1:7]
        hit = _APRILTAG_36H11_ROTATED_LOOKUP.get(_matrix_to_code36(inner_inv))
        if hit is not None:
            return hit
    return None


def resolve_tag_to_piece(
    marker_id: int, tag_to_piece_map: dict[int, str] | None = None
) -> str:
    """Resolve an AprilTag ID to a chess piece symbol ONLY when an explicit mapping is provided.

    Do not guess or claim piece recognition from AprilTag IDs until the physical
    marker-to-piece assignment is defined and verified.
    """
    if not tag_to_piece_map:
        raise SafetyFault(
            f"Marker-to-piece mapping is UNKNOWN / unconfigured; cannot claim piece recognition from AprilTag ID {marker_id}"
        )
    if marker_id not in tag_to_piece_map:
        raise SafetyFault(
            f"AprilTag ID {marker_id} is not assigned in tag_to_piece_map"
        )
    sym = tag_to_piece_map[marker_id]
    if sym not in PIECE_SYMBOLS:
        raise SafetyFault(f"Invalid piece symbol {sym!r} mapped to AprilTag ID {marker_id}")
    return sym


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
    family: str = "tag36h11"
    orientation_deg: float = 0.0
    perimeter_px: float = 0.0
    confidence: float = 1.0


def _compute_marker_metrics(
    corners_uv: tuple[tuple[float, float], ...] | list[tuple[float, float]]
) -> tuple[float, float]:
    """Compute (orientation_deg, perimeter_px) from the 4 ordered marker corners."""
    pts = [tuple(map(float, p)) for p in corners_uv]
    if len(pts) != 4:
        return 0.0, 0.0
    dx = pts[1][0] - pts[0][0]
    dy = pts[1][1] - pts[0][1]
    orientation_deg = float(math.degrees(math.atan2(dy, dx)))
    perimeter_px = float(
        sum(
            math.hypot(
                pts[(i + 1) % 4][0] - pts[i][0],
                pts[(i + 1) % 4][1] - pts[i][1],
            )
            for i in range(4)
        )
    )
    return orientation_deg, perimeter_px


def _compute_marker_confidence(
    corners_uv: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    perimeter_px: float,
) -> float:
    """Compute deterministic geometric quality score in [0.5, 1.0] from quad side symmetry and scale."""
    pts = [tuple(map(float, p)) for p in corners_uv]
    if len(pts) != 4 or perimeter_px <= 0.0:
        return 0.5
    sides = [
        math.hypot(pts[(i + 1) % 4][0] - pts[i][0], pts[(i + 1) % 4][1] - pts[i][1])
        for i in range(4)
    ]
    max_s = max(sides)
    min_s = min(sides)
    side_ratio = min_s / max(max_s, 1e-6)
    scale_score = min(1.0, max(0.0, perimeter_px / 64.0))
    return float(round(max(0.5, min(1.0, 0.85 + 0.10 * side_ratio + 0.05 * scale_score)), 4))


def _opencv_detect_apriltag_36h11_single_pass(
    gray_u8: np.ndarray,
    *,
    win_max: int = 23,
    win_step: int = 10,
    detect_inverted: bool = False,
    error_correction_rate: float | None = None,
    adaptive_thresh_constant: float | None = None,
):
    """Run a single OpenCV DICT_APRILTAG_36h11 detection pass with specified parameters."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = (
        cv2.aruco.DetectorParameters_create()
        if hasattr(cv2.aruco, "DetectorParameters_create")
        else cv2.aruco.DetectorParameters()
    )
    if win_max > 23:
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = int(win_max)
        params.adaptiveThreshWinSizeStep = int(win_step)
    if detect_inverted and hasattr(params, "detectInvertedMarker"):
        params.detectInvertedMarker = True
    if error_correction_rate is not None and hasattr(params, "errorCorrectionRate"):
        params.errorCorrectionRate = float(error_correction_rate)
    if adaptive_thresh_constant is not None and hasattr(params, "adaptiveThreshConstant"):
        params.adaptiveThreshConstant = float(adaptive_thresh_constant)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector.detectMarkers(gray_u8)
    return cv2.aruco.detectMarkers(gray_u8, aruco_dict, parameters=params)


def _opencv_detect_apriltag_36h11(gray_u8: np.ndarray):
    """Run cv2.aruco DICT_APRILTAG_36h11 across OpenCV 4.6 (detectMarkers) and 4.7+ (ArucoDetector).

    Performs primary detection with default parameters, followed by a wide-window CLAHE /
    multi-scale recovery pass so tags under illumination gradients, perspective tilt,
    or high-resolution (2592x1944) large cell sizes are not missed.
    """
    corners, ids, rejected = _opencv_detect_apriltag_36h11_single_pass(gray_u8)
    merged_corners = list(corners) if corners is not None else []
    merged_ids = [int(x) for x in ids.flatten()] if ids is not None else []
    seen_ids = set(merged_ids)

    def _AlreadyNearExisting(pts_4x2: np.ndarray) -> bool:
        cx, cy = float(pts_4x2[:, 0].mean()), float(pts_4x2[:, 1].mean())
        side = float(np.linalg.norm(pts_4x2[1] - pts_4x2[0]))
        for prev_c in merged_corners:
            p_pts = np.asarray(prev_c, dtype=float).reshape(4, 2)
            pcx, pcy = float(p_pts[:, 0].mean()), float(p_pts[:, 1].mean())
            if math.hypot(cx - pcx, cy - pcy) <= max(side, 16.0) * 0.45:
                return True
        return False

    def _MergePassResults(c_pass, ids_pass, *, scale: float = 1.0) -> None:
        if ids_pass is None:
            return
        for c, mid in zip(c_pass, ids_pass.flatten()):
            mid_int = int(mid)
            pts = np.asarray(c, dtype=np.float32).reshape(4, 2)
            if scale != 1.0:
                pts = pts * float(scale)
            if mid_int not in seen_ids and not _AlreadyNearExisting(pts):
                merged_corners.append(pts.reshape(1, 4, 2) if scale != 1.0 else c)
                merged_ids.append(mid_int)
                seen_ids.add(mid_int)

    # Secondary pass: wide adaptive threshold window + CLAHE contrast normalization (standard polarity only
    # to avoid inverted false positives on white chessboard squares / quiet-zone rings / desk clutter)
    try:
        if hasattr(cv2, "createCLAHE"):
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enh_u8 = clahe.apply(gray_u8)
        else:
            enh_u8 = gray_u8
        c_enh, ids_enh, _ = _opencv_detect_apriltag_36h11_single_pass(
            enh_u8, win_max=73, win_step=10, detect_inverted=False, error_correction_rate=0.4
        )
        _MergePassResults(c_enh, ids_enh)
    except Exception:
        pass

    # Multi-scale 0.5x pass for high-resolution frames (e.g., 2592x1944 Hikrobot MV-CE050-30UC)
    h_img, w_img = gray_u8.shape[:2]
    if max(h_img, w_img) >= 1200 and hasattr(cv2, "resize"):
        try:
            half_u8 = cv2.resize(
                gray_u8,
                (w_img // 2, h_img // 2),
                interpolation=getattr(cv2, "INTER_AREA", 3),
            )
            c_half, ids_half, _ = _opencv_detect_apriltag_36h11_single_pass(
                half_u8, win_max=53, win_step=10, detect_inverted=False, error_correction_rate=0.4
            )
            _MergePassResults(c_half, ids_half, scale=2.0)
        except Exception:
            pass

    # Shadowed / low-brightness tag recovery pass with higher adaptiveThreshConstant and strict
    # default error correction so dim tags with thin quiet zones near dark borders remain decodable.
    for win_max, win_step, thresh_c in ((23, 10, 12.0), (73, 5, 18.0), (73, 5, 20.0)):
        try:
            c_shadow, ids_shadow, _ = _opencv_detect_apriltag_36h11_single_pass(
                gray_u8,
                win_max=win_max,
                win_step=win_step,
                adaptive_thresh_constant=thresh_c,
            )
            _MergePassResults(c_shadow, ids_shadow)
        except Exception:
            pass

    # Thin-line clutter recovery passes: pencil marks / tape edges touching a tag's quiet zone
    # break the black-border contour. A grey closing (5x5, then 7x7) removes dark lines thinner
    # than the kernel while keeping the >= 8 px tag cells. Recovery only (IDs not already found);
    # corners are re-refined on the ORIGINAL image so the closing never biases pose geometry.
    if hasattr(cv2, "morphologyEx"):
        for k_close in (5, 7):
            try:
                closed_u8 = cv2.morphologyEx(
                    gray_u8, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8)
                )
                c_cl, ids_cl, _ = _opencv_detect_apriltag_36h11_single_pass(closed_u8)
                if ids_cl is None:
                    continue
                keep_c, keep_i = [], []
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                for c, mid in zip(c_cl, ids_cl.flatten()):
                    if int(mid) in seen_ids:
                        continue
                    pts = np.asarray(c, dtype=np.float32).reshape(-1, 1, 2).copy()
                    if hasattr(cv2, "cornerSubPix"):
                        cv2.cornerSubPix(gray_u8, pts, (3, 3), (-1, -1), crit)
                    keep_c.append(pts.reshape(1, 4, 2))
                    keep_i.append(int(mid))
                if keep_i:
                    _MergePassResults(tuple(keep_c), np.array(keep_i, dtype=np.int32).reshape(-1, 1))
            except Exception:
                pass

    if not merged_ids:
        return (), None, rejected
    return tuple(merged_corners), np.array(merged_ids, dtype=np.int32).reshape(-1, 1), rejected


def _sample_binary_grid_raw(
    patch: np.ndarray,
    n_cells: int,
    *,
    low_ambig: float = 95.0,
    high_ambig: float = 160.0,
    thresh: float = 127.5,
    use_median: bool = False,
) -> np.ndarray | None:
    h, w = patch.shape
    bits = np.zeros((n_cells, n_cells), dtype=np.uint8)
    for gr in range(n_cells):
        y_start = int(round((gr + 0.2) * h / float(n_cells)))
        y_end = max(y_start + 1, int(round((gr + 0.8) * h / float(n_cells))))
        for gc in range(n_cells):
            x_start = int(round((gc + 0.2) * w / float(n_cells)))
            x_end = max(x_start + 1, int(round((gc + 0.8) * w / float(n_cells))))
            cell = patch[y_start:y_end, x_start:x_end]
            cell_val = float(np.median(cell)) if use_median else float(cell.mean())
            if low_ambig < cell_val < high_ambig:
                return None
            bits[gr, gc] = 1 if cell_val >= thresh else 0
    return bits


def _sample_binary_grid(patch: np.ndarray, n_cells: int) -> np.ndarray | None:
    bits = _sample_binary_grid_raw(patch, n_cells)
    if bits is not None:
        return bits
    # Local contrast normalization fallback for dimly lit, shadowed, or glared rank bands
    p10 = float(np.percentile(patch, 10))
    p90 = float(np.percentile(patch, 90))
    if p90 - p10 < 40.0:
        return None
    norm_patch = np.clip((patch - p10) * (255.0 / (p90 - p10)), 0.0, 255.0)
    bits_norm = _sample_binary_grid_raw(
        norm_patch, n_cells, low_ambig=90.0, high_ambig=165.0, thresh=127.5
    )
    if bits_norm is not None:
        return bits_norm
    # Glare/crease-tolerant fallback: per-cell median ignores thin creases/scratches across a dark cell
    p15 = float(np.percentile(norm_patch, 15))
    p85 = float(np.percentile(norm_patch, 85))
    mid = 0.5 * (p15 + p85)
    return _sample_binary_grid_raw(
        norm_patch,
        n_cells,
        low_ambig=mid - 15.0,
        high_ambig=mid + 15.0,
        thresh=mid,
        use_median=True,
    )


def detect_apriltag_36h11_markers(image: np.ndarray) -> tuple[DetectedMarker, ...]:
    """Detect AprilTag tag36h11 (DICT_APRILTAG_36h11) markers in a 2D or 3D image array.

    Uses cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11) when
    OpenCV is installed, and also runs deterministic 8x8 / 12x12 grid decoding
    so both standard 8x8 tags and 12x12 outer-framed printable PNG sheets decode
    identically with or without C++ OpenCV.
    """
    if image is None:
        raise SafetyFault("Invalid overhead camera image array for AprilTag detection")
    raw = np.asarray(image)
    if raw.ndim == 3:
        if raw.shape[2] not in (1, 3, 4):
            raise SafetyFault("Invalid overhead camera image channels for AprilTag detection")
        if raw.dtype == np.uint8:
            if raw.shape[2] == 1:
                arr = raw[:, :, 0]
            else:
                # Exact rounded uint8 channel mean without allocating 120 MB float64 temporary
                arr = ((raw[:, :, :3].sum(axis=2, dtype=np.uint16) + 1) // 3).astype(np.uint8)
        else:
            arr = raw[:, :, :3].astype(float).mean(axis=2)
    else:
        arr = raw if raw.dtype == np.uint8 else np.asarray(raw, dtype=float)

    if arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise SafetyFault("Invalid overhead camera image array for AprilTag detection")
    if not np.issubdtype(arr.dtype, np.integer) and not np.isfinite(arr).all():
        raise SafetyFault("Invalid overhead camera image array for AprilTag detection")

    found_by_id: dict[int, DetectedMarker] = {}

    # 1. OpenCV DICT_APRILTAG_36h11 detector when cv2.aruco is available
    if cv2 is not None and hasattr(cv2, "aruco"):
        gray_u8 = arr if arr.dtype == np.uint8 else np.clip(np.round(arr), 0, 255).astype(np.uint8)
        corners, ids, rejected = _opencv_detect_apriltag_36h11(gray_u8)
        if ids is not None:
            for c, mid in zip(corners, ids.flatten()):
                pts = c.reshape(4, 2)
                center = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                c_tuple = tuple((float(p[0]), float(p[1])) for p in pts)
                orient, perim = _compute_marker_metrics(c_tuple)
                conf = _compute_marker_confidence(c_tuple, perim)
                mid_int = int(mid)
                if mid_int in found_by_id:
                    prev = found_by_id[mid_int]
                    if (
                        math.hypot(
                            center[0] - prev.center_uv[0],
                            center[1] - prev.center_uv[1],
                        )
                        > max(perim, prev.perimeter_px) * 0.08
                    ):
                        raise SafetyFault(
                            f"Duplicate AprilTag tag36h11 marker ID {mid_int} detected in frame"
                        )
                found_by_id[mid_int] = DetectedMarker(
                    mid_int,
                    center,
                    c_tuple,
                    family="tag36h11",
                    orientation_deg=orient,
                    perimeter_px=perim,
                    confidence=conf,
                )
        # Always inspect candidate rejected quads (even when some tags are already in found_by_id!)
        # in case a 12x12 printable sheet's outer black ring or a chessboard square border
        # suppressed the concentric 8x8 inner AprilTag contour on part of the board.
        for r in rejected or ():
            pts = r.reshape(4, 2).astype(np.float32)
            sides = [
                float(np.linalg.norm(pts[(idx + 1) % 4] - pts[idx]))
                for idx in range(4)
            ]
            min_side = min(sides)
            max_side = max(sides)
            if min_side < 16.0 or (max_side / max(min_side, 1e-6)) > 2.2:
                continue
            rcx = float(pts[:, 0].mean())
            rcy = float(pts[:, 1].mean())
            if any(
                math.hypot(rcx - m.center_uv[0], rcy - m.center_uv[1])
                <= max_side * 0.35
                for m in found_by_id.values()
            ):
                continue
            dst = np.array(
                [[0, 0], [119, 0], [119, 119], [0, 119]], dtype=np.float32
            )
            h_mat = cv2.getPerspectiveTransform(pts, dst)
            warped = cv2.warpPerspective(gray_u8, h_mat, (120, 120))
            cleaned = warped.copy()
            cleaned[:14, :] = 255
            cleaned[-14:, :] = 255
            cleaned[:, :14] = 255
            cleaned[:, -14:] = 255
            c2, ids2, _ = _opencv_detect_apriltag_36h11_single_pass(
                cleaned,
                error_correction_rate=0.2,
            )
            if ids2 is not None:
                h_inv = np.linalg.inv(h_mat)
                for sub_c, mid in zip(c2, ids2.flatten()):
                    mid_int = int(mid)
                    orig_c = cv2.perspectiveTransform(
                        sub_c.reshape(1, 4, 2), h_inv
                    ).reshape(4, 2)
                    center = (float(orig_c[:, 0].mean()), float(orig_c[:, 1].mean()))
                    c_tuple = tuple((float(p[0]), float(p[1])) for p in orig_c)
                    orient, perim = _compute_marker_metrics(c_tuple)
                    conf = _compute_marker_confidence(c_tuple, perim)
                    if mid_int in found_by_id:
                        prev = found_by_id[mid_int]
                        if (
                            math.hypot(
                                center[0] - prev.center_uv[0],
                                center[1] - prev.center_uv[1],
                            )
                            > max(perim, prev.perimeter_px) * 0.08
                        ):
                            raise SafetyFault(
                                f"Duplicate AprilTag tag36h11 marker ID {mid_int} detected in frame"
                            )
                        continue
                    found_by_id[mid_int] = DetectedMarker(
                        mid_int,
                        center,
                        c_tuple,
                        family="tag36h11",
                        orientation_deg=orient,
                        perimeter_px=perim,
                        confidence=conf,
                    )

    # 2. Connected-component 8x8 and 12x12 AprilTag tag36h11 decoder (always active)
    for thresh_val in (64.0, 110.0):
        dark = arr < thresh_val
        for r0, r1, c0, c1 in _iter_dark_component_bboxes(
            dark, min_area=64, min_side=16, max_aspect_diff_floor=6
        ):
            h, w = r1 - r0, c1 - c0
            patch = arr[r0:r1, c0:c1]

            # Try standard 8x8 AprilTag grid first
            bits8 = _sample_binary_grid(patch, 8)
            decoded = _decode_apriltag_36h11_8x8_grid(bits8) if bits8 is not None else None
            inner_r0, inner_r1, inner_c0, inner_c1 = float(r0), float(r1 - 1), float(c0), float(c1 - 1)

            # If patch is a 12x12 printable sheet outer ring, check its inner [2:10, 2:10] 8x8 tag
            if decoded is None:
                bits12 = _sample_binary_grid(patch, 12)
                if bits12 is not None:
                    decoded = _decode_apriltag_36h11_8x8_grid(bits12[2:10, 2:10])
                    if decoded is not None:
                        inner_r0 = r0 + (2.0 / 12.0) * h
                        inner_r1 = r0 + (10.0 / 12.0) * h - 1.0
                        inner_c0 = c0 + (2.0 / 12.0) * w
                        inner_c1 = c0 + (10.0 / 12.0) * w - 1.0

            if decoded is None:
                continue
            marker_id, rot_k = decoded
            center = (0.5 * (inner_c0 + inner_c1), 0.5 * (inner_r0 + inner_r1))
            if marker_id in found_by_id:
                prev = found_by_id[marker_id]
                if (
                    math.hypot(center[0] - prev.center_uv[0], center[1] - prev.center_uv[1])
                    > max(h, w) * 0.25
                ):
                    raise SafetyFault(
                        f"Duplicate AprilTag tag36h11 marker ID {marker_id} detected in frame"
                    )
                continue
            corners = [
                (inner_c0, inner_r0),
                (inner_c1, inner_r0),
                (inner_c1, inner_r1),
                (inner_c0, inner_r1),
            ]
            corners = corners[rot_k:] + corners[:rot_k]
            orient, perim = _compute_marker_metrics(corners)
            conf = _compute_marker_confidence(corners, perim)
            found_by_id[marker_id] = DetectedMarker(
                marker_id,
                center,
                tuple(corners),
                family="tag36h11",
                orientation_deg=orient,
                perimeter_px=perim,
                confidence=conf,
            )

    return tuple(sorted(found_by_id.values(), key=lambda m: m.marker_id))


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
    found: list[DetectedMarker] = []
    seen_ids: set[int] = set()

    for r0, r1, c0, c1 in _iter_dark_component_bboxes(
        dark, min_area=36, min_side=12, max_aspect_diff_floor=4
    ):
        h, w = r1 - r0, c1 - c0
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
        orient, perim = _compute_marker_metrics(corners)
        found.append(
            DetectedMarker(
                marker_id,
                center,
                tuple(corners),
                family="DICT_4X4_50",
                orientation_deg=orient,
                perimeter_px=perim,
            )
        )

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
    marker_family: str = "DICT_4X4_50",
    occlude_square: str | None = None,
) -> np.ndarray:
    """Render a deterministic overhead camera image with 4 corner markers and 64 squares."""
    if marker_family not in ("tag36h11", "DICT_4X4_50"):
        raise ValueError(f"Unsupported marker_family: {marker_family!r}")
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

    # Render the 4 corner markers (AprilTag tag36h11 or ArUco DICT_4X4_50)
    if corner_ids is not None:
        c_ids = corner_ids
    elif marker_family == "tag36h11":
        c_ids = DEFAULT_APRILTAG_CORNER_IDS
    else:
        c_ids = DEFAULT_CORNER_MARKER_IDS
    marker_xy = corner_marker_positions_m(board, margin_m=margin_m)
    marker_cell_px = 3 if marker_family == "tag36h11" else 4
    grid_cells = 8 if marker_family == "tag36h11" else 6
    marker_size_px = grid_cells * marker_cell_px
    for corner_name, (mx, my) in marker_xy.items():
        u, v = board_xy_to_uv(mx, my)
        c0 = int(round(u - marker_size_px / 2.0))
        r0 = int(round(v - marker_size_px / 2.0))
        if marker_family == "tag36h11":
            m_img = render_apriltag_36h11(c_ids[corner_name], cell_px=marker_cell_px)
        else:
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
            c0 = int(round(u - (patch_px - 1) / 2.0))
            r0 = int(round(v - (patch_px - 1) / 2.0))
            if c0 < 0 or r0 < 0 or c0 + patch_px > w_img or r0 + patch_px > h_img:
                raise SafetyFault(f"Localized square {sq} falls outside camera frame")
            patch = arr[r0 : r0 + patch_px, c0 : c0 + patch_px].copy()
            piece, conf = classify_square_patch(patch, sq)
            if conf < 0.99:
                c0_alt = int(round(u - half))
                r0_alt = int(round(v - half))
                if (
                    0 <= c0_alt
                    and 0 <= r0_alt
                    and c0_alt + patch_px <= w_img
                    and r0_alt + patch_px <= h_img
                ):
                    patch_alt = arr[
                        r0_alt : r0_alt + patch_px, c0_alt : c0_alt + patch_px
                    ].copy()
                    piece_alt, conf_alt = classify_square_patch(patch_alt, sq)
                    if conf_alt > conf:
                        patch, piece, conf = patch_alt, piece_alt, conf_alt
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
      Frame freshness check -> 4-marker detection (AprilTag tag36h11 or ArUco)
      -> Homography & reprojection gate -> 64-square segmentation
      -> Piece recognition -> Per-square confidence gate -> BoardObservation.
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
        marker_family: str | None = None,
    ):
        if not (math.isfinite(minimum_confidence) and 0 < minimum_confidence <= 1.0):
            raise ValueError("minimum_confidence must be in (0, 1]")
        self.board_geometry = board_geometry
        self.frame_provider = frame_provider
        self.camera_id = camera_id
        self.minimum_confidence = float(minimum_confidence)
        self.max_reprojection_error_m = float(max_reprojection_error_m)
        self.margin_m = float(margin_m)
        if marker_family is None:
            if corner_ids and any(v > 7 for v in corner_ids.values()):
                marker_family = "tag36h11"
            else:
                marker_family = "DICT_4X4_50"
        if marker_family not in ("tag36h11", "DICT_4X4_50"):
            raise ValueError(f"Unsupported marker_family: {marker_family!r}")
        self.marker_family = marker_family
        if corner_ids is not None:
            self.corner_ids = dict(corner_ids)
        elif self.marker_family == "tag36h11":
            self.corner_ids = dict(DEFAULT_APRILTAG_CORNER_IDS)
        else:
            self.corner_ids = dict(DEFAULT_CORNER_MARKER_IDS)
        self.last_localization: BoardLocalization | None = None
        self.last_detections: dict[str, SquareDetection] | None = None

    def observe(self) -> BoardObservation:
        stamp, image = self.frame_provider()
        if self.marker_family == "tag36h11":
            markers = detect_apriltag_36h11_markers(image)
        else:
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


def enumerate_laptop_cameras(max_index: int = 5) -> list[dict]:
    """Passively probe external/laptop USB camera indices via OpenCV VideoCapture when available."""
    if cv2 is None:
        return []
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                shape = list(frame.shape) if (ok and frame is not None) else None
                found.append(
                    {
                        "camera_index": idx,
                        "opened": True,
                        "frame_readable": bool(ok and frame is not None),
                        "shape": shape,
                    }
                )
        finally:
            if cap is not None:
                cap.release()
    return found


def capture_overhead_frame(camera_index: int = 0) -> tuple[float, np.ndarray]:
    """Capture a single timestamped frame from a laptop-connected USB overhead camera."""
    if not isinstance(camera_index, int) or isinstance(camera_index, bool) or camera_index < 0:
        raise SafetyFault(
            f"Invalid camera index {camera_index!r}: must be a non-negative integer"
        )
    if cv2 is None:
        raise SafetyFault("OpenCV (cv2) is required for live USB camera capture")
    cap = cv2.VideoCapture(int(camera_index))
    try:
        if not cap.isOpened():
            raise SafetyFault(f"Unable to open overhead camera index {camera_index}")
        ok, frame = cap.read()
        stamp = time.monotonic()
        if not ok or frame is None:
            raise SafetyFault(f"Failed to read frame from overhead camera index {camera_index}")
        return stamp, np.asarray(frame)
    finally:
        cap.release()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_png_image(path: str | Path, image: np.ndarray) -> Path:
    """Save a 2D grayscale or 3D RGB/BGR image array as an 8-bit PNG (via cv2 or pure-Python RFC-2083)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(np.asarray(image, dtype=float)), 0, 255).astype(np.uint8)
    if cv2 is not None:
        if cv2.imwrite(str(p), arr):
            return p
    if arr.ndim == 2:
        h, w = arr.shape
        color_type = 0
        raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        color_type = 2
        # Convert BGR->RGB for standard PNG output
        rgb = arr[:, :, ::-1]
        raw_rows = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))
    else:
        raise ValueError(f"Unsupported image shape for PNG write: {arr.shape}")
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )
    p.write_bytes(png_bytes)
    return p


def load_image_file(path: str | Path) -> np.ndarray:
    """Load an image file (PNG, JPG, BMP, TIFF) into a NumPy array, failing closed if unreadable."""
    p = Path(path)
    if not p.is_file():
        raise SafetyFault(f"Image file does not exist: {p}")
    if cv2 is not None:
        loaded = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if loaded is not None:
            return np.asarray(loaded)
    if p.suffix.lower() == ".png":
        return load_png_grayscale(p)
    raise SafetyFault(f"Failed to decode image file: {p}")



@dataclass(frozen=True)
class CameraInputConfig:
    """Configuration for live webcam, Windows camera, Hikrobot MVS industrial camera, image file, or recorded video input."""

    source_type: str = "webcam"  # 'webcam', 'windows_webcam', 'mvs', 'image', 'video'
    camera_index: int = 0
    input_path: str | Path | None = None
    width: int = 640
    height: int = 480
    fps: float = 30.0
    backend: str = "auto"  # 'auto', 'v4l2', 'dshow', 'msmf', 'mvs'
    output_dir: str | Path | None = None
    record_frames: bool = False
    exposure_time_us: float | None = None
    gain_db: float | None = None
    mvs_serial_number: str | None = None

    def __post_init__(self):
        if self.source_type not in (
            "webcam",
            "windows_webcam",
            "mvs",
            "image",
            "video",
        ):
            raise ValueError(
                f"Unsupported camera source_type: {self.source_type!r} "
                "(expected 'webcam', 'windows_webcam', 'mvs', 'image', or 'video')"
            )
        if (
            not isinstance(self.camera_index, int)
            or isinstance(self.camera_index, bool)
            or self.camera_index < 0
        ):
            raise SafetyFault(
                f"Invalid camera index {self.camera_index!r}: must be a non-negative integer"
            )
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("Camera width, height, and fps must be positive")
        if self.source_type in ("image", "video") and not self.input_path:
            raise SafetyFault(
                f"Camera source_type={self.source_type!r} requires a valid input_path"
            )


@dataclass(frozen=True)
class FramePacket:
    frame_index: int
    timestamp_s: float
    image: np.ndarray
    source_description: str
    resolution_wh: tuple[int, int]


class CameraSource:
    """Unified fail-closed camera/image/video frame source.

    Never touches or opens any Dobot serial port (hardware_commands=0).
    Provides explicit actionable error messages when a camera is unavailable,
    permissions are denied, the device disconnects, or no frames arrive.
    """

    def __init__(self, config: CameraInputConfig, *, capture_factory=None):
        self.config = config
        self._capture_factory = capture_factory
        self._cap = None
        self._image_paths: list[Path] = []
        self._npz_frames: np.ndarray | None = None
        self._cursor = 0
        self._opened = False
        self.frames_read = 0
        self.hardware_commands = 0
        self.serial_ports_opened = 0

    @property
    def mvs_device_info(self):
        return getattr(self._cap, "device_info", None)

    def open(self) -> None:
        cfg = self.config
        if cfg.source_type == "image":
            p = Path(cfg.input_path)  # type: ignore[arg-type]
            if not p.exists():
                raise SafetyFault(f"Image input path does not exist: {p}")
            if p.is_dir():
                exts = {".png", ".jpg", ".jpeg", ".bmp"}
                files = sorted(
                    f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts
                )
                if not files:
                    raise SafetyFault(f"No frames arrived: directory {p} contains no image files")
                self._image_paths = files
            elif p.is_file():
                if not os.access(p, os.R_OK):
                    raise SafetyFault(f"Camera/image permission denied: cannot read {p}")
                self._image_paths = [p]
            else:
                raise SafetyFault(f"Invalid image input path: {p}")
            self._cursor = 0
            self._opened = True
            return

        if cfg.source_type == "video":
            p = Path(cfg.input_path)  # type: ignore[arg-type]
            if not p.exists():
                raise SafetyFault(f"Video input file does not exist: {p}")
            if not os.access(p, os.R_OK):
                raise SafetyFault(f"Video permission denied: cannot read {p}")
            if p.suffix.lower() == ".npz":
                data = np.load(p)
                if "frames" not in data or len(data["frames"]) == 0:
                    raise SafetyFault(f"No frames arrived from video archive {p}")
                self._npz_frames = np.asarray(data["frames"])
                self._cursor = 0
                self._opened = True
                return
            if self._capture_factory is not None:
                self._cap = self._capture_factory(str(p))
            elif cv2 is not None:
                self._cap = cv2.VideoCapture(str(p))
            else:
                raise SafetyFault(
                    f"OpenCV (cv2) is required to decode video file {p}"
                )
            if self._cap is None or not self._cap.isOpened():
                raise SafetyFault(f"Unable to open video file {p}")
            self._opened = True
            return

        if cfg.source_type == "mvs":
            if self._capture_factory is not None:
                self._cap = self._capture_factory(cfg.camera_index)
            else:
                self._cap = MvsIndustrialCameraCapture(
                    camera_index=cfg.camera_index,
                    serial_number=cfg.mvs_serial_number,
                    exposure_time_us=cfg.exposure_time_us,
                    gain_db=cfg.gain_db,
                )
            if self._cap is None or not self._cap.isOpened():
                raise SafetyFault(
                    f"MVS industrial camera unavailable at index {cfg.camera_index}. "
                    "Verify the Hikrobot USB3 camera is connected and close MVS GUI if it holds exclusive control."
                )
            self._opened = True
            return

        # Webcam or Windows webcam
        if os.name == "posix" and cfg.source_type == "webcam" and self._capture_factory is None:
            dev_node = Path(f"/dev/video{cfg.camera_index}")
            if dev_node.exists() and not os.access(dev_node, os.R_OK | os.W_OK):
                raise SafetyFault(
                    f"Camera permissions denied on {dev_node}: add user to the 'video' group"
                )
            if not dev_node.exists():
                raise SafetyFault(
                    f"Camera unavailable in WSL/Linux ({dev_node} not found). "
                    "Attach the USB webcam via 'usbipd attach --wsl' or run verify-camera with Windows Python (C:\\Python314\\python.exe)."
                )

        if self._capture_factory is not None:
            self._cap = self._capture_factory(cfg.camera_index)
        else:
            if cv2 is None:
                raise SafetyFault("Camera unavailable: OpenCV (cv2) is not installed")
            if cfg.source_type == "windows_webcam" and hasattr(cv2, "CAP_DSHOW"):
                self._cap = cv2.VideoCapture(int(cfg.camera_index), cv2.CAP_DSHOW)
            elif cfg.backend == "dshow" and hasattr(cv2, "CAP_DSHOW"):
                self._cap = cv2.VideoCapture(int(cfg.camera_index), cv2.CAP_DSHOW)
            elif cfg.backend == "msmf" and hasattr(cv2, "CAP_MSMF"):
                self._cap = cv2.VideoCapture(int(cfg.camera_index), cv2.CAP_MSMF)
            elif cfg.backend == "v4l2" and hasattr(cv2, "CAP_V4L2"):
                self._cap = cv2.VideoCapture(int(cfg.camera_index), cv2.CAP_V4L2)
            else:
                self._cap = cv2.VideoCapture(int(cfg.camera_index))

        if self._cap is None or not self._cap.isOpened():
            raise SafetyFault(
                f"Camera unavailable at index {cfg.camera_index} (source_type={cfg.source_type!r}). "
                "Verify USB connection, Windows camera privacy settings, and that no other app holds the camera."
            )
        if cv2 is not None and hasattr(self._cap, "set"):
            self._cap.set(getattr(cv2, "CAP_PROP_FRAME_WIDTH", 3), float(cfg.width))
            self._cap.set(getattr(cv2, "CAP_PROP_FRAME_HEIGHT", 4), float(cfg.height))
            self._cap.set(getattr(cv2, "CAP_PROP_FPS", 5), float(cfg.fps))
        self._opened = True

    def read_frame(self) -> FramePacket | None:
        if not self._opened:
            raise SafetyFault("CameraSource.read_frame() called before open()")
        cfg = self.config
        stamp = time.monotonic()

        if cfg.source_type == "image":
            if self._cursor >= len(self._image_paths):
                if self.frames_read == 0:
                    raise SafetyFault("No frames arrived from image source")
                return None
            img_path = self._image_paths[self._cursor]
            self._cursor += 1
            if img_path.suffix.lower() == ".png":
                img = load_png_grayscale(img_path)
            elif cv2 is not None:
                loaded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if loaded is None:
                    raise SafetyFault(f"Failed to decode image file: {img_path}")
                img = np.asarray(loaded)
            else:
                raise SafetyFault(f"Unsupported non-PNG image without cv2: {img_path}")
            h, w = img.shape[:2]
            pkt = FramePacket(
                frame_index=self.frames_read,
                timestamp_s=stamp,
                image=img,
                source_description=f"image:{img_path.name}",
                resolution_wh=(int(w), int(h)),
            )
            self._maybe_record(pkt)
            self.frames_read += 1
            return pkt

        if self._npz_frames is not None:
            if self._cursor >= len(self._npz_frames):
                if self.frames_read == 0:
                    raise SafetyFault("No frames arrived from video source")
                return None
            img = np.asarray(self._npz_frames[self._cursor])
            self._cursor += 1
            h, w = img.shape[:2]
            pkt = FramePacket(
                frame_index=self.frames_read,
                timestamp_s=stamp,
                image=img,
                source_description=f"video:{Path(cfg.input_path).name}",  # type: ignore[arg-type]
                resolution_wh=(int(w), int(h)),
            )
            self._maybe_record(pkt)
            self.frames_read += 1
            return pkt

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if cfg.source_type == "video" and self.frames_read > 0:
                return None
            if self.frames_read == 0:
                raise SafetyFault(
                    f"No frames arrived from {cfg.source_type} (index={cfg.camera_index})"
                )
            raise SafetyFault(
                f"Camera disconnected or stopped delivering frames after {self.frames_read} frame(s)"
            )
        img = np.asarray(frame)
        if img.ndim not in (2, 3) or img.shape[0] < 16 or img.shape[1] < 16:
            raise SafetyFault(f"Invalid frame dimensions received: {img.shape}")
        h, w = img.shape[:2]
        pkt = FramePacket(
            frame_index=self.frames_read,
            timestamp_s=stamp,
            image=img,
            source_description=f"{cfg.source_type}:{cfg.camera_index if cfg.input_path is None else Path(cfg.input_path).name}",
            resolution_wh=(int(w), int(h)),
        )
        self._maybe_record(pkt)
        self.frames_read += 1
        return pkt

    def _maybe_record(self, packet: FramePacket) -> None:
        if self.config.record_frames and self.config.output_dir is not None:
            frames_dir = Path(self.config.output_dir) / "recorded_frames"
            save_png_image(
                frames_dir / f"frame_{packet.frame_index:05d}.png", packet.image
            )

    def close(self) -> None:
        self._opened = False
        if self._cap is not None and hasattr(self._cap, "release"):
            self._cap.release()
        self._cap = None

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@dataclass(frozen=True)
class FrameDetectionReport:
    """Structured per-frame AprilTag tag36h11 detection report.

    Reports only detector-verified geometric metrics (corners, center, orientation_deg,
    perimeter_px, intensity/contrast). Never fabricates confidence or 3D pose accuracy.
    """

    frame_index: int
    timestamp_s: float
    source_description: str
    resolution_wh: tuple[int, int]
    marker_family: str
    detected_count: int
    markers: tuple[DetectedMarker, ...]
    status: str
    mean_intensity: float
    contrast_std: float
    calibration_status: str = "NOT_CALIBRATED"
    board_localization_status: str = "NOT_LOCALIZED"
    robot_calibration_status: str = "NOT_CALIBRATED"
    hardware_commands: int = 0

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": round(float(self.timestamp_s), 6),
            "source_description": self.source_description,
            "resolution_wh": list(self.resolution_wh),
            "marker_family": self.marker_family,
            "detected_count": self.detected_count,
            "tag_ids": [m.marker_id for m in self.markers],
            "markers": [
                {
                    "marker_id": m.marker_id,
                    "family": m.family,
                    "center_uv": [round(m.center_uv[0], 3), round(m.center_uv[1], 3)],
                    "corners_uv": [
                        [round(c[0], 3), round(c[1], 3)] for c in m.corners_uv
                    ],
                    "orientation_deg": round(m.orientation_deg, 2),
                    "perimeter_px": round(m.perimeter_px, 2),
                }
                for m in self.markers
            ],
            "status": self.status,
            "mean_intensity": round(self.mean_intensity, 2),
            "contrast_std": round(self.contrast_std, 2),
            "calibration_status": self.calibration_status,
            "board_localization_status": self.board_localization_status,
            "robot_calibration_status": self.robot_calibration_status,
            "hardware_commands": self.hardware_commands,
        }


def analyze_apriltag_frame(
    image: np.ndarray,
    *,
    timestamp_s: float | None = None,
    frame_index: int = 0,
    source_description: str = "frame",
    marker_family: str = "tag36h11",
    calibration_status: str = "NOT_CALIBRATED",
    board_localization_status: str = "NOT_LOCALIZED",
    robot_calibration_status: str = "NOT_CALIBRATED",
) -> FrameDetectionReport:
    """Detect AprilTag tag36h11 markers in a frame and return a structured diagnostic report."""
    if marker_family != "tag36h11":
        raise SafetyFault(
            f"Unsupported marker family {marker_family!r}: live Dobot vision requires 'tag36h11' (DICT_APRILTAG_36h11)"
        )
    if image is None:
        raise SafetyFault("Invalid camera frame: image is None")
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        gray = arr[:, :, :3].mean(axis=2)
    elif arr.ndim == 2:
        gray = arr
    else:
        raise SafetyFault(f"Invalid camera frame dimensions: {arr.shape}")
    if gray.shape[0] < 16 or gray.shape[1] < 16 or not np.isfinite(gray).all():
        raise SafetyFault("Invalid or non-finite camera frame array")

    stamp = time.monotonic() if timestamp_s is None else float(timestamp_s)
    h, w = gray.shape
    mean_val = float(gray.mean())
    std_val = float(gray.std())

    markers = detect_apriltag_36h11_markers(gray)
    if len(markers) > 0:
        status = "TAGS_DETECTED"
    elif std_val < 12.0 or mean_val < 20.0 or mean_val > 248.0:
        status = "LOW_LIGHT_OR_CONTRAST"
    else:
        status = "NO_TAGS_DETECTED"

    return FrameDetectionReport(
        frame_index=int(frame_index),
        timestamp_s=stamp,
        source_description=source_description,
        resolution_wh=(int(w), int(h)),
        marker_family="tag36h11",
        detected_count=len(markers),
        markers=markers,
        status=status,
        mean_intensity=mean_val,
        contrast_std=std_val,
        calibration_status=calibration_status,
        board_localization_status=board_localization_status,
        robot_calibration_status=robot_calibration_status,
        hardware_commands=0,
    )


def _draw_line_numpy(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    h, w, _ = canvas.shape
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0)) + 1)
    xs = np.clip(np.round(np.linspace(x0, x1, steps)).astype(int), 0, w - 1)
    ys = np.clip(np.round(np.linspace(y0, y1, steps)).astype(int), 0, h - 1)
    half = max(0, thickness // 2)
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            ry = np.clip(ys + dy, 0, h - 1)
            rx = np.clip(xs + dx, 0, w - 1)
            canvas[ry, rx] = color


def _prepare_bgr_canvas(image: np.ndarray) -> np.ndarray:
    """Convert any grayscale or multi-channel image array into a writable uint8 BGR canvas."""
    arr = np.clip(np.round(np.asarray(image, dtype=float)), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=2)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[:, :, :3].copy()
    raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")


def draw_apriltag_overlay(
    image: np.ndarray, report: FrameDetectionReport
) -> np.ndarray:
    """Draw visible marker outlines, corner indices, centers, IDs, and status banner on a frame."""
    canvas = _prepare_bgr_canvas(image)

    for m in report.markers:
        pts = m.corners_uv
        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            # Top edge (c0->c1) highlighted in cyan/yellow to show orientation; other edges green
            edge_color = (0, 255, 255) if i == 0 else (0, 220, 0)
            if cv2 is not None:
                cv2.line(
                    canvas,
                    (int(round(p0[0])), int(round(p0[1]))),
                    (int(round(p1[0])), int(round(p1[1]))),
                    edge_color,
                    2,
                )
            else:
                _draw_line_numpy(canvas, p0, p1, edge_color, thickness=2)

        cx, cy = int(round(m.center_uv[0])), int(round(m.center_uv[1]))
        _draw_line_numpy(
            canvas, (cx - 6, cy), (cx + 6, cy), (0, 0, 255), thickness=2
        )
        _draw_line_numpy(
            canvas, (cx, cy - 6), (cx, cy + 6), (0, 0, 255), thickness=2
        )
        if cv2 is not None:
            label = f"ID:{m.marker_id} ({m.orientation_deg:.0f}deg)"
            lx = max(4, min(canvas.shape[1] - 140, int(round(pts[0][0]))))
            ly = max(18, int(round(pts[0][1])) - 8)
            cv2.putText(
                canvas,
                label,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 0),
                2,
            )

    if cv2 is not None:
        w, h = report.resolution_wh
        banner = (
            f"tag36h11 | tags={report.detected_count} | {w}x{h} | "
            f"status={report.status} | cal={report.calibration_status}"
        )
        cv2.putText(
            canvas,
            banner,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1,
        )
    return canvas


def draw_apriltag_error_overlay(
    image: np.ndarray,
    error_message: str,
    *,
    frame_index: int | None = None,
    banner_prefix: str = "REJECTED FRAME",
) -> np.ndarray:
    """Render an AprilTag rejection diagnostic banner directly onto a raw/undistorted frame without running detection."""
    canvas = _prepare_bgr_canvas(image)

    if cv2 is not None:
        h, w = canvas.shape[:2]
        frame_label = f" | frame={frame_index}" if frame_index is not None else ""
        header = f"{banner_prefix}{frame_label} | INVALID BOARD POSE"
        clean_err = " ".join(str(error_message).split())
        detail = clean_err[:120] + ("..." if len(clean_err) > 120 else "")
        bar_h = min(72, max(48, h))
        cv2.rectangle(canvas, (0, 0), (w, bar_h), (0, 0, 140), -1)
        cv2.putText(
            canvas,
            header,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            canvas,
            detail,
            (12, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 230, 255),
            1,
        )
    return canvas


def resize_preview_for_display(
    image: np.ndarray,
    *,
    max_width: int = 1280,
    max_height: int = 720,
) -> np.ndarray:
    """Downscale a copy of `image` to fit `(max_width, max_height)` for screen display only."""
    arr = np.asarray(image)
    if arr.ndim < 2 or max_width <= 0 or max_height <= 0:
        return arr
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if w <= 0 or h <= 0 or (w <= max_width and h <= max_height):
        return arr

    scale = min(float(max_width) / float(w), float(max_height) / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if cv2 is not None and hasattr(cv2, "resize"):
        interp = getattr(cv2, "INTER_AREA", getattr(cv2, "INTER_LINEAR", 1))
        return cv2.resize(arr, (new_w, new_h), interpolation=interp)

    ys = np.linspace(0, h - 1, new_h).astype(int)
    xs = np.linspace(0, w - 1, new_w).astype(int)
    return arr[np.ix_(ys, xs)] if arr.ndim == 2 else arr[np.ix_(ys, xs)][:, :, : arr.shape[2]]


def _desktop_preview_bounds(max_width: int, max_height: int) -> tuple[int, int]:
    """Clamp preview window dimensions to fit comfortably within the active desktop screen."""
    eff_w, eff_h = int(max_width), int(max_height)
    if sys.platform == "win32":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            screen_w = int(user32.GetSystemMetrics(0))
            screen_h = int(user32.GetSystemMetrics(1))
            if screen_w > 0 and screen_h > 0:
                eff_w = min(eff_w, max(320, int(screen_w * 0.85)))
                eff_h = min(eff_h, max(240, int(screen_h * 0.80)))
        except Exception:
            pass
    return eff_w, eff_h


def show_preview_window(
    win_name: str,
    image: np.ndarray,
    *,
    max_width: int = 1280,
    max_height: int = 720,
    cv2_mod=None,
    initialized_windows: set[str] | None = None,
) -> np.ndarray:
    """Display a screen-fitted copy in `win_name` while leaving the source frame untouched."""
    mod = cv2 if cv2_mod is None else cv2_mod
    imshow_fn = getattr(mod, "imshow", None) if mod is not None else None
    is_builtin_gui = type(imshow_fn).__name__ == "builtin_function_or_method"
    eff_w, eff_h = (
        _desktop_preview_bounds(max_width, max_height)
        if is_builtin_gui
        else (int(max_width), int(max_height))
    )
    preview = resize_preview_for_display(
        image, max_width=eff_w, max_height=eff_h
    )
    if mod is not None and imshow_fn is not None:
        first_open = initialized_windows is None or win_name not in initialized_windows
        if is_builtin_gui and first_open and hasattr(mod, "namedWindow"):
            flags = getattr(mod, "WINDOW_NORMAL", 0) | getattr(
                mod, "WINDOW_KEEPRATIO", 0
            )
            mod.namedWindow(win_name, flags)
            mod.imshow(win_name, preview)
            if hasattr(mod, "resizeWindow") and preview.ndim >= 2:
                mod.resizeWindow(win_name, int(preview.shape[1]), int(preview.shape[0]))
            if hasattr(mod, "moveWindow"):
                try:
                    mod.moveWindow(win_name, 40, 40)
                except Exception:
                    pass
            if hasattr(mod, "setWindowProperty") and hasattr(mod, "WND_PROP_TOPMOST"):
                try:
                    mod.setWindowProperty(win_name, mod.WND_PROP_TOPMOST, 1)
                    mod.setWindowProperty(win_name, mod.WND_PROP_TOPMOST, 0)
                except Exception:
                    pass
            if initialized_windows is not None:
                initialized_windows.add(win_name)
        else:
            mod.imshow(win_name, preview)
    return preview


def bring_preview_window_to_front(
    win_name: str,
    *,
    cv2_mod: Any = None,
) -> bool:
    """Best-effort bring an existing OpenCV preview window to the foreground."""
    mod = cv2 if cv2_mod is None else cv2_mod
    if mod is None or not str(win_name or "").strip():
        return False
    brought = False
    set_prop = getattr(mod, "setWindowProperty", None)
    topmost_prop = getattr(mod, "WND_PROP_TOPMOST", None)
    if callable(set_prop) and topmost_prop is not None:
        try:
            set_prop(win_name, topmost_prop, 1.0)
            wait_fn = getattr(mod, "waitKey", None)
            if callable(wait_fn):
                wait_fn(1)
            set_prop(win_name, topmost_prop, 0.0)
            brought = True
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            hwnd = user32.FindWindowW(None, str(win_name))
            if hwnd:
                # SW_RESTORE = 9; HWND_TOPMOST = -1; HWND_NOTOPMOST = -2; SWP_NOMOVE|SWP_NOSIZE|SWP_SHOWWINDOW = 0x0043
                user32.ShowWindow(hwnd, 9)
                user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0043)
                user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0043)
                fg_hwnd = user32.GetForegroundWindow()
                fg_tid = (
                    user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
                )
                cur_tid = kernel32.GetCurrentThreadId()
                attached = bool(
                    fg_tid
                    and fg_tid != cur_tid
                    and user32.AttachThreadInput(fg_tid, cur_tid, True)
                )
                try:
                    user32.BringWindowToTop(hwnd)
                    user32.SetForegroundWindow(hwnd)
                finally:
                    if attached:
                        user32.AttachThreadInput(fg_tid, cur_tid, False)
                brought = True
        except Exception:
            pass
    return brought


@dataclass(frozen=True)
class CameraIntrinsics:
    """Validated camera intrinsic matrix and lens distortion model.

    Never fabricates calibration values; rejects unmeasured or malformed parameters
    with SafetyFault('NOT CALIBRATED: ...').
    """

    camera_id: str
    resolution_wh: tuple[int, int]
    camera_matrix_K: tuple[tuple[float, float, float], ...]
    distortion_coeffs: tuple[float, ...]
    reprojection_error_px: float
    observation_count: int
    provenance: str = "measured_calibrated"
    per_view_reprojection_errors_px: tuple[float, ...] = ()
    per_view_extrinsics: tuple[dict, ...] = ()
    chessboard_pattern_wh: tuple[int, int] | None = None
    square_size_mm: float | None = None
    camera_serial_number: str | None = None
    camera_model_name: str | None = None
    calibrated_at_utc: str | None = None

    def __post_init__(self):
        if not self.camera_id or self.camera_id == "UNKNOWN_UNTIL_MEASURED":
            raise SafetyFault("NOT CALIBRATED: camera_id is missing or UNKNOWN_UNTIL_MEASURED")
        if (
            self.resolution_wh is None
            or len(self.resolution_wh) != 2
            or any(v is None or v <= 0 for v in self.resolution_wh)
        ):
            raise SafetyFault("NOT CALIBRATED: valid image resolution_wh (width, height) is required")
        w, h = int(self.resolution_wh[0]), int(self.resolution_wh[1])
        object.__setattr__(self, "resolution_wh", (w, h))

        if self.camera_matrix_K is None or self.distortion_coeffs is None:
            raise SafetyFault(
                "NOT CALIBRATED: camera_matrix_K and distortion_coeffs are required"
            )
        k_arr = np.asarray(self.camera_matrix_K, dtype=float)
        d_arr = np.asarray(self.distortion_coeffs, dtype=float).flatten()
        if (
            k_arr.shape != (3, 3)
            or not np.isfinite(k_arr).all()
            or not np.allclose(k_arr[2], [0.0, 0.0, 1.0], atol=1e-9)
            or abs(k_arr[1, 0]) > 1e-9
        ):
            raise SafetyFault("NOT CALIBRATED: camera_matrix_K must be a finite 3x3 upper-triangular pinhole matrix")
        fx, fy = float(k_arr[0, 0]), float(k_arr[1, 1])
        cx, cy = float(k_arr[0, 2]), float(k_arr[1, 2])
        if fx <= 0.0 or fy <= 0.0 or not (0.0 < cx < w and 0.0 < cy < h):
            raise SafetyFault(
                f"NOT CALIBRATED: invalid focal lengths (fx={fx}, fy={fy}) or principal point (cx={cx}, cy={cy}) for resolution {(w, h)}"
            )
        if len(d_arr) not in (4, 5, 8, 12, 14) or not np.isfinite(d_arr).all():
            raise SafetyFault(
                "NOT CALIBRATED: distortion_coeffs must contain 4, 5, 8, 12, or 14 finite values"
            )
        if (
            not math.isfinite(self.reprojection_error_px)
            or self.reprojection_error_px < 0.0
            or self.reprojection_error_px > 2.0
        ):
            raise SafetyFault(
                f"NOT CALIBRATED: reprojection_error_px={self.reprojection_error_px} exceeds valid calibration bound [0, 2.0] px"
            )
        if not isinstance(self.observation_count, int) or self.observation_count < 3:
            raise SafetyFault(
                "NOT CALIBRATED: at least 3 planar calibration observations are required"
            )
        if self.provenance not in ("measured_calibrated", "synthetic_test_fixture"):
            raise SafetyFault(
                f"NOT CALIBRATED: unrecognized calibration provenance {self.provenance!r}"
            )
        if self.square_size_mm is not None:
            if (
                isinstance(self.square_size_mm, bool)
                or not math.isfinite(float(self.square_size_mm))
                or float(self.square_size_mm) <= 0.0
            ):
                raise SafetyFault(
                    f"NOT CALIBRATED: square_size_mm must be a finite positive number, got {self.square_size_mm!r}"
                )
            object.__setattr__(self, "square_size_mm", float(self.square_size_mm))
        if self.chessboard_pattern_wh is not None:
            if (
                len(self.chessboard_pattern_wh) != 2
                or int(self.chessboard_pattern_wh[0]) < 3
                or int(self.chessboard_pattern_wh[1]) < 3
            ):
                raise SafetyFault(
                    f"NOT CALIBRATED: chessboard_pattern_wh must have >= 3x3 internal corners, got {self.chessboard_pattern_wh!r}"
                )
            object.__setattr__(
                self,
                "chessboard_pattern_wh",
                (int(self.chessboard_pattern_wh[0]), int(self.chessboard_pattern_wh[1])),
            )
        object.__setattr__(
            self,
            "camera_matrix_K",
            tuple(tuple(float(v) for v in row) for row in k_arr),
        )
        object.__setattr__(
            self, "distortion_coeffs", tuple(float(v) for v in d_arr)
        )
        object.__setattr__(
            self,
            "per_view_reprojection_errors_px",
            tuple(float(v) for v in (self.per_view_reprojection_errors_px or ())),
        )
        object.__setattr__(
            self,
            "per_view_extrinsics",
            tuple(dict(v) for v in (self.per_view_extrinsics or ())),
        )

    def validate_frame_resolution(self, image_or_wh) -> tuple[int, int]:
        """Verify that an image array or (width, height) tuple matches calibrated resolution_wh."""
        if isinstance(image_or_wh, np.ndarray):
            if image_or_wh.ndim < 2:
                raise SafetyFault("Invalid image array dimensions for resolution check")
            h, w = int(image_or_wh.shape[0]), int(image_or_wh.shape[1])
        elif isinstance(image_or_wh, (tuple, list)) and len(image_or_wh) == 2:
            w, h = int(image_or_wh[0]), int(image_or_wh[1])
        else:
            raise SafetyFault(f"Invalid resolution descriptor: {image_or_wh!r}")
        if (w, h) != self.resolution_wh:
            raise SafetyFault(
                f"Camera resolution mismatch: frame is {w}x{h} but calibration {self.camera_id!r} "
                f"requires {self.resolution_wh[0]}x{self.resolution_wh[1]}"
            )
        return (w, h)

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        if not isinstance(data, dict):
            raise SafetyFault("NOT CALIBRATED: camera calibration configuration is missing")
        if data.get("calibration_complete") is False or data.get("status") == "NOT_CALIBRATED":
            raise SafetyFault(
                "NOT CALIBRATED: camera calibration template has not been populated with measured values"
            )
        if data.get("camera_matrix_K") is None or data.get("distortion_coeffs") is None:
            raise SafetyFault(
                "NOT CALIBRATED: camera_matrix_K or distortion_coeffs is null"
            )
        if data.get("resolution_wh") is None:
            raise SafetyFault("NOT CALIBRATED: resolution_wh is null")
        pat = data.get("chessboard_pattern_wh") or data.get("chessboard_internal_corners")
        return cls(
            camera_id=str(data.get("camera_id", "UNKNOWN_UNTIL_MEASURED")),
            resolution_wh=tuple(data["resolution_wh"]),
            camera_matrix_K=tuple(tuple(r) for r in data["camera_matrix_K"]),
            distortion_coeffs=tuple(data["distortion_coeffs"]),
            reprojection_error_px=float(data.get("reprojection_error_px", -1.0)),
            observation_count=int(data.get("observation_count", 0)),
            provenance=str(data.get("provenance", "UNKNOWN")),
            per_view_reprojection_errors_px=tuple(
                float(x) for x in (data.get("per_view_reprojection_errors_px") or ())
            ),
            per_view_extrinsics=tuple(
                dict(x) for x in (data.get("per_view_extrinsics") or ())
            ),
            chessboard_pattern_wh=tuple(pat) if pat is not None else None,
            square_size_mm=(
                float(data["square_size_mm"])
                if data.get("square_size_mm") is not None
                else None
            ),
            camera_serial_number=data.get("camera_serial_number"),
            camera_model_name=data.get("camera_model_name"),
            calibrated_at_utc=data.get("calibrated_at_utc"),
        )

    def to_dict(self) -> dict:
        out = {
            "status": "CALIBRATED",
            "calibration_complete": True,
            "camera_id": self.camera_id,
            "resolution_wh": list(self.resolution_wh),
            "camera_matrix_K": [list(row) for row in self.camera_matrix_K],
            "distortion_coeffs": list(self.distortion_coeffs),
            "reprojection_error_px": round(float(self.reprojection_error_px), 6),
            "observation_count": self.observation_count,
            "provenance": self.provenance,
            "per_view_reprojection_errors_px": [
                round(float(x), 6) for x in self.per_view_reprojection_errors_px
            ],
            "per_view_extrinsics": list(self.per_view_extrinsics),
        }
        if self.chessboard_pattern_wh is not None:
            out["chessboard_pattern_wh"] = list(self.chessboard_pattern_wh)
        if self.square_size_mm is not None:
            out["square_size_mm"] = round(float(self.square_size_mm), 4)
        if self.camera_serial_number is not None:
            out["camera_serial_number"] = str(self.camera_serial_number)
        if self.camera_model_name is not None:
            out["camera_model_name"] = str(self.camera_model_name)
        if self.calibrated_at_utc is not None:
            out["calibrated_at_utc"] = str(self.calibrated_at_utc)
        return out

    def save_json(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return p

    @classmethod
    def load_json(cls, path: Path | str) -> "CameraIntrinsics":
        p = Path(path)
        if not p.is_file():
            raise SafetyFault(f"NOT CALIBRATED: camera calibration file not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def save_yaml(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        try:
            import yaml  # type: ignore

            text = yaml.safe_dump(payload, sort_keys=False)
        except ImportError:
            text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        p.write_text(text, encoding="utf-8")
        return p

    @classmethod
    def load_yaml(cls, path: Path | str) -> "CameraIntrinsics":
        p = Path(path)
        if not p.is_file():
            raise SafetyFault(f"NOT CALIBRATED: camera calibration YAML file not found: {p}")
        raw_text = p.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(raw_text)
        except ImportError:
            data = json.loads(raw_text)
        return cls.from_dict(data)

    @classmethod
    def load_file(cls, path: Path | str) -> "CameraIntrinsics":
        p = Path(path)
        if p.suffix.lower() in (".yaml", ".yml"):
            return cls.load_yaml(p)
        return cls.load_json(p)

    def pixel_to_normalized_ray(self, u: float, v: float) -> np.ndarray:
        """Convert image pixel (u, v) to a 3D ray [x_norm, y_norm, 1.0] in the camera frame.

        Note: A single 2D pixel + intrinsics only determines a ray; 3D board or robot
        coordinates require an explicit calibrated plane/board transform and 3D robot extrinsics.
        """
        if not (math.isfinite(u) and math.isfinite(v)):
            raise SafetyFault("Non-finite pixel coordinates for ray projection")
        k_arr = np.asarray(self.camera_matrix_K, dtype=float)
        fx, fy = k_arr[0, 0], k_arr[1, 1]
        cx, cy = k_arr[0, 2], k_arr[1, 2]
        x_n = (float(u) - cx) / fx
        y_n = (float(v) - cy) / fy
        return np.array([x_n, y_n, 1.0], dtype=float)


def calibrate_camera_intrinsics(
    object_points_list: list[np.ndarray],
    image_points_list: list[np.ndarray],
    resolution_wh: tuple[int, int],
    *,
    camera_id: str = "overhead_cam_01",
    max_reprojection_error_px: float = 1.5,
    provenance: str = "measured_calibrated",
    chessboard_pattern_wh: tuple[int, int] | None = None,
    square_size_mm: float | None = None,
    camera_serial_number: str | None = None,
    camera_model_name: str | None = None,
    calibrated_at_utc: str | None = None,
    source_image_names: list[str] | None = None,
) -> CameraIntrinsics:
    """Calibrate camera intrinsics and lens distortion from >= 3 planar multi-point views.

    Uses cv2.calibrateCamera when OpenCV is available, or Zhang's planar homography
    closed-form intrinsic solver when running in a pure-NumPy environment.
    Never fabricates observations or marks incomplete data as calibrated.
    """
    if (
        not isinstance(object_points_list, (list, tuple))
        or not isinstance(image_points_list, (list, tuple))
        or len(object_points_list) < 3
        or len(object_points_list) != len(image_points_list)
    ):
        raise SafetyFault(
            "NOT CALIBRATED: camera intrinsic calibration requires at least 3 paired planar observation views"
        )
    if (
        len(resolution_wh) != 2
        or int(resolution_wh[0]) <= 0
        or int(resolution_wh[1]) <= 0
    ):
        raise SafetyFault("NOT CALIBRATED: invalid image resolution_wh")
    w, h = int(resolution_wh[0]), int(resolution_wh[1])

    obj_views: list[np.ndarray] = []
    img_views: list[np.ndarray] = []
    for idx, (op, ip) in enumerate(zip(object_points_list, image_points_list)):
        o_arr = np.asarray(op, dtype=np.float32)
        i_arr = np.asarray(ip, dtype=np.float32)
        if o_arr.ndim == 2 and o_arr.shape[1] == 2:
            o_arr = np.c_[o_arr, np.zeros(len(o_arr), dtype=np.float32)]
        if (
            o_arr.ndim != 2
            or o_arr.shape[1] != 3
            or len(o_arr) < 4
            or i_arr.ndim != 2
            or i_arr.shape != (len(o_arr), 2)
            or not np.isfinite(o_arr).all()
            or not np.isfinite(i_arr).all()
        ):
            raise SafetyFault(
                f"NOT CALIBRATED: observation view {idx} must have >= 4 finite 3D/2D point pairs"
            )
        # Ensure planar points are non-collinear
        centered_xy = o_arr[:, :2] - o_arr[:, :2].mean(axis=0)
        if np.linalg.matrix_rank(centered_xy) < 2:
            raise SafetyFault(
                f"NOT CALIBRATED: observation view {idx} object points are collinear"
            )
        centered_uv = i_arr - i_arr.mean(axis=0)
        if np.linalg.matrix_rank(centered_uv) < 2:
            raise SafetyFault(
                f"NOT CALIBRATED: observation view {idx} image points are collinear or degenerate"
            )
        obj_views.append(o_arr)
        img_views.append(i_arr)

    # Reject degenerate datasets where all planar views are identical / duplicate poses
    if len(img_views) >= 2 and all(v.shape == img_views[0].shape for v in img_views):
        max_inter_view_diff = max(
            float(np.linalg.norm(v - img_views[0], axis=1).mean())
            for v in img_views[1:]
        )
        if max_inter_view_diff < 1.0:
            raise SafetyFault(
                "NOT CALIBRATED: degenerate calibration dataset; views lack pose/position diversity"
            )

    per_view_errors_px: list[float] = []
    per_view_extrinsics: list[dict] = []

    if cv2 is not None and hasattr(cv2, "calibrateCamera"):
        try:
            rms, k_mat, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                obj_views, img_views, (w, h), None, None
            )
        except Exception as exc:
            raise SafetyFault(
                f"NOT CALIBRATED: OpenCV calibrateCamera failed on dataset: {exc}"
            ) from exc
        rms_px = float(rms)
        k_arr = np.asarray(k_mat, dtype=float)
        d_arr = np.asarray(dist_coeffs, dtype=float).flatten()
        for v_idx, (o_v, i_v, rv, tv) in enumerate(
            zip(obj_views, img_views, rvecs, tvecs)
        ):
            proj_pts, _ = cv2.projectPoints(o_v, rv, tv, k_mat, dist_coeffs)
            proj_2d = proj_pts.reshape(-1, 2).astype(float)
            diff = proj_2d - i_v.astype(float)
            v_err = float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))
            per_view_errors_px.append(v_err)
            rv_flat = [round(float(x), 6) for x in np.asarray(rv, dtype=float).flatten()]
            tv_flat = [round(float(x), 6) for x in np.asarray(tv, dtype=float).flatten()]
            ext_entry = {
                "view_index": v_idx,
                "rvec_rad": rv_flat,
                "tvec": tv_flat,
                "reprojection_error_px": round(v_err, 6),
            }
            if source_image_names and v_idx < len(source_image_names):
                ext_entry["source_image"] = str(source_image_names[v_idx])
            per_view_extrinsics.append(ext_entry)
    else:
        # Zhang (2000) planar homography closed-form intrinsic estimation
        homographies = [
            estimate_homography(o[:, :2].astype(float), i.astype(float))
            for o, i in zip(obj_views, img_views)
        ]

        def _v_ij(h_m: np.ndarray, i_col: int, j_col: int) -> np.ndarray:
            return np.array(
                [
                    h_m[0, i_col] * h_m[0, j_col],
                    h_m[0, i_col] * h_m[1, j_col] + h_m[1, i_col] * h_m[0, j_col],
                    h_m[1, i_col] * h_m[1, j_col],
                    h_m[2, i_col] * h_m[0, j_col] + h_m[0, i_col] * h_m[2, j_col],
                    h_m[2, i_col] * h_m[1, j_col] + h_m[1, i_col] * h_m[2, j_col],
                    h_m[2, i_col] * h_m[2, j_col],
                ],
                dtype=float,
            )

        v_rows = []
        for h_m in homographies:
            v_rows.append(_v_ij(h_m, 0, 1))
            v_rows.append(_v_ij(h_m, 0, 0) - _v_ij(h_m, 1, 1))
        v_mat = np.asarray(v_rows, dtype=float)
        _, _, vt = np.linalg.svd(v_mat)
        b11, b12, b22, b13, b23, b33 = vt[-1]
        denom = b11 * b22 - b12 * b12
        if abs(denom) < 1e-12 or abs(b11) < 1e-12:
            raise SafetyFault("NOT CALIBRATED: degenerate planar views for Zhang intrinsic solve")
        v0 = (b12 * b13 - b11 * b23) / denom
        lam = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11
        alpha_sq = lam / b11
        beta_sq = lam * b11 / denom
        if alpha_sq <= 0 or beta_sq <= 0:
            raise SafetyFault("NOT CALIBRATED: non-positive focal length squared in Zhang solve")
        fx = math.sqrt(alpha_sq)
        fy = math.sqrt(beta_sq)
        u0 = -b13 * alpha_sq / lam
        cx = u0 if 0.0 < u0 < w else w / 2.0
        cy = v0 if 0.0 < v0 < h else h / 2.0
        k_arr = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
        d_arr = np.zeros(5, dtype=float)
        k_inv = np.linalg.inv(k_arr)

        sq_errors = []
        for v_idx, (h_m, o_v, i_v) in enumerate(zip(homographies, obj_views, img_views)):
            proj = project_points_2d(h_m, o_v[:, :2].astype(float))
            diff = proj - i_v.astype(float)
            view_sq = np.sum(diff * diff, axis=1)
            v_err = float(math.sqrt(float(np.mean(view_sq))))
            per_view_errors_px.append(v_err)
            sq_errors.extend(view_sq.tolist())
            h1, h2, h3 = h_m[:, 0], h_m[:, 1], h_m[:, 2]
            s_scale = 1.0 / max(float(np.linalg.norm(k_inv @ h1)), 1e-12)
            r1 = s_scale * (k_inv @ h1)
            r2 = s_scale * (k_inv @ h2)
            r3 = np.cross(r1, r2)
            t_v = s_scale * (k_inv @ h3)
            u_r, _, vt_r = np.linalg.svd(np.column_stack((r1, r2, r3)))
            r_mat = u_r @ vt_r
            if np.linalg.det(r_mat) < 0:
                r_mat = -r_mat
                t_v = -t_v
            ext_entry = {
                "view_index": v_idx,
                "rvec_rad": [0.0, 0.0, 0.0],
                "tvec": [round(float(x), 6) for x in t_v],
                "reprojection_error_px": round(v_err, 6),
            }
            if source_image_names and v_idx < len(source_image_names):
                ext_entry["source_image"] = str(source_image_names[v_idx])
            per_view_extrinsics.append(ext_entry)
        rms_px = float(math.sqrt(float(np.mean(sq_errors))))

    if rms_px > max_reprojection_error_px:
        raise SafetyFault(
            f"Camera intrinsic reprojection error {rms_px:.4f} px exceeds limit {max_reprojection_error_px:.4f} px"
        )
    return CameraIntrinsics(
        camera_id=camera_id,
        resolution_wh=(w, h),
        camera_matrix_K=tuple(tuple(float(v) for v in row) for row in k_arr),
        distortion_coeffs=tuple(float(v) for v in d_arr),
        reprojection_error_px=rms_px,
        observation_count=len(obj_views),
        provenance=provenance,
        per_view_reprojection_errors_px=tuple(per_view_errors_px),
        per_view_extrinsics=tuple(per_view_extrinsics),
        chessboard_pattern_wh=chessboard_pattern_wh,
        square_size_mm=square_size_mm,
        camera_serial_number=camera_serial_number,
        camera_model_name=camera_model_name,
        calibrated_at_utc=calibrated_at_utc,
    )


@dataclass(frozen=True)
class AprilTagBoardLayout:
    """Explicitly configured AprilTag tag36h11 board corner layout and physical dimensions.

    Never assumes tag IDs correspond to specific squares without explicit configuration,
    and never hardcodes unmeasured board dimensions.
    """

    corner_tag_ids: dict[str, int]
    square_size_m: float
    thickness_m: float
    margin_m: float = 0.025
    marker_family: str = "tag36h11"
    corner_positions_board_xy_m: dict[str, tuple[float, float]] | None = None

    def __post_init__(self):
        if self.marker_family != "tag36h11":
            raise SafetyFault(
                f"Unsupported board marker_family {self.marker_family!r}: expected 'tag36h11'"
            )
        if (
            not isinstance(self.corner_tag_ids, dict)
            or set(self.corner_tag_ids.keys()) != {"a1", "h1", "h8", "a8"}
        ):
            raise SafetyFault(
                "NOT CALIBRATED: corner_tag_ids must explicitly specify a1, h1, h8, and a8"
            )
        ids = []
        for k in ("a1", "h1", "h8", "a8"):
            val = self.corner_tag_ids[k]
            if val is None or not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise SafetyFault(
                    f"NOT CALIBRATED: corner_tag_ids[{k!r}] is missing or invalid ({val!r})"
                )
            ids.append(val)
        if len(set(ids)) != 4:
            raise SafetyFault(
                f"Invalid AprilTag board layout: corner_tag_ids must be 4 distinct tag IDs, got {ids}"
            )
        if (
            self.square_size_m is None
            or self.thickness_m is None
            or self.margin_m is None
            or not all(
                isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(float(x))
                and float(x) > 0.0
                for x in (self.square_size_m, self.thickness_m, self.margin_m)
            )
        ):
            raise SafetyFault(
                "NOT CALIBRATED: physical board square_size_m, thickness_m, and margin_m must be finite positive numbers"
            )
        # Validate via BoardGeometry
        board_geom = BoardGeometry(float(self.square_size_m), float(self.thickness_m))
        if self.corner_positions_board_xy_m is not None:
            if set(self.corner_positions_board_xy_m.keys()) != {"a1", "h1", "h8", "a8"}:
                raise SafetyFault(
                    "corner_positions_board_xy_m must specify a1, h1, h8, and a8"
                )
            pos_map = {
                k: (float(v[0]), float(v[1]))
                for k, v in self.corner_positions_board_xy_m.items()
            }
        else:
            pos_map = corner_marker_positions_m(board_geom, margin_m=float(self.margin_m))
        object.__setattr__(self, "corner_positions_board_xy_m", pos_map)

    @property
    def board_geometry(self) -> BoardGeometry:
        return BoardGeometry(float(self.square_size_m), float(self.thickness_m))

    @classmethod
    def from_dict(cls, data: dict) -> "AprilTagBoardLayout":
        if not isinstance(data, dict):
            raise SafetyFault("NOT CALIBRATED: board layout configuration is missing")
        return cls(
            corner_tag_ids=dict(data.get("corner_tag_ids") or data.get("corner_ids") or {}),
            square_size_m=data.get("square_size_m"),  # type: ignore[arg-type]
            thickness_m=data.get("thickness_m"),  # type: ignore[arg-type]
            margin_m=data.get("margin_m", data.get("marker_margin_from_board_edge_m", 0.025)),  # type: ignore[arg-type]
            marker_family=str(data.get("marker_family", "tag36h11")),
            corner_positions_board_xy_m=data.get("corner_positions_board_xy_m"),
        )


def localize_board_with_layout(
    detected_markers: tuple[DetectedMarker, ...],
    layout: AprilTagBoardLayout,
    *,
    max_reprojection_error_m: float = 0.002,
) -> BoardLocalization:
    """Localize the chessboard from detected AprilTag tag36h11 markers using an explicit AprilTagBoardLayout."""
    for m in detected_markers:
        if m.family != layout.marker_family:
            raise SafetyFault(
                f"Detected marker family {m.family!r} does not match configured layout family {layout.marker_family!r}"
            )
    return localize_board_from_markers(
        detected_markers,
        layout.board_geometry,
        corner_ids=layout.corner_tag_ids,
        margin_m=float(layout.margin_m),
        max_reprojection_error_m=max_reprojection_error_m,
    )


def pixel_to_board_xy(
    localization: BoardLocalization, u: float, v: float
) -> tuple[float, float]:
    """Convert image pixel coordinates (u, v) to 2D board coordinates (x_m, y_m) in meters."""
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError("Image pixel coordinates (u, v) must be finite")
    pt = project_points_2d(
        localization.h_image_to_board, np.array([[float(u), float(v)]], dtype=float)
    )[0]
    return float(pt[0]), float(pt[1])


def board_xy_to_pixel(
    localization: BoardLocalization, x_m: float, y_m: float
) -> tuple[float, float]:
    """Convert 2D board coordinates (x_m, y_m) in meters to image pixel coordinates (u, v)."""
    if not (math.isfinite(x_m) and math.isfinite(y_m)):
        raise ValueError("Board coordinates (x_m, y_m) must be finite")
    uv = project_points_2d(
        localization.h_board_to_image, np.array([[float(x_m), float(y_m)]], dtype=float)
    )[0]
    return float(uv[0]), float(uv[1])


def image_uv_to_square(
    localization: BoardLocalization, board: BoardGeometry, u: float, v: float
) -> str | None:
    """Identify the algebraic chess square ('a1'..'h8') containing pixel (u, v), or None if outside the 8x8 grid."""
    x_m, y_m = pixel_to_board_xy(localization, u, v)
    half_w = board.width / 2.0
    if not (-half_w <= x_m <= half_w and -half_w <= y_m <= half_w):
        return None
    file_idx = min(7, max(0, int(math.floor((x_m + half_w) / board.square_size))))
    rank_idx = min(7, max(0, int(math.floor((y_m + half_w) / board.square_size))))
    return f"{'abcdefgh'[file_idx]}{rank_idx + 1}"


def square_to_image_uv(
    localization: BoardLocalization, board: BoardGeometry, square_name: str
) -> tuple[float, float]:
    """Project the center of algebraic square ('a1'..'h8') into image pixel coordinates (u, v)."""
    bx, by, _ = square_position(square_name, board)
    return board_xy_to_pixel(localization, bx, by)


PIECE_TYPE_BY_SYMBOL: dict[str, str] = {
    "p": "pawn",
    "n": "knight",
    "b": "bishop",
    "r": "rook",
    "q": "queen",
    "k": "king",
}


def _is_valid_algebraic_square_name(sq: str) -> bool:
    return (
        isinstance(sq, str)
        and len(sq) == 2
        and sq[0] in "abcdefgh"
        and sq[1] in "12345678"
    )


@dataclass(frozen=True)
class PieceTagRecord:
    """Explicit mapping of a single movable AprilTag ID to a physical chess piece."""

    tag_id: int
    symbol: str
    color: str
    piece_type: str
    starting_square: str | None = None

    def __post_init__(self):
        if (
            not isinstance(self.tag_id, int)
            or isinstance(self.tag_id, bool)
            or self.tag_id < 0
            or self.tag_id not in APRILTAG_36H11_PATTERNS
        ):
            raise SafetyFault(
                f"Invalid or unsupported AprilTag tag36h11 ID in PieceTagRecord: {self.tag_id!r}"
            )
        if self.symbol not in PIECE_SYMBOLS:
            raise SafetyFault(
                f"Invalid chess piece symbol {self.symbol!r} for AprilTag ID {self.tag_id}"
            )
        expected_color = "white" if self.symbol.isupper() else "black"
        if self.color != expected_color:
            raise SafetyFault(
                f"Conflicting piece color {self.color!r} for AprilTag ID {self.tag_id} "
                f"(symbol {self.symbol!r} requires {expected_color!r})"
            )
        expected_type = PIECE_TYPE_BY_SYMBOL[self.symbol.lower()]
        if self.piece_type != expected_type:
            raise SafetyFault(
                f"Conflicting piece_type {self.piece_type!r} for AprilTag ID {self.tag_id} "
                f"(symbol {self.symbol!r} requires {expected_type!r})"
            )
        if self.starting_square is not None and not _is_valid_algebraic_square_name(
            self.starting_square
        ):
            raise SafetyFault(
                f"Invalid starting_square {self.starting_square!r} for AprilTag ID {self.tag_id}"
            )

    def to_dict(self) -> dict:
        return {
            "tag_id": self.tag_id,
            "symbol": self.symbol,
            "color": self.color,
            "piece_type": self.piece_type,
            "starting_square": self.starting_square,
        }


@dataclass(frozen=True)
class ObservedPieceTag:
    """Observed movable piece AprilTag localized onto an algebraic board square."""

    tag_id: int
    symbol: str
    color: str
    piece_type: str
    square: str
    center_uv: tuple[float, float]
    board_xy_m: tuple[float, float]
    square_offset_m: float
    orientation_deg: float

    def to_dict(self) -> dict:
        return {
            "tag_id": self.tag_id,
            "symbol": self.symbol,
            "color": self.color,
            "piece_type": self.piece_type,
            "square": self.square,
            "center_uv": [round(self.center_uv[0], 3), round(self.center_uv[1], 3)],
            "board_xy_m": [round(self.board_xy_m[0], 6), round(self.board_xy_m[1], 6)],
            "square_offset_m": round(self.square_offset_m, 6),
            "orientation_deg": round(self.orientation_deg, 2),
        }


@dataclass(frozen=True)
class AprilTagIdentityRegistry:
    """Strict AprilTag identity registry separating fixed board corners from movable chess pieces.

    Rules enforced:
      1. Fixed board-reference corner IDs (a1, h1, h8, a8) and movable piece IDs must be strictly disjoint.
      2. Piece identities are never inferred from raw tag ID numbers; every movable piece tag must be
         explicitly registered with validated symbol, color ('white'/'black'), and piece_type.
      3. Duplicate tag IDs, duplicate starting squares, or illegal king/side piece counts are rejected.
      4. Unverified / UNKNOWN provenance is rejected fail-closed.
    """

    board_corner_ids: dict[str, int]
    piece_tags: dict[int, PieceTagRecord]
    provenance: str = "UNKNOWN_UNTIL_MEASURED"

    def __post_init__(self):
        if self.provenance not in ("measured_verified", "synthetic_test_fixture"):
            raise SafetyFault(
                f"NOT CALIBRATED: AprilTagIdentityRegistry provenance {self.provenance!r} is unverified"
            )
        if (
            not isinstance(self.board_corner_ids, dict)
            or set(self.board_corner_ids.keys()) != {"a1", "h1", "h8", "a8"}
        ):
            raise SafetyFault(
                "AprilTagIdentityRegistry board_corner_ids must specify exact corners a1, h1, h8, and a8"
            )
        corner_id_list: list[int] = []
        for corner, cid in self.board_corner_ids.items():
            if (
                not isinstance(cid, int)
                or isinstance(cid, bool)
                or cid < 0
                or cid not in APRILTAG_36H11_PATTERNS
            ):
                raise SafetyFault(
                    f"Invalid board corner AprilTag ID for {corner!r}: {cid!r}"
                )
            corner_id_list.append(cid)
        if len(set(corner_id_list)) != 4:
            raise SafetyFault(
                f"Conflicting AprilTag assignment: board_corner_ids must be 4 distinct IDs, got {corner_id_list}"
            )

        if not isinstance(self.piece_tags, dict) or len(self.piece_tags) == 0:
            raise SafetyFault(
                "NOT CALIBRATED: AprilTagIdentityRegistry piece_tags mapping is empty or missing"
            )
        normalized_pieces: dict[int, PieceTagRecord] = {}
        seen_starting_squares: dict[str, int] = {}
        white_count = 0
        black_count = 0
        white_kings = 0
        black_kings = 0

        for raw_key, rec in self.piece_tags.items():
            if isinstance(rec, dict):
                rec = PieceTagRecord(
                    tag_id=int(rec.get("tag_id", raw_key)),
                    symbol=str(rec["symbol"]),
                    color=str(
                        rec.get(
                            "color",
                            "white" if str(rec["symbol"]).isupper() else "black",
                        )
                    ),
                    piece_type=str(
                        rec.get(
                            "piece_type",
                            PIECE_TYPE_BY_SYMBOL.get(str(rec["symbol"]).lower(), ""),
                        )
                    ),
                    starting_square=rec.get("starting_square"),
                )
            elif not isinstance(rec, PieceTagRecord):
                raise SafetyFault(f"Invalid PieceTagRecord entry for key {raw_key!r}")
            tid = int(raw_key)
            if tid != rec.tag_id:
                raise SafetyFault(
                    f"Conflicting AprilTag key {tid} vs PieceTagRecord.tag_id {rec.tag_id}"
                )
            if tid in normalized_pieces:
                raise SafetyFault(f"Duplicate piece AprilTag ID {tid} in registry")
            if rec.starting_square is not None:
                if rec.starting_square in seen_starting_squares:
                    raise SafetyFault(
                        f"Conflicting starting_square {rec.starting_square!r} assigned to tags "
                        f"{seen_starting_squares[rec.starting_square]} and {tid}"
                    )
                seen_starting_squares[rec.starting_square] = tid
            if rec.color == "white":
                white_count += 1
                if rec.symbol == "K":
                    white_kings += 1
            else:
                black_count += 1
                if rec.symbol == "k":
                    black_kings += 1
            normalized_pieces[tid] = rec

        overlap = set(corner_id_list) & set(normalized_pieces.keys())
        if overlap:
            raise SafetyFault(
                f"Conflicting AprilTag assignment: tag ID(s) {sorted(overlap)} assigned to both "
                "fixed board corners and movable pieces"
            )
        if white_count > 16 or black_count > 16 or white_kings > 1 or black_kings > 1:
            raise SafetyFault(
                f"Invalid chess piece tag counts in registry (white={white_count}, black={black_count}, "
                f"white_kings={white_kings}, black_kings={black_kings})"
            )
        object.__setattr__(self, "board_corner_ids", dict(self.board_corner_ids))
        object.__setattr__(self, "piece_tags", normalized_pieces)

    def is_corner_tag(self, tag_id: int) -> bool:
        return tag_id in self.board_corner_ids.values()

    def is_piece_tag(self, tag_id: int) -> bool:
        return tag_id in self.piece_tags

    def lookup_piece(self, tag_id: int) -> PieceTagRecord:
        if self.is_corner_tag(tag_id):
            raise SafetyFault(
                f"AprilTag ID {tag_id} is a fixed board-reference corner tag, not a movable piece"
            )
        if tag_id not in self.piece_tags:
            raise SafetyFault(
                f"AprilTag ID {tag_id} is not registered in AprilTagIdentityRegistry"
            )
        return self.piece_tags[tag_id]

    def reconstruct_board_state(
        self,
        detected_markers: tuple[DetectedMarker, ...],
        localization: BoardLocalization,
        board_geometry: BoardGeometry,
        *,
        max_square_center_offset_m: float | None = None,
        expected_piece_tag_ids: set[int] | None = None,
    ) -> tuple[dict[str, str], tuple[ObservedPieceTag, ...]]:
        """Reconstruct verified board occupancy and piece-tag records from detected AprilTags.

        Fails closed on:
          - Missing corner reference tags
          - Unregistered or conflicting tag IDs
          - Piece tags outside the 8x8 board or drifted off square centers
          - Multiple piece tags occupying the same square
          - Missing expected active piece tags
        """
        by_id = {m.marker_id: m for m in detected_markers}
        missing_corners = [
            corner
            for corner, cid in self.board_corner_ids.items()
            if cid not in by_id
        ]
        if missing_corners:
            raise SafetyFault(
                f"Missing fixed board-reference AprilTag corner(s): {missing_corners}"
            )

        corner_set = set(self.board_corner_ids.values())
        max_offset = (
            0.38 * board_geometry.square_size
            if max_square_center_offset_m is None
            else float(max_square_center_offset_m)
        )
        pieces_by_square: dict[str, str] = {}
        square_tag_owner: dict[str, int] = {}
        observed_list: list[ObservedPieceTag] = []
        seen_piece_ids: set[int] = set()

        for m in sorted(detected_markers, key=lambda x: x.marker_id):
            if m.marker_id in corner_set:
                continue
            if m.marker_id not in self.piece_tags:
                raise SafetyFault(
                    f"Unregistered AprilTag ID {m.marker_id} detected on chessboard; "
                    "refusing to infer piece identity from raw ID"
                )
            rec = self.piece_tags[m.marker_id]
            bx, by = pixel_to_board_xy(localization, m.center_uv[0], m.center_uv[1])
            sq = image_uv_to_square(
                localization, board_geometry, m.center_uv[0], m.center_uv[1]
            )
            if sq is None:
                raise SafetyFault(
                    f"Board drift or displaced piece tag: AprilTag {m.marker_id} ({rec.symbol}) "
                    f"localized outside 8x8 grid at ({bx:.4f}, {by:.4f}) m"
                )
            sq_cx, sq_cy, _ = square_position(sq, board_geometry)
            offset_m = float(math.hypot(bx - sq_cx, by - sq_cy))
            if offset_m > max_offset:
                raise SafetyFault(
                    f"Board/piece drift detected: AprilTag {m.marker_id} ({rec.symbol}) on square {sq} "
                    f"is offset by {offset_m:.4f} m > max {max_offset:.4f} m"
                )
            if sq in pieces_by_square:
                prev_tid = square_tag_owner[sq]
                raise SafetyFault(
                    f"Conflicting AprilTag square assignment: both tag {prev_tid} and tag {m.marker_id} "
                    f"map to square {sq}"
                )
            pieces_by_square[sq] = rec.symbol
            square_tag_owner[sq] = m.marker_id
            seen_piece_ids.add(m.marker_id)
            observed_list.append(
                ObservedPieceTag(
                    tag_id=m.marker_id,
                    symbol=rec.symbol,
                    color=rec.color,
                    piece_type=rec.piece_type,
                    square=sq,
                    center_uv=m.center_uv,
                    board_xy_m=(bx, by),
                    square_offset_m=offset_m,
                    orientation_deg=m.orientation_deg,
                )
            )

        if expected_piece_tag_ids is not None:
            missing_pieces = sorted(set(expected_piece_tag_ids) - seen_piece_ids)
            if missing_pieces:
                raise SafetyFault(
                    f"Missing expected movable piece AprilTag ID(s): {missing_pieces}"
                )

        return pieces_by_square, tuple(observed_list)

    @classmethod
    def from_dict(cls, data: dict) -> "AprilTagIdentityRegistry":
        if not isinstance(data, dict):
            raise SafetyFault("NOT CALIBRATED: AprilTagIdentityRegistry data is missing")
        raw_pieces = data.get("piece_tags") or {}
        parsed_pieces = {int(k): v for k, v in raw_pieces.items()}
        return cls(
            board_corner_ids=dict(data.get("board_corner_ids") or {}),
            piece_tags=parsed_pieces,
            provenance=str(data.get("provenance", "UNKNOWN_UNTIL_MEASURED")),
        )

    def to_dict(self) -> dict:
        return {
            "provenance": self.provenance,
            "board_corner_ids": dict(self.board_corner_ids),
            "piece_tags": {
                str(tid): rec.to_dict() for tid, rec in sorted(self.piece_tags.items())
            },
        }


def build_synthetic_starting_apriltag_registry(
    *,
    corner_ids: dict[str, int] | None = None,
) -> tuple[AprilTagIdentityRegistry, dict[str, int]]:
    """Construct a complete, disjoint 36-tag synthetic fixture registry (4 corners + 32 starting chess pieces).

    Uses corner IDs {a1: 173, h1: 174, h8: 175, a8: 176}, white piece IDs 1..16 on ranks 1..2,
    and black piece IDs 177..192 on ranks 7..8. Marked explicitly as 'synthetic_test_fixture'.
    """
    c_ids = dict(corner_ids or DEFAULT_APRILTAG_CORNER_IDS)
    white_back = [
        ("a1", "R"),
        ("b1", "N"),
        ("c1", "B"),
        ("d1", "Q"),
        ("e1", "K"),
        ("f1", "B"),
        ("g1", "N"),
        ("h1", "R"),
    ]
    white_pawns = [(f"{f}2", "P") for f in "abcdefgh"]
    black_pawns = [(f"{f}7", "p") for f in "abcdefgh"]
    black_back = [
        ("a8", "r"),
        ("b8", "n"),
        ("c8", "b"),
        ("d8", "q"),
        ("e8", "k"),
        ("f8", "b"),
        ("g8", "n"),
        ("h8", "r"),
    ]
    piece_tags: dict[int, PieceTagRecord] = {}
    square_to_tag: dict[str, int] = {}

    for idx, (sq, sym) in enumerate(white_back + white_pawns, start=1):
        rec = PieceTagRecord(
            tag_id=idx,
            symbol=sym,
            color="white",
            piece_type=PIECE_TYPE_BY_SYMBOL[sym.lower()],
            starting_square=sq,
        )
        piece_tags[idx] = rec
        square_to_tag[sq] = idx

    for offset, (sq, sym) in enumerate(black_pawns + black_back):
        tid = 177 + offset
        rec = PieceTagRecord(
            tag_id=tid,
            symbol=sym,
            color="black",
            piece_type=PIECE_TYPE_BY_SYMBOL[sym.lower()],
            starting_square=sq,
        )
        piece_tags[tid] = rec
        square_to_tag[sq] = tid

    registry = AprilTagIdentityRegistry(
        board_corner_ids=c_ids,
        piece_tags=piece_tags,
        provenance="synthetic_test_fixture",
    )
    return registry, square_to_tag


def render_synthetic_apriltag_chessboard(
    square_to_tag_id: dict[str, int],
    registry: AprilTagIdentityRegistry,
    layout: AprilTagBoardLayout,
    *,
    image_size_px: int = 640,
    square_px: int = 56,
    tag_cell_px: int = 4,
    omit_tag_ids: set[int] | tuple[int, ...] = (),
    square_xy_offsets_m: dict[str, tuple[float, float]] | None = None,
    corner_uv_offsets_px: dict[str, tuple[float, float]] | None = None,
    extra_tags_uv: list[tuple[int, float, float]] | None = None,
) -> np.ndarray:
    """Render a synthetic overhead chessboard where both the 4 fixed corners and all active pieces carry tag36h11 markers."""
    board = layout.board_geometry
    img = np.full((image_size_px, image_size_px), 248.0, dtype=float)
    px_per_m = square_px / board.square_size
    center_px = image_size_px / 2.0
    omitted = set(omit_tag_ids)

    def board_xy_to_uv(x_m: float, y_m: float) -> tuple[float, float]:
        return center_px + x_m * px_per_m, center_px - y_m * px_per_m

    # Draw subtle alternating chessboard squares in light gray so piece tags have clean quiet zones
    for f_idx, f in enumerate("abcdefgh"):
        for r_idx, r in enumerate("12345678"):
            sq = f"{f}{r}"
            bx, by, _ = square_position(sq, board)
            u, v = board_xy_to_uv(bx, by)
            c0 = int(round(u - square_px / 2.0))
            r0 = int(round(v - square_px / 2.0))
            bg = 235.0 if (f_idx + r_idx) % 2 == 1 else 215.0
            img[r0 : r0 + square_px, c0 : c0 + square_px] = bg

    marker_size_px = 8 * tag_cell_px
    quiet_px = tag_cell_px

    def _stamp_tag(tid: int, u: float, v: float) -> None:
        if tid in omitted:
            return
        tag_img = render_apriltag_36h11(tid, cell_px=tag_cell_px)
        c0 = int(round(u - marker_size_px / 2.0))
        r0 = int(round(v - marker_size_px / 2.0))
        q0_r = max(0, r0 - quiet_px)
        q1_r = min(image_size_px, r0 + marker_size_px + quiet_px)
        q0_c = max(0, c0 - quiet_px)
        q1_c = min(image_size_px, c0 + marker_size_px + quiet_px)
        img[q0_r:q1_r, q0_c:q1_c] = 255.0
        img[r0 : r0 + marker_size_px, c0 : c0 + marker_size_px] = tag_img

    # 1. Fixed corner reference AprilTags
    corner_xy = corner_marker_positions_m(board, margin_m=float(layout.margin_m))
    for corner_name, (mx, my) in corner_xy.items():
        cid = registry.board_corner_ids[corner_name]
        u, v = board_xy_to_uv(mx, my)
        if corner_uv_offsets_px and corner_name in corner_uv_offsets_px:
            du, dv = corner_uv_offsets_px[corner_name]
            u += float(du)
            v += float(dv)
        _stamp_tag(cid, u, v)

    # 2. Movable piece AprilTags on board squares
    for sq, tid in sorted(square_to_tag_id.items()):
        if sq.startswith("capture_"):
            continue
        bx, by, _ = square_position(sq, board)
        if square_xy_offsets_m and sq in square_xy_offsets_m:
            dx, dy = square_xy_offsets_m[sq]
            bx += float(dx)
            by += float(dy)
        u, v = board_xy_to_uv(bx, by)
        _stamp_tag(tid, u, v)

    # 3. Optional extra injected tags (for conflict/unregistered tag rejection tests)
    for tid, u, v in extra_tags_uv or ():
        _stamp_tag(tid, float(u), float(v))

    return img


class AprilTagBoardStateObserver(BoardObserver):
    """End-to-end AprilTag tag36h11 board & piece state observer.

    Pipeline:
      1. Acquire frame (timestamp, image)
      2. Detect all AprilTag tag36h11 markers
      3. Localize board homography from the 4 fixed corner reference tags
      4. Reconstruct piece occupancy via strict AprilTagIdentityRegistry
      5. Return verified BoardObservation + record per-tag diagnostics
    """

    def __init__(
        self,
        layout: AprilTagBoardLayout,
        registry: AprilTagIdentityRegistry,
        frame_provider,
        *,
        camera_id: str = "overhead_apriltag_cam_01",
        max_reprojection_error_m: float = 0.003,
        max_square_center_offset_m: float | None = None,
        expected_piece_tag_ids_provider=None,
    ):
        if dict(layout.corner_tag_ids) != dict(registry.board_corner_ids):
            raise SafetyFault(
                "AprilTagBoardLayout.corner_tag_ids must match AprilTagIdentityRegistry.board_corner_ids"
            )
        self.layout = layout
        self.registry = registry
        self.frame_provider = frame_provider
        self.camera_id = camera_id
        self.max_reprojection_error_m = float(max_reprojection_error_m)
        self.max_square_center_offset_m = max_square_center_offset_m
        self.expected_piece_tag_ids_provider = expected_piece_tag_ids_provider
        self.last_markers: tuple[DetectedMarker, ...] = ()
        self.last_localization: BoardLocalization | None = None
        self.last_observed_piece_tags: tuple[ObservedPieceTag, ...] = ()

    def observe(self) -> BoardObservation:
        stamp, image = self.frame_provider()
        markers = detect_apriltag_36h11_markers(image)
        localization = localize_board_with_layout(
            markers,
            self.layout,
            max_reprojection_error_m=self.max_reprojection_error_m,
        )
        expected_ids = (
            self.expected_piece_tag_ids_provider()
            if self.expected_piece_tag_ids_provider is not None
            else None
        )
        pieces, observed_tags = self.registry.reconstruct_board_state(
            markers,
            localization,
            self.layout.board_geometry,
            max_square_center_offset_m=self.max_square_center_offset_m,
            expected_piece_tag_ids=expected_ids,
        )
        self.last_markers = markers
        self.last_localization = localization
        self.last_observed_piece_tags = observed_tags
        return BoardObservation(
            stamp=float(stamp),
            pieces=pieces,
            source=self.camera_id,
            confidence=1.0,
        )


# Official Hikrobot MVS pixel format constants
MVS_PIXEL_MONO8 = 0x01080001
MVS_PIXEL_BAYER_GR8 = 0x01080008
MVS_PIXEL_BAYER_RG8 = 0x01080009
MVS_PIXEL_BAYER_GB8 = 0x0108000A
MVS_PIXEL_BAYER_BG8 = 0x0108000B
MVS_PIXEL_RGB8_PACKED = 0x02180014
MVS_PIXEL_BGR8_PACKED = 0x02180015


@dataclass(frozen=True)
class MvsCameraDeviceInfo:
    """Discovered Hikrobot MVS industrial camera identity and preserved hardware parameters."""

    device_index: int
    manufacturer: str
    model_name: str
    serial_number: str
    device_version: str
    usb_vid: int
    usb_pid: int
    width: int
    height: int
    pixel_format: int
    exposure_auto: int
    exposure_time_us: float
    gain_auto: int
    gain_db: float
    acquisition_frame_rate_fps: float
    width_max: int = 0
    height_max: int = 0
    offset_x: int = 0
    offset_y: int = 0

    def to_dict(self) -> dict:
        return {
            "device_index": self.device_index,
            "manufacturer": self.manufacturer,
            "model_name": self.model_name,
            "serial_number": self.serial_number,
            "device_version": self.device_version,
            "usb_vid_pid": f"0x{self.usb_vid:04x}:0x{self.usb_pid:04x}",
            "width": self.width,
            "height": self.height,
            "width_max": self.width_max,
            "height_max": self.height_max,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "pixel_format": f"0x{self.pixel_format:08x}",
            "exposure_auto": self.exposure_auto,
            "exposure_time_us": round(self.exposure_time_us, 3),
            "gain_auto": self.gain_auto,
            "gain_db": round(self.gain_db, 3),
            "acquisition_frame_rate_fps": round(self.acquisition_frame_rate_fps, 3),
        }


def _load_mvs_sdk_module():
    """Locate and import Hikrobot MVS 5.1.1 Python bindings (`MvCameraControl_class`)."""
    import sys

    runtime_candidates = [
        os.environ.get("MVCAM_COMMON_RUNENV", ""),
        r"C:\Program Files (x86)\Common Files\MVS\Runtime",
        r"C:\Program Files\Common Files\MVS\Runtime",
    ]
    for rt in runtime_candidates:
        if rt and os.path.isdir(rt):
            os.environ["MVCAM_COMMON_RUNENV"] = rt
            win64 = os.path.join(rt, "Win64_x64")
            if os.path.isdir(win64):
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(win64)
                    except OSError:
                        pass
                if win64 not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = (
                        win64 + os.pathsep + os.environ.get("PATH", "")
                    )
            break

    mvimport_candidates = [
        r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport",
        r"C:\Program Files\MVS\Development\Samples\Python\MvImport",
    ]
    for p in mvimport_candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    try:
        import MvCameraControl_class as mvs_mod  # type: ignore[import-not-found]

        return mvs_mod
    except Exception as exc:
        raise SafetyFault(
            f"Hikrobot MVS Python SDK (MvCameraControl_class) unavailable: {exc}. "
            "Run with Windows Python where MVS 5.1.1 is installed."
        ) from exc


class MvsIndustrialCameraCapture:
    """OpenCV-compatible capture wrapper around the Hikrobot MVS 5.1.1 USB3 Vision SDK.

    Supports device discovery by index or serial number (e.g., MV-CE050-30UC `00DA8639425`),
    preserves original camera parameters before applying exposure/gain overrides, debayers
    raw 8-bit Bayer frames, tracks dropped packets, and guarantees clean device release on
    close or exception.
    """

    def __init__(
        self,
        *,
        camera_index: int = 0,
        serial_number: str | None = None,
        exposure_time_us: float | None = 10000.0,
        gain_db: float | None = 0.0,
        timeout_ms: int = 2000,
        mvs_module=None,
    ):
        self.camera_index = int(camera_index)
        self.requested_serial = serial_number
        self.requested_exposure_us = exposure_time_us
        self.requested_gain_db = gain_db
        self.timeout_ms = int(timeout_ms)
        self._mvs = mvs_module or _load_mvs_sdk_module()
        self._cam = None
        self._opened = False
        self._grabbing = False
        self._payload_size = 0
        self._data_buf = None
        self._frame_info = None
        self.device_info: MvsCameraDeviceInfo | None = None
        self.lost_packets_total = 0
        self.frames_captured = 0
        self._open_device()

    @staticmethod
    def _decode_cchar(arr) -> str:
        raw = bytes(arr).split(b"\x00", 1)[0]
        return raw.decode("utf-8", errors="replace").strip()

    def _open_device(self) -> None:
        import ctypes

        mvs = self._mvs
        mvs.MvCamera.MV_CC_Initialize()
        dev_list = mvs.MV_CC_DEVICE_INFO_LIST()
        ret = mvs.MvCamera.MV_CC_EnumDevices(
            mvs.MV_USB_DEVICE | mvs.MV_GIGE_DEVICE, dev_list
        )
        if ret != 0 or dev_list.nDeviceNum == 0:
            raise SafetyFault(
                f"No Hikrobot MVS industrial camera found (EnumDevices ret=0x{ret:08x}, count={dev_list.nDeviceNum})"
            )

        selected_idx = None
        selected_info = None
        for idx in range(dev_list.nDeviceNum):
            info = ctypes.cast(
                dev_list.pDeviceInfo[idx], ctypes.POINTER(mvs.MV_CC_DEVICE_INFO)
            ).contents
            if info.nTLayerType == mvs.MV_USB_DEVICE:
                sn = self._decode_cchar(info.SpecialInfo.stUsb3VInfo.chSerialNumber)
            else:
                sn = self._decode_cchar(info.SpecialInfo.stGigEInfo.chSerialNumber)
            if self.requested_serial is not None:
                if sn == self.requested_serial:
                    selected_idx = idx
                    selected_info = info
                    break
            elif idx == self.camera_index:
                selected_idx = idx
                selected_info = info
                break

        if selected_info is None or selected_idx is None:
            raise SafetyFault(
                f"Requested MVS industrial camera (index={self.camera_index}, serial={self.requested_serial!r}) not found"
            )

        cam = mvs.MvCamera()
        r_handle = cam.MV_CC_CreateHandle(selected_info)
        if r_handle != 0:
            raise SafetyFault(
                f"MVS MV_CC_CreateHandle failed with code 0x{r_handle:08x}"
            )

        r_open = cam.MV_CC_OpenDevice(mvs.MV_ACCESS_Exclusive, 0)
        if r_open != 0:
            cam.MV_CC_DestroyHandle()
            raise SafetyFault(
                f"MVS MV_CC_OpenDevice failed with code 0x{r_open:08x}. "
                "Ensure the MVS GUI application is closed or disconnected so Python has exclusive access."
            )

        self._cam = cam
        self._opened = True
        try:
            def _get_int(name: str) -> int:
                iv = mvs.MVCC_INTVALUE()
                return int(iv.nCurValue) if cam.MV_CC_GetIntValue(name, iv) == 0 else 0

            def _get_enum(name: str) -> int:
                ev = mvs.MVCC_ENUMVALUE()
                return int(ev.nCurValue) if cam.MV_CC_GetEnumValue(name, ev) == 0 else 0

            def _get_float(name: str) -> float:
                fv = mvs.MVCC_FLOATVALUE()
                return (
                    float(fv.fCurValue)
                    if cam.MV_CC_GetFloatValue(name, fv) == 0
                    else 0.0
                )

            if selected_info.nTLayerType == mvs.MV_USB_DEVICE:
                u = selected_info.SpecialInfo.stUsb3VInfo
                manuf = self._decode_cchar(u.chManufacturerName)
                model = self._decode_cchar(u.chModelName)
                sn = self._decode_cchar(u.chSerialNumber)
                ver = self._decode_cchar(u.chDeviceVersion)
                vid, pid = int(u.idVendor), int(u.idProduct)
            else:
                g = selected_info.SpecialInfo.stGigEInfo
                manuf = self._decode_cchar(g.chManufacturerName)
                model = self._decode_cchar(g.chModelName)
                sn = self._decode_cchar(g.chSerialNumber)
                ver = self._decode_cchar(g.chDeviceVersion)
                vid, pid = 0, 0

            # Ensure full-sensor FOV before StartGrabbing/PayloadSize in case MVS left a cropped ROI or binning active.
            if hasattr(cam, "MV_CC_SetIntValue"):
                for node_name in (
                    "BinningHorizontal",
                    "BinningVertical",
                    "DecimationHorizontal",
                    "DecimationVertical",
                ):
                    cur_node = _get_int(node_name)
                    if cur_node > 1:
                        cam.MV_CC_SetIntValue(node_name, 1)
                if _get_int("OffsetX") != 0:
                    cam.MV_CC_SetIntValue("OffsetX", 0)
                if _get_int("OffsetY") != 0:
                    cam.MV_CC_SetIntValue("OffsetY", 0)
                max_w = _get_int("WidthMax")
                max_h = _get_int("HeightMax")
                if max_w > 0 and _get_int("Width") != max_w:
                    cam.MV_CC_SetIntValue("Width", max_w)
                if max_h > 0 and _get_int("Height") != max_h:
                    cam.MV_CC_SetIntValue("Height", max_h)

            cam.MV_CC_SetEnumValue("AcquisitionMode", 2)  # Continuous
            cam.MV_CC_SetEnumValue("TriggerMode", 0)  # Off
            if hasattr(cam, "MV_CC_SetImageNodeNum"):
                cam.MV_CC_SetImageNodeNum(3)
            if hasattr(cam, "MV_CC_SetGrabStrategy"):
                cam.MV_CC_SetGrabStrategy(1)  # MV_GrabStrategy_LatestImagesOnly (must be set BEFORE StartGrabbing)
            if self.requested_exposure_us is not None:
                cam.MV_CC_SetEnumValue("ExposureAuto", 0)
                cam.MV_CC_SetFloatValue(
                    "ExposureTime", float(self.requested_exposure_us)
                )
            if self.requested_gain_db is not None:
                cam.MV_CC_SetEnumValue("GainAuto", 0)
                cam.MV_CC_SetFloatValue("Gain", float(self.requested_gain_db))

            width_max = _get_int("WidthMax")
            height_max = _get_int("HeightMax")
            self.device_info = MvsCameraDeviceInfo(
                device_index=selected_idx,
                manufacturer=manuf,
                model_name=model,
                serial_number=sn,
                device_version=ver,
                usb_vid=vid,
                usb_pid=pid,
                width=_get_int("Width"),
                height=_get_int("Height"),
                width_max=width_max,
                height_max=height_max,
                offset_x=_get_int("OffsetX"),
                offset_y=_get_int("OffsetY"),
                pixel_format=_get_enum("PixelFormat"),
                exposure_auto=_get_enum("ExposureAuto"),
                exposure_time_us=_get_float("ExposureTime"),
                gain_auto=_get_enum("GainAuto"),
                gain_db=_get_float("Gain"),
                acquisition_frame_rate_fps=_get_float("AcquisitionFrameRate"),
            )

            payload = _get_int("PayloadSize")
            if payload <= 0:
                payload = self.device_info.width * self.device_info.height * 3
            self._payload_size = payload
            self._data_buf = (ctypes.c_ubyte * self._payload_size)()
            self._frame_info = mvs.MV_FRAME_OUT_INFO_EX()

            r_grab = cam.MV_CC_StartGrabbing()
            if r_grab != 0:
                raise SafetyFault(
                    f"MVS MV_CC_StartGrabbing failed with code 0x{r_grab:08x}"
                )
            self._grabbing = True
        except Exception:
            self.release()
            raise

    def isOpened(self) -> bool:
        return bool(self._opened and self._grabbing)

    def set(self, *_args) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        import ctypes

        if not self.isOpened() or self._cam is None:
            return False, None
        ctypes.memset(
            ctypes.byref(self._frame_info), 0, ctypes.sizeof(self._frame_info)
        )
        ret = self._cam.MV_CC_GetOneFrameTimeout(
            self._data_buf, self._payload_size, self._frame_info, self.timeout_ms
        )
        if ret != 0:
            return False, None

        w = int(self._frame_info.nWidth)
        h = int(self._frame_info.nHeight)
        px_type = int(self._frame_info.enPixelType)
        self.lost_packets_total += int(getattr(self._frame_info, "nLostPacket", 0))
        self.frames_captured += 1

        if px_type in (MVS_PIXEL_RGB8_PACKED, MVS_PIXEL_BGR8_PACKED):
            raw = np.frombuffer(
                self._data_buf, dtype=np.uint8, count=w * h * 3
            ).reshape((h, w, 3)).copy()
            if px_type == MVS_PIXEL_RGB8_PACKED and cv2 is not None:
                return True, cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            return True, raw

        raw_2d = np.frombuffer(
            self._data_buf, dtype=np.uint8, count=w * h
        ).reshape((h, w)).copy()
        if cv2 is not None and px_type in (
            MVS_PIXEL_BAYER_GR8,
            MVS_PIXEL_BAYER_RG8,
            MVS_PIXEL_BAYER_GB8,
            MVS_PIXEL_BAYER_BG8,
        ):
            # Hikrobot 0x01080008 (BayerGR8 in PFNC / RG in OpenCV convention)
            code = getattr(cv2, "COLOR_BAYER_RG2BGR", None)
            if code is not None:
                return True, cv2.cvtColor(raw_2d, code)
        return True, raw_2d

    def release(self) -> None:
        cam = self._cam
        self._cam = None
        if cam is not None:
            try:
                if self._grabbing:
                    cam.MV_CC_StopGrabbing()
            except Exception:
                pass
            try:
                if self._opened:
                    cam.MV_CC_CloseDevice()
            except Exception:
                pass
            try:
                cam.MV_CC_DestroyHandle()
            except Exception:
                pass
        self._grabbing = False
        self._opened = False


TEMPORARY_VISION_KIT_TAG_IDS = tuple(range(181, 197))


@dataclass(frozen=True)
class TemporaryAprilTagGridObservation:
    """Observed 4x4 temporary AprilTag sheet (IDs 181..196) on the DOBOT Vision Kit plate.

    Strictly separated from the 36-tag production chess registry (`AprilTagIdentityRegistry`).
    Infers the actual `(row, col)` grid arrangement in camera image coordinates directly from
    observed tag centers without assuming row/column orientation.
    """

    rows: int
    cols: int
    expected_tag_ids: tuple[int, ...]
    detected_tag_ids: tuple[int, ...]
    missing_tag_ids: tuple[int, ...]
    grid_id_matrix: tuple[tuple[int | None, ...], ...]
    tag_grid_rc: dict[int, tuple[int, int]]
    tag_centers_uv: dict[int, tuple[float, float]]
    tag_orientations_deg: dict[int, float]
    tag_side_lengths_px: dict[int, float]
    mean_tag_side_px: float | None
    mean_pitch_u_px: float | None
    mean_pitch_v_px: float | None
    physical_dimensions_status: str
    tag_board_xy_mm: dict[int, tuple[float, float]] | None = None

    def to_dict(self) -> dict:
        return {
            "purpose": "temporary_4x4_vision_kit_grid_not_chess_pieces",
            "rows": self.rows,
            "cols": self.cols,
            "expected_count": len(self.expected_tag_ids),
            "detected_count": len(self.detected_tag_ids),
            "expected_tag_ids": list(self.expected_tag_ids),
            "detected_tag_ids": list(self.detected_tag_ids),
            "missing_tag_ids": list(self.missing_tag_ids),
            "grid_id_matrix": [list(r) for r in self.grid_id_matrix],
            "tag_grid_rc": {
                str(tid): [rc[0], rc[1]] for tid, rc in sorted(self.tag_grid_rc.items())
            },
            "tag_centers_uv": {
                str(tid): [round(uv[0], 2), round(uv[1], 2)]
                for tid, uv in sorted(self.tag_centers_uv.items())
            },
            "tag_orientations_deg": {
                str(tid): round(deg, 2)
                for tid, deg in sorted(self.tag_orientations_deg.items())
            },
            "tag_side_lengths_px": {
                str(tid): round(px, 2)
                for tid, px in sorted(self.tag_side_lengths_px.items())
            },
            "mean_tag_side_px": (
                round(self.mean_tag_side_px, 2)
                if self.mean_tag_side_px is not None
                else None
            ),
            "mean_pitch_u_px": (
                round(self.mean_pitch_u_px, 2)
                if self.mean_pitch_u_px is not None
                else None
            ),
            "mean_pitch_v_px": (
                round(self.mean_pitch_v_px, 2)
                if self.mean_pitch_v_px is not None
                else None
            ),
            "physical_dimensions_status": self.physical_dimensions_status,
            "tag_board_xy_mm": (
                {
                    str(tid): [round(xy[0], 3), round(xy[1], 3)]
                    for tid, xy in sorted(self.tag_board_xy_mm.items())
                }
                if self.tag_board_xy_mm is not None
                else None
            ),
        }


def observe_temporary_apriltag_grid(
    markers: tuple[DetectedMarker, ...] | list[DetectedMarker],
    *,
    rows: int = 4,
    cols: int = 4,
    expected_ids: tuple[int, ...] = TEMPORARY_VISION_KIT_TAG_IDS,
    tag_size_mm: float | None = None,
    center_spacing_mm: float | None = None,
) -> TemporaryAprilTagGridObservation:
    """Analyze a temporary 4x4 AprilTag calibration/test sheet (IDs 181..196) from detected markers.

    Does not assume image row order equals physical tag ID order; clusters observed centers
    into `rows` (top-to-bottom in image `v`) and `cols` (left-to-right in image `u`) when all
    `rows * cols` markers are detected. Never fabricates physical dimensions if `tag_size_mm`
    or `center_spacing_mm` are unmeasured (`None`).
    """
    exp_set = set(int(x) for x in expected_ids)
    relevant = [m for m in markers if m.marker_id in exp_set]
    by_id = {m.marker_id: m for m in relevant}
    detected_ids = tuple(sorted(by_id.keys()))
    missing_ids = tuple(sorted(exp_set - set(detected_ids)))

    centers_uv = {tid: by_id[tid].center_uv for tid in detected_ids}
    orients_deg = {tid: by_id[tid].orientation_deg for tid in detected_ids}
    sides_px = {tid: by_id[tid].perimeter_px / 4.0 for tid in detected_ids}
    mean_side = float(np.mean(list(sides_px.values()))) if sides_px else None

    grid_matrix: list[list[int | None]] = [[None for _ in range(cols)] for _ in range(rows)]
    tag_rc: dict[int, tuple[int, int]] = {}
    pitch_u_list: list[float] = []
    pitch_v_list: list[float] = []

    if len(relevant) == rows * cols:
        # Sort by image v (top-to-bottom) into `rows` bands, then by image u (left-to-right) within each row
        sorted_by_v = sorted(relevant, key=lambda m: m.center_uv[1])
        for r_idx in range(rows):
            row_slice = sorted_by_v[r_idx * cols : (r_idx + 1) * cols]
            row_sorted_u = sorted(row_slice, key=lambda m: m.center_uv[0])
            for c_idx, m in enumerate(row_sorted_u):
                grid_matrix[r_idx][c_idx] = m.marker_id
                tag_rc[m.marker_id] = (r_idx, c_idx)
                if c_idx > 0:
                    prev_m = row_sorted_u[c_idx - 1]
                    pitch_u_list.append(
                        float(
                            math.hypot(
                                m.center_uv[0] - prev_m.center_uv[0],
                                m.center_uv[1] - prev_m.center_uv[1],
                            )
                        )
                    )
        for r_idx in range(1, rows):
            for c_idx in range(cols):
                tid_cur = grid_matrix[r_idx][c_idx]
                tid_prev = grid_matrix[r_idx - 1][c_idx]
                if tid_cur is not None and tid_prev is not None:
                    u1, v1 = centers_uv[tid_cur]
                    u0, v0 = centers_uv[tid_prev]
                    pitch_v_list.append(float(math.hypot(u1 - u0, v1 - v0)))

    mean_pu = float(np.mean(pitch_u_list)) if pitch_u_list else None
    mean_pv = float(np.mean(pitch_v_list)) if pitch_v_list else None

    board_xy_mm: dict[int, tuple[float, float]] | None = None
    if (
        tag_size_mm is not None
        and center_spacing_mm is not None
        and tag_size_mm > 0
        and center_spacing_mm > 0
        and len(tag_rc) == rows * cols
    ):
        phys_status = "MEASURED_GRID_DIMENSIONS_PROVIDED"
        board_xy_mm = {}
        for tid, (r_idx, c_idx) in tag_rc.items():
            # Grid coordinates in mm relative to top-left grid tag (row=0, col=0)
            board_xy_mm[tid] = (
                float(c_idx) * float(center_spacing_mm),
                float(r_idx) * float(center_spacing_mm),
            )
    else:
        phys_status = "NOT_CALIBRATED_MISSING_PHYSICAL_DIMENSIONS"

    return TemporaryAprilTagGridObservation(
        rows=rows,
        cols=cols,
        expected_tag_ids=tuple(sorted(exp_set)),
        detected_tag_ids=detected_ids,
        missing_tag_ids=missing_ids,
        grid_id_matrix=tuple(tuple(r) for r in grid_matrix),
        tag_grid_rc=tag_rc,
        tag_centers_uv=centers_uv,
        tag_orientations_deg=orients_deg,
        tag_side_lengths_px=sides_px,
        mean_tag_side_px=mean_side,
        mean_pitch_u_px=mean_pu,
        mean_pitch_v_px=mean_pv,
        physical_dimensions_status=phys_status,
        tag_board_xy_mm=board_xy_mm,
    )


def enumerate_mvs_cameras(
    *,
    serial_number: str | None = None,
    mvs_module=None,
) -> dict:
    """Enumerate available Hikrobot MVS USB3 Vision / GigE cameras and optionally match by serial number.

    Never opens a serial/robot port or sends robot commands.
    """
    import ctypes

    mvs = mvs_module or _load_mvs_sdk_module()
    mvs.MvCamera.MV_CC_Initialize()
    dev_list = mvs.MV_CC_DEVICE_INFO_LIST()
    ret = mvs.MvCamera.MV_CC_EnumDevices(
        mvs.MV_USB_DEVICE | mvs.MV_GIGE_DEVICE, dev_list
    )
    if ret != 0:
        raise SafetyFault(
            f"Hikrobot MVS MV_CC_EnumDevices failed with code 0x{ret:08x}"
        )

    devices: list[dict] = []
    matched_device: dict | None = None
    for idx in range(int(dev_list.nDeviceNum)):
        info = ctypes.cast(
            dev_list.pDeviceInfo[idx], ctypes.POINTER(mvs.MV_CC_DEVICE_INFO)
        ).contents
        if info.nTLayerType == mvs.MV_USB_DEVICE:
            u = info.SpecialInfo.stUsb3VInfo
            manuf = MvsIndustrialCameraCapture._decode_cchar(u.chManufacturerName)
            model = MvsIndustrialCameraCapture._decode_cchar(u.chModelName)
            sn = MvsIndustrialCameraCapture._decode_cchar(u.chSerialNumber)
            ver = MvsIndustrialCameraCapture._decode_cchar(u.chDeviceVersion)
            vid, pid = int(u.idVendor), int(u.idProduct)
            tlayer = "USB3_Vision"
        else:
            g = info.SpecialInfo.stGigEInfo
            manuf = MvsIndustrialCameraCapture._decode_cchar(g.chManufacturerName)
            model = MvsIndustrialCameraCapture._decode_cchar(g.chModelName)
            sn = MvsIndustrialCameraCapture._decode_cchar(g.chSerialNumber)
            ver = MvsIndustrialCameraCapture._decode_cchar(g.chDeviceVersion)
            vid, pid = 0, 0
            tlayer = "GigE_Vision"

        rec = {
            "device_index": idx,
            "transport_layer": tlayer,
            "manufacturer": manuf,
            "model_name": model,
            "serial_number": sn,
            "device_version": ver,
            "usb_vid_pid": f"0x{vid:04x}:0x{pid:04x}",
            "matches_requested_serial": (
                sn == serial_number if serial_number is not None else False
            ),
        }
        devices.append(rec)
        if serial_number is not None and sn == serial_number:
            matched_device = rec

    if serial_number is not None and matched_device is None:
        raise SafetyFault(
            f"Requested Hikrobot MVS camera serial {serial_number!r} not found among {len(devices)} enumerated device(s)"
        )

    return {
        "status": "MVS_CAMERA_ENUMERATION_COMPLETE",
        "device_count": len(devices),
        "requested_serial_number": serial_number,
        "matched_device": matched_device,
        "devices": devices,
        "mvs_exclusive_handle_note": (
            "Stop acquisition and close/disconnect the camera in the Hikrobot MVS GUI before opening "
            "the camera from Python."
        ),
        "hardware_commands": 0,
    }


@dataclass(frozen=True)
class ChessboardPatternSpec:
    """Physical geometry specification for a planar calibration chessboard.

    For an standard 8x8 chessboard, `internal_corners_wh` is `(7, 7)`.
    Requires an explicitly measured positive `square_size_mm`; never fabricates dimensions.
    """

    square_size_mm: float
    internal_corners_wh: tuple[int, int] = (7, 7)

    def __post_init__(self):
        if (
            self.square_size_mm is None
            or isinstance(self.square_size_mm, bool)
            or not isinstance(self.square_size_mm, (int, float))
            or not math.isfinite(float(self.square_size_mm))
            or float(self.square_size_mm) <= 0.0
        ):
            raise SafetyFault(
                f"NOT CALIBRATED: chessboard square_size_mm must be an explicitly measured positive number, got {self.square_size_mm!r}"
            )
        if (
            self.internal_corners_wh is None
            or len(self.internal_corners_wh) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 3
                for v in self.internal_corners_wh
            )
        ):
            raise SafetyFault(
                f"Invalid chessboard internal_corners_wh {self.internal_corners_wh!r}: expected (cols >= 3, rows >= 3)"
            )
        object.__setattr__(self, "square_size_mm", float(self.square_size_mm))
        object.__setattr__(
            self,
            "internal_corners_wh",
            (int(self.internal_corners_wh[0]), int(self.internal_corners_wh[1])),
        )

    @property
    def cols(self) -> int:
        return self.internal_corners_wh[0]

    @property
    def rows(self) -> int:
        return self.internal_corners_wh[1]

    @property
    def total_corners(self) -> int:
        return self.cols * self.rows

    def object_points_mm(self) -> np.ndarray:
        """Return (N, 3) float32 canonical row-major 3D object points in millimetres (Z = 0)."""
        pts = np.zeros((self.rows * self.cols, 3), dtype=np.float32)
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                pts[idx, 0] = float(c) * float(self.square_size_mm)
                pts[idx, 1] = float(r) * float(self.square_size_mm)
                pts[idx, 2] = 0.0
                idx += 1
        return pts

    def object_points_m(self) -> np.ndarray:
        """Return (N, 3) float32 canonical row-major 3D object points in metres (Z = 0)."""
        return self.object_points_mm() / 1000.0


@dataclass(frozen=True)
class ChessboardCornerDetection:
    """Result of detecting and validating internal chessboard corners on a single frame."""

    detected: bool
    accepted: bool
    pattern_size_wh: tuple[int, int]
    resolution_wh: tuple[int, int]
    corners_uv: tuple[tuple[float, float], ...]
    sharpness_laplacian_var: float
    mean_brightness: float
    contrast_std: float
    bbox_coverage_fraction: float
    min_edge_margin_px: float
    centroid_uv: tuple[float, float] | None
    span_wh_px: tuple[float, float] | None
    orientation_deg: float | None
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "detected": self.detected,
            "accepted": self.accepted,
            "pattern_size_wh": list(self.pattern_size_wh),
            "resolution_wh": list(self.resolution_wh),
            "corner_count": len(self.corners_uv),
            "corners_uv": [[round(u, 4), round(v, 4)] for u, v in self.corners_uv],
            "sharpness_laplacian_var": round(self.sharpness_laplacian_var, 3),
            "mean_brightness": round(self.mean_brightness, 3),
            "contrast_std": round(self.contrast_std, 3),
            "bbox_coverage_fraction": round(self.bbox_coverage_fraction, 5),
            "min_edge_margin_px": round(self.min_edge_margin_px, 2),
            "centroid_uv": (
                [round(self.centroid_uv[0], 3), round(self.centroid_uv[1], 3)]
                if self.centroid_uv is not None
                else None
            ),
            "span_wh_px": (
                [round(self.span_wh_px[0], 3), round(self.span_wh_px[1], 3)]
                if self.span_wh_px is not None
                else None
            ),
            "orientation_deg": (
                round(self.orientation_deg, 2)
                if self.orientation_deg is not None
                else None
            ),
            "rejection_reasons": list(self.rejection_reasons),
        }


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    """Compute variance of the 2D Laplacian as a focus/blur sharpness metric."""
    if cv2 is not None and hasattr(cv2, "Laplacian"):
        lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
        return float(lap.var())
    g = gray.astype(float)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * g[1:-1, 1:-1]
        + g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
    )
    return float(np.var(lap))


def _canonicalize_and_validate_chessboard_grid(
    pts_uv: np.ndarray, cols: int, rows: int
) -> tuple[np.ndarray, bool, str]:
    """Canonicalize corner ordering to deterministic row-major order and verify grid topology.

    For a symmetric (e.g. 7x7) chessboard, OpenCV can return the grid rotated 180 degrees.
    We canonicalize orientation so the first row vector `(0,0) -> (cols-1,0)` points in the
    positive image +u half-plane (or +v if vertical) with right-handed `(row_vec x col_vec) > 0`,
    and verify that every row and column progresses monotonically without self-intersection.
    """
    if pts_uv.shape != (rows * cols, 2) or not np.isfinite(pts_uv).all():
        return pts_uv, False, "invalid_corner_array_shape"

    grid = pts_uv.reshape(rows, cols, 2).copy()

    row_vec = grid[0, -1] - grid[0, 0]
    col_vec = grid[-1, 0] - grid[0, 0]
    cross_z = float(row_vec[0] * col_vec[1] - row_vec[1] * col_vec[0])

    if rows == cols:
        # Enforce right-handed 2D image basis (det([row_vec, col_vec]) > 0), then select
        # the unique 90-degree rotation whose row vector aligns most strongly with +u
        # (prevents 90-degree jumping on stationary square boards).
        if cross_z < 0.0:
            grid = np.transpose(grid, (1, 0, 2)).copy()
        best_rot = grid
        best_score: tuple[float, float] | None = None
        for k in range(4):
            cand = np.rot90(grid, k, axes=(0, 1))
            rv = cand[0, -1] - cand[0, 0]
            score = (round(float(rv[0]), 3), float(-cand[0, 0, 0] - cand[0, 0, 1]))
            if best_score is None or score > best_score:
                best_score = score
                best_rot = cand
        grid = best_rot.copy()
        row_vec = grid[0, -1] - grid[0, 0]
        col_vec = grid[-1, 0] - grid[0, 0]
        cross_z = float(row_vec[0] * col_vec[1] - row_vec[1] * col_vec[0])
    else:
        # Rectangular grids cannot transpose; canonicalize 180-deg flip toward +u / +v.
        if row_vec[0] < -1e-6 or (abs(row_vec[0]) <= 1e-6 and row_vec[1] < 0.0):
            grid = grid[::-1, ::-1, :].copy()
            row_vec = grid[0, -1] - grid[0, 0]
            col_vec = grid[-1, 0] - grid[0, 0]
            cross_z = float(row_vec[0] * col_vec[1] - row_vec[1] * col_vec[0])

    if abs(cross_z) < 1.0:
        return grid.reshape(-1, 2), False, "collinear_or_degenerate_corner_grid"

    row_norm = float(np.linalg.norm(row_vec))
    col_norm = float(np.linalg.norm(col_vec))
    if row_norm < 4.0 or col_norm < 4.0:
        return grid.reshape(-1, 2), False, "corner_grid_span_too_small"
    row_dir = row_vec / row_norm
    col_dir = col_vec / col_norm

    # Verify every step along every row projects positively onto row_dir
    for r in range(rows):
        diffs = np.diff(grid[r, :, :], axis=0)
        projs = diffs @ row_dir
        if np.any(projs <= 0.5):
            return (
                grid.reshape(-1, 2),
                False,
                f"non_monotonic_row_ordering_at_row_{r}",
            )

    # Verify every step along every column projects positively onto col_dir
    for c in range(cols):
        diffs = np.diff(grid[:, c, :], axis=0)
        projs = diffs @ col_dir
        if np.any(projs <= 0.5):
            return (
                grid.reshape(-1, 2),
                False,
                f"non_monotonic_col_ordering_at_col_{c}",
            )

    return grid.reshape(-1, 2), True, ""


def detect_chessboard_corners_7x7(
    image: np.ndarray,
    *,
    pattern_size_wh: tuple[int, int] = (7, 7),
    refine_subpix: bool = True,
    min_sharpness_laplacian_var: float = 20.0,
    min_brightness: float = 15.0,
    max_brightness: float = 248.0,
    min_contrast_std: float = 10.0,
    min_edge_margin_px: float = 6.0,
    min_coverage_fraction: float = 0.015,
    previous_accepted_poses: list[tuple[float, float, float, float]] | None = None,
    min_pose_diversity_score: float = 8.0,
) -> ChessboardCornerDetection:
    """Detect and validate internal chessboard corners (default 7x7 for an 8x8 chessboard).

    Applies OpenCV chessboard detection + subpixel corner refinement, enforces canonical
    row-major ordering, and rejects blurred, poorly lit, edge-clipped, or duplicate-pose views
    with explicit rejection reasons.
    """
    arr = np.asarray(image)
    if arr.ndim == 3:
        if cv2 is not None and hasattr(cv2, "cvtColor"):
            gray_f = cv2.cvtColor(
                np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
            ).astype(float)
        else:
            gray_f = arr.mean(axis=2).astype(float)
    elif arr.ndim == 2:
        gray_f = arr.astype(float)
    else:
        raise SafetyFault("Invalid image dimensions for chessboard corner detection")

    if gray_f.shape[0] < 32 or gray_f.shape[1] < 32 or not np.isfinite(gray_f).all():
        raise SafetyFault("Invalid or non-finite image array for chessboard corner detection")

    if len(pattern_size_wh) != 2 or int(pattern_size_wh[0]) < 3 or int(pattern_size_wh[1]) < 3:
        raise SafetyFault(
            f"Invalid chessboard pattern_size_wh {pattern_size_wh!r}: expected (cols >= 3, rows >= 3)"
        )
    cols, rows = int(pattern_size_wh[0]), int(pattern_size_wh[1])
    h_img, w_img = int(gray_f.shape[0]), int(gray_f.shape[1])
    gray_u8 = np.clip(np.round(gray_f), 0, 255).astype(np.uint8)

    sharpness = _compute_laplacian_variance(gray_f)
    mean_b = float(gray_f.mean())
    std_c = float(gray_f.std())
    rejections: list[str] = []

    if sharpness < float(min_sharpness_laplacian_var):
        rejections.append(
            f"image_blurred: laplacian_variance={sharpness:.2f} < min={min_sharpness_laplacian_var:.2f}"
        )
    if mean_b < float(min_brightness) or mean_b > float(max_brightness):
        rejections.append(
            f"bad_exposure_brightness: mean={mean_b:.1f} outside [{min_brightness:.1f}, {max_brightness:.1f}]"
        )
    if std_c < float(min_contrast_std):
        rejections.append(
            f"low_contrast: std={std_c:.2f} < min={min_contrast_std:.2f}"
        )

    found = False
    raw_corners: np.ndarray | None = None
    if cv2 is not None and hasattr(cv2, "findChessboardCorners"):
        flags = (
            getattr(cv2, "CALIB_CB_ADAPTIVE_THRESH", 1)
            | getattr(cv2, "CALIB_CB_NORMALIZE_IMAGE", 2)
        )
        ok, c_arr = cv2.findChessboardCorners(gray_u8, (cols, rows), flags)
        if ok and c_arr is not None and len(c_arr) == cols * rows:
            found = True
            if refine_subpix and hasattr(cv2, "cornerSubPix"):
                win_sz = (
                    min(11, max(3, w_img // 60)),
                    min(11, max(3, h_img // 60)),
                )
                crit = (
                    getattr(cv2, "TERM_CRITERIA_EPS", 2)
                    + getattr(cv2, "TERM_CRITERIA_MAX_ITER", 1),
                    40,
                    0.001,
                )
                c_arr = cv2.cornerSubPix(
                    gray_u8, c_arr.astype(np.float32), win_sz, (-1, -1), crit
                )
            raw_corners = c_arr.reshape(-1, 2).astype(float)
        elif hasattr(cv2, "findChessboardCornersSB"):
            ok_sb, c_sb = cv2.findChessboardCornersSB(gray_u8, (cols, rows), 0)
            if ok_sb and c_sb is not None and len(c_sb) == cols * rows:
                found = True
                raw_corners = c_sb.reshape(-1, 2).astype(float)

    if not found or raw_corners is None:
        rejections.append(
            f"pattern_not_found: {cols}x{rows} internal chessboard corners not detected"
        )
        return ChessboardCornerDetection(
            detected=False,
            accepted=False,
            pattern_size_wh=(cols, rows),
            resolution_wh=(w_img, h_img),
            corners_uv=(),
            sharpness_laplacian_var=sharpness,
            mean_brightness=mean_b,
            contrast_std=std_c,
            bbox_coverage_fraction=0.0,
            min_edge_margin_px=0.0,
            centroid_uv=None,
            span_wh_px=None,
            orientation_deg=None,
            rejection_reasons=tuple(rejections),
        )

    canon_pts, grid_ok, grid_err = _canonicalize_and_validate_chessboard_grid(
        raw_corners, cols, rows
    )
    if not grid_ok:
        rejections.append(f"invalid_corner_ordering: {grid_err}")

    u_min, v_min = float(canon_pts[:, 0].min()), float(canon_pts[:, 1].min())
    u_max, v_max = float(canon_pts[:, 0].max()), float(canon_pts[:, 1].max())
    span_w = u_max - u_min
    span_h = v_max - v_min
    coverage = float((span_w * span_h) / max(float(w_img * h_img), 1.0))
    edge_margin = float(
        min(u_min, v_min, (w_img - 1) - u_max, (h_img - 1) - v_max)
    )
    centroid = (float(canon_pts[:, 0].mean()), float(canon_pts[:, 1].mean()))
    row0_vec = canon_pts[cols - 1] - canon_pts[0]
    orient_deg = float(math.degrees(math.atan2(row0_vec[1], row0_vec[0])))

    if edge_margin < float(min_edge_margin_px):
        rejections.append(
            f"too_close_to_image_border: margin={edge_margin:.1f}px < min={min_edge_margin_px:.1f}px"
        )
    if coverage < float(min_coverage_fraction):
        rejections.append(
            f"board_coverage_too_small: fraction={coverage:.4f} < min={min_coverage_fraction:.4f}"
        )

    if previous_accepted_poses:
        for prev_cx, prev_cy, prev_span, prev_ang in previous_accepted_poses:
            pos_dist = math.hypot(centroid[0] - prev_cx, centroid[1] - prev_cy)
            span_diff = abs(math.hypot(span_w, span_h) - prev_span)
            ang_diff = abs(((orient_deg - prev_ang + 180.0) % 360.0) - 180.0)
            diversity_score = pos_dist + 0.6 * span_diff + 2.0 * ang_diff
            if diversity_score < float(min_pose_diversity_score):
                rejections.append(
                    f"insufficient_pose_diversity: score={diversity_score:.2f} < min={min_pose_diversity_score:.2f} "
                    "(move/tilt the chessboard to a new position, angle, or distance)"
                )
                break

    accepted = len(rejections) == 0
    return ChessboardCornerDetection(
        detected=True,
        accepted=accepted,
        pattern_size_wh=(cols, rows),
        resolution_wh=(w_img, h_img),
        corners_uv=tuple((float(p[0]), float(p[1])) for p in canon_pts),
        sharpness_laplacian_var=sharpness,
        mean_brightness=mean_b,
        contrast_std=std_c,
        bbox_coverage_fraction=coverage,
        min_edge_margin_px=edge_margin,
        centroid_uv=centroid,
        span_wh_px=(span_w, span_h),
        orientation_deg=orient_deg,
        rejection_reasons=tuple(rejections),
    )


_PLAIN_BOARD_CORNER_COORDS_SQ: dict[str, tuple[float, float]] = {
    "grid_0_0": (0.0, 0.0),
    "grid_8_0": (8.0, 0.0),
    "grid_8_8": (8.0, 8.0),
    "grid_0_8": (0.0, 8.0),
}
_SQ_COORDS_TO_PLAIN_CORNER: dict[tuple[int, int], str] = {
    (int(v[0]), int(v[1])): k for k, v in _PLAIN_BOARD_CORNER_COORDS_SQ.items()
}


def _resolve_plain_board_orientation_vectors(
    a1_grid_corner: str,
    h1_grid_corner: str,
    h8_grid_corner: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Resolve affine mapping from algebraic board units to canonical `[0..8] x [0..8]` grid units."""
    if a1_grid_corner not in _PLAIN_BOARD_CORNER_COORDS_SQ:
        raise SafetyFault(
            f"Invalid a1_grid_corner {a1_grid_corner!r}: expected one of {sorted(_PLAIN_BOARD_CORNER_COORDS_SQ)}"
        )
    if h1_grid_corner not in _PLAIN_BOARD_CORNER_COORDS_SQ:
        raise SafetyFault(
            f"Invalid h1_grid_corner {h1_grid_corner!r}: expected one of {sorted(_PLAIN_BOARD_CORNER_COORDS_SQ)}"
        )
    p_a1 = np.array(_PLAIN_BOARD_CORNER_COORDS_SQ[a1_grid_corner], dtype=float)
    p_h1 = np.array(_PLAIN_BOARD_CORNER_COORDS_SQ[h1_grid_corner], dtype=float)
    edge = p_h1 - p_a1
    if not (
        (abs(edge[0]) == 8.0 and edge[1] == 0.0)
        or (edge[0] == 0.0 and abs(edge[1]) == 8.0)
    ):
        raise SafetyFault(
            f"a1_grid_corner {a1_grid_corner!r} and h1_grid_corner {h1_grid_corner!r} "
            "must be adjacent orthogonal corners of the 8x8 grid"
        )
    e_file = edge / 8.0
    if e_file[0] != 0.0:
        e_rank = np.array([0.0, 1.0 if p_a1[1] == 0.0 else -1.0], dtype=float)
    else:
        e_rank = np.array([1.0 if p_a1[0] == 0.0 else -1.0, 0.0], dtype=float)
    p_a8 = p_a1 + 8.0 * e_rank
    p_h8 = p_a1 + 8.0 * e_file + 8.0 * e_rank
    a8_corner = _SQ_COORDS_TO_PLAIN_CORNER[(int(round(p_a8[0])), int(round(p_a8[1])))]
    h8_corner = _SQ_COORDS_TO_PLAIN_CORNER[(int(round(p_h8[0])), int(round(p_h8[1])))]
    if h8_grid_corner is not None and h8_grid_corner != h8_corner:
        raise SafetyFault(
            f"h8_grid_corner {h8_grid_corner!r} disagrees with implied {h8_corner!r} "
            f"from a1={a1_grid_corner!r}, h1={h1_grid_corner!r}"
        )
    return p_a1, e_file, e_rank, a8_corner, h8_corner


def _detect_plain_corners_and_homography(
    image: np.ndarray,
    *,
    intrinsics: "CameraIntrinsics | None" = None,
    undistort_processor: "CameraUndistortionProcessor | None" = None,
    apply_undistortion: bool = True,
    allow_uncalibrated_raw: bool = False,
    max_homography_rmse_px: float = 5.0,
    min_sharpness_laplacian_var: float = 10.0,
    min_contrast_std: float = 10.0,
) -> tuple[
    np.ndarray,
    bool,
    "CameraIntrinsics | None",
    ChessboardCornerDetection,
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    """Undistort image if calibrated, detect 49 internal corners, and fit grid homographies."""
    work_img = np.asarray(image)
    undist_applied = False
    eff_intrinsics = intrinsics
    if undistort_processor is not None:
        work_img = undistort_processor.undistort_frame(work_img)
        undist_applied = True
        if eff_intrinsics is None:
            eff_intrinsics = undistort_processor.intrinsics
    elif intrinsics is not None:
        intrinsics.validate_frame_resolution(work_img)
        if apply_undistortion:
            work_img = CameraUndistortionProcessor(intrinsics).undistort_frame(work_img)
            undist_applied = True
    elif not allow_uncalibrated_raw:
        raise SafetyFault(
            "NOT CALIBRATED: intrinsics or undistort_processor is required for plain chessboard localization"
        )

    det = detect_chessboard_corners_7x7(
        work_img,
        pattern_size_wh=(7, 7),
        min_sharpness_laplacian_var=min_sharpness_laplacian_var,
        min_contrast_std=min_contrast_std,
    )
    if not det.detected or not det.accepted or len(det.corners_uv) != 49:
        raise SafetyFault(
            f"Plain 8x8 chessboard localization failed: {'; '.join(det.rejection_reasons) or '49 internal corners not accepted'}"
        )

    cols, rows = det.pattern_size_wh
    grid_pts = np.array(
        [[float(c + 1), float(r + 1)] for r in range(rows) for c in range(cols)],
        dtype=float,
    )
    img_pts = np.asarray(det.corners_uv, dtype=float)
    h_g2i = estimate_homography(grid_pts, img_pts)
    h_i2g = estimate_homography(img_pts, grid_pts)
    proj_uv = project_points_2d(h_g2i, grid_pts)
    errs = np.linalg.norm(proj_uv - img_pts, axis=1)
    rmse_px = float(math.sqrt(float(np.mean(errs ** 2))))
    max_err_px = float(errs.max())
    if rmse_px > float(max_homography_rmse_px):
        raise SafetyFault(
            f"Plain chessboard homography RMSE {rmse_px:.3f} px exceeds limit {max_homography_rmse_px:.3f} px"
        )
    return work_img, undist_applied, eff_intrinsics, det, h_g2i, h_i2g, rmse_px, max_err_px


@dataclass(frozen=True)
class PlainChessboardObservation:
    """Single-frame localization record for a plain 8x8 chessboard (49 internal corners)."""

    timestamp_s: float
    frame_index: int
    resolution_wh: tuple[int, int]
    pattern_size_wh: tuple[int, int]
    detected_corner_count: int
    accepted: bool
    undistortion_applied: bool
    camera_id: str | None
    corners_uv: tuple[tuple[float, float], ...]
    h_grid_to_image: tuple[tuple[float, float, float], ...]
    h_image_to_grid: tuple[tuple[float, float, float], ...]
    homography_reprojection_rmse_px: float
    homography_max_error_px: float
    mean_square_pitch_u_px: float
    mean_square_pitch_v_px: float
    mean_square_pitch_px: float
    square_pitch_aspect_ratio: float
    internal_7x7_span_wh_px: tuple[float, float]
    outer_8x8_corners_uv: dict[str, tuple[float, float]]
    outer_8x8_edge_lengths_px: dict[str, float]
    provisional_square_centers_uv: dict[str, tuple[float, float]]
    board_width_mm: float | None = None
    square_size_mm: float | None = None
    scale_calibrated_mm: bool = False
    a1_grid_corner: str | None = None
    h1_grid_corner: str | None = None
    a8_grid_corner: str | None = None
    h8_grid_corner: str | None = None
    orientation_verified: bool = False
    orientation_status: str = "PROVISIONAL_UNVERIFIED_AWAITING_A1_H8"
    algebraic_square_centers_uv: dict[str, tuple[float, float]] | None = None
    sharpness_laplacian_var: float = 0.0
    mean_brightness: float = 0.0
    contrast_std: float = 0.0
    bbox_coverage_fraction: float = 0.0
    min_edge_margin_px: float = 0.0
    centroid_uv: tuple[float, float] = (0.0, 0.0)
    orientation_deg: float = 0.0
    rejection_reasons: tuple[str, ...] = ()
    visible_tag36h11_ids: tuple[int, ...] = ()
    used_for_intrinsics_calibration: bool = False

    def to_dict(self) -> dict:
        return {
            "status": (
                "PLAIN_CHESSBOARD_8X8_VERIFIED"
                if (self.scale_calibrated_mm and self.orientation_verified)
                else "PLAIN_CHESSBOARD_8X8_PROVISIONAL"
            ),
            "timestamp_s": round(float(self.timestamp_s), 6),
            "frame_index": int(self.frame_index),
            "resolution_wh": list(self.resolution_wh),
            "pattern_size_wh": list(self.pattern_size_wh),
            "detected_corner_count": int(self.detected_corner_count),
            "accepted": bool(self.accepted),
            "undistortion_applied": bool(self.undistortion_applied),
            "camera_id": self.camera_id,
            "homography_reprojection_rmse_px": round(float(self.homography_reprojection_rmse_px), 4),
            "homography_max_error_px": round(float(self.homography_max_error_px), 4),
            "h_grid_to_image": [list(r) for r in self.h_grid_to_image],
            "h_image_to_grid": [list(r) for r in self.h_image_to_grid],
            "board_dimensions_px": {
                "mean_square_pitch_u_px": round(float(self.mean_square_pitch_u_px), 3),
                "mean_square_pitch_v_px": round(float(self.mean_square_pitch_v_px), 3),
                "mean_square_pitch_px": round(float(self.mean_square_pitch_px), 3),
                "square_pitch_aspect_ratio": round(float(self.square_pitch_aspect_ratio), 5),
                "internal_7x7_span_wh_px": [
                    round(float(self.internal_7x7_span_wh_px[0]), 3),
                    round(float(self.internal_7x7_span_wh_px[1]), 3),
                ],
                "outer_8x8_edge_lengths_px": {
                    k: round(float(v), 3) for k, v in self.outer_8x8_edge_lengths_px.items()
                },
            },
            "outer_8x8_corners_uv": {
                k: [round(float(uv[0]), 3), round(float(uv[1]), 3)]
                for k, uv in self.outer_8x8_corners_uv.items()
            },
            "scale_calibrated_mm": bool(self.scale_calibrated_mm),
            "board_width_mm": (
                round(float(self.board_width_mm), 4) if self.board_width_mm is not None else None
            ),
            "square_size_mm": (
                round(float(self.square_size_mm), 4) if self.square_size_mm is not None else None
            ),
            "orientation_verified": bool(self.orientation_verified),
            "orientation_status": self.orientation_status,
            "a1_grid_corner": self.a1_grid_corner,
            "h1_grid_corner": self.h1_grid_corner,
            "a8_grid_corner": self.a8_grid_corner,
            "h8_grid_corner": self.h8_grid_corner,
            "provisional_square_centers_uv": {
                k: [round(float(uv[0]), 2), round(float(uv[1]), 2)]
                for k, uv in self.provisional_square_centers_uv.items()
            },
            "algebraic_square_centers_uv": (
                {
                    k: [round(float(uv[0]), 2), round(float(uv[1]), 2)]
                    for k, uv in self.algebraic_square_centers_uv.items()
                }
                if self.algebraic_square_centers_uv is not None
                else None
            ),
            "corners_uv": [[round(float(u), 3), round(float(v), 3)] for u, v in self.corners_uv],
            "focus_and_exposure_metrics": {
                "sharpness_laplacian_var": round(float(self.sharpness_laplacian_var), 3),
                "mean_brightness": round(float(self.mean_brightness), 3),
                "contrast_std": round(float(self.contrast_std), 3),
                "bbox_coverage_fraction": round(float(self.bbox_coverage_fraction), 5),
                "min_edge_margin_px": round(float(self.min_edge_margin_px), 2),
                "centroid_uv": [round(float(self.centroid_uv[0]), 3), round(float(self.centroid_uv[1]), 3)],
                "orientation_deg": round(float(self.orientation_deg), 2),
            },
            "rejection_reasons": list(self.rejection_reasons),
            "visible_tag36h11_ids": list(self.visible_tag36h11_ids),
            "used_for_intrinsics_calibration": bool(self.used_for_intrinsics_calibration),
        }


def localize_plain_chessboard_8x8(
    image: np.ndarray,
    *,
    intrinsics: "CameraIntrinsics | None" = None,
    undistort_processor: "CameraUndistortionProcessor | None" = None,
    apply_undistortion: bool = True,
    allow_uncalibrated_raw: bool = False,
    timestamp_s: float = 0.0,
    frame_index: int = 0,
    board_width_mm: float | None = None,
    a1_grid_corner: str | None = None,
    h1_grid_corner: str | None = None,
    h8_grid_corner: str | None = None,
    max_homography_rmse_px: float = 5.0,
    min_sharpness_laplacian_var: float = 10.0,
    min_contrast_std: float = 10.0,
    scan_visible_tag36h11: bool = True,
) -> PlainChessboardObservation:
    """Detect all 49 internal corners of a plain 8x8 chessboard, fit homography, and map squares.

    Does NOT assume a square size in mm unless `board_width_mm` is explicitly provided, and
    keeps `orientation_verified=False` (`PROVISIONAL_UNVERIFIED_AWAITING_A1_H8`) until A1/H8
    corners are explicitly specified.
    """
    if (a1_grid_corner is None) != (h1_grid_corner is None):
        raise SafetyFault(
            "Both a1_grid_corner and h1_grid_corner must be provided together to verify board orientation"
        )
    bw_mm: float | None = None
    sq_mm: float | None = None
    if board_width_mm is not None:
        if (
            isinstance(board_width_mm, bool)
            or not isinstance(board_width_mm, (int, float))
            or not math.isfinite(float(board_width_mm))
            or float(board_width_mm) <= 0.0
        ):
            raise SafetyFault(f"board_width_mm must be finite and positive, got {board_width_mm!r}")
        bw_mm = float(board_width_mm)
        sq_mm = bw_mm / 8.0

    work_img, undist_applied, eff_intr, det, h_g2i, h_i2g, rmse_px, max_err_px = (
        _detect_plain_corners_and_homography(
            image,
            intrinsics=intrinsics,
            undistort_processor=undistort_processor,
            apply_undistortion=apply_undistortion,
            allow_uncalibrated_raw=allow_uncalibrated_raw,
            max_homography_rmse_px=max_homography_rmse_px,
            min_sharpness_laplacian_var=min_sharpness_laplacian_var,
            min_contrast_std=min_contrast_std,
        )
    )

    grid_uv = np.asarray(det.corners_uv, dtype=float).reshape(7, 7, 2)
    du = np.linalg.norm(grid_uv[:, 1:, :] - grid_uv[:, :-1, :], axis=2)
    dv = np.linalg.norm(grid_uv[1:, :, :] - grid_uv[:-1, :, :], axis=2)
    pitch_u = float(du.mean())
    pitch_v = float(dv.mean())
    mean_pitch = 0.5 * (pitch_u + pitch_v)
    aspect_uv = pitch_u / max(1e-9, pitch_v)
    span_7_u = float(np.linalg.norm(grid_uv[:, -1, :] - grid_uv[:, 0, :], axis=1).mean())
    span_7_v = float(np.linalg.norm(grid_uv[-1, :, :] - grid_uv[0, :, :], axis=1).mean())

    outer_keys = list(_PLAIN_BOARD_CORNER_COORDS_SQ.keys())
    outer_sq = np.array([_PLAIN_BOARD_CORNER_COORDS_SQ[k] for k in outer_keys], dtype=float)
    outer_px = project_points_2d(h_g2i, outer_sq)
    outer_map = {
        k: (float(outer_px[i, 0]), float(outer_px[i, 1]))
        for i, k in enumerate(outer_keys)
    }
    e_top = float(np.linalg.norm(outer_px[1] - outer_px[0]))
    e_right = float(np.linalg.norm(outer_px[2] - outer_px[1]))
    e_bottom = float(np.linalg.norm(outer_px[3] - outer_px[2]))
    e_left = float(np.linalg.norm(outer_px[0] - outer_px[3]))
    outer_edges = {
        "top_px": e_top,
        "right_px": e_right,
        "bottom_px": e_bottom,
        "left_px": e_left,
        "mean_width_px": 0.5 * (e_top + e_bottom),
        "mean_height_px": 0.5 * (e_right + e_left),
    }

    prov_labels: list[str] = []
    prov_pts_sq: list[tuple[float, float]] = []
    for r in range(8):
        for c in range(8):
            prov_labels.append(f"r{r}_c{c}")
            prov_pts_sq.append((float(c) + 0.5, float(r) + 0.5))
    prov_uv_arr = project_points_2d(h_g2i, np.asarray(prov_pts_sq, dtype=float))
    provisional_centers = {
        lbl: (float(prov_uv_arr[i, 0]), float(prov_uv_arr[i, 1]))
        for i, lbl in enumerate(prov_labels)
    }

    orient_verified = False
    orient_status = "PROVISIONAL_UNVERIFIED_AWAITING_A1_H8"
    a8_corner: str | None = None
    h8_corner: str | None = None
    alg_centers: dict[str, tuple[float, float]] | None = None
    if a1_grid_corner is not None and h1_grid_corner is not None:
        p_a1, e_file, e_rank, a8_corner, h8_corner = _resolve_plain_board_orientation_vectors(
            a1_grid_corner, h1_grid_corner, h8_grid_corner=h8_grid_corner
        )
        orient_verified = True
        orient_status = "VERIFIED_A1_H8_ORIENTATION"
        alg_labels: list[str] = []
        alg_pts_sq: list[np.ndarray] = []
        for f_idx, f_ch in enumerate("abcdefgh"):
            for r_idx, r_ch in enumerate("12345678"):
                alg_labels.append(f"{f_ch}{r_ch}")
                alg_pts_sq.append(p_a1 + (f_idx + 0.5) * e_file + (r_idx + 0.5) * e_rank)
        alg_uv_arr = project_points_2d(h_g2i, np.asarray(alg_pts_sq, dtype=float))
        alg_centers = {
            lbl: (float(alg_uv_arr[i, 0]), float(alg_uv_arr[i, 1]))
            for i, lbl in enumerate(alg_labels)
        }

    visible_tags: tuple[int, ...] = ()
    if scan_visible_tag36h11:
        visible_tags = tuple(
            sorted({int(m.marker_id) for m in detect_apriltag_36h11_markers(work_img)})
        )

    assert det.centroid_uv is not None and det.orientation_deg is not None
    return PlainChessboardObservation(
        timestamp_s=float(timestamp_s),
        frame_index=int(frame_index),
        resolution_wh=det.resolution_wh,
        pattern_size_wh=det.pattern_size_wh,
        detected_corner_count=len(det.corners_uv),
        accepted=bool(det.accepted),
        undistortion_applied=undist_applied,
        camera_id=eff_intr.camera_id if eff_intr is not None else None,
        corners_uv=det.corners_uv,
        h_grid_to_image=tuple(tuple(float(v) for v in row) for row in h_g2i),
        h_image_to_grid=tuple(tuple(float(v) for v in row) for row in h_i2g),
        homography_reprojection_rmse_px=rmse_px,
        homography_max_error_px=max_err_px,
        mean_square_pitch_u_px=pitch_u,
        mean_square_pitch_v_px=pitch_v,
        mean_square_pitch_px=mean_pitch,
        square_pitch_aspect_ratio=aspect_uv,
        internal_7x7_span_wh_px=(span_7_u, span_7_v),
        outer_8x8_corners_uv=outer_map,
        outer_8x8_edge_lengths_px=outer_edges,
        provisional_square_centers_uv=provisional_centers,
        board_width_mm=bw_mm,
        square_size_mm=sq_mm,
        scale_calibrated_mm=(bw_mm is not None),
        a1_grid_corner=a1_grid_corner,
        h1_grid_corner=h1_grid_corner,
        a8_grid_corner=a8_corner,
        h8_grid_corner=h8_corner,
        orientation_verified=orient_verified,
        orientation_status=orient_status,
        algebraic_square_centers_uv=alg_centers,
        sharpness_laplacian_var=float(det.sharpness_laplacian_var),
        mean_brightness=float(det.mean_brightness),
        contrast_std=float(det.contrast_std),
        bbox_coverage_fraction=float(det.bbox_coverage_fraction),
        min_edge_margin_px=float(det.min_edge_margin_px),
        centroid_uv=det.centroid_uv,
        orientation_deg=float(det.orientation_deg),
        rejection_reasons=det.rejection_reasons,
        visible_tag36h11_ids=visible_tags,
        used_for_intrinsics_calibration=False,
    )


def draw_plain_chessboard_overlay(
    image: np.ndarray,
    obs: PlainChessboardObservation | None,
    *,
    error_message: str | None = None,
    visible_markers: tuple[DetectedMarker, ...] | list[DetectedMarker] = (),
) -> np.ndarray:
    """Draw 49 internal corners, extrapolated 8x8 border, 64 square centers, and corner labels."""
    canvas = np.asarray(image)
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    else:
        canvas = canvas.copy()
    if canvas.ndim == 2:
        canvas = np.stack([canvas, canvas, canvas], axis=2)
    if cv2 is None:
        return canvas

    if obs is None:
        cv2.putText(
            canvas,
            f"PLAIN BOARD UNDETECTED: {error_message or '49 internal corners missing'}",
            (20, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        return canvas

    poly_keys = ("grid_0_0", "grid_8_0", "grid_8_8", "grid_0_8")
    poly = np.array([obs.outer_8x8_corners_uv[k] for k in poly_keys], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], True, (0, 255, 255), 3)

    for k in poly_keys:
        u, v = obs.outer_8x8_corners_uv[k]
        iu, iv = int(round(u)), int(round(v))
        cv2.circle(canvas, (iu, iv), 8, (0, 255, 255), -1)
        cv2.putText(
            canvas,
            k,
            (max(8, iu - 55), max(28, iv - 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

    for idx, (u, v) in enumerate(obs.corners_uv):
        color = (0, 165, 255) if idx == 0 else (0, 255, 0)
        cv2.circle(canvas, (int(round(u)), int(round(v))), 5 if idx > 0 else 8, color, -1)

    centers_dict = (
        obs.algebraic_square_centers_uv
        if obs.algebraic_square_centers_uv is not None
        else obs.provisional_square_centers_uv
    )
    key_corners_to_label = (
        {"a1", "h1", "a8", "h8", "e2", "e4"}
        if obs.algebraic_square_centers_uv is not None
        else {"r0_c0", "r0_c7", "r7_c0", "r7_c7"}
    )
    for lbl, (u, v) in centers_dict.items():
        iu, iv = int(round(u)), int(round(v))
        cv2.circle(canvas, (iu, iv), 4, (255, 220, 0), -1)
        if lbl in key_corners_to_label:
            cv2.putText(
                canvas,
                lbl,
                (max(8, iu - 32), max(28, iv + 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                3,
            )
            cv2.putText(
                canvas,
                lbl,
                (max(8, iu - 32), max(28, iv + 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 140, 0),
                2,
            )

    for m in visible_markers:
        pts = np.asarray(m.corners_uv, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (255, 0, 255), 2)
        cu, cv_y = int(round(m.center_uv[0])), int(round(m.center_uv[1]))
        cv2.putText(
            canvas,
            f"T{int(m.marker_id)}",
            (max(8, cu - 24), max(28, cv_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2,
        )

    scale_str = (
        f"width={obs.board_width_mm:.1f}mm (sq={obs.square_size_mm:.2f}mm)"
        if obs.scale_calibrated_mm and obs.board_width_mm is not None and obs.square_size_mm is not None
        else f"width_px={obs.outer_8x8_edge_lengths_px['mean_width_px']:.1f}px (mm UNCONFIRMED)"
    )
    orient_str = (
        f"A1={obs.a1_grid_corner}, H1={obs.h1_grid_corner}"
        if obs.orientation_verified
        else "PROVISIONAL (A1/H8 UNVERIFIED)"
    )
    banner1 = (
        f"Frame {obs.frame_index} {obs.resolution_wh[0]}x{obs.resolution_wh[1]} | "
        f"49/49 corners | sharp={obs.sharpness_laplacian_var:.1f} | "
        f"H_rmse={obs.homography_reprojection_rmse_px:.3f}px"
    )
    banner2 = f"{scale_str} | {orient_str}"
    cv2.putText(canvas, banner1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 0), 2)
    cv2.putText(canvas, banner2, (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 255), 2)
    return canvas


def summarize_stationary_plain_chessboard_stability(records: list[dict]) -> dict:
    """Compute stationary multi-frame corner repeatability & plain-board geometry metrics."""
    if not records:
        return {
            "frames_analyzed": 0,
            "used_for_intrinsics_calibration": False,
            "validation_note": (
                "Stationary plain-chessboard repeatability check only; "
                "must not be confused with multi-view intrinsic camera calibration."
            ),
        }

    timestamps = [float(r["timestamp_s"]) for r in records if r.get("timestamp_s") is not None]
    distinct_ts = len({round(t, 6) for t in timestamps})
    strictly_inc = (
        all(timestamps[i + 1] > timestamps[i] for i in range(len(timestamps) - 1))
        if len(timestamps) > 1
        else True
    )
    duration_s = (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    mean_fps = ((len(timestamps) - 1) / duration_s) if duration_s > 1e-6 else 0.0

    def _stats(vals: list[float]) -> dict | None:
        if not vals:
            return None
        a = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
        }

    identical_corner_pairs = 0
    prev_c = None
    corner_arrays: list[np.ndarray] = []
    centroids: list[tuple[float, float]] = []
    rmses: list[float] = []
    max_errs: list[float] = []
    pitches: list[float] = []
    outer_w: list[float] = []
    outer_h: list[float] = []
    sharpnesses: list[float] = []
    brightnesses: list[float] = []

    for r in records:
        c_list = r.get("corners_uv") or []
        if prev_c is not None and c_list == prev_c:
            identical_corner_pairs += 1
        prev_c = c_list
        if len(c_list) == 49:
            corner_arrays.append(np.asarray(c_list, dtype=float))
        rmses.append(float(r["homography_reprojection_rmse_px"]))
        max_errs.append(float(r["homography_max_error_px"]))
        dims = r.get("board_dimensions_px") or {}
        if "mean_square_pitch_px" in dims:
            pitches.append(float(dims["mean_square_pitch_px"]))
        edges = dims.get("outer_8x8_edge_lengths_px") or {}
        if "mean_width_px" in edges:
            outer_w.append(float(edges["mean_width_px"]))
        if "mean_height_px" in edges:
            outer_h.append(float(edges["mean_height_px"]))
        foc = r.get("focus_and_exposure_metrics") or {}
        if "sharpness_laplacian_var" in foc:
            sharpnesses.append(float(foc["sharpness_laplacian_var"]))
        if "mean_brightness" in foc:
            brightnesses.append(float(foc["mean_brightness"]))
        if "centroid_uv" in foc:
            centroids.append((float(foc["centroid_uv"][0]), float(foc["centroid_uv"][1])))

    corner_jitter_px: list[float] = []
    if len(corner_arrays) >= 2:
        stacked = np.stack(corner_arrays, axis=0)  # (N, 49, 2)
        stds = np.std(stacked, axis=0)  # (49, 2)
        corner_jitter_px = [float(math.hypot(float(s[0]), float(s[1]))) for s in stds]

    centroid_jitter = 0.0
    if len(centroids) >= 2:
        c_arr = np.asarray(centroids, dtype=float)
        c_std = np.std(c_arr, axis=0)
        centroid_jitter = float(math.hypot(float(c_std[0]), float(c_std[1])))

    return {
        "frames_analyzed": len(records),
        "accepted_frames_count": sum(1 for r in records if r.get("accepted")),
        "all_49_corners_detected_frames": len(corner_arrays),
        "distinct_timestamps_count": distinct_ts,
        "strictly_increasing_timestamps": strictly_inc,
        "identical_consecutive_corner_frames": identical_corner_pairs,
        "capture_duration_s": round(duration_s, 4),
        "mean_frame_rate_fps": round(mean_fps, 3),
        "sharpness_laplacian_var": _stats(sharpnesses),
        "mean_brightness": _stats(brightnesses),
        "homography_reprojection_rmse_px": _stats(rmses),
        "homography_max_error_px_max": round(max(max_errs), 4) if max_errs else None,
        "mean_corner_jitter_px": (
            round(float(np.mean(corner_jitter_px)), 4) if corner_jitter_px else 0.0
        ),
        "max_corner_jitter_px": (
            round(float(np.max(corner_jitter_px)), 4) if corner_jitter_px else 0.0
        ),
        "centroid_jitter_px": round(centroid_jitter, 4),
        "square_pitch_px": _stats(pitches),
        "outer_board_width_px": _stats(outer_w),
        "outer_board_height_px": _stats(outer_h),
        "scale_calibrated_mm": bool(records[-1].get("scale_calibrated_mm")),
        "orientation_verified": bool(records[-1].get("orientation_verified")),
        "used_for_intrinsics_calibration": False,
        "validation_note": (
            "Stationary plain-chessboard localization & corner repeatability validation only; "
            "identical viewpoints are NOT multi-view intrinsic calibration samples."
        ),
    }


def render_synthetic_chessboard_calibration_view(
    pattern: ChessboardPatternSpec,
    *,
    resolution_wh: tuple[int, int] = (640, 480),
    camera_matrix_K: np.ndarray | None = None,
    distortion_coeffs: np.ndarray | None = None,
    rvec: tuple[float, float, float] = (0.08, -0.06, 0.04),
    tvec_mm: tuple[float, float, float] = (-75.0, -75.0, 420.0),
    blur_ksize: int = 0,
    contrast_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a deterministic synthetic 8x8 chessboard image (7x7 internal corners) and ground-truth 2D corners.

    Returns `(image_u8, true_corners_uv)` for offline testing of corner detection, calibration,
    and distortion correction.
    """
    w, h = int(resolution_wh[0]), int(resolution_wh[1])
    cols, rows = pattern.cols, pattern.rows
    squares_x = cols + 1
    squares_y = rows + 1
    sq_mm = float(pattern.square_size_mm)

    if camera_matrix_K is None:
        k_mat = np.array(
            [[550.0, 0.0, w / 2.0], [0.0, 550.0, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    else:
        k_mat = np.asarray(camera_matrix_K, dtype=np.float64)

    if distortion_coeffs is None:
        d_vec = np.zeros(5, dtype=np.float64)
    else:
        d_vec = np.asarray(distortion_coeffs, dtype=np.float64).flatten()

    rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tv = np.asarray(tvec_mm, dtype=np.float64).reshape(3, 1)

    # Render clean high-res planar board texture with white quiet border
    cell_px = 40
    margin_cells = 2
    tex_w = (squares_x + 2 * margin_cells) * cell_px
    tex_h = (squares_y + 2 * margin_cells) * cell_px
    board_tex = np.full((tex_h, tex_w), 240, dtype=np.uint8)
    for sr in range(squares_y):
        for sc in range(squares_x):
            val = 25 if (sr + sc) % 2 == 0 else 235
            r0 = (sr + margin_cells) * cell_px
            c0 = (sc + margin_cells) * cell_px
            board_tex[r0 : r0 + cell_px, c0 : c0 + cell_px] = val

    # Note: internal corner (c, r) for c in 0..cols-1, r in 0..rows-1 is at board coordinate
    # (c * sq_mm, r * sq_mm, 0), which corresponds to texture pixel ((c + 1 + margin_cells) * cell_px, (r + 1 + margin_cells) * cell_px).
    obj_pts = pattern.object_points_mm().astype(np.float64)
    if cv2 is not None and hasattr(cv2, "projectPoints"):
        proj_corners, _ = cv2.projectPoints(obj_pts, rv, tv, k_mat, d_vec)
        true_uv = proj_corners.reshape(-1, 2).astype(float)

        # Project the 4 outer corners of the texture to warp the planar chessboard into the image
        x_min_mm = -(1 + margin_cells) * sq_mm
        y_min_mm = -(1 + margin_cells) * sq_mm
        x_max_mm = (cols + margin_cells) * sq_mm
        y_max_mm = (rows + margin_cells) * sq_mm
        quad_3d = np.array(
            [
                [x_min_mm, y_min_mm, 0.0],
                [x_max_mm, y_min_mm, 0.0],
                [x_max_mm, y_max_mm, 0.0],
                [x_min_mm, y_max_mm, 0.0],
            ],
            dtype=np.float64,
        )
        # First warp using zero-distortion homography, then apply forward lens distortion if non-zero
        quad_pinhole, _ = cv2.projectPoints(
            quad_3d, rv, tv, k_mat, np.zeros(5, dtype=np.float64)
        )
        src_quad = np.array(
            [[0, 0], [tex_w, 0], [tex_w, tex_h], [0, tex_h]], dtype=np.float32
        )
        h_mat = cv2.getPerspectiveTransform(
            src_quad, quad_pinhole.reshape(4, 2).astype(np.float32)
        )
        pinhole_img = cv2.warpPerspective(
            board_tex,
            h_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=210,
        )
        if np.linalg.norm(d_vec) > 1e-9:
            # Map each distorted output pixel (u_d, v_d) back to its pinhole source pixel (u_p, v_p)
            grid_u, grid_v = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
            fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
            cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
            x_n = (grid_u - cx) / fx
            y_n = (grid_v - cy) / fy
            # Inverse of forward distortion: to render a distorted image from a pinhole image,
            # the value at distorted coordinate (x_d, y_d) comes from undistorted coordinate (x_u, y_u).
            pts_dist = np.column_stack((grid_u.ravel(), grid_v.ravel())).reshape(
                -1, 1, 2
            )
            pts_undist = cv2.undistortPoints(pts_dist, k_mat, d_vec, P=k_mat).reshape(
                h, w, 2
            )
            img_out = cv2.remap(
                pinhole_img,
                pts_undist[:, :, 0].astype(np.float32),
                pts_undist[:, :, 1].astype(np.float32),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=210,
            )
        else:
            img_out = pinhole_img
    else:
        img_out = np.full((h, w), 210, dtype=np.uint8)
        true_uv = obj_pts[:, :2].copy()

    if contrast_scale != 1.0:
        img_out = np.clip(
            128.0 + (img_out.astype(float) - 128.0) * float(contrast_scale), 0, 255
        ).astype(np.uint8)
    if blur_ksize and int(blur_ksize) >= 3 and cv2 is not None:
        k = int(blur_ksize) | 1
        img_out = cv2.GaussianBlur(img_out, (k, k), 0)

    return img_out, true_uv


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale or 3D image array into a contiguous 3-channel BGR uint8 array."""
    arr = np.clip(np.round(np.asarray(image, dtype=float)), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        g = arr[:, :, 0]
        return np.stack([g, g, g], axis=2)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[:, :, :3].copy()
    raise SafetyFault(f"Unsupported image dimensions for BGR conversion: {arr.shape}")


def draw_chessboard_calibration_overlay(
    image: np.ndarray,
    detection: ChessboardCornerDetection,
    *,
    accepted_count: int = 0,
    target_count: int = 25,
) -> np.ndarray:
    """Draw detected 7x7 chessboard corners and calibration capture status banner onto a frame."""
    canvas = _ensure_bgr_uint8(image)
    if cv2 is None:
        return canvas

    cols, rows = detection.pattern_size_wh
    if detection.detected and len(detection.corners_uv) == cols * rows:
        pts = np.asarray(detection.corners_uv, dtype=np.float32).reshape(-1, 1, 2)
        cv2.drawChessboardCorners(canvas, (cols, rows), pts, True)
        p0 = (int(round(detection.corners_uv[0][0])), int(round(detection.corners_uv[0][1])))
        cv2.circle(canvas, p0, 9, (0, 255, 255), 2)
        cv2.putText(
            canvas,
            "(0,0)",
            (p0[0] + 8, p0[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
        )

    banner_color = (0, 210, 0) if detection.accepted else (0, 80, 255)
    status_str = "ACCEPTED" if detection.accepted else "REJECTED"
    line1 = (
        f"Chessboard {cols}x{rows}: {status_str} | Accepted: {accepted_count}/{target_count} "
        f"| Sharpness={detection.sharpness_laplacian_var:.1f}"
    )
    cv2.putText(
        canvas, line1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, banner_color, 2
    )
    if detection.rejection_reasons:
        cv2.putText(
            canvas,
            f"Reason: {detection.rejection_reasons[0]}",
            (14, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 140, 255),
            2,
        )
    return canvas


def run_chessboard_calibration_capture(
    config: CameraInputConfig,
    *,
    output_dir: Path,
    pattern_size_wh: tuple[int, int] = (7, 7),
    square_size_mm: float | None = None,
    min_captures: int = 20,
    target_captures: int = 25,
    max_captures: int = 30,
    max_total_frames: int = 0,
    headless: bool = False,
    min_sharpness_laplacian_var: float = 20.0,
    min_pose_diversity_score: float = 8.0,
    capture_factory=None,
) -> dict:
    """Capture and validate 20-30 chessboard calibration views from MVS camera, webcam, or image stream.

    Saves original raw PNG frames, annotated overlays, camera settings, timestamps, and corner
    detection metadata. Cleanly shuts down on Q, Esc, window close, or Ctrl+C.
    Never touches any robot serial port or issues hardware motion commands.
    """
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw_frames"
    preview_dir = output_dir / "preview_frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    captures_jsonl = output_dir / "captures.jsonl"

    cols, rows = int(pattern_size_wh[0]), int(pattern_size_wh[1])
    accepted_poses: list[tuple[float, float, float, float]] = []
    accepted_records: list[dict] = []
    rejected_records: list[dict] = []
    mvs_device_dict: dict | None = None
    resolution_wh: tuple[int, int] | None = None

    completion_status = "COMPLETED"
    termination_reason = "end_of_stream"
    win_name = f"Dobot {cols}x{rows} Chessboard Calibration Capture (Q/Esc=Quit)"
    preview_windows: set[str] = set()

    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()

    try:
        with captures_jsonl.open("a", encoding="utf-8") as log_fp:
            while True:
                if len(accepted_records) >= int(max_captures):
                    termination_reason = "max_captures_reached"
                    break
                if max_total_frames > 0 and source.frames_read >= int(max_total_frames):
                    termination_reason = "max_total_frames_reached"
                    break

                pkt = source.read_frame()
                if pkt is None:
                    termination_reason = "end_of_stream"
                    break

                resolution_wh = pkt.resolution_wh
                det = detect_chessboard_corners_7x7(
                    pkt.image,
                    pattern_size_wh=(cols, rows),
                    min_sharpness_laplacian_var=min_sharpness_laplacian_var,
                    previous_accepted_poses=accepted_poses,
                    min_pose_diversity_score=min_pose_diversity_score,
                )

                frame_rec = {
                    "frame_index": pkt.frame_index,
                    "timestamp_s": round(float(pkt.timestamp_s), 6),
                    "source_description": pkt.source_description,
                    "detection": det.to_dict(),
                }

                if det.accepted and det.centroid_uv is not None and det.span_wh_px is not None:
                    cap_idx = len(accepted_records)
                    raw_path = raw_dir / f"calib_{cap_idx:03d}_frame_{pkt.frame_index:04d}.png"
                    prev_path = preview_dir / f"calib_{cap_idx:03d}_preview.png"
                    save_png_image(raw_path, pkt.image)
                    overlay = draw_chessboard_calibration_overlay(
                        pkt.image,
                        det,
                        accepted_count=cap_idx + 1,
                        target_count=target_captures,
                    )
                    save_png_image(prev_path, overlay)
                    frame_rec["raw_image_path"] = str(raw_path)
                    frame_rec["preview_image_path"] = str(prev_path)
                    accepted_records.append(frame_rec)
                    accepted_poses.append(
                        (
                            det.centroid_uv[0],
                            det.centroid_uv[1],
                            math.hypot(det.span_wh_px[0], det.span_wh_px[1]),
                            det.orientation_deg or 0.0,
                        )
                    )
                else:
                    overlay = draw_chessboard_calibration_overlay(
                        pkt.image,
                        det,
                        accepted_count=len(accepted_records),
                        target_count=target_captures,
                    )
                    rejected_records.append(frame_rec)

                log_fp.write(json.dumps(frame_rec, allow_nan=False) + "\n")
                log_fp.flush()

                if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                    show_preview_window(
                        win_name, overlay, initialized_windows=preview_windows
                    )
                    key_code = cv2.waitKey(1 if config.source_type != "image" else 30) & 0xFF
                    if hasattr(cv2, "getWindowProperty"):
                        try:
                            vis = cv2.getWindowProperty(
                                win_name, getattr(cv2, "WND_PROP_VISIBLE", 1)
                            )
                            if vis < 1:
                                termination_reason = "window_closed"
                                break
                        except Exception:
                            termination_reason = "window_closed"
                            break
                    if key_code in (ord("q"), ord("Q"), 27):
                        termination_reason = "user_quit_key"
                        break
    except KeyboardInterrupt:
        completion_status = "INTERRUPTED"
        termination_reason = "keyboard_interrupt"
    finally:
        source.close()
        if not headless and cv2 is not None and hasattr(cv2, "destroyAllWindows"):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    dataset_sufficient = len(accepted_records) >= int(min_captures)
    manifest = {
        "status": (
            "CALIBRATION_CAPTURE_READY"
            if dataset_sufficient
            else "CALIBRATION_CAPTURE_INCOMPLETE"
        ),
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "pattern_size_wh": [cols, rows],
        "square_size_mm": float(square_size_mm) if square_size_mm is not None else None,
        "resolution_wh": list(resolution_wh) if resolution_wh is not None else None,
        "camera_settings": {
            "source_type": config.source_type,
            "mvs_serial_number": config.mvs_serial_number,
            "exposure_time_us": config.exposure_time_us,
            "gain_db": config.gain_db,
            "mvs_device": mvs_device_dict,
        },
        "min_required_captures": int(min_captures),
        "target_captures": int(target_captures),
        "max_captures": int(max_captures),
        "accepted_count": len(accepted_records),
        "rejected_count": len(rejected_records),
        "dataset_sufficient_for_production": dataset_sufficient,
        "accepted_captures": accepted_records,
        "rejected_captures": rejected_records,
        "captures_jsonl": str(captures_jsonl),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def calibrate_chessboard_dataset(
    *,
    square_size_mm: float,
    pattern_size_wh: tuple[int, int] = (7, 7),
    capture_manifest_path: Path | None = None,
    image_dir: Path | None = None,
    image_paths: list[Path] | None = None,
    camera_id: str = "hikrobot_mv_ce050_30uc_00DA8639425",
    min_views: int = 3,
    max_reprojection_error_px: float = 1.5,
    provenance: str = "measured_calibrated",
    output_json_path: Path | None = None,
    output_yaml_path: Path | None = None,
    undistort_preview_path: Path | None = None,
    min_sharpness_laplacian_var: float = 15.0,
) -> dict:
    """Solve OpenCV intrinsic camera calibration from a chessboard capture manifest or image directory.

    Requires an explicitly measured `square_size_mm > 0`. Rejects inadequate, blurred, or
    degenerate datasets. Saves JSON and/or YAML calibration files with complete metadata and
    optional undistorted preview image.
    """
    spec = ChessboardPatternSpec(
        square_size_mm=square_size_mm, internal_corners_wh=pattern_size_wh
    )
    if int(min_views) < 3:
        raise SafetyFault("NOT CALIBRATED: min_views must be at least 3")

    obj_pts_mm = spec.object_points_mm()
    obj_views: list[np.ndarray] = []
    img_views: list[np.ndarray] = []
    source_names: list[str] = []
    rejected_files: list[dict] = []
    resolution_wh: tuple[int, int] | None = None
    sample_image: np.ndarray | None = None
    camera_serial: str | None = None
    camera_model: str | None = None

    if capture_manifest_path is not None:
        m_data = json.loads(Path(capture_manifest_path).read_text(encoding="utf-8"))
        cam_settings = m_data.get("camera_settings") or {}
        mvs_dev = cam_settings.get("mvs_device") or {}
        camera_serial = mvs_dev.get("serial_number") or cam_settings.get("mvs_serial_number")
        camera_model = mvs_dev.get("model_name")
        if m_data.get("resolution_wh"):
            resolution_wh = (
                int(m_data["resolution_wh"][0]),
                int(m_data["resolution_wh"][1]),
            )
        for rec in m_data.get("accepted_captures") or []:
            det = rec.get("detection") or {}
            c_uv = det.get("corners_uv") or []
            res = det.get("resolution_wh")
            if res:
                cur_wh = (int(res[0]), int(res[1]))
                if resolution_wh is None:
                    resolution_wh = cur_wh
                elif cur_wh != resolution_wh:
                    raise SafetyFault(
                        f"Resolution mismatch across calibration captures: {cur_wh} vs {resolution_wh}"
                    )
            if len(c_uv) == spec.total_corners:
                obj_views.append(obj_pts_mm)
                img_views.append(np.asarray(c_uv, dtype=np.float32))
                raw_p = rec.get("raw_image_path", f"frame_{rec.get('frame_index', len(source_names))}")
                source_names.append(str(raw_p))
                if sample_image is None and raw_p and Path(raw_p).is_file():
                    sample_image = load_image_file(Path(raw_p))

    candidate_paths: list[Path] = []
    if image_paths:
        candidate_paths.extend(Path(p) for p in image_paths)
    if image_dir is not None:
        d_path = Path(image_dir)
        if not d_path.is_dir():
            raise SafetyFault(f"Calibration image directory does not exist: {d_path}")
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
            candidate_paths.extend(sorted(d_path.glob(ext)))

    accepted_poses: list[tuple[float, float, float, float]] = []
    for img_p in candidate_paths:
        img = load_image_file(img_p)
        h_i, w_i = int(img.shape[0]), int(img.shape[1])
        if resolution_wh is None:
            resolution_wh = (w_i, h_i)
        elif (w_i, h_i) != resolution_wh:
            raise SafetyFault(
                f"Resolution mismatch in calibration dataset: {img_p.name} is {w_i}x{h_i}, expected {resolution_wh[0]}x{resolution_wh[1]}"
            )
        det = detect_chessboard_corners_7x7(
            img,
            pattern_size_wh=spec.internal_corners_wh,
            min_sharpness_laplacian_var=min_sharpness_laplacian_var,
            previous_accepted_poses=accepted_poses,
            min_pose_diversity_score=4.0,
        )
        if det.accepted and det.centroid_uv is not None and det.span_wh_px is not None:
            obj_views.append(obj_pts_mm)
            img_views.append(np.asarray(det.corners_uv, dtype=np.float32))
            source_names.append(img_p.name)
            accepted_poses.append(
                (
                    det.centroid_uv[0],
                    det.centroid_uv[1],
                    math.hypot(det.span_wh_px[0], det.span_wh_px[1]),
                    det.orientation_deg or 0.0,
                )
            )
            if sample_image is None:
                sample_image = img
        else:
            rejected_files.append(
                {
                    "image": img_p.name,
                    "rejection_reasons": list(det.rejection_reasons),
                }
            )

    if len(obj_views) < int(min_views):
        raise SafetyFault(
            f"NOT CALIBRATED: insufficient valid chessboard views ({len(obj_views)} < required {min_views}); "
            f"rejected={len(rejected_files)}"
        )
    if resolution_wh is None:
        raise SafetyFault("NOT CALIBRATED: could not determine image resolution_wh from dataset")

    intrinsics = calibrate_camera_intrinsics(
        obj_views,
        img_views,
        resolution_wh,
        camera_id=camera_id,
        max_reprojection_error_px=max_reprojection_error_px,
        provenance=provenance,
        chessboard_pattern_wh=spec.internal_corners_wh,
        square_size_mm=spec.square_size_mm,
        camera_serial_number=camera_serial,
        camera_model_name=camera_model,
        source_image_names=source_names,
    )

    saved_json = None
    saved_yaml = None
    saved_preview = None
    if output_json_path is not None:
        saved_json = str(intrinsics.save_json(output_json_path))
    if output_yaml_path is not None:
        saved_yaml = str(intrinsics.save_yaml(output_yaml_path))
    if undistort_preview_path is not None and sample_image is not None:
        proc = CameraUndistortionProcessor(intrinsics)
        comp = proc.render_comparison_preview(sample_image)
        saved_preview = str(save_png_image(Path(undistort_preview_path), comp))

    result = intrinsics.to_dict()
    result["rejected_views"] = rejected_files
    result["saved_json_path"] = saved_json
    result["saved_yaml_path"] = saved_yaml
    result["undistort_preview_path"] = saved_preview
    result["hardware_commands"] = 0
    return result


class CameraUndistortionProcessor:
    """Real-time OpenCV lens distortion correction with cached remap lookup tables.

    Uses `cv2.getOptimalNewCameraMatrix()`, precomputes maps with `cv2.initUndistortRectifyMap()`,
    applies `cv2.remap()` to incoming frames, and caches mappings by `(resolution_wh, alpha)`.
    Strictly rejects incoming frames whose resolution does not match `intrinsics.resolution_wh`.
    """

    def __init__(self, intrinsics: CameraIntrinsics, *, alpha: float = 0.0):
        if not isinstance(intrinsics, CameraIntrinsics):
            raise SafetyFault("NOT CALIBRATED: CameraUndistortionProcessor requires a valid CameraIntrinsics")
        if not math.isfinite(float(alpha)) or not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
        self.intrinsics = intrinsics
        self.alpha = float(alpha)
        self._map_cache: dict[
            tuple[int, int, float], tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]
        ] = {}
        self.maps_computed_count = 0
        self.cache_hit_count = 0

    @classmethod
    def from_file(cls, path: Path | str, *, alpha: float = 0.0) -> "CameraUndistortionProcessor":
        return cls(CameraIntrinsics.load_file(path), alpha=alpha)

    def _get_or_create_maps(
        self, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
        self.intrinsics.validate_frame_resolution((width, height))
        key = (int(width), int(height), round(self.alpha, 6))
        if key in self._map_cache:
            self.cache_hit_count += 1
            return self._map_cache[key]

        k_mat = np.asarray(self.intrinsics.camera_matrix_K, dtype=np.float64)
        d_vec = np.asarray(self.intrinsics.distortion_coeffs, dtype=np.float64)

        if (
            cv2 is not None
            and hasattr(cv2, "getOptimalNewCameraMatrix")
            and hasattr(cv2, "initUndistortRectifyMap")
        ):
            new_k, roi = cv2.getOptimalNewCameraMatrix(
                k_mat, d_vec, (width, height), self.alpha, (width, height)
            )
            map1, map2 = cv2.initUndistortRectifyMap(
                k_mat,
                d_vec,
                None,
                new_k,
                (width, height),
                getattr(cv2, "CV_32FC1", 5),
            )
            roi_tuple = tuple(int(x) for x in roi) if roi is not None else (0, 0, width, height)
        else:
            new_k = k_mat.copy()
            map1, map2 = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
            )
            roi_tuple = (0, 0, width, height)

        entry = (map1, map2, np.asarray(new_k, dtype=float), roi_tuple)
        self._map_cache[key] = entry
        self.maps_computed_count += 1
        return entry

    @property
    def optimal_new_camera_matrix_K(self) -> np.ndarray:
        w, h = self.intrinsics.resolution_wh
        _, _, new_k, _ = self._get_or_create_maps(w, h)
        return new_k.copy()

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply cached `cv2.remap()` undistortion to `frame` after verifying resolution."""
        arr = np.asarray(frame)
        w, h = self.intrinsics.validate_frame_resolution(arr)
        map1, map2, _, _ = self._get_or_create_maps(w, h)
        if cv2 is not None and hasattr(cv2, "remap"):
            return cv2.remap(
                arr,
                map1,
                map2,
                interpolation=getattr(cv2, "INTER_LINEAR", 1),
                borderMode=getattr(cv2, "BORDER_CONSTANT", 0),
            )
        return arr.copy()

    def render_comparison_preview(self, frame: np.ndarray) -> np.ndarray:
        """Render a side-by-side Raw vs Undistorted comparison image with alignment guide lines."""
        raw_bgr = _ensure_bgr_uint8(frame)
        undist_bgr = _ensure_bgr_uint8(self.undistort_frame(frame))
        h, w = raw_bgr.shape[:2]
        comp = np.hstack([raw_bgr.copy(), undist_bgr.copy()])
        if cv2 is not None:
            for frac in (0.2, 0.5, 0.8):
                y = int(round(h * frac))
                cv2.line(comp, (0, y), (2 * w - 1, y), (0, 180, 0), 1)
            cv2.line(comp, (w, 0), (w, h - 1), (255, 255, 0), 2)
            cv2.putText(
                comp,
                f"RAW ({w}x{h})",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 140, 255),
                2,
            )
            cv2.putText(
                comp,
                f"UNDISTORTED (RMS={self.intrinsics.reprojection_error_px:.3f}px)",
                (w + 16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        return comp


# ============================================================================
# Section 5: 32-AprilTag Chessboard Integration (tag36h11 IDs 0-31)
# ============================================================================
# Layout:
#   - First two chess ranks (ranks 1 and 2: a1..h1, a2..h2) contain 16 tags.
#   - Middle four ranks (ranks 3, 4, 5, 6: a3..h6) are ordinary alternating squares.
#   - Last two ranks (ranks 7 and 8: a7..h7, a8..h8) contain the remaining 16 tags.
#   - Intended unique AprilTags: 32 tag36h11 markers with IDs 0..31.
#   - Stage: Board localization only (printed square markers are strictly distinguished
#     from markers attached to movable chess pieces).

APRILTAG_32_BOARD_TAG_IDS: tuple[int, ...] = tuple(range(32))
APRILTAG_32_LOWER_RANK_SQUARES: tuple[str, ...] = tuple(
    f"{f}{r}" for r in ("1", "2") for f in "abcdefgh"
)
APRILTAG_32_MIDDLE_UNTAGGED_SQUARES: tuple[str, ...] = tuple(
    f"{f}{r}" for r in ("3", "4", "5", "6") for f in "abcdefgh"
)
APRILTAG_32_UPPER_RANK_SQUARES: tuple[str, ...] = tuple(
    f"{f}{r}" for r in ("7", "8") for f in "abcdefgh"
)
APRILTAG_32_TAGGED_SQUARES: tuple[str, ...] = (
    APRILTAG_32_LOWER_RANK_SQUARES + APRILTAG_32_UPPER_RANK_SQUARES
)


def default_apriltag_32_square_mapping() -> dict[int, str]:
    """Return canonical bijection mapping tag36h11 IDs 0..31 to ranks 1-2 (0..15) and ranks 7-8 (16..31)."""
    return {
        tid: sq for tid, sq in zip(APRILTAG_32_BOARD_TAG_IDS, APRILTAG_32_TAGGED_SQUARES)
    }


@dataclass(frozen=True)
class AprilTag32ChessboardLayout:
    """Physical and topological specification for the 32-AprilTag chessboard (tag36h11 IDs 0..31).

    Enforces:
      - Exactly 32 unique tag36h11 IDs 0..31.
      - First two ranks (1-2) contain 16 tags, middle four ranks (3-6) are untagged alternating squares,
        and last two ranks (7-8) contain 16 tags.
      - Requires explicitly measured positive `square_size_mm` and `tag_size_mm` (`<= square_size_mm`).
      - Distinguishes printed board-localization square markers from movable piece markers.
    """

    square_size_mm: float | None = None
    tag_size_mm: float = 22.0
    thickness_mm: float = 10.0
    tag_to_square: dict[int, str] | None = None
    marker_family: str = "tag36h11"
    movable_piece_tag_ids: frozenset[int] = frozenset()
    board_width_mm: float | None = None
    external_anchor_tag_ids: frozenset[int] = frozenset()

    def __post_init__(self):
        if self.marker_family != "tag36h11":
            raise SafetyFault(
                f"Unsupported marker_family {self.marker_family!r} for 32-tag chessboard: expected 'tag36h11'"
            )
        resolved_sq_mm = self.square_size_mm
        if resolved_sq_mm is None and self.board_width_mm is not None:
            if (
                not isinstance(self.board_width_mm, bool)
                and isinstance(self.board_width_mm, (int, float))
                and math.isfinite(float(self.board_width_mm))
                and float(self.board_width_mm) > 0.0
            ):
                resolved_sq_mm = float(self.board_width_mm) / 8.0

        for name, val in (
            ("square_size_mm", resolved_sq_mm),
            ("tag_size_mm", self.tag_size_mm),
            ("thickness_mm", self.thickness_mm),
        ):
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise SafetyFault(
                    f"NOT CALIBRATED: {name} must be an explicitly measured positive number, got {val!r}"
                )
        sq_mm = float(resolved_sq_mm)
        tg_mm = float(self.tag_size_mm)
        th_mm = float(self.thickness_mm)
        bw_mm = float(self.board_width_mm) if self.board_width_mm is not None else 8.0 * sq_mm
        if abs(bw_mm - 8.0 * sq_mm) > 0.5:
            raise SafetyFault(
                f"Inconsistent 32-tag chessboard dimensions: board_width_mm ({bw_mm} mm) != 8 * square_size_mm ({8.0 * sq_mm} mm)"
            )
        if tg_mm > sq_mm:
            raise SafetyFault(
                f"Invalid 32-tag chessboard geometry: tag_size_mm ({tg_mm} mm) cannot exceed square_size_mm ({sq_mm} mm)"
            )

        raw_map = (
            default_apriltag_32_square_mapping()
            if self.tag_to_square is None
            else {int(k): str(v) for k, v in self.tag_to_square.items()}
        )
        if len(raw_map) != 32:
            raise SafetyFault(
                f"Invalid 32-tag chessboard layout: expected exactly 32 tag-to-square mappings, got {len(raw_map)}"
            )
        if set(raw_map.keys()) != set(APRILTAG_32_BOARD_TAG_IDS):
            raise SafetyFault(
                f"Invalid 32-tag chessboard layout: tag IDs must be exactly 0..31, got {sorted(raw_map.keys())}"
            )
        for tid in raw_map.keys():
            if tid not in APRILTAG_36H11_PATTERNS:
                raise SafetyFault(
                    f"Tag ID {tid} is not a valid AprilTag tag36h11 code"
                )

        mapped_squares = list(raw_map.values())
        if len(set(mapped_squares)) != 32:
            raise SafetyFault(
                "Invalid 32-tag chessboard layout: duplicate chess square assignments detected"
            )
        middle_assigned = set(mapped_squares) & set(APRILTAG_32_MIDDLE_UNTAGGED_SQUARES)
        if middle_assigned:
            raise SafetyFault(
                f"Invalid 32-tag chessboard layout: middle ranks 3..6 must be untagged squares, "
                f"but tags were assigned to {sorted(middle_assigned)}"
            )
        if set(mapped_squares) != set(APRILTAG_32_TAGGED_SQUARES):
            raise SafetyFault(
                "Invalid 32-tag chessboard layout: tags 0..31 must map bijectively to the 16 squares in "
                "ranks 1..2 and the 16 squares in ranks 7..8"
            )

        piece_ids = frozenset(int(x) for x in (self.movable_piece_tag_ids or ()))
        overlap = piece_ids & set(APRILTAG_32_BOARD_TAG_IDS)
        if overlap:
            raise SafetyFault(
                f"Marker role conflict: printed board square tag IDs {sorted(overlap)} cannot also be "
                "registered as movable chess piece tags"
            )

        anchor_ids = frozenset(int(x) for x in (self.external_anchor_tag_ids or ()))
        for aid in anchor_ids:
            if aid not in APRILTAG_36H11_PATTERNS:
                raise SafetyFault(
                    f"External anchor tag ID {aid} is not a valid AprilTag tag36h11 code"
                )
        anchor_board_overlap = anchor_ids & set(APRILTAG_32_BOARD_TAG_IDS)
        if anchor_board_overlap:
            raise SafetyFault(
                f"Marker role conflict: printed board square tag IDs {sorted(anchor_board_overlap)} "
                "cannot also be external anchor tags"
            )
        anchor_piece_overlap = anchor_ids & piece_ids
        if anchor_piece_overlap:
            raise SafetyFault(
                f"Marker role conflict: external anchor tag IDs {sorted(anchor_piece_overlap)} "
                "cannot also be registered as movable chess piece tags"
            )

        object.__setattr__(self, "square_size_mm", sq_mm)
        object.__setattr__(self, "board_width_mm", bw_mm)
        object.__setattr__(self, "tag_size_mm", tg_mm)
        object.__setattr__(self, "thickness_mm", th_mm)
        object.__setattr__(self, "tag_to_square", dict(raw_map))
        object.__setattr__(self, "movable_piece_tag_ids", piece_ids)
        object.__setattr__(self, "external_anchor_tag_ids", anchor_ids)

    @property
    def square_size_m(self) -> float:
        assert self.square_size_mm is not None
        return self.square_size_mm / 1000.0

    @property
    def tag_size_m(self) -> float:
        return self.tag_size_mm / 1000.0

    @property
    def thickness_m(self) -> float:
        return self.thickness_mm / 1000.0

    @property
    def board_geometry(self) -> BoardGeometry:
        return BoardGeometry(self.square_size_m, self.thickness_m)

    @property
    def square_to_tag(self) -> dict[str, int]:
        assert self.tag_to_square is not None
        return {sq: tid for tid, sq in self.tag_to_square.items()}

    def tag_center_board_xyz_m(self, tag_id: int) -> tuple[float, float, float]:
        """Return 3D center (x_m, y_m, 0.0) in the board frame for printed board tag `tag_id` (0..31)."""
        assert self.tag_to_square is not None
        if int(tag_id) not in self.tag_to_square:
            raise SafetyFault(
                f"Tag ID {tag_id} is not one of the 32 printed board square tags (0..31)"
            )
        sq = self.tag_to_square[int(tag_id)]
        bx, by, _ = square_position(sq, self.board_geometry)
        return float(bx), float(by), 0.0

    def tag_corners_board_xyz_m(self, tag_id: int) -> np.ndarray:
        """Return (4, 3) 3D corner coordinates in the board frame (TL, TR, BR, BL in image view)."""
        cx, cy, _ = self.tag_center_board_xyz_m(tag_id)
        half = 0.5 * self.tag_size_m
        # In overhead image coordinates: +u is +x_board (a->h), +v is -y_board (rank 8 -> rank 1).
        # Therefore top-left in image is (cx - half, cy + half, 0), top-right is (cx + half, cy + half, 0),
        # bottom-right is (cx + half, cy - half, 0), bottom-left is (cx - half, cy - half, 0).
        return np.array(
            [
                [cx - half, cy + half, 0.0],
                [cx + half, cy + half, 0.0],
                [cx + half, cy - half, 0.0],
                [cx - half, cy - half, 0.0],
            ],
            dtype=float,
        )

    @classmethod
    def from_dict(cls, data: dict) -> "AprilTag32ChessboardLayout":
        if not isinstance(data, dict):
            raise SafetyFault("NOT CALIBRATED: 32-tag chessboard layout dict is missing")
        raw_t2s = data.get("tag_to_square")
        t2s = {int(k): str(v) for k, v in raw_t2s.items()} if raw_t2s is not None else None
        return cls(
            square_size_mm=data.get("square_size_mm"),  # type: ignore[arg-type]
            tag_size_mm=data.get("tag_size_mm"),  # type: ignore[arg-type]
            thickness_mm=float(data.get("thickness_mm", 10.0)),
            tag_to_square=t2s,
            marker_family=str(data.get("marker_family", "tag36h11")),
            movable_piece_tag_ids=frozenset(
                int(x) for x in (data.get("movable_piece_tag_ids") or ())
            ),
            board_width_mm=data.get("board_width_mm"),
            external_anchor_tag_ids=frozenset(
                int(x) for x in (data.get("external_anchor_tag_ids") or ())
            ),
        )

    def to_dict(self) -> dict:
        assert self.tag_to_square is not None
        assert self.square_size_mm is not None
        assert self.board_width_mm is not None
        return {
            "board_design": "apriltag_32_ranks_1_2_and_7_8",
            "stage": "board_localization_only",
            "marker_role": "printed_board_square_tag",
            "marker_family": self.marker_family,
            "board_width_mm": round(self.board_width_mm, 4),
            "square_size_mm": round(self.square_size_mm, 4),
            "tag_size_mm": round(self.tag_size_mm, 4),
            "thickness_mm": round(self.thickness_mm, 4),
            "intended_unique_tag_count": 32,
            "lower_tagged_ranks": ["1", "2"],
            "middle_untagged_ranks": ["3", "4", "5", "6"],
            "upper_tagged_ranks": ["7", "8"],
            "tag_to_square": {
                str(tid): sq for tid, sq in sorted(self.tag_to_square.items())
            },
            "movable_piece_tag_ids": sorted(self.movable_piece_tag_ids),
            "external_anchor_tag_ids": sorted(self.external_anchor_tag_ids),
        }


@dataclass(frozen=True)
class AprilTag32BoardObservation:
    """Verified localization and 6-DOF pose record for the 32-AprilTag chessboard."""

    timestamp_s: float
    frame_index: int
    marker_family: str
    stage: str
    expected_board_tag_ids: tuple[int, ...]
    detected_board_tag_ids: tuple[int, ...]
    missing_board_tag_ids: tuple[int, ...]
    non_board_piece_or_other_tag_ids: tuple[int, ...]
    square_by_tag_id: dict[int, str]
    tag_id_by_square: dict[str, int]
    tag_centers_uv: dict[int, tuple[float, float]]
    tag_orientations_deg: dict[int, float]
    circular_mean_orientation_deg: float
    max_orientation_deviation_deg: float
    orientation_verified: bool
    localization: BoardLocalization
    reprojection_rmse_px: float
    max_reprojection_error_px: float
    per_tag_reprojection_error_px: dict[int, float]
    per_tag_reprojection_error_mm: dict[int, float]
    all_64_squares_uv: dict[str, tuple[float, float]]
    undistortion_applied: bool
    pose_rvec_rad: tuple[float, float, float] | None = None
    pose_tvec_m: tuple[float, float, float] | None = None
    camera_T_board: tuple[tuple[float, ...], ...] | None = None
    pose_reprojection_rmse_px: float | None = None
    detected_markers: tuple[DetectedMarker, ...] = ()
    tag_board_positions_mm: dict[int, tuple[float, float]] = field(default_factory=dict)
    tag_confidences: dict[int, float] = field(default_factory=dict)
    lower_rank_band_tag_count: int = 0
    upper_rank_band_tag_count: int = 0
    roi_recovered_tag_ids: tuple[int, ...] = ()
    detected_external_anchor_tag_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        return {
            "status": "APRILTAG_32_BOARD_LOCALIZED",
            "stage": self.stage,
            "marker_role": "printed_board_square_tag",
            "timestamp_s": round(float(self.timestamp_s), 6),
            "frame_index": int(self.frame_index),
            "marker_family": self.marker_family,
            "undistortion_applied": bool(self.undistortion_applied),
            "expected_board_tag_count": len(self.expected_board_tag_ids),
            "detected_board_tag_count": len(self.detected_board_tag_ids),
            "missing_board_tag_count": len(self.missing_board_tag_ids),
            "lower_rank_band_tag_count": int(self.lower_rank_band_tag_count),
            "upper_rank_band_tag_count": int(self.upper_rank_band_tag_count),
            "roi_recovered_tag_ids": list(self.roi_recovered_tag_ids),
            "detected_external_anchor_tag_ids": list(self.detected_external_anchor_tag_ids),
            "detected_board_tag_ids": list(self.detected_board_tag_ids),
            "missing_board_tag_ids": list(self.missing_board_tag_ids),
            "non_board_piece_or_other_tag_ids": list(
                self.non_board_piece_or_other_tag_ids
            ),
            "square_by_tag_id": {
                str(tid): sq for tid, sq in sorted(self.square_by_tag_id.items())
            },
            "tag_id_by_square": dict(sorted(self.tag_id_by_square.items())),
            "tag_centers_uv": {
                str(tid): [round(uv[0], 3), round(uv[1], 3)]
                for tid, uv in sorted(self.tag_centers_uv.items())
            },
            "tag_board_positions_mm": {
                str(tid): [round(xy[0], 3), round(xy[1], 3)]
                for tid, xy in sorted(self.tag_board_positions_mm.items())
            },
            "tag_confidences": {
                str(tid): round(conf, 4)
                for tid, conf in sorted(self.tag_confidences.items())
            },
            "tag_orientations_deg": {
                str(tid): round(deg, 2)
                for tid, deg in sorted(self.tag_orientations_deg.items())
            },
            "circular_mean_orientation_deg": round(
                self.circular_mean_orientation_deg, 2
            ),
            "max_orientation_deviation_deg": round(
                self.max_orientation_deviation_deg, 2
            ),
            "orientation_verified": bool(self.orientation_verified),
            "h_board_to_image": self.localization.h_board_to_image.tolist(),
            "h_image_to_board": self.localization.h_image_to_board.tolist(),
            "reprojection_rmse_px": round(self.reprojection_rmse_px, 4),
            "max_reprojection_error_px": round(self.max_reprojection_error_px, 4),
            "max_reprojection_error_mm": round(
                self.localization.max_reprojection_error_m * 1000.0, 4
            ),
            "per_tag_reprojection_error_px": {
                str(tid): round(err, 4)
                for tid, err in sorted(self.per_tag_reprojection_error_px.items())
            },
            "per_tag_reprojection_error_mm": {
                str(tid): round(err, 4)
                for tid, err in sorted(self.per_tag_reprojection_error_mm.items())
            },
            "all_64_squares_uv": {
                sq: [round(uv[0], 3), round(uv[1], 3)]
                for sq, uv in sorted(self.all_64_squares_uv.items())
            },
            "pose_rvec_rad": (
                [round(x, 6) for x in self.pose_rvec_rad]
                if self.pose_rvec_rad is not None
                else None
            ),
            "pose_tvec_m": (
                [round(x, 6) for x in self.pose_tvec_m]
                if self.pose_tvec_m is not None
                else None
            ),
            "camera_T_board": (
                [list(row) for row in self.camera_T_board]
                if self.camera_T_board is not None
                else None
            ),
            "pose_reprojection_rmse_px": (
                round(self.pose_reprojection_rmse_px, 4)
                if self.pose_reprojection_rmse_px is not None
                else None
            ),
        }


def _circular_angle_stats_deg(angles_deg: list[float]) -> tuple[float, float, float]:
    """Return (circular_mean_deg, resultant_length, max_abs_deviation_deg) for a list of angles in degrees."""
    if not angles_deg:
        return 0.0, 1.0, 0.0
    rads = np.radians(angles_deg)
    mean_sin = float(np.mean(np.sin(rads)))
    mean_cos = float(np.mean(np.cos(rads)))
    res_len = math.hypot(mean_sin, mean_cos)
    circ_mean = float(math.degrees(math.atan2(mean_sin, mean_cos))) % 360.0
    devs = [abs(((a - circ_mean + 180.0) % 360.0) - 180.0) for a in angles_deg]
    return circ_mean, res_len, float(max(devs))


def _recover_missing_board_tags_via_homography(
    gray: np.ndarray,
    layout: AprilTag32ChessboardLayout,
    board_markers: list[DetectedMarker],
    missing_ids: tuple[int, ...],
) -> tuple[list[DetectedMarker], list[int], list[str], list[str]]:
    """Use preliminary homography from detected board tags to warp and decode missing board squares.

    Returns `(recovered_markers, recovered_ids, out_of_frame_squares, in_frame_unrecovered_squares)`.
    """
    if len(board_markers) < 4 or not missing_ids:
        return [], [], [], []
    assert layout.tag_to_square is not None

    src_xy = np.array(
        [layout.tag_center_board_xyz_m(m.marker_id)[:2] for m in board_markers],
        dtype=float,
    )
    dst_uv = np.array(
        [[m.center_uv[0], m.center_uv[1]] for m in board_markers],
        dtype=float,
    )
    centered = src_xy - src_xy.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        return [], [], [], []

    try:
        prelim_h_b2i = estimate_homography(src_xy, dst_uv)
    except Exception:
        return [], [], [], []

    h_img, w_img = gray.shape[:2]
    sq_m = layout.square_size_m
    tag_m = layout.tag_size_m
    patch_half_m = 0.65 * sq_m
    patch_px = 128

    dst_patch_corners = np.array(
        [
            [0.0, 0.0],
            [patch_px - 1.0, 0.0],
            [patch_px - 1.0, patch_px - 1.0],
            [0.0, patch_px - 1.0],
        ],
        dtype=np.float32,
    )

    recovered_markers: list[DetectedMarker] = []
    recovered_ids: list[int] = []
    out_of_frame_squares: list[str] = []
    in_frame_unrecovered_squares: list[str] = []

    for tid in missing_ids:
        sq = layout.tag_to_square[tid]
        cx, cy, _ = layout.tag_center_board_xyz_m(tid)
        # Check if tag corners project inside image bounds
        tag_corners_b = layout.tag_corners_board_xyz_m(tid)[:, :2]
        proj_tag_uv = project_points_2d(prelim_h_b2i, tag_corners_b)
        if (
            np.any(proj_tag_uv[:, 0] < 2.0)
            or np.any(proj_tag_uv[:, 0] >= w_img - 2.0)
            or np.any(proj_tag_uv[:, 1] < 2.0)
            or np.any(proj_tag_uv[:, 1] >= h_img - 2.0)
        ):
            out_of_frame_squares.append(f"{sq}(id={tid})")
            continue

        patch_corners_b = np.array(
            [
                [cx - patch_half_m, cy + patch_half_m],
                [cx + patch_half_m, cy + patch_half_m],
                [cx + patch_half_m, cy - patch_half_m],
                [cx - patch_half_m, cy - patch_half_m],
            ],
            dtype=float,
        )
        proj_patch_uv = project_points_2d(prelim_h_b2i, patch_corners_b).astype(np.float32)

        decoded_marker: DetectedMarker | None = None
        if cv2 is not None and hasattr(cv2, "warpPerspective"):
            h_img2patch = cv2.getPerspectiveTransform(proj_patch_uv, dst_patch_corners)
            h_patch2img = cv2.getPerspectiveTransform(dst_patch_corners, proj_patch_uv)
            patch = cv2.warpPerspective(
                gray.astype(np.uint8) if gray.dtype != np.uint8 else gray,
                h_img2patch,
                (patch_px, patch_px),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            # 1) Try standard + multi-pass detector on the rectified square patch (and glare-stretched variant)
            sub_markers = list(detect_apriltag_36h11_markers(patch))
            if not any(int(sm.marker_id) == int(tid) for sm in sub_markers):
                p_low, p_high = np.percentile(patch, (5.0, 88.0))
                if p_high - p_low >= 30.0:
                    glare_norm = np.clip(
                        (patch.astype(np.float32) - float(p_low))
                        * (255.0 / float(p_high - p_low)),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    sub_markers.extend(detect_apriltag_36h11_markers(glare_norm))
            for sm in sub_markers:
                if int(sm.marker_id) == int(tid):
                    pts_patch = np.array(
                        [[[c[0], c[1]] for c in sm.corners_uv]], dtype=np.float32
                    )
                    pts_img = cv2.perspectiveTransform(pts_patch, h_patch2img)[0]
                    corners_uv = tuple((float(p[0]), float(p[1])) for p in pts_img)
                    center_uv = (
                        float(np.mean(pts_img[:, 0])),
                        float(np.mean(pts_img[:, 1])),
                    )
                    orient_deg, perim = _compute_marker_metrics(corners_uv)
                    decoded_marker = DetectedMarker(
                        int(tid),
                        center_uv,
                        corners_uv,
                        family="tag36h11",
                        orientation_deg=orient_deg,
                        perimeter_px=perim,
                        confidence=min(0.92, float(sm.confidence)),
                    )
                    break

            # 2) If contour detection missed the quad border inside the rectified square,
            # sample the expected tag footprint directly across scales and small offsets.
            if decoded_marker is None:
                expected_frac = tag_m / (2.0 * patch_half_m)
                half_center = 0.5 * (patch_px - 1.0)
                patch_f = patch.astype(float)
                for scale_mult in (1.0, 0.94, 1.06, 0.88, 1.12):
                    half_span = 0.5 * patch_px * expected_frac * scale_mult
                    if half_span < 12.0 or half_span >= 0.49 * patch_px:
                        continue
                    for du in (0.0, -2.5, 2.5):
                        for dv in (0.0, -2.5, 2.5):
                            cx_p = half_center + du
                            cy_p = half_center + dv
                            r0 = max(0, int(round(cy_p - half_span)))
                            r1 = min(patch_px, int(round(cy_p + half_span)))
                            c0 = max(0, int(round(cx_p - half_span)))
                            c1 = min(patch_px, int(round(cx_p + half_span)))
                            if r1 - r0 < 16 or c1 - c0 < 16:
                                continue
                            bits8 = _sample_binary_grid(patch_f[r0:r1, c0:c1], 8)
                            decoded = (
                                _decode_apriltag_36h11_8x8_grid(bits8)
                                if bits8 is not None
                                else None
                            )
                            if decoded is not None and int(decoded[0]) == int(tid):
                                rot_k = int(decoded[1])
                                cand_patch_quad = np.array(
                                    [
                                        [float(c0), float(r0)],
                                        [float(c1 - 1), float(r0)],
                                        [float(c1 - 1), float(r1 - 1)],
                                        [float(c0), float(r1 - 1)],
                                    ],
                                    dtype=float,
                                )
                                ordered_patch_quad = np.roll(cand_patch_quad, -rot_k, axis=0)
                                pts_img = cv2.perspectiveTransform(
                                    ordered_patch_quad.reshape(1, 4, 2).astype(np.float32),
                                    h_patch2img,
                                )[0]
                                corners_uv = tuple(
                                    (float(p[0]), float(p[1])) for p in pts_img
                                )
                                center_uv = (
                                    float(np.mean(pts_img[:, 0])),
                                    float(np.mean(pts_img[:, 1])),
                                )
                                orient_deg, perim = _compute_marker_metrics(corners_uv)
                                decoded_marker = DetectedMarker(
                                    int(tid),
                                    center_uv,
                                    corners_uv,
                                    family="tag36h11",
                                    orientation_deg=orient_deg,
                                    perimeter_px=perim,
                                    confidence=0.88,
                                )
                                break
                        if decoded_marker is not None:
                            break
                    if decoded_marker is not None:
                        break

        if decoded_marker is not None:
            recovered_markers.append(decoded_marker)
            recovered_ids.append(int(tid))
        else:
            in_frame_unrecovered_squares.append(f"{sq}(id={tid})")

    return (
        recovered_markers,
        recovered_ids,
        out_of_frame_squares,
        in_frame_unrecovered_squares,
    )


def _solve_board_pose_pnp(
    obj_3d: np.ndarray,
    img_2d: np.ndarray,
    intrinsics: CameraIntrinsics | None,
    *,
    undistortion_applied: bool,
    max_reprojection_error_px: float,
) -> tuple[
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    tuple[tuple[float, ...], ...] | None,
    float | None,
]:
    """Solve 6-DOF `camera_T_board` pose via `cv2.solvePnP` when intrinsics are available."""
    if intrinsics is None or cv2 is None or not hasattr(cv2, "solvePnP"):
        return None, None, None, None
    obj_arr = np.asarray(obj_3d, dtype=np.float64).reshape(-1, 3)
    img_arr = np.asarray(img_2d, dtype=np.float64).reshape(-1, 2)
    k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=np.float64)
    d_vec = (
        np.zeros(5, dtype=np.float64)
        if undistortion_applied
        else np.asarray(intrinsics.distortion_coeffs, dtype=np.float64)
    )
    ok_pnp, rvec_sol, tvec_sol = cv2.solvePnP(
        obj_arr,
        img_arr,
        k_mat,
        d_vec,
        flags=getattr(cv2, "SOLVEPNP_ITERATIVE", 0),
    )
    if not ok_pnp:
        raise SafetyFault("OpenCV solvePnP failed to estimate 6-DOF board pose")
    r_mat, _ = cv2.Rodrigues(rvec_sol)
    t_flat = tvec_sol.flatten()
    if float(t_flat[2]) <= 0.0:
        raise SafetyFault(
            f"Invalid solvePnP board pose: board Z depth in camera frame is non-positive ({float(t_flat[2]):.4f} m)"
        )
    proj_pnp, _ = cv2.projectPoints(obj_arr, rvec_sol, tvec_sol, k_mat, d_vec)
    pnp_diff = proj_pnp.reshape(-1, 2) - img_arr
    pose_rmse_px = float(math.sqrt(float(np.mean(np.sum(pnp_diff * pnp_diff, axis=1)))))
    if pose_rmse_px > float(max_reprojection_error_px) * 1.5:
        raise SafetyFault(
            f"solvePnP 3D pose reprojection RMSE {pose_rmse_px:.3f} px exceeds safe bound"
        )
    t_4x4 = np.eye(4, dtype=float)
    t_4x4[:3, :3] = r_mat
    t_4x4[:3, 3] = t_flat
    return (
        tuple(float(x) for x in rvec_sol.flatten()),  # type: ignore[return-value]
        tuple(float(x) for x in t_flat),  # type: ignore[return-value]
        tuple(tuple(float(v) for v in row) for row in t_4x4),
        pose_rmse_px,
    )


def _project_image_uv_to_board_xyz_m(
    u: float,
    v: float,
    *,
    h_image_to_board: np.ndarray,
    height_above_board_m: float = 0.0,
    camera_T_board: tuple[tuple[float, ...], ...] | np.ndarray | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> tuple[float, float, float]:
    """Project pixel `(u, v)` onto a plane parallel to the chessboard at `height_above_board_m`.

    When 6-DOF `camera_T_board` and `intrinsics` are available, intersects the camera ray with
    `z_board = normal_sign * height_above_board_m` where `normal_sign` moves toward the camera,
    supporting both normal and left-handed printed sheets without parallax sign inversion.
    """
    if (
        camera_T_board is not None
        and intrinsics is not None
        and (abs(float(height_above_board_m)) > 0.0)
    ):
        t_cb = np.asarray(camera_T_board, dtype=float)
        r_cb = t_cb[:3, :3]
        p_cb = t_cb[:3, 3]
        cam_orig_b = -r_cb.T @ p_cb
        normal_sign = 1.0 if float(cam_orig_b[2]) >= 0.0 else -1.0
        z_b = normal_sign * float(height_above_board_m)
        k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=float)
        ray_cam = np.linalg.inv(k_mat) @ np.array([float(u), float(v), 1.0], dtype=float)
        ray_b = r_cb.T @ ray_cam
        if abs(float(ray_b[2])) > 1e-6:
            lam = (z_b - float(cam_orig_b[2])) / float(ray_b[2])
            if lam > 0.0:
                hit_b = cam_orig_b + lam * ray_b
                return float(hit_b[0]), float(hit_b[1]), float(z_b)
    pt_uv = np.array([[float(u), float(v)]], dtype=float)
    pt_b_m = project_points_2d(h_image_to_board, pt_uv)[0]
    return float(pt_b_m[0]), float(pt_b_m[1]), 0.0


def localize_apriltag_32_chessboard(
    image: np.ndarray,
    layout: AprilTag32ChessboardLayout,
    *,
    intrinsics: CameraIntrinsics | None = None,
    undistort_processor: CameraUndistortionProcessor | None = None,
    timestamp_s: float = 0.0,
    now_s: float | None = None,
    max_age_s: float = 1.0,
    frame_index: int = 0,
    min_detected_board_tags: int = 4,
    require_all_32: bool = False,
    require_both_rank_bands: bool = True,
    max_orientation_deviation_deg: float = 20.0,
    max_reprojection_error_px: float = 3.5,
    max_reprojection_error_mm: float = 3.0,
    reject_unregistered_non_board_tags: bool = False,
    pre_detected_markers: tuple[DetectedMarker, ...] | list[DetectedMarker] | None = None,
    enable_homography_roi_recovery: bool = True,
) -> AprilTag32BoardObservation:
    """Decode, validate, and localize the 32-AprilTag chessboard (tag36h11 IDs 0..31).

    Performs:
      1. Stale observation check (`now_s - timestamp_s <= max_age_s`).
      2. Optional real-time lens undistortion via `CameraUndistortionProcessor`.
      3. OpenCV `tag36h11` detection, family verification, and codebook validation.
      4. Duplicate tag ID rejection and missing tag ID reporting.
      5. Strict separation of printed board-square tags (`0..31`) from piece markers (`>= 32`).
      6. Homography-guided square-ROI perspective rectification for missing board tags.
      7. Orientation consistency verification across detected board tags (supporting uniform
         or opposing-player 180-deg rank-band layouts while rejecting rotated outliers).
      8. Planar homography (`H_board_to_image`, `H_image_to_board`) and 6-DOF board pose
         (`rvec`, `tvec`, `camera_T_board` via `cv2.solvePnP`) using calibrated intrinsics and
         measured physical dimensions.
      9. Reprojection/residual validation in both pixels and millimetres.
    """
    if not math.isfinite(float(timestamp_s)):
        raise SafetyFault("Invalid non-finite observation timestamp_s")
    if now_s is not None:
        age = float(now_s) - float(timestamp_s)
        if age < -1e-6 or age > float(max_age_s):
            raise SafetyFault(
                f"Stale or out-of-order AprilTag board observation: age={age:.4f}s exceeds max_age_s={max_age_s:.4f}s"
            )

    work_img = np.asarray(image)
    undist_applied = False
    if undistort_processor is not None:
        work_img = undistort_processor.undistort_frame(work_img)
        undist_applied = True
        if intrinsics is None:
            intrinsics = undistort_processor.intrinsics
    elif intrinsics is not None:
        intrinsics.validate_frame_resolution(work_img)

    if pre_detected_markers is not None:
        markers = tuple(pre_detected_markers)
    else:
        markers = detect_apriltag_36h11_markers(work_img)

    # Validate marker family, codebook membership, and check for duplicate IDs
    seen_ids: set[int] = set()
    board_markers: list[DetectedMarker] = []
    anchor_tag_ids_found: list[int] = []
    other_tag_ids: list[int] = []
    assert layout.tag_to_square is not None

    for m in markers:
        if m.family != layout.marker_family:
            raise SafetyFault(
                f"Invalid AprilTag family {m.family!r} on marker {m.marker_id}: expected {layout.marker_family!r}"
            )
        if int(m.marker_id) not in APRILTAG_36H11_PATTERNS:
            raise SafetyFault(
                f"Decoded marker ID {m.marker_id} is not a legitimate verified tag36h11 identity"
            )
        mid = int(m.marker_id)
        if mid in seen_ids:
            raise SafetyFault(
                f"Duplicate AprilTag tag36h11 marker ID {mid} detected on chessboard"
            )
        seen_ids.add(mid)

        if mid in layout.tag_to_square:
            board_markers.append(m)
        elif mid in layout.external_anchor_tag_ids:
            anchor_tag_ids_found.append(mid)
        else:
            if (
                reject_unregistered_non_board_tags
                and mid not in layout.movable_piece_tag_ids
            ):
                raise SafetyFault(
                    f"Unrecognized non-board AprilTag ID {mid} detected during board localization "
                    "(not in board tags 0..31, external anchors, or registered movable_piece_tag_ids)"
                )
            other_tag_ids.append(mid)

    board_markers.sort(key=lambda x: x.marker_id)
    detected_ids = tuple(m.marker_id for m in board_markers)
    missing_ids = tuple(sorted(set(APRILTAG_32_BOARD_TAG_IDS) - set(detected_ids)))

    roi_recovered_ids: list[int] = []
    out_of_frame_squares: list[str] = []
    in_frame_unrecovered_squares: list[str] = []

    if (
        enable_homography_roi_recovery
        and pre_detected_markers is None
        and len(board_markers) >= 4
        and len(missing_ids) > 0
    ):
        gray_for_roi = (
            work_img[:, :, :3].mean(axis=2)
            if work_img.ndim == 3
            else work_img.astype(float)
        )
        rec_markers, rec_ids, oof_sq, inf_sq = _recover_missing_board_tags_via_homography(
            gray_for_roi,
            layout,
            board_markers,
            missing_ids,
        )
        out_of_frame_squares = oof_sq
        in_frame_unrecovered_squares = inf_sq
        if rec_markers:
            board_markers.extend(rec_markers)
            board_markers.sort(key=lambda x: x.marker_id)
            roi_recovered_ids = sorted(rec_ids)
            detected_ids = tuple(m.marker_id for m in board_markers)
            missing_ids = tuple(sorted(set(APRILTAG_32_BOARD_TAG_IDS) - set(detected_ids)))

    if require_all_32 and len(missing_ids) > 0:
        raise SafetyFault(
            f"Missing required printed AprilTag board marker(s) (require_all_32=True): missing IDs {list(missing_ids)}"
        )
    if len(board_markers) < max(4, int(min_detected_board_tags)):
        raise SafetyFault(
            f"Insufficient printed AprilTag board markers detected: {len(board_markers)} < required {max(4, int(min_detected_board_tags))} "
            f"(missing={list(missing_ids)})"
        )

    # Verify rank-band coverage and 2D non-collinearity
    sq_by_id: dict[int, str] = {}
    id_by_sq: dict[str, int] = {}
    centers_uv: dict[int, tuple[float, float]] = {}
    orients_deg: dict[int, float] = {}
    confidences_by_id: dict[int, float] = {}
    lower_band_angles: list[float] = []
    upper_band_angles: list[float] = []
    lower_band_count = 0
    upper_band_count = 0

    for m in board_markers:
        sq = layout.tag_to_square[m.marker_id]
        sq_by_id[m.marker_id] = sq
        id_by_sq[sq] = m.marker_id
        centers_uv[m.marker_id] = (float(m.center_uv[0]), float(m.center_uv[1]))
        orients_deg[m.marker_id] = float(m.orientation_deg)
        confidences_by_id[m.marker_id] = float(getattr(m, "confidence", 1.0))
        if sq[1] in ("1", "2"):
            lower_band_count += 1
            lower_band_angles.append(float(m.orientation_deg))
        elif sq[1] in ("7", "8"):
            upper_band_count += 1
            upper_band_angles.append(float(m.orientation_deg))

    if require_both_rank_bands and (lower_band_count == 0 or upper_band_count == 0):
        diag_parts: list[str] = []
        if out_of_frame_squares:
            diag_parts.append(
                f"projected_outside_camera_fov={out_of_frame_squares[:6]}"
                + (f"(+{len(out_of_frame_squares)-6} more)" if len(out_of_frame_squares) > 6 else "")
            )
        if in_frame_unrecovered_squares:
            diag_parts.append(
                f"in_frame_undecoded={in_frame_unrecovered_squares[:6]}"
                + (f"(+{len(in_frame_unrecovered_squares)-6} more)" if len(in_frame_unrecovered_squares) > 6 else "")
            )
        diag_suffix = f" [{'; '.join(diag_parts)}]" if diag_parts else ""
        raise SafetyFault(
            f"Ambiguous single-band board observation: lower_ranks(1..2)={lower_band_count}, "
            f"upper_ranks(7..8)={upper_band_count}; tags from both rank bands are required{diag_suffix}"
        )

    # Verify orientation consistency across all detected printed board tags.
    # Supports:
    #   (a) Uniform board orientation (all tags 0..31 printed with identical orientation), and
    #   (b) Opposing-player symmetric rank bands (ranks 7..8 rotated 180 deg relative to ranks 1..2
    #       when both bands have >= 2 consistent tags), while rejecting any individual rotated outlier tag.
    all_angles = list(orients_deg.values())
    circ_mean_deg, res_len_all, max_orient_dev = _circular_angle_stats_deg(all_angles)

    if (
         (res_len_all < 0.2 or max_orient_dev > float(max_orientation_deviation_deg))
        and len(lower_band_angles) >= 2
        and len(upper_band_angles) >= 2
    ):
        mean_low, res_low, dev_low = _circular_angle_stats_deg(lower_band_angles)
        mean_up, res_up, dev_up = _circular_angle_stats_deg(upper_band_angles)
        band_delta = abs(((mean_up - mean_low + 180.0) % 360.0) - 180.0)
        # Opposing-player layout has ~180 deg offset between lower_ranks(1..2) and upper_ranks(7..8)
        if (
            res_low >= 0.8
            and res_up >= 0.8
            and abs(band_delta - 180.0) <= float(max_orientation_deviation_deg)
            and max(dev_low, dev_up) <= float(max_orientation_deviation_deg)
        ):
            normalized_angles = lower_band_angles + [
                (a + 180.0) % 360.0 for a in upper_band_angles
            ]
            circ_mean_deg, res_len_all, max_orient_dev = _circular_angle_stats_deg(
                normalized_angles
            )

    if res_len_all < 0.2:
        raise SafetyFault(
            "Inconsistent AprilTag orientations on chessboard: circular mean resultant length < 0.2"
        )
    if max_orient_dev > float(max_orientation_deviation_deg):
        raise SafetyFault(
            f"AprilTag orientation verification failed: max deviation {max_orient_dev:.2f} deg "
            f"exceeds limit {max_orientation_deviation_deg:.2f} deg"
        )

    # Estimate planar homographies between board (x_m, y_m) and image (u, v)
    src_board_xy = np.array(
        [layout.tag_center_board_xyz_m(m.marker_id)[:2] for m in board_markers],
        dtype=float,
    )
    dst_image_uv = np.array(
        [[m.center_uv[0], m.center_uv[1]] for m in board_markers],
        dtype=float,
    )
    centered_xy = src_board_xy - src_board_xy.mean(axis=0)
    if np.linalg.matrix_rank(centered_xy) < 2:
        raise SafetyFault("Degenerate collinear AprilTag board positions; cannot solve homography")

    h_board_to_img = estimate_homography(src_board_xy, dst_image_uv)
    h_img_to_board = estimate_homography(dst_image_uv, src_board_xy)

    proj_uv = project_points_2d(h_board_to_img, src_board_xy)
    reproj_board_xy = project_points_2d(h_img_to_board, dst_image_uv)
    err_px_arr = np.linalg.norm(proj_uv - dst_image_uv, axis=1)
    err_m_arr = np.linalg.norm(reproj_board_xy - src_board_xy, axis=1)

    rmse_px = float(math.sqrt(float(np.mean(err_px_arr ** 2))))
    max_err_px = float(err_px_arr.max())
    max_err_m = float(err_m_arr.max())
    max_err_mm = max_err_m * 1000.0

    if max_err_px > float(max_reprojection_error_px):
        raise SafetyFault(
            f"AprilTag 32-board pixel reprojection error {max_err_px:.3f} px exceeds limit {max_reprojection_error_px:.3f} px"
        )
    if max_err_mm > float(max_reprojection_error_mm):
        raise SafetyFault(
            f"AprilTag 32-board metric residual {max_err_mm:.3f} mm exceeds limit {max_reprojection_error_mm:.3f} mm"
        )

    per_tag_px = {
        m.marker_id: float(err_px_arr[i]) for i, m in enumerate(board_markers)
    }
    per_tag_mm = {
        m.marker_id: float(err_m_arr[i] * 1000.0) for i, m in enumerate(board_markers)
    }
    tag_board_pos_mm = {
        m.marker_id: (
            float(reproj_board_xy[i, 0] * 1000.0),
            float(reproj_board_xy[i, 1] * 1000.0),
        )
        for i, m in enumerate(board_markers)
    }

    localization = BoardLocalization(
        marker_centers_uv={
            layout.tag_to_square[m.marker_id]: (float(m.center_uv[0]), float(m.center_uv[1]))
            for m in board_markers
        },
        h_board_to_image=h_board_to_img,
        h_image_to_board=h_img_to_board,
        max_reprojection_error_m=max_err_m,
    )

    # Project all 64 squares (including the 32 untagged middle squares on ranks 3..6)
    bg = layout.board_geometry
    all_64_uv: dict[str, tuple[float, float]] = {}
    for f in "abcdefgh":
        for r in "12345678":
            sq = f"{f}{r}"
            all_64_uv[sq] = square_to_image_uv(localization, bg, sq)

    # Solve 6-DOF board pose (camera_T_board) via cv2.solvePnP when calibrated intrinsics are provided
    pose_rvec: tuple[float, float, float] | None = None
    pose_tvec: tuple[float, float, float] | None = None
    cam_t_board_tuple: tuple[tuple[float, ...], ...] | None = None
    pose_rmse_px: float | None = None

    if intrinsics is not None and cv2 is not None and hasattr(cv2, "solvePnP"):
        obj_3d_list: list[np.ndarray] = []
        img_2d_list: list[np.ndarray] = []
        for m in board_markers:
            cx, cy, cz = layout.tag_center_board_xyz_m(m.marker_id)
            obj_3d_list.append(np.array([[cx, cy, cz]], dtype=np.float64))
            img_2d_list.append(
                np.array([[m.center_uv[0], m.center_uv[1]]], dtype=np.float64)
            )
        pose_rvec, pose_tvec, cam_t_board_tuple, pose_rmse_px = _solve_board_pose_pnp(
            np.vstack(obj_3d_list),
            np.vstack(img_2d_list),
            intrinsics,
            undistortion_applied=undist_applied,
            max_reprojection_error_px=max_reprojection_error_px,
        )

    return AprilTag32BoardObservation(
        timestamp_s=float(timestamp_s),
        frame_index=int(frame_index),
        marker_family=layout.marker_family,
        stage="board_localization_only",
        expected_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
        detected_board_tag_ids=detected_ids,
        missing_board_tag_ids=missing_ids,
        non_board_piece_or_other_tag_ids=tuple(sorted(other_tag_ids)),
        square_by_tag_id=sq_by_id,
        tag_id_by_square=id_by_sq,
        tag_centers_uv=centers_uv,
        tag_orientations_deg=orients_deg,
        circular_mean_orientation_deg=circ_mean_deg,
        max_orientation_deviation_deg=max_orient_dev,
        orientation_verified=True,
        localization=localization,
        reprojection_rmse_px=rmse_px,
        max_reprojection_error_px=max_err_px,
        per_tag_reprojection_error_px=per_tag_px,
        per_tag_reprojection_error_mm=per_tag_mm,
        all_64_squares_uv=all_64_uv,
        undistortion_applied=undist_applied,
        pose_rvec_rad=pose_rvec,
        pose_tvec_m=pose_tvec,
        camera_T_board=cam_t_board_tuple,
        pose_reprojection_rmse_px=pose_rmse_px,
        detected_markers=tuple(board_markers),
        tag_board_positions_mm=tag_board_pos_mm,
        tag_confidences=confidences_by_id,
        lower_rank_band_tag_count=lower_band_count,
        upper_rank_band_tag_count=upper_band_count,
        roi_recovered_tag_ids=tuple(roi_recovered_ids),
        detected_external_anchor_tag_ids=tuple(sorted(anchor_tag_ids_found)),
    )


def draw_apriltag_32_board_overlay(
    image: np.ndarray,
    observation: AprilTag32BoardObservation,
) -> np.ndarray:
    """Draw annotated evidence image for 32-AprilTag or plain-board external-anchor localization."""
    canvas = _ensure_bgr_uint8(image)
    if cv2 is None:
        return canvas

    is_anchor_mode = observation.stage == "external_anchor_fallback"
    if is_anchor_mode and observation.all_64_squares_uv:
        # Draw full 8x8 chessboard perimeter and grid lines plus a..h / 1..8 labels
        a1_uv = observation.all_64_squares_uv.get("a1")
        h1_uv = observation.all_64_squares_uv.get("h1")
        if a1_uv is not None and h1_uv is not None:
            pts_chk = project_points_2d(
                observation.localization.h_image_to_board,
                np.array([a1_uv, h1_uv], dtype=float),
            )
            sq_m_est = float(np.linalg.norm(pts_chk[1] - pts_chk[0]) / 7.0)
            if math.isfinite(sq_m_est) and sq_m_est > 1e-4:
                half_b = 4.0 * sq_m_est
                h_b2i = observation.localization.h_board_to_image
                grid_seg_pts: list[list[float]] = []
                for k in range(-4, 5):
                    c_m = float(k) * sq_m_est
                    grid_seg_pts.extend(
                        [
                            [-half_b, c_m],
                            [half_b, c_m],
                            [c_m, -half_b],
                            [c_m, half_b],
                        ]
                    )
                grid_uv = project_points_2d(h_b2i, np.array(grid_seg_pts, dtype=float))
                for idx in range(0, len(grid_uv), 2):
                    p0 = (int(round(grid_uv[idx][0])), int(round(grid_uv[idx][1])))
                    p1 = (int(round(grid_uv[idx + 1][0])), int(round(grid_uv[idx + 1][1])))
                    is_outer = idx in (0, 2, 32, 34)
                    cv2.line(
                        canvas,
                        p0,
                        p1,
                        (0, 255, 255) if is_outer else (0, 170, 110),
                        2 if is_outer else 1,
                    )

        for sq, (u, v) in observation.all_64_squares_uv.items():
            pt = (int(round(u)), int(round(v)))
            cv2.circle(canvas, pt, 3, (0, 220, 0), -1)
            show_label = (
                sq in ("a1", "h1", "a8", "h8", "e2", "e4")
                or sq[1] == "1"
                or sq[0] == "a"
            )
            if show_label:
                lbl = sq if sq in ("a1", "h1", "a8", "h8", "e2", "e4") else (sq[0] if sq[1] == "1" else sq[1])
                lbl_color = (0, 255, 255) if sq in ("e2", "e4") else (180, 255, 180)
                cv2.putText(
                    canvas,
                    lbl,
                    (pt[0] + 4, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44 if sq in ("a1", "h1", "a8", "h8", "e2", "e4") else 0.36,
                    lbl_color,
                    1,
                )
    else:
        # Draw projected centers for all 64 squares (green for tagged ranks 1-2/7-8, cyan for middle ranks 3-6)
        for sq, (u, v) in observation.all_64_squares_uv.items():
            pt = (int(round(u)), int(round(v)))
            is_tagged_rank = sq[1] in ("1", "2", "7", "8")
            color = (0, 220, 0) if is_tagged_rank else (255, 200, 0)
            cv2.circle(canvas, pt, 4, color, -1)
            if sq in ("a1", "h1", "a8", "h8", "e4", "d4"):
                cv2.putText(
                    canvas,
                    sq,
                    (pt[0] + 5, pt[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                )

    # Draw each detected AprilTag quad and ID -> square label
    for m in observation.detected_markers:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in m.corners_uv], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 120), thickness=2)
        cx, cy = int(round(m.center_uv[0])), int(round(m.center_uv[1]))
        sq = observation.square_by_tag_id.get(m.marker_id, f"A{m.marker_id}" if is_anchor_mode else "?")
        lbl_txt = sq if is_anchor_mode else f"{m.marker_id}:{sq}"
        cv2.putText(
            canvas,
            lbl_txt,
            (cx - 18, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (50, 255, 255),
            1,
        )

    if is_anchor_mode:
        banner = (
            f"Plain 8x8 + Anchors {list(observation.detected_external_anchor_tag_ids)}: "
            f"{len(observation.detected_external_anchor_tag_ids)} active | RMSE={observation.reprojection_rmse_px:.2f}px"
        )
    else:
        banner = (
            f"AprilTag-32 Board: {len(observation.detected_board_tag_ids)}/32 tags | "
            f"RMSE={observation.reprojection_rmse_px:.2f}px | "
            f"Max={observation.localization.max_reprojection_error_m * 1000.0:.2f}mm"
        )
    cv2.putText(
        canvas, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2
    )
    return canvas


def render_synthetic_apriltag_32_chessboard(
    layout: AprilTag32ChessboardLayout,
    *,
    image_size_px: int = 720,
    square_px: int = 64,
    tag_cell_px: int = 5,
    omit_tag_ids: set[int] | tuple[int, ...] = (),
    rotate_tag_90_ids: set[int] | tuple[int, ...] = (),
    rotate_tag_180_ids: set[int] | tuple[int, ...] = (),
    inject_duplicate_tag: tuple[int, float, float] | None = None,
    extra_non_board_tags: list[tuple[int, float, float]] | None = None,
    piece_tags_by_square: dict[str, int] | None = None,
    piece_tags_board_xy_mm: list[tuple[int, float, float]] | None = None,
    upper_ranks_contrast_scale: float = 1.0,
    draw_inner_tag_border_box_ids: set[int] | tuple[int, ...] = (),
) -> np.ndarray:
    """Render a deterministic synthetic image of the 32-AprilTag chessboard (ranks 1-2 & 7-8 tagged, ranks 3-6 plain)."""
    board = layout.board_geometry
    img = np.full((image_size_px, image_size_px), 245.0, dtype=float)
    px_per_m = square_px / board.square_size
    center_px = image_size_px / 2.0
    omitted = set(int(x) for x in omit_tag_ids)
    rotated_90 = set(int(x) for x in rotate_tag_90_ids)
    rotated_180 = set(int(x) for x in rotate_tag_180_ids)
    boxed_ids = set(int(x) for x in draw_inner_tag_border_box_ids)

    def board_xy_to_uv(x_m: float, y_m: float) -> tuple[float, float]:
        return center_px + x_m * px_per_m, center_px - y_m * px_per_m

    # Render all 64 alternating chessboard squares
    for f_idx, f in enumerate("abcdefgh"):
        for r_idx, r in enumerate("12345678"):
            sq = f"{f}{r}"
            bx, by, _ = square_position(sq, board)
            u, v = board_xy_to_uv(bx, by)
            c0 = int(round(u - square_px / 2.0))
            r0 = int(round(v - square_px / 2.0))
            val = 232.0 if (f_idx + r_idx) % 2 == 1 else 190.0
            img[r0 : r0 + square_px, c0 : c0 + square_px] = val

    marker_size_px = 8 * tag_cell_px
    quiet_px = tag_cell_px
    assert layout.tag_to_square is not None

    def _stamp(tid: int, u: float, v: float, rot_k: int = 0, draw_outer_box: bool = False) -> None:
        tag_img = render_apriltag_36h11(tid, cell_px=tag_cell_px)
        if rot_k:
            tag_img = np.rot90(tag_img, -rot_k)
        c0 = int(round(u - marker_size_px / 2.0))
        r0 = int(round(v - marker_size_px / 2.0))
        q0_r = max(0, r0 - quiet_px)
        q1_r = min(image_size_px, r0 + marker_size_px + quiet_px)
        q0_c = max(0, c0 - quiet_px)
        q1_c = min(image_size_px, c0 + marker_size_px + quiet_px)
        if draw_outer_box:
            b0_r = max(0, q0_r - 2)
            b1_r = min(image_size_px, q1_r + 2)
            b0_c = max(0, q0_c - 2)
            b1_c = min(image_size_px, q1_c + 2)
            img[b0_r:b1_r, b0_c:b1_c] = 20.0
        img[q0_r:q1_r, q0_c:q1_c] = 255.0
        r_end = min(image_size_px, r0 + marker_size_px)
        c_end = min(image_size_px, c0 + marker_size_px)
        if r0 >= 0 and c0 >= 0 and r_end > r0 and c_end > c0:
            img[r0:r_end, c0:c_end] = tag_img[: r_end - r0, : c_end - c0]

    for tid, sq in sorted(layout.tag_to_square.items()):
        if tid in omitted:
            continue
        if piece_tags_by_square and sq in piece_tags_by_square:
            # Square is occupied/occluded by a chess piece marker
            continue
        bx, by, _ = square_position(sq, board)
        u, v = board_xy_to_uv(bx, by)
        rot_k = 1 if tid in rotated_90 else (2 if tid in rotated_180 else 0)
        _stamp(tid, u, v, rot_k=rot_k, draw_outer_box=(tid in boxed_ids))

    if abs(float(upper_ranks_contrast_scale) - 1.0) > 1e-6:
        # Apply simulated illumination / contrast attenuation across upper ranks (7..8)
        _, y_r6, _ = square_position("a6", board)
        _, v_split = board_xy_to_uv(0.0, y_r6)
        v_end = max(1, int(round(v_split)))
        upper_slice = img[:v_end, :]
        img[:v_end, :] = np.clip(128.0 + (upper_slice - 128.0) * float(upper_ranks_contrast_scale), 0.0, 255.0)

    if piece_tags_by_square:
        for sq, ptid in sorted(piece_tags_by_square.items()):
            bx, by, _ = square_position(sq, board)
            u, v = board_xy_to_uv(bx, by)
            _stamp(int(ptid), u, v)

    if piece_tags_board_xy_mm:
        for ptid, x_mm, y_mm in piece_tags_board_xy_mm:
            u, v = board_xy_to_uv(float(x_mm) / 1000.0, float(y_mm) / 1000.0)
            _stamp(int(ptid), u, v)

    if inject_duplicate_tag is not None:
        dup_id, du, dv = inject_duplicate_tag
        _stamp(int(dup_id), float(du), float(dv))

    for extra_id, eu, ev in extra_non_board_tags or ():
        _stamp(int(extra_id), float(eu), float(ev))

    return img


# =============================================================================
# Phase 2: Real-Time 32-AprilTag Board and Movable Chess Piece Tracking
# =============================================================================


@dataclass(frozen=True)
class AprilTag32PieceSpec:
    """Metadata for a single movable chess piece AprilTag marker (strictly ID >= 32)."""

    tag_id: int
    piece_symbol: str  # 'P','N','B','R','Q','K' (white) or 'p','n','b','r','q','k' (black)
    starting_square: str
    tag_height_mm: float = 0.0
    allow_board_tag_ids: bool = False

    def __post_init__(self):
        tid = int(self.tag_id)
        if not bool(self.allow_board_tag_ids) and tid in APRILTAG_32_BOARD_TAG_IDS:
            raise SafetyFault(
                f"Movable piece tag ID {tid} conflicts with stationary board square tag IDs 0..31"
            )
        if tid not in APRILTAG_36H11_PATTERNS:
            raise SafetyFault(
                f"Movable piece tag ID {tid} is not a valid tag36h11 marker code"
            )
        if self.piece_symbol not in ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"):
            raise SafetyFault(f"Invalid chess piece symbol {self.piece_symbol!r}")
        if (
            len(self.starting_square) != 2
            or self.starting_square[0] not in "abcdefgh"
            or self.starting_square[1] not in "12345678"
        ):
            raise SafetyFault(f"Invalid starting chess square {self.starting_square!r}")
        if not math.isfinite(float(self.tag_height_mm)) or float(self.tag_height_mm) < 0.0:
            raise SafetyFault(f"Invalid piece tag_height_mm {self.tag_height_mm!r}")

    @property
    def color(self) -> str:
        return "white" if self.piece_symbol.isupper() else "black"

    def to_dict(self) -> dict:
        return {
            "tag_id": int(self.tag_id),
            "piece_symbol": self.piece_symbol,
            "color": self.color,
            "starting_square": self.starting_square,
            "tag_height_mm": round(float(self.tag_height_mm), 3),
        }


@dataclass(frozen=True)
class AprilTag32PieceRegistry:
    """Registry of movable AprilTag IDs (>= 32) attached to chess pieces, strictly disjoint from board IDs 0..31."""

    pieces_by_tag_id: dict[int, AprilTag32PieceSpec]

    def __post_init__(self):
        seen_tags: set[int] = set()
        seen_start_squares: set[str] = set()
        clean: dict[int, AprilTag32PieceSpec] = {}
        for tid, spec in (self.pieces_by_tag_id or {}).items():
            if int(tid) != int(spec.tag_id):
                raise SafetyFault(
                    f"Piece registry key {tid} does not match spec.tag_id {spec.tag_id}"
                )
            if not bool(spec.allow_board_tag_ids) and spec.tag_id in APRILTAG_32_BOARD_TAG_IDS:
                raise SafetyFault(
                    f"Piece registry tag ID {spec.tag_id} conflicts with board tag IDs 0..31"
                )
            if spec.tag_id in seen_tags:
                raise SafetyFault(f"Duplicate piece tag ID {spec.tag_id} in registry")
            if spec.starting_square in seen_start_squares:
                raise SafetyFault(
                    f"Duplicate starting_square {spec.starting_square} in piece registry"
                )
            seen_tags.add(spec.tag_id)
            seen_start_squares.add(spec.starting_square)
            clean[int(spec.tag_id)] = spec
        object.__setattr__(self, "pieces_by_tag_id", clean)

    @property
    def tag_ids(self) -> frozenset[int]:
        return frozenset(self.pieces_by_tag_id.keys())

    @classmethod
    def single_piece(
        cls,
        *,
        tag_id: int,
        piece_symbol: str = "P",
        starting_square: str = "e2",
        tag_height_mm: float = 0.0,
    ) -> "AprilTag32PieceRegistry":
        """Create a single-piece registry for isolated piece tracking tests (strictly ID >= 32)."""
        spec = AprilTag32PieceSpec(
            tag_id=int(tag_id),
            piece_symbol=str(piece_symbol),
            starting_square=str(starting_square),
            tag_height_mm=float(tag_height_mm),
        )
        return cls(pieces_by_tag_id={spec.tag_id: spec})

    def without_tag_ids(
        self, excluded_ids: frozenset[int] | set[int] | tuple[int, ...]
    ) -> "AprilTag32PieceRegistry":
        """Return a copy of this registry omitting reserved/external anchor tag IDs."""
        excl = {int(x) for x in excluded_ids}
        return AprilTag32PieceRegistry(
            pieces_by_tag_id={
                tid: spec
                for tid, spec in self.pieces_by_tag_id.items()
                if tid not in excl
            }
        )

    @classmethod
    def default_32_pieces(
        cls,
        *,
        default_tag_height_mm: float = 0.0,
        exclude_tag_ids: frozenset[int] | set[int] | tuple[int, ...] = (),
    ) -> "AprilTag32PieceRegistry":
        """Create the standard 32-piece registry on the reserved piece-tag block 100..131.

        White 100..115 (ranks 1..2), Black 116..131 (ranks 7..8). The block is disjoint from
        printed-board tags 0..31 and external anchors 40..43 (see `piece_identity.py`). A
        requested exclusion that overlaps the block is a hard SafetyFault: silently dropping
        pieces (the former 32..63 default lost a2..d2 under anchors 40..43) is not allowed.
        Note: this fixed square->ID layout is a convenience for synthetic tests; live play
        binds identities from the observed start position (`discover_piece_identities`).
        """
        excl = {int(x) for x in exclude_tag_ids}
        first_id = 100
        overlap = sorted(excl & set(range(first_id, first_id + 32)))
        if overlap:
            raise SafetyFault(
                f"Marker role conflict: excluded/reserved tag IDs {overlap} overlap the default "
                f"32-piece tag block {first_id}..{first_id + 31}"
            )
        back_rank_white = ["R", "N", "B", "Q", "K", "B", "N", "R"]
        back_rank_black = ["r", "n", "b", "q", "k", "b", "n", "r"]
        specs: dict[int, AprilTag32PieceSpec] = {}
        tid = first_id
        # White rank 1 (a1..h1): 100..107
        for f_idx, f in enumerate("abcdefgh"):
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol=back_rank_white[f_idx],
                starting_square=f"{f}1",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # White rank 2 (a2..h2): 108..115
        for f in "abcdefgh":
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol="P",
                starting_square=f"{f}2",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # Black rank 7 (a7..h7): 116..123
        for f in "abcdefgh":
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol="p",
                starting_square=f"{f}7",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # Black rank 8 (a8..h8): 124..131
        for f_idx, f in enumerate("abcdefgh"):
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol=back_rank_black[f_idx],
                starting_square=f"{f}8",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        return cls(pieces_by_tag_id=specs)

    @classmethod
    def from_dict(cls, data: dict) -> "AprilTag32PieceRegistry":
        raw_pieces = data.get("pieces") or data.get("pieces_by_tag_id") or {}
        specs: dict[int, AprilTag32PieceSpec] = {}
        if isinstance(raw_pieces, list):
            for item in raw_pieces:
                spec = AprilTag32PieceSpec(
                    tag_id=int(item["tag_id"]),
                    piece_symbol=str(item["piece_symbol"]),
                    starting_square=str(item["starting_square"]),
                    tag_height_mm=float(item.get("tag_height_mm", 0.0)),
                )
                specs[spec.tag_id] = spec
        elif isinstance(raw_pieces, dict):
            for k, item in raw_pieces.items():
                spec = AprilTag32PieceSpec(
                    tag_id=int(item.get("tag_id", k)),
                    piece_symbol=str(item["piece_symbol"]),
                    starting_square=str(item["starting_square"]),
                    tag_height_mm=float(item.get("tag_height_mm", 0.0)),
                )
                specs[spec.tag_id] = spec
        return cls(pieces_by_tag_id=specs)

    def to_dict(self) -> dict:
        return {
            "marker_role": "movable_chess_piece_tag",
            "piece_count": len(self.pieces_by_tag_id),
            "pieces": [
                spec.to_dict()
                for _, spec in sorted(self.pieces_by_tag_id.items())
            ],
        }


@dataclass(frozen=True)
class TrackedPieceObservation:
    """Single-frame calibrated observation of a movable chess piece AprilTag."""

    tag_id: int
    piece_symbol: str
    piece_color: str
    center_uv: tuple[float, float]
    board_xy_mm: tuple[float, float]
    square: str | None
    distance_to_square_center_mm: float
    confidence: float
    reprojection_error_px: float
    orientation_deg: float
    ambiguous_square: bool = False
    out_of_board: bool = False
    rejection_reason: str | None = None

    def to_dict(self) -> dict:
        out = {
            "tag_id": int(self.tag_id),
            "piece_symbol": self.piece_symbol,
            "piece_color": self.piece_color,
            "center_uv": [round(self.center_uv[0], 3), round(self.center_uv[1], 3)],
            "board_xy_mm": [round(self.board_xy_mm[0], 3), round(self.board_xy_mm[1], 3)],
            "square": self.square,
            "distance_to_square_center_mm": round(self.distance_to_square_center_mm, 3),
            "confidence": round(self.confidence, 4),
            "reprojection_error_px": round(self.reprojection_error_px, 4),
            "orientation_deg": round(self.orientation_deg, 2),
            "ambiguous_square": bool(self.ambiguous_square),
            "out_of_board": bool(self.out_of_board),
        }
        if self.rejection_reason is not None:
            out["rejection_reason"] = self.rejection_reason
        return out


@dataclass(frozen=True)
class PieceTrackState:
    """Multi-frame temporal state for a tracked chess piece marker."""

    tag_id: int
    piece_symbol: str
    piece_color: str
    status: str  # "STABLE" | "MOVING" | "OCCLUDED" | "CAPTURED"
    stable_square: str | None
    candidate_square: str | None
    last_board_xy_mm: tuple[float, float]
    last_center_uv: tuple[float, float]
    velocity_mm_s: float
    consecutive_stable_frames: int
    frames_since_seen: int
    last_seen_timestamp_s: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "tag_id": int(self.tag_id),
            "piece_symbol": self.piece_symbol,
            "piece_color": self.piece_color,
            "status": self.status,
            "stable_square": self.stable_square,
            "candidate_square": self.candidate_square,
            "last_board_xy_mm": [
                round(self.last_board_xy_mm[0], 3),
                round(self.last_board_xy_mm[1], 3),
            ],
            "last_center_uv": [
                round(self.last_center_uv[0], 3),
                round(self.last_center_uv[1], 3),
            ],
            "velocity_mm_s": round(self.velocity_mm_s, 3),
            "consecutive_stable_frames": int(self.consecutive_stable_frames),
            "frames_since_seen": int(self.frames_since_seen),
            "last_seen_timestamp_s": round(self.last_seen_timestamp_s, 6),
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True)
class DetectedChessTransition:
    """Reliable square-to-square piece transition (e.g., e2 -> e4) confirmed over consecutive stable frames."""

    uci: str
    from_square: str
    to_square: str
    piece_tag_id: int
    piece_symbol: str
    piece_color: str
    timestamp_s: float
    frame_index: int
    stable_frames_confirmed: int
    board_displacement_mm: float
    confidence: float
    captured_piece_tag_id: int | None = None
    captured_piece_symbol: str | None = None
    from_board_xy_mm: tuple[float, float] | None = None
    to_board_xy_mm: tuple[float, float] | None = None
    measured_displacement_mm: float | None = None
    from_center_uv: tuple[float, float] | None = None
    to_center_uv: tuple[float, float] | None = None
    pixel_displacement_px: float | None = None

    def to_dict(self) -> dict:
        out = {
            "event": "PIECE_MOVE_TRANSITION",
            "uci": self.uci,
            "from_square": self.from_square,
            "to_square": self.to_square,
            "piece_tag_id": int(self.piece_tag_id),
            "piece_symbol": self.piece_symbol,
            "piece_color": self.piece_color,
            "captured_piece_tag_id": (
                int(self.captured_piece_tag_id)
                if self.captured_piece_tag_id is not None
                else None
            ),
            "captured_piece_symbol": self.captured_piece_symbol,
            "timestamp_s": round(float(self.timestamp_s), 6),
            "frame_index": int(self.frame_index),
            "stable_frames_confirmed": int(self.stable_frames_confirmed),
            "board_displacement_mm": round(float(self.board_displacement_mm), 3),
            "confidence": round(float(self.confidence), 4),
        }
        if self.from_board_xy_mm is not None:
            out["from_board_xy_mm"] = [
                round(float(self.from_board_xy_mm[0]), 3),
                round(float(self.from_board_xy_mm[1]), 3),
            ]
        if self.to_board_xy_mm is not None:
            out["to_board_xy_mm"] = [
                round(float(self.to_board_xy_mm[0]), 3),
                round(float(self.to_board_xy_mm[1]), 3),
            ]
        if self.measured_displacement_mm is not None:
            out["measured_displacement_mm"] = round(float(self.measured_displacement_mm), 3)
            out["displacement_error_vs_nominal_mm"] = round(
                float(self.measured_displacement_mm) - float(self.board_displacement_mm),
                3,
            )
        if self.from_center_uv is not None:
            out["from_center_uv"] = [
                round(float(self.from_center_uv[0]), 3),
                round(float(self.from_center_uv[1]), 3),
            ]
        if self.to_center_uv is not None:
            out["to_center_uv"] = [
                round(float(self.to_center_uv[0]), 3),
                round(float(self.to_center_uv[1]), 3),
            ]
        if self.pixel_displacement_px is not None:
            out["pixel_displacement_px"] = round(float(self.pixel_displacement_px), 3)
        return out


@dataclass(frozen=True)
class AprilTag32BoardAndPieceFrameReport:
    """Complete frame observation report for the 32-AprilTag board and movable piece markers."""

    timestamp_s: float
    frame_index: int
    board_observation: AprilTag32BoardObservation
    piece_observations: tuple[TrackedPieceObservation, ...]
    piece_tracks: dict[int, PieceTrackState]
    stable_square_occupancy: dict[str, int]
    stable_square_pieces: dict[str, str]
    detected_transitions: tuple[DetectedChessTransition, ...]
    rejected_ambiguous_tag_ids: tuple[int, ...]
    using_cached_board_reference: bool = False
    board_localization_source: str = "board_tags_32"
    external_anchor_observations: tuple["ExternalAnchorMeasurement", ...] = ()

    def to_dict(self) -> dict:
        out = {
            "status": "APRILTAG_32_BOARD_AND_PIECE_FRAME",
            "timestamp_s": round(float(self.timestamp_s), 6),
            "frame_index": int(self.frame_index),
            "using_cached_board_reference": bool(self.using_cached_board_reference),
            "board_localization_source": self.board_localization_source,
            "board": self.board_observation.to_dict(),
            "piece_observation_count": len(self.piece_observations),
            "piece_observations": [p.to_dict() for p in self.piece_observations],
            "piece_tracks": {
                str(tid): tr.to_dict() for tid, tr in sorted(self.piece_tracks.items())
            },
            "stable_square_occupancy": {
                sq: int(tid) for sq, tid in sorted(self.stable_square_occupancy.items())
            },
            "stable_square_pieces": dict(sorted(self.stable_square_pieces.items())),
            "detected_transitions": [t.to_dict() for t in self.detected_transitions],
            "rejected_ambiguous_tag_ids": list(self.rejected_ambiguous_tag_ids),
        }
        if self.external_anchor_observations:
            out["external_anchor_observations"] = [
                a.to_dict() for a in self.external_anchor_observations
            ]
        return out

    def to_jsonl_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


class AprilTagBoardAndPieceTracker:
    """Real-time tracker for either the 32-AprilTag chessboard OR a plain 8x8 chessboard with external anchors.

    Enforces:
      - Strict mode separation between 32-tag printed chessboards (IDs 0..31) and plain 8x8 chessboards
        localized from 4 registered external anchors (e.g., IDs 40..43).
      - Rejection of missing, duplicate, unregistered, ambiguous-border, out-of-board, and unstable
        piece/board detections.
      - Calibrated piece position mapping in millimetres to chess squares (a1..h8) with 6-DOF height parallax
        compensation (`tag_height_mm`).
      - Multi-frame temporal filtering (`STABLE`, `MOVING`, `OCCLUDED`, `CAPTURED`) so transitions
        such as `e2 -> e4` are emitted only after `min_stable_frames` consistent observations.
    """

    def __init__(
        self,
        layout: AprilTag32ChessboardLayout,
        piece_registry: AprilTag32PieceRegistry | None = None,
        *,
        intrinsics: CameraIntrinsics | None = None,
        undistort_processor: CameraUndistortionProcessor | None = None,
        min_stable_frames: int = 3,
        movement_threshold_mm: float = 5.5,
        max_square_radius_ratio: float = 0.42,
        max_occlusion_frames: int = 300,
        max_frame_gap_s: float = 2.0,
        min_board_tags_during_play: int = 4,
        require_both_rank_bands: bool = True,
        external_anchor_tag_ids: frozenset[int] | set[int] | tuple[int, ...] = (),
        external_anchor_registration: "ExternalAnchorRegistration | None" = None,
        use_anchor_fallback: bool = True,
        board_localization_mode: str = "auto",
        max_piece_reprojection_error_px: float = 8.0,
        min_piece_confidence: float = 0.25,
        auto_detect_single_piece: bool = False,
        auto_piece_symbol: str = "P",
        auto_piece_starting_square: str = "e2",
        auto_piece_height_mm: float = 0.0,
    ) -> None:
        if board_localization_mode not in ("auto", "apriltag_32", "plain_external_anchors"):
            raise SafetyFault(
                f"Invalid board_localization_mode {board_localization_mode!r}: "
                "expected 'auto', 'apriltag_32', or 'plain_external_anchors'"
            )
        if max_piece_reprojection_error_px <= 0.0:
            raise SafetyFault("max_piece_reprojection_error_px must be > 0")
        if not (0.0 <= float(min_piece_confidence) <= 1.0):
            raise SafetyFault("min_piece_confidence must be in [0.0, 1.0]")

        anchor_ids = (
            frozenset(int(x) for x in (external_anchor_tag_ids or ()))
            | frozenset(layout.external_anchor_tag_ids)
            | (
                frozenset(external_anchor_registration.anchors_by_id.keys())
                if external_anchor_registration is not None
                else frozenset()
            )
        )
        self.external_anchor_tag_ids = anchor_ids
        self.external_anchor_registration = external_anchor_registration
        self.use_anchor_fallback = bool(use_anchor_fallback)
        self.board_localization_mode = str(board_localization_mode)
        if self.board_localization_mode == "auto":
            if (
                external_anchor_registration is not None
                and external_anchor_registration.provenance == "measured_plain_board_external_anchors"
            ):
                self._resolved_board_mode = "plain_external_anchors"
            else:
                self._resolved_board_mode = "apriltag_32"
        else:
            if (
                self.board_localization_mode == "plain_external_anchors"
                and external_anchor_registration is None
            ):
                raise SafetyFault(
                    "Plain-board external-anchor tracking requires external_anchor_registration"
                )
            self._resolved_board_mode = self.board_localization_mode

        self.auto_detect_single_piece = bool(auto_detect_single_piece)
        self.auto_piece_symbol = str(auto_piece_symbol)
        self.auto_piece_starting_square = str(auto_piece_starting_square)
        self.auto_piece_height_mm = float(auto_piece_height_mm)
        if self.auto_detect_single_piece and self._resolved_board_mode != "plain_external_anchors":
            raise SafetyFault(
                "auto_detect_single_piece is only supported in plain_external_anchors mode"
            )

        if piece_registry is not None:
            self.piece_registry = piece_registry
        elif self.auto_detect_single_piece:
            self.piece_registry = AprilTag32PieceRegistry(pieces_by_tag_id={})
        else:
            self.piece_registry = AprilTag32PieceRegistry.default_32_pieces(exclude_tag_ids=anchor_ids)
        overlap_anchor_piece = self.piece_registry.tag_ids & anchor_ids
        if overlap_anchor_piece:
            raise SafetyFault(
                f"Marker role conflict: external anchor tag IDs {sorted(overlap_anchor_piece)} "
                "cannot also be registered as movable piece tags"
            )
        # Ensure layout registers non-board movable piece and external anchor tag IDs
        merged_piece_ids = frozenset(
            (layout.movable_piece_tag_ids | self.piece_registry.tag_ids)
            - (set(APRILTAG_32_BOARD_TAG_IDS) if self.auto_detect_single_piece else set())
        )
        self.layout = AprilTag32ChessboardLayout(
            square_size_mm=layout.square_size_mm,
            tag_size_mm=layout.tag_size_mm,
            thickness_mm=layout.thickness_mm,
            tag_to_square=layout.tag_to_square,
            marker_family=layout.marker_family,
            movable_piece_tag_ids=merged_piece_ids,
            board_width_mm=layout.board_width_mm,
            external_anchor_tag_ids=anchor_ids,
        )
        self.intrinsics = intrinsics
        self.undistort_processor = undistort_processor
        self.min_stable_frames = max(1, int(min_stable_frames))
        self.movement_threshold_mm = float(movement_threshold_mm)
        self.max_square_radius_ratio = float(max_square_radius_ratio)
        self.max_occlusion_frames = max(1, int(max_occlusion_frames))
        self.max_frame_gap_s = float(max_frame_gap_s)
        self.min_board_tags_during_play = max(4, int(min_board_tags_during_play))
        self.require_both_rank_bands = bool(require_both_rank_bands)
        self.max_piece_reprojection_error_px = float(max_piece_reprojection_error_px)
        self.min_piece_confidence = float(min_piece_confidence)

        self._last_board_obs: AprilTag32BoardObservation | None = None
        self._last_timestamp_s: float | None = None
        self._frame_counter: int = 0
        self._tracks: dict[int, PieceTrackState] = {}
        self._transition_history: list[DetectedChessTransition] = []
        self._settled_xy_samples: dict[tuple[int, str], list[tuple[float, float]]] = {}
        self._candidate_xy_samples: dict[int, list[tuple[float, float]]] = {}
        self._settled_uv_samples: dict[tuple[int, str], list[tuple[float, float]]] = {}
        self._candidate_uv_samples: dict[int, list[tuple[float, float]]] = {}
        self._auto_detected_piece_tag_id: int | None = None
        self._observed_piece_tag_ids: set[int] = set()

    @property
    def resolved_board_mode(self) -> str:
        return self._resolved_board_mode

    @property
    def auto_detected_piece_tag_id(self) -> int | None:
        return self._auto_detected_piece_tag_id

    @property
    def detected_movable_piece_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._observed_piece_tag_ids))

    @property
    def transition_history(self) -> tuple[DetectedChessTransition, ...]:
        return tuple(self._transition_history)

    @property
    def tracks(self) -> dict[int, PieceTrackState]:
        return dict(self._tracks)

    def _classify_board_xy_m(
        self, x_m: float, y_m: float
    ) -> tuple[str | None, float, bool, bool]:
        """Classify `(x_m, y_m)` into `(square, dist_to_center_mm, is_ambiguous, out_of_board)`."""
        sq_m = self.layout.square_size_m
        half_board_m = 4.0 * sq_m
        col_f = x_m / sq_m + 3.5
        row_f = y_m / sq_m + 3.5
        col_idx = int(round(col_f))
        row_idx = int(round(row_f))
        is_out = (
            abs(float(x_m)) > half_board_m + 1e-6
            or abs(float(y_m)) > half_board_m + 1e-6
            or col_idx < 0
            or col_idx > 7
            or row_idx < 0
            or row_idx > 7
        )
        if is_out:
            clamped_cx_m = (max(0, min(7, col_idx)) - 3.5) * sq_m
            clamped_cy_m = (max(0, min(7, row_idx)) - 3.5) * sq_m
            dist_mm = math.hypot(x_m - clamped_cx_m, y_m - clamped_cy_m) * 1000.0
            return None, float(dist_mm), True, True
        sq = f"{'abcdefgh'[col_idx]}{row_idx + 1}"
        cx_m, cy_m, _ = square_position(sq, self.layout.board_geometry)
        dist_m = math.hypot(x_m - cx_m, y_m - cy_m)
        dist_mm = dist_m * 1000.0
        max_radius_m = self.max_square_radius_ratio * sq_m
        is_ambiguous = dist_m > max_radius_m
        return (None if is_ambiguous else sq), float(dist_mm), bool(is_ambiguous), False

    def _map_board_xy_m_to_square(
        self, x_m: float, y_m: float
    ) -> tuple[str | None, float, bool]:
        """Map board coordinates `(x_m, y_m)` to `(square, dist_to_center_mm, is_ambiguous)`."""
        sq, dist_mm, is_ambiguous, _ = self._classify_board_xy_m(x_m, y_m)
        return sq, dist_mm, is_ambiguous

    def _estimate_marker_reproj_error_px(
        self, marker: DetectedMarker, h_board_to_img: np.ndarray, h_img_to_board: np.ndarray
    ) -> float:
        """Compute round-trip homography consistency residual in pixels for a piece marker."""
        corners_uv = np.array(marker.corners_uv, dtype=float)
        corners_b = project_points_2d(h_img_to_board, corners_uv)
        reproj_uv = project_points_2d(h_board_to_img, corners_b)
        err = np.linalg.norm(reproj_uv - corners_uv, axis=1)
        return float(math.sqrt(float(np.mean(err ** 2))))

    def _localize_board_for_frame(
        self,
        work_img: np.ndarray,
        all_markers,
        *,
        timestamp_s: float,
        f_idx: int,
        reject_unregistered_tags: bool = True,
    ) -> tuple["AprilTag32BoardObservation", bool, str]:
        """Localize the board for one frame (printed tags, external anchors, or cached reference).

        Returns `(board_obs, using_cached_board, board_localization_source)`.
        """
        is_plain_mode = self._resolved_board_mode == "plain_external_anchors"
        using_cached_board = False
        if is_plain_mode:
            assert self.external_anchor_registration is not None
            board_localization_source = "external_anchors"
            try:
                board_obs = localize_board_from_external_anchors(
                    work_img,
                    self.external_anchor_registration,
                    intrinsics=self.intrinsics,
                    undistortion_applied=(self.undistort_processor is not None),
                    timestamp_s=timestamp_s,
                    frame_index=f_idx,
                    pre_detected_markers=all_markers,
                    board_layout=self.layout,
                )
                self._last_board_obs = board_obs
            except SafetyFault:
                if self._last_board_obs is None:
                    raise
                board_obs = self._last_board_obs
                using_cached_board = True
                board_localization_source = "cached_board_reference"
        else:
            board_localization_source = "board_tags_32"
            detected_board_count_in_markers = sum(
                1 for m in all_markers if int(m.marker_id) in APRILTAG_32_BOARD_TAG_IDS
            )
            try:
                board_obs = localize_apriltag_32_chessboard(
                    work_img,
                    self.layout,
                    intrinsics=self.intrinsics,
                    undistort_processor=None,  # already undistorted if processor present
                    timestamp_s=timestamp_s,
                    frame_index=f_idx,
                    min_detected_board_tags=self.min_board_tags_during_play,
                    require_both_rank_bands=self.require_both_rank_bands,
                    reject_unregistered_non_board_tags=reject_unregistered_tags,
                    pre_detected_markers=(
                        all_markers if detected_board_count_in_markers == 32 else None
                    ),
                )
                self._last_board_obs = board_obs
            except SafetyFault:
                board_obs = None
                if (
                    self.use_anchor_fallback
                    and self.external_anchor_registration is not None
                ):
                    try:
                        board_obs = localize_board_from_external_anchors(
                            work_img,
                            self.external_anchor_registration,
                            intrinsics=self.intrinsics,
                            undistortion_applied=(self.undistort_processor is not None),
                            timestamp_s=timestamp_s,
                            frame_index=f_idx,
                            pre_detected_markers=all_markers,
                            board_layout=self.layout,
                        )
                        self._last_board_obs = board_obs
                        board_localization_source = "external_anchors"
                    except SafetyFault:
                        board_obs = None
                if board_obs is None:
                    if self._last_board_obs is None:
                        raise
                    board_obs = self._last_board_obs
                    using_cached_board = True
                    board_localization_source = "cached_board_reference"

        return board_obs, using_cached_board, board_localization_source

    def process_frame(
        self,
        image: np.ndarray,
        *,
        timestamp_s: float,
        now_s: float | None = None,
        frame_index: int | None = None,
        reject_unregistered_tags: bool = True,
    ) -> AprilTag32BoardAndPieceFrameReport:
        """Process a camera frame, localize the board, update piece tracks, and detect reliable move transitions."""
        if not math.isfinite(float(timestamp_s)):
            raise SafetyFault("Invalid non-finite frame timestamp_s")
        if now_s is not None:
            age = float(now_s) - float(timestamp_s)
            if age < -1e-6 or age > self.max_frame_gap_s:
                raise SafetyFault(
                    f"Stale camera frame for board/piece tracking: age={age:.4f}s > {self.max_frame_gap_s:.4f}s"
                )
        if self._last_timestamp_s is not None:
            dt = float(timestamp_s) - float(self._last_timestamp_s)
            if dt < -1e-6:
                raise SafetyFault(
                    f"Out-of-order frame timestamp {timestamp_s:.4f}s < previous {self._last_timestamp_s:.4f}s"
                )
            if dt > self.max_frame_gap_s:
                # Reset consecutive stability counters after a stale temporal gap
                for tid, prev in list(self._tracks.items()):
                    self._tracks[tid] = PieceTrackState(
                        tag_id=prev.tag_id,
                        piece_symbol=prev.piece_symbol,
                        piece_color=prev.piece_color,
                        status=prev.status,
                        stable_square=prev.stable_square,
                        candidate_square=prev.candidate_square,
                        last_board_xy_mm=prev.last_board_xy_mm,
                        last_center_uv=prev.last_center_uv,
                        velocity_mm_s=0.0,
                        consecutive_stable_frames=0,
                        frames_since_seen=prev.frames_since_seen,
                        last_seen_timestamp_s=prev.last_seen_timestamp_s,
                        confidence=prev.confidence,
                    )
        else:
            dt = 0.0

        f_idx = self._frame_counter if frame_index is None else int(frame_index)
        self._frame_counter = f_idx + 1

        work_img = np.asarray(image)
        if self.undistort_processor is not None:
            work_img = self.undistort_processor.undistort_frame(work_img)
            if self.intrinsics is None:
                self.intrinsics = self.undistort_processor.intrinsics
        elif self.intrinsics is not None:
            self.intrinsics.validate_frame_resolution(work_img)

        all_markers = detect_apriltag_36h11_markers(work_img)
        is_plain_mode = self._resolved_board_mode == "plain_external_anchors"

        # Check for duplicate marker IDs in the same frame and enforce mode-specific tag allowlists
        seen_ids: set[int] = set()
        for m in all_markers:
            mid = int(m.marker_id)
            if mid in seen_ids:
                raise SafetyFault(
                    f"Duplicate AprilTag marker ID {mid} detected in tracking frame {f_idx}"
                )
            seen_ids.add(mid)
            if reject_unregistered_tags and not self.auto_detect_single_piece:
                if is_plain_mode:
                    if mid in APRILTAG_32_BOARD_TAG_IDS:
                        raise SafetyFault(
                            f"Unexpected 32-board AprilTag ID {mid} detected in plain-board "
                            "external-anchor mode"
                        )
                    if (
                        mid not in self.external_anchor_tag_ids
                        and mid not in self.piece_registry.tag_ids
                    ):
                        raise SafetyFault(
                            f"Unregistered AprilTag ID {mid} detected in plain-board tracking: "
                            f"expected external anchor ({sorted(self.external_anchor_tag_ids)}) "
                            f"or registered piece tag ({sorted(self.piece_registry.tag_ids)})"
                        )
                elif (
                    mid not in APRILTAG_32_BOARD_TAG_IDS
                    and mid not in self.external_anchor_tag_ids
                    and mid not in self.piece_registry.tag_ids
                ):
                    raise SafetyFault(
                        f"Unregistered AprilTag ID {mid} detected: neither a board tag (0..31), "
                        "an external anchor tag, nor a registered movable piece tag"
                    )

        if self.auto_detect_single_piece:
            movable_markers = [
                m for m in all_markers if int(m.marker_id) not in self.external_anchor_tag_ids
            ]
            for m in movable_markers:
                mid = int(m.marker_id)
                if mid not in APRILTAG_36H11_PATTERNS:
                    raise SafetyFault(
                        f"Detected AprilTag ID {mid} is not a valid tag36h11 code"
                    )
            if len(movable_markers) > 1:
                raise SafetyFault(
                    "Single movable piece expected in auto-detect mode, detected multiple non-anchor "
                    f"marker IDs {sorted(int(m.marker_id) for m in movable_markers)}"
                )
            if len(movable_markers) == 1:
                mid = int(movable_markers[0].marker_id)
                if (
                    self._auto_detected_piece_tag_id is not None
                    and mid != self._auto_detected_piece_tag_id
                ):
                    raise SafetyFault(
                        f"Unexpected movable piece marker ID {mid}: auto-detect mode already bound "
                        f"to single test piece ID {self._auto_detected_piece_tag_id}"
                    )
                if mid not in self.piece_registry.tag_ids:
                    new_spec = AprilTag32PieceSpec(
                        tag_id=mid,
                        piece_symbol=self.auto_piece_symbol,
                        starting_square=self.auto_piece_starting_square,
                        tag_height_mm=self.auto_piece_height_mm,
                        allow_board_tag_ids=True,
                    )
                    updated_pieces = dict(self.piece_registry.pieces_by_tag_id)
                    updated_pieces[mid] = new_spec
                    self.piece_registry = AprilTag32PieceRegistry(pieces_by_tag_id=updated_pieces)
                self._auto_detected_piece_tag_id = mid

        board_obs, using_cached_board, board_localization_source = self._localize_board_for_frame(
            work_img,
            all_markers,
            timestamp_s=timestamp_s,
            f_idx=f_idx,
            reject_unregistered_tags=reject_unregistered_tags,
        )

        ext_anchor_obs: tuple[ExternalAnchorMeasurement, ...] = ()
        if self.external_anchor_tag_ids:
            try:
                anchor_layout_for_meas = (
                    self.external_anchor_registration.layout
                    if self.external_anchor_registration is not None
                    else ExternalAnchorLayout(
                        anchor_tag_ids=tuple(sorted(self.external_anchor_tag_ids)),
                        tag_size_mm=24.0,
                    )
                )
                ext_anchor_obs = tuple(
                    detect_and_measure_external_anchors(
                        work_img,
                        board_obs,
                        anchor_layout_for_meas,
                        intrinsics=self.intrinsics,
                        pre_detected_markers=all_markers,
                        require_all_anchors=False,
                        max_tag_size_error_mm=6.0,
                    )
                )
            except SafetyFault:
                ext_anchor_obs = ()

        h_i2b = board_obs.localization.h_image_to_board
        h_b2i = board_obs.localization.h_board_to_image

        piece_obs_list: list[TrackedPieceObservation] = []
        rejected_ambiguous: list[int] = []
        observed_piece_map: dict[int, TrackedPieceObservation] = {}

        for m in all_markers:
            mid = int(m.marker_id)
            if mid in self.external_anchor_tag_ids:
                continue
            if not is_plain_mode and mid in APRILTAG_32_BOARD_TAG_IDS:
                continue
            if mid not in self.piece_registry.tag_ids:
                rejected_ambiguous.append(mid)
                continue

            spec = self.piece_registry.pieces_by_tag_id[mid]
            height_m = spec.tag_height_mm / 1000.0
            x_m, y_m, _ = _project_image_uv_to_board_xyz_m(
                m.center_uv[0],
                m.center_uv[1],
                h_image_to_board=h_i2b,
                height_above_board_m=height_m,
                camera_T_board=board_obs.camera_T_board,
                intrinsics=self.intrinsics,
            )

            # Evaluate piece quad geometry squareness in the piece plane to reject distorted/blurred tags
            corner_xy_m = [
                _project_image_uv_to_board_xyz_m(
                    cu,
                    cv_pt,
                    h_image_to_board=h_i2b,
                    height_above_board_m=height_m,
                    camera_T_board=board_obs.camera_T_board,
                    intrinsics=self.intrinsics,
                )[:2]
                for cu, cv_pt in m.corners_uv
            ]
            side_lengths_m = [
                math.hypot(
                    corner_xy_m[(i + 1) % 4][0] - corner_xy_m[i][0],
                    corner_xy_m[(i + 1) % 4][1] - corner_xy_m[i][1],
                )
                for i in range(4)
            ]
            max_side_m = max(side_lengths_m) if side_lengths_m else 0.0
            min_side_m = min(side_lengths_m) if side_lengths_m else 0.0
            quad_squareness = (min_side_m / max_side_m) if max_side_m > 1e-9 else 0.0

            x_mm, y_mm = x_m * 1000.0, y_m * 1000.0
            sq, dist_mm, is_ambig, is_out = self._classify_board_xy_m(x_m, y_m)
            reproj_px = self._estimate_marker_reproj_error_px(m, h_b2i, h_i2b)
            conf = float(getattr(m, "confidence", 1.0))

            rejection_reason: str | None = None
            if is_out:
                rejection_reason = "out_of_board"
            elif is_ambig or sq is None:
                rejection_reason = "ambiguous_square_border"
            elif not math.isfinite(reproj_px) or reproj_px > self.max_piece_reprojection_error_px:
                rejection_reason = "unstable_high_reprojection_error"
            elif not math.isfinite(conf) or conf < self.min_piece_confidence:
                rejection_reason = "unstable_low_confidence"
            elif quad_squareness < 0.45:
                rejection_reason = "unstable_distorted_marker"

            eff_ambig = bool(is_ambig or rejection_reason is not None)
            eff_sq = None if eff_ambig else sq
            if eff_ambig:
                rejected_ambiguous.append(mid)

            p_obs = TrackedPieceObservation(
                tag_id=mid,
                piece_symbol=spec.piece_symbol,
                piece_color=spec.color,
                center_uv=(float(m.center_uv[0]), float(m.center_uv[1])),
                board_xy_mm=(x_mm, y_mm),
                square=eff_sq,
                distance_to_square_center_mm=dist_mm,
                confidence=conf,
                reprojection_error_px=reproj_px,
                orientation_deg=float(m.orientation_deg),
                ambiguous_square=eff_ambig,
                out_of_board=is_out,
                rejection_reason=rejection_reason,
            )
            piece_obs_list.append(p_obs)
            observed_piece_map[mid] = p_obs
            self._observed_piece_tag_ids.add(mid)

        piece_obs_list.sort(key=lambda x: x.tag_id)
        transitions_this_frame: list[DetectedChessTransition] = []

        # Update temporal tracks for all known or previously tracked piece IDs
        tracked_ids = sorted(set(self._tracks.keys()) | set(observed_piece_map.keys()))
        for tid in tracked_ids:
            prev = self._tracks.get(tid)
            obs = observed_piece_map.get(tid)

            if obs is not None:
                if prev is None:
                    # First time seeing this piece marker
                    cand_sq = obs.square
                    can_advance = (
                        cand_sq is not None
                        and not obs.ambiguous_square
                        and not using_cached_board
                    )
                    consec = 1 if can_advance else 0
                    if consec == 1 and cand_sq is not None:
                        self._candidate_xy_samples[tid] = [obs.board_xy_mm]
                        self._candidate_uv_samples[tid] = [obs.center_uv]
                    else:
                        self._candidate_xy_samples[tid] = []
                        self._candidate_uv_samples[tid] = []
                    is_stable = consec >= self.min_stable_frames
                    if is_stable and cand_sq is not None:
                        self._settled_xy_samples.setdefault((tid, cand_sq), []).append(
                            obs.board_xy_mm
                        )
                        self._settled_uv_samples.setdefault((tid, cand_sq), []).append(
                            obs.center_uv
                        )
                    self._tracks[tid] = PieceTrackState(
                        tag_id=tid,
                        piece_symbol=obs.piece_symbol,
                        piece_color=obs.piece_color,
                        status="STABLE" if is_stable else "MOVING",
                        stable_square=cand_sq if is_stable else None,
                        candidate_square=cand_sq,
                        last_board_xy_mm=obs.board_xy_mm,
                        last_center_uv=obs.center_uv,
                        velocity_mm_s=0.0,
                        consecutive_stable_frames=consec,
                        frames_since_seen=0,
                        last_seen_timestamp_s=float(timestamp_s),
                        confidence=obs.confidence,
                    )
                else:
                    disp_mm = math.hypot(
                        obs.board_xy_mm[0] - prev.last_board_xy_mm[0],
                        obs.board_xy_mm[1] - prev.last_board_xy_mm[1],
                    )
                    vel_mm_s = disp_mm / dt if dt > 1e-4 else 0.0
                    is_step_stationary = (
                        not using_cached_board
                        and disp_mm <= self.movement_threshold_mm
                        and obs.square is not None
                        and not obs.ambiguous_square
                        and obs.square == prev.candidate_square
                    )
                    if is_step_stationary:
                        consec = prev.consecutive_stable_frames + 1
                        cand_sq = obs.square
                        self._candidate_xy_samples.setdefault(tid, []).append(obs.board_xy_mm)
                        self._candidate_uv_samples.setdefault(tid, []).append(obs.center_uv)
                    elif (
                        not using_cached_board
                        and obs.square is not None
                        and not obs.ambiguous_square
                    ):
                        consec = 1
                        cand_sq = obs.square
                        self._candidate_xy_samples[tid] = [obs.board_xy_mm]
                        self._candidate_uv_samples[tid] = [obs.center_uv]
                    else:
                        consec = 0
                        cand_sq = None
                        self._candidate_xy_samples[tid] = []
                        self._candidate_uv_samples[tid] = []

                    prev_stable_sq = prev.stable_square
                    if consec >= self.min_stable_frames and cand_sq is not None:
                        new_status = "STABLE"
                        new_stable_sq = cand_sq
                        settled_list = self._settled_xy_samples.setdefault((tid, cand_sq), [])
                        settled_uv_list = self._settled_uv_samples.setdefault((tid, cand_sq), [])
                        if prev_stable_sq != new_stable_sq:
                            settled_list.clear()
                            settled_list.extend(self._candidate_xy_samples.get(tid, [obs.board_xy_mm]))
                            settled_uv_list.clear()
                            settled_uv_list.extend(self._candidate_uv_samples.get(tid, [obs.center_uv]))
                        else:
                            settled_list.append(obs.board_xy_mm)
                            settled_uv_list.append(obs.center_uv)
                            if len(settled_list) > 50:
                                del settled_list[:-50]
                            if len(settled_uv_list) > 50:
                                del settled_uv_list[:-50]

                        if prev_stable_sq is not None and new_stable_sq != prev_stable_sq:
                            # Verified transition prev_stable_sq -> new_stable_sq!
                            bx0, by0, _ = square_position(prev_stable_sq, self.layout.board_geometry)
                            bx1, by1, _ = square_position(new_stable_sq, self.layout.board_geometry)
                            move_disp_mm = math.hypot(bx1 - bx0, by1 - by0) * 1000.0
                            from_samples = self._settled_xy_samples.get((tid, prev_stable_sq))
                            to_samples = settled_list
                            if from_samples:
                                fx = float(np.mean([p[0] for p in from_samples]))
                                fy = float(np.mean([p[1] for p in from_samples]))
                                from_xy = (fx, fy)
                            else:
                                from_xy = (float(bx0 * 1000.0), float(by0 * 1000.0))
                            if to_samples:
                                tx = float(np.mean([p[0] for p in to_samples]))
                                ty = float(np.mean([p[1] for p in to_samples]))
                                to_xy = (tx, ty)
                            else:
                                to_xy = obs.board_xy_mm
                            measured_disp_mm = math.hypot(
                                to_xy[0] - from_xy[0], to_xy[1] - from_xy[1]
                            )
                            from_uv_samples = self._settled_uv_samples.get((tid, prev_stable_sq))
                            if from_uv_samples:
                                from_uv = (
                                    float(np.mean([p[0] for p in from_uv_samples])),
                                    float(np.mean([p[1] for p in from_uv_samples])),
                                )
                            else:
                                from_uv = board_obs.all_64_squares_uv.get(prev_stable_sq)
                            if settled_uv_list:
                                to_uv = (
                                    float(np.mean([p[0] for p in settled_uv_list])),
                                    float(np.mean([p[1] for p in settled_uv_list])),
                                )
                            else:
                                to_uv = obs.center_uv
                            pixel_disp_px = (
                                math.hypot(to_uv[0] - from_uv[0], to_uv[1] - from_uv[1])
                                if from_uv is not None and to_uv is not None
                                else None
                            )

                            # Check if an opponent piece previously occupied new_stable_sq (capture)
                            cap_tid: int | None = None
                            cap_sym: str | None = None
                            for other_tid, other_tr in list(self._tracks.items()):
                                if (
                                    other_tid != tid
                                    and other_tr.stable_square == new_stable_sq
                                    and other_tr.piece_color != obs.piece_color
                                ):
                                    cap_tid = other_tid
                                    cap_sym = other_tr.piece_symbol
                                    self._tracks[other_tid] = PieceTrackState(
                                        tag_id=other_tr.tag_id,
                                        piece_symbol=other_tr.piece_symbol,
                                        piece_color=other_tr.piece_color,
                                        status="CAPTURED",
                                        stable_square=None,
                                        candidate_square=None,
                                        last_board_xy_mm=other_tr.last_board_xy_mm,
                                        last_center_uv=other_tr.last_center_uv,
                                        velocity_mm_s=0.0,
                                        consecutive_stable_frames=0,
                                        frames_since_seen=other_tr.frames_since_seen,
                                        last_seen_timestamp_s=other_tr.last_seen_timestamp_s,
                                        confidence=other_tr.confidence,
                                    )
                                    break

                            transition = DetectedChessTransition(
                                uci=f"{prev_stable_sq}{new_stable_sq}",
                                from_square=prev_stable_sq,
                                to_square=new_stable_sq,
                                piece_tag_id=tid,
                                piece_symbol=obs.piece_symbol,
                                piece_color=obs.piece_color,
                                timestamp_s=float(timestamp_s),
                                frame_index=f_idx,
                                stable_frames_confirmed=consec,
                                board_displacement_mm=move_disp_mm,
                                confidence=obs.confidence,
                                captured_piece_tag_id=cap_tid,
                                captured_piece_symbol=cap_sym,
                                from_board_xy_mm=from_xy,
                                to_board_xy_mm=to_xy,
                                measured_displacement_mm=measured_disp_mm,
                                from_center_uv=from_uv,
                                to_center_uv=to_uv,
                                pixel_displacement_px=pixel_disp_px,
                            )
                            transitions_this_frame.append(transition)
                            self._transition_history.append(transition)
                    else:
                        new_status = "MOVING"
                        new_stable_sq = prev_stable_sq

                    self._tracks[tid] = PieceTrackState(
                        tag_id=tid,
                        piece_symbol=obs.piece_symbol,
                        piece_color=obs.piece_color,
                        status=new_status,
                        stable_square=new_stable_sq,
                        candidate_square=cand_sq,
                        last_board_xy_mm=obs.board_xy_mm,
                        last_center_uv=obs.center_uv,
                        velocity_mm_s=vel_mm_s,
                        consecutive_stable_frames=consec,
                        frames_since_seen=0,
                        last_seen_timestamp_s=float(timestamp_s),
                        confidence=obs.confidence,
                    )
            else:
                assert prev is not None
                if prev.status == "CAPTURED":
                    continue
                missing_frames = prev.frames_since_seen + 1
                new_status = "OCCLUDED"
                keep_stable = prev.stable_square if missing_frames <= self.max_occlusion_frames else None
                self._tracks[tid] = PieceTrackState(
                    tag_id=prev.tag_id,
                    piece_symbol=prev.piece_symbol,
                    piece_color=prev.piece_color,
                    status=new_status,
                    stable_square=keep_stable,
                    candidate_square=None,
                    last_board_xy_mm=prev.last_board_xy_mm,
                    last_center_uv=prev.last_center_uv,
                    velocity_mm_s=0.0,
                    consecutive_stable_frames=0,
                    frames_since_seen=missing_frames,
                    last_seen_timestamp_s=prev.last_seen_timestamp_s,
                    confidence=max(0.0, prev.confidence * 0.9),
                )

        # Build stable square occupancy map, rejecting two stable pieces claiming the same square
        stable_sq_occ: dict[str, int] = {}
        stable_sq_sym: dict[str, str] = {}
        for tid, tr in sorted(self._tracks.items()):
            if tr.status == "STABLE" and tr.stable_square is not None:
                sq = tr.stable_square
                if sq in stable_sq_occ and stable_sq_occ[sq] != tid:
                    rejected_ambiguous.extend([stable_sq_occ[sq], tid])
                    continue
                stable_sq_occ[sq] = tid
                stable_sq_sym[sq] = tr.piece_symbol

        self._last_timestamp_s = float(timestamp_s)

        return AprilTag32BoardAndPieceFrameReport(
            timestamp_s=float(timestamp_s),
            frame_index=f_idx,
            board_observation=board_obs,
            piece_observations=tuple(piece_obs_list),
            piece_tracks=dict(self._tracks),
            stable_square_occupancy=stable_sq_occ,
            stable_square_pieces=stable_sq_sym,
            detected_transitions=tuple(transitions_this_frame),
            rejected_ambiguous_tag_ids=tuple(sorted(set(rejected_ambiguous))),
            using_cached_board_reference=using_cached_board,
            board_localization_source=board_localization_source,
            external_anchor_observations=ext_anchor_obs,
        )


def draw_apriltag_board_and_piece_tracking_overlay(
    image: np.ndarray,
    report: AprilTag32BoardAndPieceFrameReport,
) -> np.ndarray:
    """Render an annotated camera preview showing board localization, external anchors, piece tracks, and transitions."""
    canvas = draw_apriltag_32_board_overlay(image, report.board_observation)
    if report.external_anchor_observations:
        canvas = draw_external_anchors_overlay(canvas, report.external_anchor_observations)
    if cv2 is None:
        return canvas

    settled_xy_by_tid: dict[int, tuple[float, float]] = {}
    for p_obs in report.piece_observations:
        u, v = int(round(p_obs.center_uv[0])), int(round(p_obs.center_uv[1]))
        tr = report.piece_tracks.get(p_obs.tag_id)
        status = tr.status if tr is not None else "MOVING"
        if p_obs.rejection_reason is not None or p_obs.ambiguous_square:
            color = (0, 0, 255)
            sq_label = "OUT" if p_obs.out_of_board else "AMBIG"
            rej_tag = f" REJ:{p_obs.rejection_reason}" if p_obs.rejection_reason else ""
            label = (
                f"P{p_obs.tag_id}({p_obs.piece_symbol}@{sq_label} "
                f"{p_obs.board_xy_mm[0]:.1f},{p_obs.board_xy_mm[1]:.1f}mm{rej_tag})"
            )
        else:
            color = (255, 180, 0) if status == "STABLE" else (0, 165, 255)
            sq_label = p_obs.square or "?"
            label = (
                f"P{p_obs.tag_id}({p_obs.piece_symbol}@{sq_label} "
                f"{p_obs.board_xy_mm[0]:.1f},{p_obs.board_xy_mm[1]:.1f}mm {status})"
            )
            if tr is not None and tr.stable_square is not None and tr.stable_square != p_obs.square:
                settled_uv = report.board_observation.all_64_squares_uv.get(tr.stable_square)
                if settled_uv is not None:
                    p0 = (int(round(settled_uv[0])), int(round(settled_uv[1])))
                    cv2.arrowedLine(canvas, p0, (u, v), (0, 220, 255), 2, tipLength=0.15)
        cv2.circle(canvas, (u, v), 11, color, 2)
        cv2.putText(
            canvas,
            label,
            (max(8, u - 40), max(22, v + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            1,
        )
        settled_xy_by_tid[p_obs.tag_id] = p_obs.board_xy_mm

    if report.detected_transitions:
        last_tr = report.detected_transitions[-1]
        if last_tr.from_center_uv is not None and last_tr.to_center_uv is not None:
            p0 = (int(round(last_tr.from_center_uv[0])), int(round(last_tr.from_center_uv[1])))
            p1 = (int(round(last_tr.to_center_uv[0])), int(round(last_tr.to_center_uv[1])))
            cv2.arrowedLine(canvas, p0, p1, (0, 255, 255), 3, tipLength=0.18)
        disp_val = (
            last_tr.measured_displacement_mm
            if last_tr.measured_displacement_mm is not None
            else last_tr.board_displacement_mm
        )
        px_part = (
            f" / {last_tr.pixel_displacement_px:.1f}px"
            if last_tr.pixel_displacement_px is not None
            else ""
        )
        move_banner = (
            f"CONFIRMED MOVE P{last_tr.piece_tag_id}: {last_tr.from_square}->{last_tr.to_square} "
            f"({disp_val:.2f}mm{px_part})"
        )
        cv2.putText(
            canvas,
            move_banner,
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 220, 255),
            2,
        )
    elif report.rejected_ambiguous_tag_ids:
        rej_banner = f"REJECTED TAG(S): {list(report.rejected_ambiguous_tag_ids)} (unstable/ambiguous/out-of-board)"
        cv2.putText(
            canvas,
            rej_banner,
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
    elif report.using_cached_board_reference:
        cv2.putText(
            canvas,
            "ANCHORS OCCLUDED: USING CACHED BOARD REF (HOLDING STABILITY)",
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 140, 255),
            2,
        )
    return canvas


def compute_guided_move_distance_report(
    *,
    start_observation: TrackedPieceObservation,
    end_observation: TrackedPieceObservation,
    transition: DetectedChessTransition | None,
    board_width_mm: float,
    square_size_mm: float,
    piece_height_mm: float = 0.0,
    expected_from_square: str = "e2",
    expected_to_square: str = "e4",
    board_reprojection_rmse_start_px: float | None = None,
    board_reprojection_rmse_end_px: float | None = None,
    registration_anchor_rmse_mm: float | None = None,
    camera_T_board: tuple[tuple[float, ...], ...] | None = None,
    board_width_physically_verified: bool = False,
    piece_height_physically_verified: bool = False,
) -> dict:
    """Compute Phase 4 planar displacement, error metrics, and parallax caveats for a guided move."""
    geom = BoardGeometry(float(square_size_mm) / 1000.0, 0.01)
    src_cx_m, src_cy_m, _ = square_position(expected_from_square, geom)
    dst_cx_m, dst_cy_m, _ = square_position(expected_to_square, geom)
    src_cx_mm = float(src_cx_m) * 1000.0
    src_cy_mm = float(src_cy_m) * 1000.0
    dst_cx_mm = float(dst_cx_m) * 1000.0
    dst_cy_mm = float(dst_cy_m) * 1000.0

    sx_mm = float(start_observation.board_xy_mm[0])
    sy_mm = float(start_observation.board_xy_mm[1])
    ex_mm = float(end_observation.board_xy_mm[0])
    ey_mm = float(end_observation.board_xy_mm[1])

    actual_disp_mm = math.hypot(ex_mm - sx_mm, ey_mm - sy_mm)
    expected_disp_mm = math.hypot(dst_cx_mm - src_cx_mm, dst_cy_mm - src_cy_mm)
    signed_err_mm = actual_disp_mm - expected_disp_mm
    abs_err_mm = abs(signed_err_mm)
    rel_err_pct = (abs_err_mm / expected_disp_mm * 100.0) if expected_disp_mm > 1e-9 else 0.0

    tilt_deg: float | None = None
    parallax_mm_per_mm_h: float | None = None
    cam_dist_mm: float | None = None
    if camera_T_board is not None and len(camera_T_board) >= 3:
        r02 = float(camera_T_board[0][2])
        r12 = float(camera_T_board[1][2])
        r22 = float(camera_T_board[2][2])
        tz = float(camera_T_board[2][3])
        tilt_rad = math.atan2(math.hypot(r02, r12), max(abs(r22), 1e-9))
        tilt_deg = math.degrees(tilt_rad)
        parallax_mm_per_mm_h = math.tan(tilt_rad)
        cam_dist_mm = abs(tz) * 1000.0

    return {
        "recorded_dimensions": {
            "board_width_mm": round(float(board_width_mm), 4),
            "square_size_mm": round(float(square_size_mm), 4),
            "expected_move_uci": f"{expected_from_square}{expected_to_square}",
            "expected_displacement_mm": round(expected_disp_mm, 4),
            "expected_start_square_center_mm": [round(src_cx_mm, 3), round(src_cy_mm, 3)],
            "expected_end_square_center_mm": [round(dst_cx_mm, 3), round(dst_cy_mm, 3)],
            "ruler_verified": bool(board_width_physically_verified),
            "provenance_note": (
                "Board width and nominal square spacing come from previously recorded measurements; "
                "physical millimeter-level accuracy claims require fresh ruler verification of the current printout."
            ),
        },
        "assumptions": {
            "piece_marker_height_mm": round(float(piece_height_mm), 3),
            "piece_marker_height_ruler_verified": bool(piece_height_physically_verified),
            "plane_projection_note": (
                "Marker center is intersected with z = piece_marker_height_mm in board coordinates; "
                "when height=0.0 is assumed without caliper measurement, any elevated tag thickness introduces lateral parallax."
            ),
        },
        "parallax_analysis": {
            "camera_tilt_deg": round(tilt_deg, 2) if tilt_deg is not None else None,
            "camera_distance_mm": round(cam_dist_mm, 2) if cam_dist_mm is not None else None,
            "lateral_parallax_mm_per_mm_height": (
                round(parallax_mm_per_mm_h, 4) if parallax_mm_per_mm_h is not None else None
            ),
            "note": (
                "Because the camera views obliquely, unmodeled tag elevation dz shifts board-plane coordinates by ~dz * tan(tilt); "
                "coplanar start/end translations cancel most constant offset, leaving small perspective scale effects (~dz / Z)."
            ),
        },
        "camera_derived_estimates": {
            "detected_start_board_xy_mm": [round(sx_mm, 3), round(sy_mm, 3)],
            "detected_end_board_xy_mm": [round(ex_mm, 3), round(ey_mm, 3)],
            "actual_planar_displacement_mm": round(actual_disp_mm, 3),
            "signed_distance_error_mm": round(signed_err_mm, 3),
            "absolute_distance_error_mm": round(abs_err_mm, 3),
            "relative_error_pct": round(rel_err_pct, 3),
            "transition_measured_displacement_mm": (
                round(float(transition.measured_displacement_mm), 3)
                if transition is not None and transition.measured_displacement_mm is not None
                else None
            ),
            "transition_pixel_displacement_px": (
                round(float(transition.pixel_displacement_px), 2)
                if transition is not None and transition.pixel_displacement_px is not None
                else None
            ),
            "start_square_center_residual_mm": round(
                float(start_observation.distance_to_square_center_mm), 3
            ),
            "start_square_center_dx_dy_mm": [
                round(sx_mm - src_cx_mm, 3),
                round(sy_mm - src_cy_mm, 3),
            ],
            "end_square_center_residual_mm": round(
                float(end_observation.distance_to_square_center_mm), 3
            ),
            "end_square_center_dx_dy_mm": [
                round(ex_mm - dst_cx_mm, 3),
                round(ey_mm - dst_cy_mm, 3),
            ],
            "start_confidence": round(float(start_observation.confidence), 4),
            "end_confidence": round(float(end_observation.confidence), 4),
            "transition_confidence": (
                round(float(transition.confidence), 4) if transition is not None else None
            ),
            "start_piece_reprojection_error_px": round(
                float(start_observation.reprojection_error_px), 3
            ),
            "end_piece_reprojection_error_px": round(
                float(end_observation.reprojection_error_px), 3
            ),
            "board_pose_reprojection_rmse_start_px": (
                round(float(board_reprojection_rmse_start_px), 4)
                if board_reprojection_rmse_start_px is not None
                else None
            ),
            "board_pose_reprojection_rmse_end_px": (
                round(float(board_reprojection_rmse_end_px), 4)
                if board_reprojection_rmse_end_px is not None
                else None
            ),
            "registration_anchor_rmse_mm": (
                round(float(registration_anchor_rmse_mm), 4)
                if registration_anchor_rmse_mm is not None
                else None
            ),
        },
    }


def draw_guided_e2_e4_demo_overlay(
    image: np.ndarray,
    report: AprilTag32BoardAndPieceFrameReport | None,
    *,
    stage_label: str,
    instruction_text: str,
    substatus_text: str = "",
    detected_fixed_ids: tuple[int, ...] | list[int] = (),
    detected_piece_id: int | None = None,
    source_square: str = "e2",
    dest_square: str = "e4",
    square_size_mm: float = 34.875,
    countdown_remaining_s: float | None = None,
    verified: bool | None = None,
    measured_displacement_mm: float | None = None,
    expected_displacement_mm: float | None = None,
    live_displacement_mm: float | None = None,
    error_mm: float | None = None,
    recording_active: bool = True,
    recorded_frame_count: int | None = None,
    cached_board_obs: AprilTag32BoardObservation | None = None,
    cached_anchors: tuple[ExternalAnchorMeasurement, ...] = (),
) -> np.ndarray:
    """Render guided live E2->E4 demonstration overlay with square highlights, HUD, recording status, and countdown."""
    if report is not None:
        canvas = draw_apriltag_board_and_piece_tracking_overlay(image, report)
        eff_board = report.board_observation
        piece_obs = report.piece_observations[0] if len(report.piece_observations) == 1 else None
    else:
        raw_arr = np.asarray(image)
        if raw_arr.ndim == 2:
            canvas = np.stack([raw_arr, raw_arr, raw_arr], axis=2).copy()
        else:
            canvas = raw_arr.copy()
        if cached_board_obs is not None:
            canvas = draw_apriltag_32_board_overlay(canvas, cached_board_obs)
        if cached_anchors:
            canvas = draw_external_anchors_overlay(canvas, cached_anchors)
        eff_board = cached_board_obs
        piece_obs = None

    if cv2 is None:
        return canvas

    h_img, w_img = canvas.shape[:2]
    scale = max(0.55, w_img / 1600.0)
    thick = max(1, int(round(scale * 2.0)))

    # Highlight source (E2) and destination (E4) square boundaries on board plane
    if eff_board is not None and hasattr(eff_board, "localization"):
        geom = BoardGeometry(float(square_size_mm) / 1000.0, 0.01)
        half_m = (float(square_size_mm) / 1000.0) * 0.5
        h_b2i = eff_board.localization.h_board_to_image
        overlay_tint = canvas.copy()
        for sq_name, bgr, tag_txt in (
            (source_square, (60, 230, 80), f"{source_square.upper()} [SRC]"),
            (dest_square, (0, 215, 255), f"{dest_square.upper()} [DST]"),
        ):
            try:
                cx_m, cy_m, _ = square_position(sq_name, geom)
                sq_corners_m = np.array(
                    [
                        [cx_m - half_m, cy_m - half_m],
                        [cx_m + half_m, cy_m - half_m],
                        [cx_m + half_m, cy_m + half_m],
                        [cx_m - half_m, cy_m + half_m],
                    ],
                    dtype=float,
                )
                sq_uv = project_points_2d(h_b2i, sq_corners_m)
                poly = np.round(sq_uv).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(overlay_tint, [poly], bgr)
                cv2.polylines(canvas, [poly], True, bgr, max(2, thick + 1))
                tx = int(round(float(np.min(sq_uv[:, 0]))))
                ty = max(int(round(36 * scale)), int(round(float(np.min(sq_uv[:, 1])) - 8 * scale)))
                cv2.putText(
                    canvas,
                    tag_txt,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * scale,
                    bgr,
                    max(2, thick),
                )
            except Exception:
                pass
        cv2.addWeighted(overlay_tint, 0.16, canvas, 0.84, 0.0, canvas)

    # Top semi-transparent HUD banner so instructions & telemetry remain legible (ROI-only copy avoids full-frame copy lag)
    hud_h = min(h_img // 3, int(round(170 * scale)))
    hud_roi = canvas[:hud_h, :]
    hud_bg = hud_roi.copy()
    cv2.rectangle(hud_bg, (0, 0), (w_img, hud_h), (18, 22, 28), -1)
    cv2.addWeighted(hud_bg, 0.84, hud_roi, 0.16, 0.0, hud_roi)

    if verified is True:
        headline_color = (80, 255, 110)
    elif verified is False:
        headline_color = (70, 70, 255)
    elif countdown_remaining_s is not None and countdown_remaining_s > 0.0:
        headline_color = (0, 220, 255)
    elif "READY" in instruction_text or "MOVE NOW" in instruction_text:
        headline_color = (80, 245, 170)
    else:
        headline_color = (255, 225, 120)

    cv2.putText(
        canvas,
        instruction_text,
        (int(round(20 * scale)), int(round(48 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.90 * scale,
        headline_color,
        max(2, thick + 1),
    )

    fixed_txt = list(detected_fixed_ids)
    pid_txt = f"ID {detected_piece_id}" if detected_piece_id is not None else "Searching..."
    if piece_obs is not None:
        sq_txt = piece_obs.square or ("OUT" if piece_obs.out_of_board else "AMBIG")
        pos_txt = (
            f"@{sq_txt} ({piece_obs.board_xy_mm[0]:.1f}, {piece_obs.board_xy_mm[1]:.1f} mm, "
            f"conf={piece_obs.confidence:.3f})"
        )
    else:
        pos_txt = substatus_text or "monitoring"
    reproj_txt = (
        f"RMSE={eff_board.reprojection_rmse_px:.2f}px"
        if eff_board is not None
        else "board=cached"
    )
    line2 = f"Stage: {stage_label} | Fixed Markers: {fixed_txt} | Piece: {pid_txt} {pos_txt} | {reproj_txt}"
    cv2.putText(
        canvas,
        line2,
        (int(round(20 * scale)), int(round(92 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56 * scale,
        (240, 240, 240),
        max(1, thick),
    )

    if measured_displacement_mm is not None and expected_displacement_mm is not None:
        err_part = f" | Abs Error: {error_mm:.2f} mm" if error_mm is not None else ""
        line3 = (
            f"Displacement: {measured_displacement_mm:.2f} mm "
            f"(Expected {expected_displacement_mm:.2f} mm{err_part})"
        )
    elif expected_displacement_mm is not None:
        live_part = f"{live_displacement_mm:.1f} mm" if live_displacement_mm is not None else "-- mm"
        sub_part = f" | {substatus_text}" if substatus_text else ""
        line3 = (
            f"Displacement: {live_part} (Nominal {source_square.upper()}->{dest_square.upper()}: "
            f"{expected_displacement_mm:.2f} mm){sub_part}"
        )
    else:
        line3 = substatus_text or (
            f"Target move: {source_square.upper()} -> {dest_square.upper()} | Press Q/Esc to abort"
        )
    cv2.putText(
        canvas,
        line3,
        (int(round(20 * scale)), int(round(136 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * scale,
        (190, 235, 255),
        max(1, thick),
    )

    # Top-right recording status badge (always visible during guided demo)
    rec_margin = int(round(20 * scale))
    rec_w = int(round(225 * scale))
    rec_h = int(round(48 * scale))
    rec_x1 = max(20, w_img - rec_w - rec_margin)
    rec_y1 = int(round(14 * scale))
    rec_bg = (30, 30, 140) if recording_active else (55, 55, 55)
    rec_border = (80, 90, 255) if recording_active else (160, 160, 160)
    cv2.rectangle(canvas, (rec_x1, rec_y1), (rec_x1 + rec_w, rec_y1 + rec_h), rec_bg, -1)
    cv2.rectangle(canvas, (rec_x1, rec_y1), (rec_x1 + rec_w, rec_y1 + rec_h), rec_border, max(1, thick))
    dot_r = max(4, int(round(8 * scale)))
    dot_cx = rec_x1 + int(round(20 * scale))
    dot_cy = rec_y1 + rec_h // 2
    cv2.circle(
        canvas,
        (dot_cx, dot_cy),
        dot_r,
        (60, 60, 255) if recording_active else (180, 180, 180),
        -1,
    )
    frame_suffix = f" ({recorded_frame_count}f)" if recorded_frame_count is not None else ""
    rec_txt = f"{'REC MP4' if recording_active else 'REC OFF'}{frame_suffix}"
    cv2.putText(
        canvas,
        rec_txt,
        (dot_cx + int(round(16 * scale)), rec_y1 + int(round(32 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56 * scale,
        (255, 255, 255),
        max(1, thick),
    )

    # Prominent countdown pill in top-right HUD + centered countdown banner directly below HUD
    if countdown_remaining_s is not None and countdown_remaining_s > 0.0:
        cd_num = max(1, int(math.ceil(float(countdown_remaining_s))))
        cd_txt = f"MOVE IN {cd_num}s"
        box_w = int(round(255 * scale))
        box_h = int(round(62 * scale))
        x1 = max(20, rec_x1 - box_w - int(round(16 * scale)))
        y1 = int(round(12 * scale))
        cv2.rectangle(canvas, (x1, y1), (x1 + box_w, y1 + box_h), (0, 140, 255), -1)
        cv2.rectangle(canvas, (x1, y1), (x1 + box_w, y1 + box_h), (255, 255, 255), max(2, thick))
        cv2.putText(
            canvas,
            cd_txt,
            (x1 + int(round(20 * scale)), y1 + int(round(43 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95 * scale,
            (255, 255, 255),
            max(2, thick + 1),
        )
        banner_txt = f"COUNTDOWN: {cd_num}"
        banner_font_scale = 1.6 * scale
        banner_thick = max(3, thick + 2)
        (tw, th), baseline = cv2.getTextSize(
            banner_txt, cv2.FONT_HERSHEY_SIMPLEX, banner_font_scale, banner_thick
        )
        pad_x = int(round(36 * scale))
        pad_y = int(round(18 * scale))
        bw = min(w_img - 20, tw + 2 * pad_x)
        bh = th + baseline + 2 * pad_y
        bx1 = max(10, (w_img - bw) // 2)
        by1 = min(max(hud_h + int(round(14 * scale)), int(round(18 * scale))), max(10, h_img - bh - 10))
        banner_roi = canvas[by1 : by1 + bh, bx1 : bx1 + bw]
        if banner_roi.size > 0:
            banner_bg = banner_roi.copy()
            cv2.rectangle(banner_bg, (0, 0), (bw, bh), (0, 95, 215), -1)
            cv2.addWeighted(banner_bg, 0.86, banner_roi, 0.14, 0.0, banner_roi)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + bw, by1 + bh), (255, 255, 255), max(2, thick))
        text_x = bx1 + max(8, (bw - tw) // 2)
        text_y = by1 + pad_y + th
        cv2.putText(
            canvas,
            banner_txt,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            banner_font_scale,
            (255, 255, 255),
            banner_thick,
        )
    return canvas


def summarize_stationary_board_pose_stability(records: list[dict]) -> dict:
    """Compute stationary multi-frame board detection & 6-DOF pose stability metrics.

    Explicitly marks `used_for_intrinsics_calibration=False` so identical stationary frames
    are never confused with multi-view intrinsic calibration samples.
    """
    if not records:
        return {
            "frames_analyzed": 0,
            "used_for_intrinsics_calibration": False,
            "validation_note": (
                "Stationary board-pose stability validation only; "
                "identical frames must not be used for intrinsic calibration."
            ),
        }

    timestamps = [float(r["timestamp_s"]) for r in records if r.get("timestamp_s") is not None]
    distinct_ts = len({round(t, 6) for t in timestamps})
    strictly_inc = all(
        timestamps[i + 1] > timestamps[i] for i in range(len(timestamps) - 1)
    ) if len(timestamps) > 1 else True
    duration_s = (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    mean_fps = ((len(timestamps) - 1) / duration_s) if duration_s > 1e-6 else 0.0

    tag_counts = [int(r.get("detected_board_tag_count", 0)) for r in records]
    reproj_rmses = [
        float(r["reprojection_rmse_px"])
        for r in records
        if r.get("reprojection_rmse_px") is not None
    ]
    max_err_pxs = [
        float(r["max_reprojection_error_px"])
        for r in records
        if r.get("max_reprojection_error_px") is not None
    ]
    max_err_mms = [
        float(r["max_reprojection_error_mm"])
        for r in records
        if r.get("max_reprojection_error_mm") is not None
    ]
    pose_rmses = [
        float(r["pose_reprojection_rmse_px"])
        for r in records
        if r.get("pose_reprojection_rmse_px") is not None
    ]
    tvecs_mm = [
        [float(v) * 1000.0 for v in r["pose_tvec_m"]]
        for r in records
        if r.get("pose_tvec_m") is not None
    ]
    rvecs_rad = [
        [float(v) for v in r["pose_rvec_rad"]]
        for r in records
        if r.get("pose_rvec_rad") is not None
    ]

    # Check pixel jitter per tag center across stationary frames
    centers_by_tid: dict[str, list[tuple[float, float]]] = {}
    identical_center_pairs = 0
    prev_centers = None
    for r in records:
        tc = r.get("tag_centers_uv") or {}
        if prev_centers is not None and tc == prev_centers:
            identical_center_pairs += 1
        prev_centers = tc
        for tid_k, uv in tc.items():
            centers_by_tid.setdefault(str(tid_k), []).append((float(uv[0]), float(uv[1])))

    tag_center_stds_px: list[float] = []
    for pts in centers_by_tid.values():
        if len(pts) >= 2:
            arr_uv = np.asarray(pts, dtype=float)
            std_uv = np.std(arr_uv, axis=0)
            tag_center_stds_px.append(float(math.hypot(float(std_uv[0]), float(std_uv[1]))))

    def _stats_1d(vals: list[float]) -> dict | None:
        if not vals:
            return None
        a = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
        }

    tvec_arr = np.asarray(tvecs_mm, dtype=float) if tvecs_mm else None
    rvec_arr = np.asarray(rvecs_rad, dtype=float) if rvecs_rad else None

    return {
        "frames_analyzed": len(records),
        "distinct_timestamps_count": distinct_ts,
        "strictly_increasing_timestamps": strictly_inc,
        "identical_consecutive_tag_center_frames": identical_center_pairs,
        "capture_duration_s": round(duration_s, 4),
        "mean_frame_rate_fps": round(mean_fps, 3),
        "detected_board_tag_count_min": min(tag_counts) if tag_counts else 0,
        "detected_board_tag_count_max": max(tag_counts) if tag_counts else 0,
        "detected_board_tag_count_mean": round(float(np.mean(tag_counts)), 3) if tag_counts else 0.0,
        "all_32_detected_frames": sum(1 for c in tag_counts if c == 32),
        "reprojection_rmse_px": _stats_1d(reproj_rmses),
        "max_reprojection_error_px_max": round(max(max_err_pxs), 4) if max_err_pxs else None,
        "max_reprojection_error_mm_max": round(max(max_err_mms), 4) if max_err_mms else None,
        "pose_reprojection_rmse_px": _stats_1d(pose_rmses),
        "pose_tvec_mm_mean": (
            [round(float(x), 4) for x in tvec_arr.mean(axis=0)]
            if tvec_arr is not None
            else None
        ),
        "pose_tvec_mm_std": (
            [round(float(x), 4) for x in tvec_arr.std(axis=0)]
            if tvec_arr is not None
            else None
        ),
        "pose_translation_jitter_norm_std_mm": (
            round(float(np.linalg.norm(tvec_arr.std(axis=0))), 4)
            if tvec_arr is not None
            else None
        ),
        "pose_rvec_rad_mean": (
            [round(float(x), 6) for x in rvec_arr.mean(axis=0)]
            if rvec_arr is not None
            else None
        ),
        "pose_rvec_mrad_std": (
            [round(float(x * 1000.0), 4) for x in rvec_arr.std(axis=0)]
            if rvec_arr is not None
            else None
        ),
        "mean_tag_center_jitter_px": (
            round(float(np.mean(tag_center_stds_px)), 4)
            if tag_center_stds_px
            else 0.0
        ),
        "max_tag_center_jitter_px": (
            round(float(np.max(tag_center_stds_px)), 4)
            if tag_center_stds_px
            else 0.0
        ),
        "used_for_intrinsics_calibration": False,
        "validation_note": (
            "Stationary board-pose stability validation only; "
            "stationary frames are NOT diverse intrinsic calibration views."
        ),
    }


DEFAULT_EXTERNAL_ANCHOR_TAG_IDS: tuple[int, ...] = (40, 41, 42, 43)


@dataclass(frozen=True)
class ExternalAnchorLayout:
    """Physical specification for external AprilTag36h11 corner anchors (e.g., IDs 40..43, 24 mm)."""

    anchor_tag_ids: tuple[int, ...] = DEFAULT_EXTERNAL_ANCHOR_TAG_IDS
    tag_size_mm: float = 24.0
    marker_family: str = "tag36h11"
    anchor_height_mm: float = 0.0

    def __post_init__(self):
        if self.marker_family != "tag36h11":
            raise SafetyFault(
                f"Unsupported external anchor marker_family {self.marker_family!r}: expected 'tag36h11'"
            )
        if (
            self.tag_size_mm is None
            or isinstance(self.tag_size_mm, bool)
            or not isinstance(self.tag_size_mm, (int, float))
            or not math.isfinite(float(self.tag_size_mm))
            or float(self.tag_size_mm) <= 0.0
        ):
            raise SafetyFault(
                f"External anchor tag_size_mm must be positive and finite, got {self.tag_size_mm!r}"
            )
        if (
            isinstance(self.anchor_height_mm, bool)
            or not isinstance(self.anchor_height_mm, (int, float))
            or not math.isfinite(float(self.anchor_height_mm))
            or float(self.anchor_height_mm) < 0.0
        ):
            raise SafetyFault(
                f"External anchor anchor_height_mm must be finite and >= 0, got {self.anchor_height_mm!r}"
            )
        ids = tuple(sorted({int(x) for x in self.anchor_tag_ids}))
        if len(ids) != len(self.anchor_tag_ids) or len(ids) < 4:
            raise SafetyFault(
                f"ExternalAnchorLayout requires at least 4 distinct tag IDs, got {self.anchor_tag_ids!r}"
            )
        for tid in ids:
            if tid in APRILTAG_32_BOARD_TAG_IDS:
                raise SafetyFault(
                    f"External anchor tag ID {tid} conflicts with printed board square tags 0..31"
                )
            if tid not in APRILTAG_36H11_PATTERNS:
                raise SafetyFault(
                    f"External anchor tag ID {tid} is not a valid AprilTag tag36h11 code"
                )
        object.__setattr__(self, "anchor_tag_ids", ids)
        object.__setattr__(self, "tag_size_mm", float(self.tag_size_mm))
        object.__setattr__(self, "anchor_height_mm", float(self.anchor_height_mm))

    @property
    def tag_size_m(self) -> float:
        return self.tag_size_mm / 1000.0

    @property
    def anchor_height_m(self) -> float:
        return self.anchor_height_mm / 1000.0

    def to_dict(self) -> dict:
        return {
            "marker_role": "external_board_corner_anchor",
            "marker_family": self.marker_family,
            "anchor_tag_ids": list(self.anchor_tag_ids),
            "tag_size_mm": round(self.tag_size_mm, 4),
            "anchor_height_mm": round(self.anchor_height_mm, 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExternalAnchorLayout":
        return cls(
            anchor_tag_ids=tuple(int(x) for x in (data.get("anchor_tag_ids") or DEFAULT_EXTERNAL_ANCHOR_TAG_IDS)),
            tag_size_mm=float(data.get("tag_size_mm", 24.0)),
            marker_family=str(data.get("marker_family", "tag36h11")),
            anchor_height_mm=float(data.get("anchor_height_mm", 0.0)),
        )


@dataclass(frozen=True)
class ExternalAnchorMeasurement:
    """Measured board-relative geometry of one external AprilTag36h11 corner anchor."""

    tag_id: int
    center_uv: tuple[float, float]
    corners_uv: tuple[tuple[float, float], ...]
    board_center_xyz_m: tuple[float, float, float]
    board_corners_xyz_m: tuple[tuple[float, float, float], ...]
    board_xy_mm: tuple[float, float]
    measured_side_lengths_mm: tuple[float, float, float, float]
    mean_measured_tag_size_mm: float
    tag_size_error_mm: float
    board_yaw_deg: float
    nearest_board_corner: str
    confidence: float
    sample_count: int = 1
    center_std_mm: tuple[float, float] = (0.0, 0.0)
    center_std_px: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        return {
            "tag_id": int(self.tag_id),
            "center_uv": [round(self.center_uv[0], 3), round(self.center_uv[1], 3)],
            "corners_uv": [
                [round(float(c[0]), 3), round(float(c[1]), 3)] for c in self.corners_uv
            ],
            "board_center_xyz_m": [round(float(v), 6) for v in self.board_center_xyz_m],
            "board_corners_xyz_m": [
                [round(float(v), 6) for v in pt] for pt in self.board_corners_xyz_m
            ],
            "board_xy_mm": [
                round(float(self.board_xy_mm[0]), 3),
                round(float(self.board_xy_mm[1]), 3),
            ],
            "measured_side_lengths_mm": [
                round(float(s), 3) for s in self.measured_side_lengths_mm
            ],
            "mean_measured_tag_size_mm": round(float(self.mean_measured_tag_size_mm), 3),
            "tag_size_error_mm": round(float(self.tag_size_error_mm), 3),
            "board_yaw_deg": round(float(self.board_yaw_deg), 2),
            "nearest_board_corner": self.nearest_board_corner,
            "confidence": round(float(self.confidence), 4),
            "sample_count": int(self.sample_count),
            "center_std_mm": [
                round(float(self.center_std_mm[0]), 4),
                round(float(self.center_std_mm[1]), 4),
            ],
            "center_std_px": [
                round(float(self.center_std_px[0]), 4),
                round(float(self.center_std_px[1]), 4),
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExternalAnchorMeasurement":
        return cls(
            tag_id=int(data["tag_id"]),
            center_uv=(float(data["center_uv"][0]), float(data["center_uv"][1])),
            corners_uv=tuple((float(c[0]), float(c[1])) for c in data["corners_uv"]),
            board_center_xyz_m=tuple(float(v) for v in data["board_center_xyz_m"]),  # type: ignore[arg-type]
            board_corners_xyz_m=tuple(
                tuple(float(v) for v in pt) for pt in data["board_corners_xyz_m"]  # type: ignore[misc]
            ),
            board_xy_mm=(float(data["board_xy_mm"][0]), float(data["board_xy_mm"][1])),
            measured_side_lengths_mm=tuple(float(v) for v in data["measured_side_lengths_mm"]),  # type: ignore[arg-type]
            mean_measured_tag_size_mm=float(data["mean_measured_tag_size_mm"]),
            tag_size_error_mm=float(data["tag_size_error_mm"]),
            board_yaw_deg=float(data["board_yaw_deg"]),
            nearest_board_corner=str(data["nearest_board_corner"]),
            confidence=float(data.get("confidence", 1.0)),
            sample_count=int(data.get("sample_count", 1)),
            center_std_mm=tuple(float(v) for v in data.get("center_std_mm", (0.0, 0.0))),  # type: ignore[arg-type]
            center_std_px=tuple(float(v) for v in data.get("center_std_px", (0.0, 0.0))),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ExternalAnchorRegistration:
    """Registered board-relative 3D/2D geometry for external corner anchors."""

    layout: ExternalAnchorLayout
    board_layout: AprilTag32ChessboardLayout
    anchors_by_id: dict[int, ExternalAnchorMeasurement]
    provenance: str = "measured_board_relative_calibrated"
    frame_count: int = 1
    camera_id: str | None = None
    board_pose_reprojection_rmse_px: float | None = None
    anchor_only_board_reproj_rmse_px: float | None = None
    anchor_only_board_rmse_mm: float | None = None
    leave_one_anchor_out_rmse_mm: float | None = None
    leave_one_anchor_out_max_error_mm: float | None = None
    anchors_enclosed_area_mm2: float = 0.0
    camera_T_board: tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self):
        if set(self.anchors_by_id.keys()) != set(self.layout.anchor_tag_ids):
            raise SafetyFault(
                f"ExternalAnchorRegistration mismatch: expected anchors {list(self.layout.anchor_tag_ids)}, "
                f"got {sorted(self.anchors_by_id.keys())}"
            )
        if not math.isfinite(float(self.anchors_enclosed_area_mm2)) or self.anchors_enclosed_area_mm2 <= 0.0:
            raise SafetyFault(
                f"Degenerate external anchor polygon area: {self.anchors_enclosed_area_mm2}"
            )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "status": "EXTERNAL_ANCHORS_BOARD_RELATIVE_REGISTERED",
            "provenance": self.provenance,
            "frame_count": int(self.frame_count),
            "camera_id": self.camera_id,
            "anchor_layout": self.layout.to_dict(),
            "board_layout": self.board_layout.to_dict(),
            "board_pose_reprojection_rmse_px": (
                round(float(self.board_pose_reprojection_rmse_px), 4)
                if self.board_pose_reprojection_rmse_px is not None
                else None
            ),
            "anchor_only_board_reproj_rmse_px": (
                round(float(self.anchor_only_board_reproj_rmse_px), 4)
                if self.anchor_only_board_reproj_rmse_px is not None
                else None
            ),
            "anchor_only_board_rmse_mm": (
                round(float(self.anchor_only_board_rmse_mm), 4)
                if self.anchor_only_board_rmse_mm is not None
                else None
            ),
            "leave_one_anchor_out_rmse_mm": (
                round(float(self.leave_one_anchor_out_rmse_mm), 4)
                if self.leave_one_anchor_out_rmse_mm is not None
                else None
            ),
            "leave_one_anchor_out_max_error_mm": (
                round(float(self.leave_one_anchor_out_max_error_mm), 4)
                if self.leave_one_anchor_out_max_error_mm is not None
                else None
            ),
            "anchors_enclosed_area_mm2": round(float(self.anchors_enclosed_area_mm2), 2),
            "camera_T_board": (
                [list(r) for r in self.camera_T_board]
                if self.camera_T_board is not None
                else None
            ),
            "anchors": {
                str(tid): m.to_dict() for tid, m in sorted(self.anchors_by_id.items())
            },
        }

    def save_json(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def from_dict(cls, data: dict) -> "ExternalAnchorRegistration":
        if not isinstance(data, dict) or "anchors" not in data:
            raise SafetyFault("Invalid ExternalAnchorRegistration JSON payload")
        a_layout = ExternalAnchorLayout.from_dict(data["anchor_layout"])
        b_layout = AprilTag32ChessboardLayout.from_dict(data["board_layout"])
        anchors = {
            int(k): ExternalAnchorMeasurement.from_dict(v)
            for k, v in data["anchors"].items()
        }
        cam_t_raw = data.get("camera_T_board")
        cam_t = (
            tuple(tuple(float(v) for v in r) for r in cam_t_raw)
            if cam_t_raw is not None
            else None
        )
        return cls(
            layout=a_layout,
            board_layout=b_layout,
            anchors_by_id=anchors,
            provenance=str(data.get("provenance", "measured_board_relative_calibrated")),
            frame_count=int(data.get("frame_count", 1)),
            camera_id=data.get("camera_id"),
            board_pose_reprojection_rmse_px=data.get("board_pose_reprojection_rmse_px"),
            anchor_only_board_reproj_rmse_px=data.get("anchor_only_board_reproj_rmse_px"),
            anchor_only_board_rmse_mm=data.get("anchor_only_board_rmse_mm"),
            leave_one_anchor_out_rmse_mm=data.get("leave_one_anchor_out_rmse_mm"),
            leave_one_anchor_out_max_error_mm=data.get("leave_one_anchor_out_max_error_mm"),
            anchors_enclosed_area_mm2=float(data.get("anchors_enclosed_area_mm2", 0.0)),
            camera_T_board=cam_t,
        )

    @classmethod
    def load_file(cls, path: Path | str) -> "ExternalAnchorRegistration":
        p = Path(path)
        if not p.is_file():
            raise SafetyFault(f"External anchor registration file not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _polygon_area_2d(pts_xy: np.ndarray) -> float:
    """Compute unsigned area of an ordered or centroid-sorted 2D quad/polygon."""
    pts = np.asarray(pts_xy, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    x = ordered[:, 0]
    y = ordered[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _nearest_chess_corner_label(x_mm: float, y_mm: float) -> str:
    """Describe which board corner quadrant `(a1, h1, h8, a8)` lies closest to `(x_mm, y_mm)`."""
    file_lbl = "a" if x_mm < 0.0 else "h"
    rank_lbl = "1" if y_mm < 0.0 else "8"
    return f"{file_lbl}{rank_lbl}"


def detect_and_measure_external_anchors(
    image: np.ndarray,
    board_obs: AprilTag32BoardObservation,
    anchor_layout: ExternalAnchorLayout,
    *,
    intrinsics: CameraIntrinsics | None = None,
    pre_detected_markers: tuple[DetectedMarker, ...] | list[DetectedMarker] | None = None,
    require_all_anchors: bool = True,
    max_tag_size_error_mm: float = 4.0,
) -> tuple[ExternalAnchorMeasurement, ...]:
    """Detect external corner AprilTag36h11 markers and measure their coordinates in the board frame."""
    markers = (
        tuple(pre_detected_markers)
        if pre_detected_markers is not None
        else detect_apriltag_36h11_markers(image)
    )
    anchor_set = set(anchor_layout.anchor_tag_ids)
    by_id: dict[int, DetectedMarker] = {}
    for m in markers:
        mid = int(m.marker_id)
        if mid not in anchor_set:
            continue
        if m.family != anchor_layout.marker_family:
            raise SafetyFault(
                f"External anchor tag {mid} has unexpected family {m.family!r} "
                f"(expected {anchor_layout.marker_family!r})"
            )
        if mid not in APRILTAG_36H11_PATTERNS:
            raise SafetyFault(f"External anchor tag {mid} is not a valid tag36h11 code")
        if mid in by_id:
            raise SafetyFault(f"Duplicate external anchor tag ID {mid} detected in frame")
        by_id[mid] = m

    missing = sorted(anchor_set - set(by_id.keys()))
    if require_all_anchors and missing:
        raise SafetyFault(
            f"Missing required external anchor AprilTag ID(s): {missing} "
            f"(detected={sorted(by_id.keys())})"
        )

    h_i2b = board_obs.localization.h_image_to_board
    h_above_m = anchor_layout.anchor_height_m
    results: list[ExternalAnchorMeasurement] = []

    for mid in sorted(by_id.keys()):
        m = by_id[mid]
        cx_m, cy_m, cz_m = _project_image_uv_to_board_xyz_m(
            m.center_uv[0],
            m.center_uv[1],
            h_image_to_board=h_i2b,
            height_above_board_m=h_above_m,
            camera_T_board=board_obs.camera_T_board,
            intrinsics=intrinsics,
        )
        corners_b: list[tuple[float, float, float]] = []
        for cu, cv_pt in m.corners_uv:
            bx, by, bz = _project_image_uv_to_board_xyz_m(
                cu,
                cv_pt,
                h_image_to_board=h_i2b,
                height_above_board_m=h_above_m,
                camera_T_board=board_obs.camera_T_board,
                intrinsics=intrinsics,
            )
            corners_b.append((bx, by, bz))

        sides_mm: list[float] = []
        for idx in range(4):
            p0 = corners_b[idx]
            p1 = corners_b[(idx + 1) % 4]
            sides_mm.append(
                math.hypot((p1[0] - p0[0]) * 1000.0, (p1[1] - p0[1]) * 1000.0)
            )
        mean_side_mm = float(sum(sides_mm) / 4.0)
        size_err_mm = mean_side_mm - float(anchor_layout.tag_size_mm)
        if abs(size_err_mm) > float(max_tag_size_error_mm):
            raise SafetyFault(
                f"External anchor tag {mid} measured marker width {mean_side_mm:.2f} mm "
                f"differs from configured {anchor_layout.tag_size_mm:.2f} mm by {size_err_mm:+.2f} mm "
                f"(limit +-{max_tag_size_error_mm:.2f} mm)"
            )

        yaw_deg = float(
            math.degrees(
                math.atan2(
                    corners_b[1][1] - corners_b[0][1],
                    corners_b[1][0] - corners_b[0][0],
                )
            )
        )
        x_mm, y_mm = cx_m * 1000.0, cy_m * 1000.0
        results.append(
            ExternalAnchorMeasurement(
                tag_id=mid,
                center_uv=(float(m.center_uv[0]), float(m.center_uv[1])),
                corners_uv=tuple((float(c[0]), float(c[1])) for c in m.corners_uv),
                board_center_xyz_m=(cx_m, cy_m, cz_m),
                board_corners_xyz_m=tuple(corners_b),
                board_xy_mm=(x_mm, y_mm),
                measured_side_lengths_mm=tuple(sides_mm),  # type: ignore[arg-type]
                mean_measured_tag_size_mm=mean_side_mm,
                tag_size_error_mm=size_err_mm,
                board_yaw_deg=yaw_deg,
                nearest_board_corner=_nearest_chess_corner_label(x_mm, y_mm),
                confidence=float(getattr(m, "confidence", 1.0)),
            )
        )
    return tuple(results)


def _finalize_external_anchor_registration(
    *,
    per_anchor_samples: dict[int, list[ExternalAnchorMeasurement]],
    last_meas_map: dict[int, ExternalAnchorMeasurement],
    last_ref_obj_3d: np.ndarray,
    last_ref_img_2d: np.ndarray,
    ref_label: str,
    last_undistortion_applied: bool,
    board_pose_rmses: list[float],
    last_camera_T_board: tuple[tuple[float, ...], ...] | None,
    layout_with_anchors: AprilTag32ChessboardLayout,
    anchor_layout: ExternalAnchorLayout,
    eff_intrinsics: CameraIntrinsics | None,
    frame_count: int,
    provenance: str,
    max_cross_validation_error_mm: float,
    max_reprojection_error_px: float,
    require_anchors_outside_board: bool = False,
    measured_anchor_coords_mm: dict[int, tuple[float, float]] | None = None,
    output_json_path: Path | str | None = None,
) -> ExternalAnchorRegistration:
    """Average multi-frame anchor poses, check physical constraints, and run leave-one-out cross-validation."""
    averaged_anchors: dict[int, ExternalAnchorMeasurement] = {}
    anchor_centers_mm: list[tuple[float, float]] = []
    half_board_mm = 4.0 * float(layout_with_anchors.square_size_mm or 0.0)

    if measured_anchor_coords_mm is not None:
        missing_meas = [
            aid for aid in anchor_layout.anchor_tag_ids if aid not in measured_anchor_coords_mm
        ]
        if missing_meas:
            raise SafetyFault(
                f"measured_anchor_coords_mm missing required anchor IDs: {missing_meas}"
            )

    for aid in anchor_layout.anchor_tag_ids:
        samples = per_anchor_samples[aid]
        centers_uv_arr = np.asarray([s.center_uv for s in samples], dtype=float)
        corners_uv_arr = np.asarray([s.corners_uv for s in samples], dtype=float)
        centers_3d_arr = np.asarray([s.board_center_xyz_m for s in samples], dtype=float)
        corners_3d_arr = np.asarray([s.board_corners_xyz_m for s in samples], dtype=float)

        mean_uv = centers_uv_arr.mean(axis=0)
        mean_corners_uv = corners_uv_arr.mean(axis=0)
        mean_center_3d = centers_3d_arr.mean(axis=0)
        mean_corners_3d = corners_3d_arr.mean(axis=0)
        std_mm = np.std(centers_3d_arr[:, :2] * 1000.0, axis=0)
        std_px = np.std(centers_uv_arr, axis=0)

        sides_mm = tuple(
            math.hypot(
                (float(mean_corners_3d[(i + 1) % 4, 0]) - float(mean_corners_3d[i, 0])) * 1000.0,
                (float(mean_corners_3d[(i + 1) % 4, 1]) - float(mean_corners_3d[i, 1])) * 1000.0,
            )
            for i in range(4)
        )
        mean_side = float(sum(sides_mm) / 4.0)
        yaw_deg = float(
            math.degrees(
                math.atan2(
                    float(mean_corners_3d[1, 1] - mean_corners_3d[0, 1]),
                    float(mean_corners_3d[1, 0] - mean_corners_3d[0, 0]),
                )
            )
        )
        x_mm = float(mean_center_3d[0] * 1000.0)
        y_mm = float(mean_center_3d[1] * 1000.0)
        if require_anchors_outside_board and half_board_mm > 0.0:
            if abs(x_mm) <= half_board_mm and abs(y_mm) <= half_board_mm:
                raise SafetyFault(
                    f"External anchor tag {aid} center ({x_mm:.2f}, {y_mm:.2f}) mm lies inside "
                    f"the chessboard (half-width {half_board_mm:.2f} mm); place anchors 40..43 outside the board"
                )
        if measured_anchor_coords_mm is not None:
            mx_mm, my_mm = measured_anchor_coords_mm[aid]
            diff_mm = math.hypot(x_mm - float(mx_mm), y_mm - float(my_mm))
            if diff_mm > float(max_cross_validation_error_mm):
                raise SafetyFault(
                    f"Anchor {aid} visual position ({x_mm:.2f}, {y_mm:.2f}) mm disagrees with "
                    f"measured ({float(mx_mm):.2f}, {float(my_mm):.2f}) mm by {diff_mm:.2f} mm "
                    f"(limit {max_cross_validation_error_mm:.2f} mm)"
                )

        anchor_centers_mm.append((x_mm, y_mm))
        averaged_anchors[aid] = ExternalAnchorMeasurement(
            tag_id=aid,
            center_uv=(float(mean_uv[0]), float(mean_uv[1])),
            corners_uv=tuple((float(p[0]), float(p[1])) for p in mean_corners_uv),
            board_center_xyz_m=tuple(float(v) for v in mean_center_3d),  # type: ignore[arg-type]
            board_corners_xyz_m=tuple(
                tuple(float(v) for v in row) for row in mean_corners_3d  # type: ignore[misc]
            ),
            board_xy_mm=(x_mm, y_mm),
            measured_side_lengths_mm=sides_mm,  # type: ignore[arg-type]
            mean_measured_tag_size_mm=mean_side,
            tag_size_error_mm=mean_side - float(anchor_layout.tag_size_mm),
            board_yaw_deg=yaw_deg,
            nearest_board_corner=_nearest_chess_corner_label(x_mm, y_mm),
            confidence=float(np.mean([s.confidence for s in samples])),
            sample_count=len(samples),
            center_std_mm=(float(std_mm[0]), float(std_mm[1])),
            center_std_px=(float(std_px[0]), float(std_px[1])),
        )

    centers_arr = np.asarray(anchor_centers_mm, dtype=float)
    if np.linalg.matrix_rank(centers_arr - centers_arr.mean(axis=0)) < 2:
        raise SafetyFault(
            "External corner anchors are collinear; 4 non-collinear corner anchors required"
        )
    area_mm2 = _polygon_area_2d(centers_arr)
    min_expected_area_mm2 = (4.0 * float(layout_with_anchors.square_size_mm or 34.875)) ** 2
    if area_mm2 < min_expected_area_mm2:
        raise SafetyFault(
            f"External anchor polygon area {area_mm2:.1f} mm^2 is too small "
            f"(expected >= {min_expected_area_mm2:.1f} mm^2)"
        )

    anchor_obj_3d = np.vstack(
        [np.asarray(averaged_anchors[aid].board_corners_xyz_m, dtype=float) for aid in anchor_layout.anchor_tag_ids]
    )
    anchor_img_2d = np.vstack(
        [np.asarray(last_meas_map[aid].corners_uv, dtype=float) for aid in anchor_layout.anchor_tag_ids]
    )
    h_b2i_anc = estimate_homography(anchor_obj_3d[:, :2], anchor_img_2d)
    h_i2b_anc = estimate_homography(anchor_img_2d, anchor_obj_3d[:, :2])

    if eff_intrinsics is not None and cv2 is not None and hasattr(cv2, "solvePnP"):
        rvec_anc_t, tvec_anc_t, cam_t_board_anc, _ = _solve_board_pose_pnp(
            anchor_obj_3d,
            anchor_img_2d,
            eff_intrinsics,
            undistortion_applied=bool(last_undistortion_applied),
            max_reprojection_error_px=max(float(max_reprojection_error_px), 10.0),
        )
        assert cam_t_board_anc is not None and rvec_anc_t is not None and tvec_anc_t is not None
        k_mat = np.asarray(eff_intrinsics.camera_matrix_K, dtype=np.float64)
        d_vec = (
            np.zeros(5, dtype=np.float64)
            if last_undistortion_applied
            else np.asarray(eff_intrinsics.distortion_coeffs, dtype=np.float64)
        )
        proj_ref_uv, _ = cv2.projectPoints(
            last_ref_obj_3d.astype(np.float64),
            np.asarray(rvec_anc_t, dtype=np.float64),
            np.asarray(tvec_anc_t, dtype=np.float64),
            k_mat,
            d_vec,
        )
        px_errs = np.linalg.norm(proj_ref_uv.reshape(-1, 2) - last_ref_img_2d, axis=1)
        mm_errs: list[float] = []
        for idx in range(len(last_ref_img_2d)):
            bx_m, by_m, _ = _project_image_uv_to_board_xyz_m(
                float(last_ref_img_2d[idx, 0]),
                float(last_ref_img_2d[idx, 1]),
                h_image_to_board=h_i2b_anc,
                height_above_board_m=0.0,
                camera_T_board=cam_t_board_anc,
                intrinsics=eff_intrinsics,
            )
            mm_errs.append(
                math.hypot(
                    (bx_m - float(last_ref_obj_3d[idx, 0])) * 1000.0,
                    (by_m - float(last_ref_obj_3d[idx, 1])) * 1000.0,
                )
            )
        anchor_only_px_rmse = float(math.sqrt(float(np.mean(px_errs ** 2))))
        anchor_only_mm_rmse = float(math.sqrt(float(np.mean(np.asarray(mm_errs) ** 2))))
    else:
        ref_xy = last_ref_obj_3d[:, :2]
        proj_uv = project_points_2d(h_b2i_anc, ref_xy)
        proj_xy = project_points_2d(h_i2b_anc, last_ref_img_2d)
        anchor_only_px_rmse = float(
            math.sqrt(float(np.mean(np.sum((proj_uv - last_ref_img_2d) ** 2, axis=1))))
        )
        anchor_only_mm_rmse = float(
            math.sqrt(float(np.mean(np.sum(((proj_xy - ref_xy) * 1000.0) ** 2, axis=1))))
        )

    loo_errs_mm: list[float] = []
    for held_aid in anchor_layout.anchor_tag_ids:
        train_obj = np.vstack(
            [
                np.asarray(averaged_anchors[aid].board_corners_xyz_m, dtype=float)
                for aid in anchor_layout.anchor_tag_ids
                if aid != held_aid
            ]
        )
        train_img = np.vstack(
            [
                np.asarray(last_meas_map[aid].corners_uv, dtype=float)
                for aid in anchor_layout.anchor_tag_ids
                if aid != held_aid
            ]
        )
        h_loo = estimate_homography(train_img, train_obj[:, :2])
        held_uv = np.array([last_meas_map[held_aid].center_uv], dtype=float)
        pred_xy = project_points_2d(h_loo, held_uv)[0]
        true_xy = np.asarray(averaged_anchors[held_aid].board_center_xyz_m[:2], dtype=float)
        loo_errs_mm.append(float(np.linalg.norm((pred_xy - true_xy) * 1000.0)))

    loo_rmse_mm = float(math.sqrt(float(np.mean(np.asarray(loo_errs_mm) ** 2))))
    loo_max_mm = float(max(loo_errs_mm))

    if anchor_only_mm_rmse > float(max_cross_validation_error_mm):
        raise SafetyFault(
            f"External anchor vs {ref_label} cross-validation RMSE {anchor_only_mm_rmse:.3f} mm "
            f"exceeds limit {max_cross_validation_error_mm:.3f} mm"
        )
    if anchor_only_px_rmse > float(max_reprojection_error_px):
        raise SafetyFault(
            f"External anchor vs {ref_label} reprojection RMSE {anchor_only_px_rmse:.3f} px "
            f"exceeds limit {max_reprojection_error_px:.3f} px"
        )

    reg = ExternalAnchorRegistration(
        layout=anchor_layout,
        board_layout=layout_with_anchors,
        anchors_by_id=averaged_anchors,
        provenance=provenance,
        frame_count=frame_count,
        camera_id=eff_intrinsics.camera_id if eff_intrinsics is not None else None,
        board_pose_reprojection_rmse_px=(
            float(np.mean(board_pose_rmses)) if board_pose_rmses else None
        ),
        anchor_only_board_reproj_rmse_px=anchor_only_px_rmse,
        anchor_only_board_rmse_mm=anchor_only_mm_rmse,
        leave_one_anchor_out_rmse_mm=loo_rmse_mm,
        leave_one_anchor_out_max_error_mm=loo_max_mm,
        anchors_enclosed_area_mm2=area_mm2,
        camera_T_board=last_camera_T_board,
    )
    if output_json_path is not None:
        reg.save_json(output_json_path)
    return reg


def register_board_relative_external_anchors(
    frames: list[tuple[np.ndarray, float, int]] | tuple[tuple[np.ndarray, float, int], ...],
    board_layout: AprilTag32ChessboardLayout,
    anchor_layout: ExternalAnchorLayout,
    *,
    intrinsics: CameraIntrinsics | None = None,
    undistort_processor: CameraUndistortionProcessor | None = None,
    min_detected_board_tags: int = 16,
    require_all_32_board_tags: bool = False,
    max_tag_size_error_mm: float = 4.0,
    max_cross_validation_error_mm: float = 4.0,
    max_reprojection_error_px: float = 10.0,
    output_json_path: Path | str | None = None,
) -> ExternalAnchorRegistration:
    """Register 4 external corner anchors relative to the 32-AprilTag chessboard and cross-validate accuracy."""
    if not frames:
        raise SafetyFault("Cannot register external anchors with zero frames")

    layout_with_anchors = AprilTag32ChessboardLayout(
        square_size_mm=board_layout.square_size_mm,
        tag_size_mm=board_layout.tag_size_mm,
        thickness_mm=board_layout.thickness_mm,
        tag_to_square=board_layout.tag_to_square,
        marker_family=board_layout.marker_family,
        movable_piece_tag_ids=board_layout.movable_piece_tag_ids,
        board_width_mm=board_layout.board_width_mm,
        external_anchor_tag_ids=frozenset(anchor_layout.anchor_tag_ids)
        | board_layout.external_anchor_tag_ids,
    )

    per_anchor_samples: dict[int, list[ExternalAnchorMeasurement]] = {
        aid: [] for aid in anchor_layout.anchor_tag_ids
    }
    last_board_obs: AprilTag32BoardObservation | None = None
    last_meas_map: dict[int, ExternalAnchorMeasurement] = {}
    board_pose_rmses: list[float] = []
    eff_intrinsics = intrinsics

    for img, ts_s, f_idx in frames:
        work_img = np.asarray(img)
        undist_applied = False
        if undistort_processor is not None:
            work_img = undistort_processor.undistort_frame(work_img)
            undist_applied = True
            if eff_intrinsics is None:
                eff_intrinsics = undistort_processor.intrinsics
        markers = detect_apriltag_36h11_markers(work_img)
        b_obs = localize_apriltag_32_chessboard(
            work_img,
            layout_with_anchors,
            intrinsics=eff_intrinsics,
            undistort_processor=None,
            timestamp_s=ts_s,
            frame_index=f_idx,
            min_detected_board_tags=min_detected_board_tags,
            require_all_32=require_all_32_board_tags,
            reject_unregistered_non_board_tags=False,
            pre_detected_markers=markers,
        )
        if undist_applied:
            object.__setattr__(b_obs, "undistortion_applied", True)
        meas_list = detect_and_measure_external_anchors(
            work_img,
            b_obs,
            anchor_layout,
            intrinsics=eff_intrinsics,
            pre_detected_markers=markers,
            require_all_anchors=True,
            max_tag_size_error_mm=max_tag_size_error_mm,
        )
        for meas in meas_list:
            per_anchor_samples[meas.tag_id].append(meas)
            last_meas_map[meas.tag_id] = meas
        last_board_obs = b_obs
        if b_obs.pose_reprojection_rmse_px is not None:
            board_pose_rmses.append(float(b_obs.pose_reprojection_rmse_px))

    assert last_board_obs is not None
    board_tag_obj_3d = np.array(
        [layout_with_anchors.tag_center_board_xyz_m(tid) for tid in last_board_obs.detected_board_tag_ids],
        dtype=float,
    )
    board_tag_img_2d = np.array(
        [last_board_obs.tag_centers_uv[tid] for tid in last_board_obs.detected_board_tag_ids],
        dtype=float,
    )
    return _finalize_external_anchor_registration(
        per_anchor_samples=per_anchor_samples,
        last_meas_map=last_meas_map,
        last_ref_obj_3d=board_tag_obj_3d,
        last_ref_img_2d=board_tag_img_2d,
        ref_label="32-board",
        last_undistortion_applied=bool(last_board_obs.undistortion_applied),
        board_pose_rmses=board_pose_rmses,
        last_camera_T_board=last_board_obs.camera_T_board,
        layout_with_anchors=layout_with_anchors,
        anchor_layout=anchor_layout,
        eff_intrinsics=eff_intrinsics,
        frame_count=len(frames),
        provenance="measured_board_relative_calibrated",
        max_cross_validation_error_mm=max_cross_validation_error_mm,
        max_reprojection_error_px=max_reprojection_error_px,
        output_json_path=output_json_path,
    )


def discover_plain_board_fixed_anchors(
    frames: list[tuple[np.ndarray, float, int]] | tuple[tuple[np.ndarray, float, int], ...],
    *,
    intrinsics: CameraIntrinsics | None = None,
    undistort_processor: CameraUndistortionProcessor | None = None,
    apply_undistortion: bool = True,
    allow_uncalibrated_raw: bool = False,
) -> dict[str, tuple[int, ...]]:
    """Automatically classify visible tag36h11 markers around vs. inside a plain 8x8 chessboard."""
    if not frames:
        raise SafetyFault("Cannot discover fixed anchors on plain chessboard with zero frames")

    eff_intrinsics = intrinsics
    consistent_outer: set[int] | None = None
    all_in_board: set[int] = set()
    all_outer_seen: set[int] = set()

    for img, _ts_s, _f_idx in frames:
        work_img, _undist_applied, frame_intr, _det, _h_g2i, h_i2g, _rmse, _max_err = (
            _detect_plain_corners_and_homography(
                img,
                intrinsics=eff_intrinsics,
                undistort_processor=undistort_processor,
                apply_undistortion=apply_undistortion,
                allow_uncalibrated_raw=allow_uncalibrated_raw,
            )
        )
        if eff_intrinsics is None and frame_intr is not None:
            eff_intrinsics = frame_intr
        markers = detect_apriltag_36h11_markers(work_img)
        frame_outer: set[int] = set()
        for m in markers:
            mid = int(m.marker_id)
            gx, gy = project_points_2d(
                h_i2g, np.array([[float(m.center_uv[0]), float(m.center_uv[1])]], dtype=float)
            )[0]
            inside_board = 0.0 <= float(gx) <= 8.0 and 0.0 <= float(gy) <= 8.0
            if inside_board:
                all_in_board.add(mid)
            elif mid not in APRILTAG_32_BOARD_TAG_IDS:
                frame_outer.add(mid)
                all_outer_seen.add(mid)
        consistent_outer = (
            frame_outer if consistent_outer is None else (consistent_outer & frame_outer)
        )

    fixed_ids = tuple(sorted(consistent_outer or ()))
    if len(fixed_ids) < 4:
        raise SafetyFault(
            f"Expected at least 4 consistent fixed external anchor markers outside the plain "
            f"8x8 chessboard across all frames, detected consistent={list(fixed_ids)} "
            f"(ever_seen_outside={sorted(all_outer_seen)}, inside_board={sorted(all_in_board)})"
        )
    return {
        "fixed_anchor_ids": fixed_ids,
        "in_board_marker_ids": tuple(sorted(all_in_board)),
    }


def register_plain_chessboard_external_anchors(
    frames: list[tuple[np.ndarray, float, int]] | tuple[tuple[np.ndarray, float, int], ...],
    *,
    board_width_mm: float,
    a1_grid_corner: str,
    h1_grid_corner: str,
    anchor_layout: ExternalAnchorLayout,
    intrinsics: CameraIntrinsics | None = None,
    undistort_processor: CameraUndistortionProcessor | None = None,
    apply_undistortion: bool = True,
    allow_uncalibrated_raw: bool = False,
    thickness_mm: float = 10.0,
    h8_grid_corner: str | None = None,
    measured_anchor_coords_mm: dict[int, tuple[float, float]] | None = None,
    require_anchors_outside_board: bool = True,
    max_tag_size_error_mm: float = 4.0,
    max_cross_validation_error_mm: float = 4.0,
    max_reprojection_error_px: float = 10.0,
    output_json_path: Path | str | None = None,
) -> ExternalAnchorRegistration:
    """Register 4 fixed tag36h11 corner anchors relative to a verified plain 8x8 chessboard."""
    if not frames:
        raise SafetyFault("Cannot register external anchors on plain chessboard with zero frames")
    if (
        isinstance(board_width_mm, bool)
        or not isinstance(board_width_mm, (int, float))
        or not math.isfinite(float(board_width_mm))
        or float(board_width_mm) <= 0.0
    ):
        raise SafetyFault(f"board_width_mm must be finite and positive, got {board_width_mm!r}")

    bw_mm = float(board_width_mm)
    sq_mm = bw_mm / 8.0
    sq_m = sq_mm / 1000.0
    p_a1, e_file, e_rank, _, _ = _resolve_plain_board_orientation_vectors(
        a1_grid_corner, h1_grid_corner, h8_grid_corner=h8_grid_corner
    )

    layout_with_anchors = AprilTag32ChessboardLayout(
        board_width_mm=bw_mm,
        square_size_mm=sq_mm,
        tag_size_mm=min(float(anchor_layout.tag_size_mm), sq_mm),
        thickness_mm=float(thickness_mm),
        external_anchor_tag_ids=frozenset(anchor_layout.anchor_tag_ids),
    )

    grid_corners_sq = np.array(
        [[float(c + 1), float(r + 1)] for r in range(7) for c in range(7)],
        dtype=float,
    )
    delta_sq = grid_corners_sq - p_a1
    u_alg_sq = delta_sq @ e_file
    v_alg_sq = delta_sq @ e_rank
    board_49_obj_3d = np.column_stack(
        [(u_alg_sq - 4.0) * sq_m, (v_alg_sq - 4.0) * sq_m, np.zeros(49, dtype=float)]
    )

    per_anchor_samples: dict[int, list[ExternalAnchorMeasurement]] = {
        aid: [] for aid in anchor_layout.anchor_tag_ids
    }
    last_meas_map: dict[int, ExternalAnchorMeasurement] = {}
    last_img_49: np.ndarray | None = None
    last_undist_applied = False
    last_cam_t_board: tuple[tuple[float, ...], ...] | None = None
    board_pose_rmses: list[float] = []
    eff_intrinsics = intrinsics

    for img, ts_s, f_idx in frames:
        work_img, undist_applied, frame_intr, det, _, _, rmse_px, max_err_px = (
            _detect_plain_corners_and_homography(
                img,
                intrinsics=eff_intrinsics,
                undistort_processor=undistort_processor,
                apply_undistortion=apply_undistortion,
                allow_uncalibrated_raw=allow_uncalibrated_raw,
            )
        )
        if eff_intrinsics is None and frame_intr is not None:
            eff_intrinsics = frame_intr
        img_49 = np.asarray(det.corners_uv, dtype=float)
        h_b2i = estimate_homography(board_49_obj_3d[:, :2], img_49)
        h_i2b = estimate_homography(img_49, board_49_obj_3d[:, :2])
        pose_rvec, pose_tvec, cam_t_board, pose_rmse = _solve_board_pose_pnp(
            board_49_obj_3d,
            img_49,
            eff_intrinsics,
            undistortion_applied=undist_applied,
            max_reprojection_error_px=max(float(max_reprojection_error_px), 10.0),
        )
        loc = BoardLocalization(
            marker_centers_uv={"plain_center": tuple(float(x) for x in det.centroid_uv)},  # type: ignore[arg-type]
            h_board_to_image=h_b2i,
            h_image_to_board=h_i2b,
            max_reprojection_error_m=0.003,
        )
        dummy_bg = layout_with_anchors.board_geometry
        all_64 = {
            f"{f}{r}": square_to_image_uv(loc, dummy_bg, f"{f}{r}")
            for f in "abcdefgh"
            for r in "12345678"
        }
        plain_as_obs = AprilTag32BoardObservation(
            timestamp_s=float(ts_s),
            frame_index=int(f_idx),
            marker_family="tag36h11",
            stage="plain_chessboard_49_corners",
            expected_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
            detected_board_tag_ids=(),
            missing_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
            non_board_piece_or_other_tag_ids=(),
            square_by_tag_id={},
            tag_id_by_square={},
            tag_centers_uv={},
            tag_orientations_deg={},
            circular_mean_orientation_deg=0.0,
            max_orientation_deviation_deg=0.0,
            orientation_verified=True,
            localization=loc,
            reprojection_rmse_px=rmse_px,
            max_reprojection_error_px=max_err_px,
            per_tag_reprojection_error_px={},
            per_tag_reprojection_error_mm={},
            all_64_squares_uv=all_64,
            undistortion_applied=undist_applied,
            pose_rvec_rad=pose_rvec,
            pose_tvec_m=pose_tvec,
            camera_T_board=cam_t_board,
            pose_reprojection_rmse_px=pose_rmse,
            detected_markers=(),
            detected_external_anchor_tag_ids=tuple(sorted(anchor_layout.anchor_tag_ids)),
        )
        markers = detect_apriltag_36h11_markers(work_img)
        meas_list = detect_and_measure_external_anchors(
            work_img,
            plain_as_obs,
            anchor_layout,
            intrinsics=eff_intrinsics,
            pre_detected_markers=markers,
            require_all_anchors=True,
            max_tag_size_error_mm=max_tag_size_error_mm,
        )
        for meas in meas_list:
            per_anchor_samples[meas.tag_id].append(meas)
            last_meas_map[meas.tag_id] = meas
        last_img_49 = img_49
        last_undist_applied = undist_applied
        last_cam_t_board = cam_t_board
        if pose_rmse is not None:
            board_pose_rmses.append(float(pose_rmse))

    assert last_img_49 is not None
    return _finalize_external_anchor_registration(
        per_anchor_samples=per_anchor_samples,
        last_meas_map=last_meas_map,
        last_ref_obj_3d=board_49_obj_3d,
        last_ref_img_2d=last_img_49,
        ref_label="plain-chessboard-49-corners",
        last_undistortion_applied=last_undist_applied,
        board_pose_rmses=board_pose_rmses,
        last_camera_T_board=last_cam_t_board,
        layout_with_anchors=layout_with_anchors,
        anchor_layout=anchor_layout,
        eff_intrinsics=eff_intrinsics,
        frame_count=len(frames),
        provenance="measured_plain_board_external_anchors",
        max_cross_validation_error_mm=max_cross_validation_error_mm,
        max_reprojection_error_px=max_reprojection_error_px,
        require_anchors_outside_board=require_anchors_outside_board,
        measured_anchor_coords_mm=measured_anchor_coords_mm,
        output_json_path=output_json_path,
    )


MIDDLE_RANK_INNER_CORNER_PATTERN = (7, 3)


def detect_middle_rank_inner_corners(gray_u8: np.ndarray) -> np.ndarray | None:
    """Detect the 7x3 inner-corner grid of chess ranks 3..6 (rank borders 3|4, 4|5, 5|6).

    This is the only fully visible 8x4 checker block when all 32 pieces stand on ranks
    1, 2, 7 and 8. Returns (21, 2) image points in OpenCV row-major order, or None.
    """
    if cv2 is None:
        return None
    g = np.asarray(gray_u8)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.uint8)
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0) | getattr(cv2, "CALIB_CB_ACCURACY", 0)
        ok, c = cv2.findChessboardCornersSB(g, MIDDLE_RANK_INNER_CORNER_PATTERN, flags)
        if ok and c is not None and len(c) == 21:
            return np.asarray(c, dtype=float).reshape(21, 2)
    ok, c = cv2.findChessboardCorners(
        g,
        MIDDLE_RANK_INNER_CORNER_PATTERN,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if ok and c is not None and len(c) == 21:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
        c = cv2.cornerSubPix(g, c.astype(np.float32), (5, 5), (-1, -1), crit)
        return np.asarray(c, dtype=float).reshape(21, 2)
    return None


def _middle_rank_object_points_m(sq_m: float, file_sign: float, rank_sign: float) -> np.ndarray:
    """Board-frame (x a->h, y rank1->rank8, z up) points for the 7x3 grid in OpenCV order."""
    pts = []
    for j in range(3):
        for i in range(7):
            pts.append([file_sign * (i - 3) * sq_m, rank_sign * (j - 1) * sq_m, 0.0])
    return np.asarray(pts, dtype=float)


def register_external_anchors_from_middle_ranks(
    frames: list[tuple[np.ndarray, float, int]] | tuple[tuple[np.ndarray, float, int], ...],
    *,
    board_width_mm: float,
    anchor_layout: ExternalAnchorLayout,
    intrinsics: CameraIntrinsics,
    undistort_processor: CameraUndistortionProcessor | None = None,
    orientation_tag_ranks: dict[int, int],
    min_orientation_tags: int = 8,
    min_orientation_agreement: float = 0.9,
    min_square_contrast: float = 30.0,
    thickness_mm: float = 10.0,
    require_anchors_outside_board: bool = True,
    max_tag_size_error_mm: float = 4.0,
    max_cross_validation_error_mm: float = 4.0,
    max_reprojection_error_px: float = 10.0,
    output_json_path: Path | str | None = None,
) -> tuple[ExternalAnchorRegistration, dict]:
    """Register external anchors relative to the board WITHOUT clearing the pieces.

    Uses the 21 inner corners of the visible ranks 3..6. The 0/180-degree ambiguity of that
    grid is resolved from where tags with a declared start rank (`orientation_tag_ranks`,
    e.g. the printed piece-tag manifest) actually stand; mirrored (left-handed) poses are
    rejected by requiring the camera above the board (+z). The light/dark parity of the 32
    middle squares (a1 dark) is checked, which also catches a one-square grid shift.
    Returns `(registration, diagnostics)`.
    """
    if not frames:
        raise SafetyFault("Cannot register external anchors with zero frames")
    if intrinsics is None:
        raise SafetyFault("Middle-rank anchor registration requires calibrated intrinsics")
    bw_mm = float(board_width_mm)
    if not math.isfinite(bw_mm) or bw_mm <= 0.0:
        raise SafetyFault(f"board_width_mm must be finite and positive, got {board_width_mm!r}")
    sq_mm = bw_mm / 8.0
    sq_m = sq_mm / 1000.0
    undist = undistort_processor or CameraUndistortionProcessor(intrinsics)
    layout_with_anchors = AprilTag32ChessboardLayout(
        board_width_mm=bw_mm,
        square_size_mm=sq_mm,
        tag_size_mm=min(float(anchor_layout.tag_size_mm), sq_mm),
        thickness_mm=float(thickness_mm),
        external_anchor_tag_ids=frozenset(anchor_layout.anchor_tag_ids),
    )
    k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=np.float64)
    zero_d = np.zeros(5, dtype=np.float64)

    per_anchor_samples: dict[int, list[ExternalAnchorMeasurement]] = {
        aid: [] for aid in anchor_layout.anchor_tag_ids
    }
    last_meas_map: dict[int, ExternalAnchorMeasurement] = {}
    board_pose_rmses: list[float] = []
    last_obj = last_img = last_cam_t_board = None
    frame_diag: list[dict] = []
    a1_uv_per_frame: list[tuple[float, float]] = []

    for img, ts_s, f_idx in frames:
        work = undist.undistort_frame(np.asarray(img))
        gray = work if work.ndim == 2 else cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        corners = detect_middle_rank_inner_corners(gray)
        if corners is None:
            frame_diag.append({"frame_index": int(f_idx), "status": "middle_rank_grid_not_found"})
            continue
        markers = detect_apriltag_36h11_markers(work)
        centers = {int(m.marker_id): m.center_uv for m in markers}

        # Hypotheses: 4 sign combos; keep right-handed (camera above board) ones, then vote.
        hyps = []
        for fs, rs in ((1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)):
            obj = _middle_rank_object_points_m(sq_m, fs, rs)
            rvec, tvec, cam_t_board_h, rmse = _safe_pnp(obj, corners, intrinsics, max_reprojection_error_px)
            if cam_t_board_h is None:
                continue
            t = np.asarray(cam_t_board_h, dtype=float)
            cam_z = float((-t[:3, :3].T @ t[:3, 3])[2])
            if cam_z <= 0.0:
                continue  # mirrored / camera below board
            h_i2b = estimate_homography(corners, obj[:, :2])
            agree = total = 0
            for tid, rank in orientation_tag_ranks.items():
                if int(tid) not in centers:
                    continue
                y_m = project_points_2d(h_i2b, np.asarray([centers[int(tid)]], dtype=float))[0][1]
                rank_f = y_m / sq_m + 4.5  # 1-based fractional rank at board level
                total += 1
                # +-1 rank tolerates tag-height parallax (< ~0.4 square) but rejects a flipped
                # board and a grid shifted by whole ranks (same colour parity at 2-rank shifts).
                agree += int(abs(rank_f - int(rank)) <= 1.0)
            hyps.append((agree, total, fs, rs, obj, rvec, tvec, cam_t_board_h, rmse, h_i2b))
        if not hyps:
            frame_diag.append({"frame_index": int(f_idx), "status": "no_right_handed_pose"})
            continue
        hyps.sort(key=lambda h: (-h[0], h[2] < 0))
        agree, total, fs, rs, obj, rvec, tvec, cam_t_board_h, rmse, h_i2b = hyps[0]
        if total < int(min_orientation_tags):
            # Too little evidence in this frame (hand, warm-up frame): skip it, never guess.
            frame_diag.append({
                "frame_index": int(f_idx),
                "status": "orientation_evidence_insufficient",
                "reference_tags_visible": int(total),
            })
            continue
        if agree / float(total) < float(min_orientation_agreement):
            raise SafetyFault(
                f"Orientation unresolved: {agree}/{total} reference tags agree with the best "
                "a1 hypothesis; the physical start position contradicts the declared manifest"
            )
        # Square-colour parity on ranks 3..6 (a1 dark => (file+rank) even is dark).
        dark_vals, light_vals = [], []
        h_b2i = estimate_homography(obj[:, :2], corners)
        for f in range(8):
            for r in range(2, 6):
                cx, cy = (f - 3.5) * sq_m, (r - 3.5) * sq_m
                u, v = project_points_2d(h_b2i, np.asarray([[cx, cy]], dtype=float))[0]
                u2, v2 = project_points_2d(h_b2i, np.asarray([[cx + sq_m, cy]], dtype=float))[0]
                half = max(2, int(0.2 * math.hypot(u2 - u, v2 - v)))
                ui, vi = int(round(u)), int(round(v))
                patch = gray[max(0, vi - half): vi + half + 1, max(0, ui - half): ui + half + 1]
                if patch.size == 0:
                    continue
                (dark_vals if (f + r) % 2 == 0 else light_vals).append(float(np.median(patch)))
        contrast = (float(np.mean(light_vals)) - float(np.mean(dark_vals))) if dark_vals and light_vals else 0.0
        if contrast < float(min_square_contrast):
            raise SafetyFault(
                f"Square colour parity check failed (light-dark = {contrast:.1f} < {min_square_contrast}); "
                "grid may be shifted by one square or the board printing is non-standard (a1 must be dark)"
            )

        cam_t_board = cam_t_board_h
        loc = BoardLocalization(
            marker_centers_uv={"plain_center": tuple(float(x) for x in corners.mean(axis=0))},  # type: ignore[arg-type]
            h_board_to_image=h_b2i,
            h_image_to_board=h_i2b,
            max_reprojection_error_m=0.003,
        )
        all_64 = {
            f"{fl}{rk}": square_to_image_uv(loc, layout_with_anchors.board_geometry, f"{fl}{rk}")
            for fl in "abcdefgh"
            for rk in "12345678"
        }
        obs = AprilTag32BoardObservation(
            timestamp_s=float(ts_s),
            frame_index=int(f_idx),
            marker_family="tag36h11",
            stage="plain_chessboard_middle_ranks_21_corners",
            expected_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
            detected_board_tag_ids=(),
            missing_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
            non_board_piece_or_other_tag_ids=(),
            square_by_tag_id={},
            tag_id_by_square={},
            tag_centers_uv={},
            tag_orientations_deg={},
            circular_mean_orientation_deg=0.0,
            max_orientation_deviation_deg=0.0,
            orientation_verified=True,
            localization=loc,
            reprojection_rmse_px=float(rmse),
            max_reprojection_error_px=float(rmse),
            per_tag_reprojection_error_px={},
            per_tag_reprojection_error_mm={},
            all_64_squares_uv=all_64,
            undistortion_applied=True,
            pose_rvec_rad=rvec,
            pose_tvec_m=tvec,
            camera_T_board=cam_t_board,
            pose_reprojection_rmse_px=rmse,
            detected_markers=(),
            detected_external_anchor_tag_ids=tuple(sorted(anchor_layout.anchor_tag_ids)),
        )
        meas_list = detect_and_measure_external_anchors(
            work,
            obs,
            anchor_layout,
            intrinsics=intrinsics,
            pre_detected_markers=markers,
            require_all_anchors=False,
            max_tag_size_error_mm=max_tag_size_error_mm,
        )
        for meas in meas_list:
            per_anchor_samples[meas.tag_id].append(meas)
            last_meas_map[meas.tag_id] = meas
        board_pose_rmses.append(float(rmse))
        a1_uv = project_points_2d(h_b2i, np.asarray([[-3.5 * sq_m, -3.5 * sq_m]], dtype=float))[0]
        a1_uv_per_frame.append((float(a1_uv[0]), float(a1_uv[1])))
        last_obj, last_img, last_cam_t_board = obj, corners, cam_t_board
        frame_diag.append({
            "frame_index": int(f_idx),
            "status": "ok",
            "pose_rmse_px": round(float(rmse), 4),
            "orientation_votes": f"{agree}/{total}",
            "square_contrast": round(contrast, 1),
            "anchors_measured": sorted(m.tag_id for m in meas_list),
        })

    if last_obj is None:
        raise SafetyFault(
            "No frame gave a middle-rank 7x3 checker grid with sufficient orientation evidence; "
            f"cannot register anchors ({[d['status'] for d in frame_diag]})"
        )
    n_ok = len(a1_uv_per_frame)
    if n_ok < min(3, len(frames)):
        raise SafetyFault(f"Only {n_ok} usable registration frame(s); need >= {min(3, len(frames))}")
    a1_arr = np.asarray(a1_uv_per_frame, dtype=float)
    a1_spread_px = float(np.max(np.linalg.norm(a1_arr - a1_arr.mean(axis=0), axis=1)))
    if a1_spread_px > 10.0:
        raise SafetyFault(
            f"Frames disagree on where a1 is (spread {a1_spread_px:.1f} px); board moved or orientation flipped"
        )
    missing = [aid for aid, s in per_anchor_samples.items() if not s]
    if missing:
        raise SafetyFault(
            f"External anchor(s) {missing} were never measured in {len(frames)} frames; "
            "every registered anchor needs at least one measurement"
        )
    reg = _finalize_external_anchor_registration(
        per_anchor_samples=per_anchor_samples,
        last_meas_map=last_meas_map,
        last_ref_obj_3d=last_obj,
        last_ref_img_2d=last_img,
        ref_label="plain-chessboard-middle-ranks-21-corners",
        last_undistortion_applied=True,
        board_pose_rmses=board_pose_rmses,
        last_camera_T_board=last_cam_t_board,
        layout_with_anchors=layout_with_anchors,
        anchor_layout=anchor_layout,
        eff_intrinsics=intrinsics,
        frame_count=len(frames),
        provenance="measured_plain_board_middle_ranks_pieces_in_place",
        max_cross_validation_error_mm=max_cross_validation_error_mm,
        max_reprojection_error_px=max_reprojection_error_px,
        require_anchors_outside_board=require_anchors_outside_board,
        output_json_path=output_json_path,
    )
    diagnostics = {
        "frames": frame_diag,
        "frames_used": sum(1 for d in frame_diag if d["status"] == "ok"),
        "a1_corner_image_spread_px": round(a1_spread_px, 3),
        "anchor_sample_counts": {int(k): len(v) for k, v in per_anchor_samples.items()},
        "orientation_source": "declared start ranks of visible piece tags",
    }
    return reg, diagnostics


def _safe_pnp(obj, img, intrinsics, max_reprojection_error_px):
    """`_solve_board_pose_pnp` on undistorted points; returns Nones instead of raising."""
    try:
        rvec, tvec, cam_t_board, rmse = _solve_board_pose_pnp(
            obj, img, intrinsics, undistortion_applied=True,
            max_reprojection_error_px=max(float(max_reprojection_error_px), 10.0),
        )
    except SafetyFault:
        return None, None, None, None
    return rvec, tvec, cam_t_board, rmse


def localize_board_from_external_anchors(
    image: np.ndarray,
    registration: ExternalAnchorRegistration,
    *,
    intrinsics: CameraIntrinsics | None = None,
    undistortion_applied: bool = False,
    timestamp_s: float = 0.0,
    frame_index: int = 0,
    min_anchors: int = 3,
    max_reprojection_error_px: float = 10.0,
    pre_detected_markers: tuple[DetectedMarker, ...] | list[DetectedMarker] | None = None,
    board_layout: AprilTag32ChessboardLayout | None = None,
) -> AprilTag32BoardObservation:
    """Localize the chessboard pose and all 64 squares from registered external corner anchors."""
    markers = (
        tuple(pre_detected_markers)
        if pre_detected_markers is not None
        else detect_apriltag_36h11_markers(image)
    )
    reg_ids = set(registration.anchors_by_id.keys())
    found_anchors: dict[int, DetectedMarker] = {}
    for m in markers:
        mid = int(m.marker_id)
        if mid in reg_ids:
            if mid in found_anchors:
                raise SafetyFault(f"Duplicate external anchor tag {mid} detected")
            found_anchors[mid] = m

    if len(found_anchors) < max(2, int(min_anchors)):
        raise SafetyFault(
            f"Insufficient external anchors for board fallback: {len(found_anchors)} < {max(2, int(min_anchors))}"
        )

    obj_3d_corners = np.vstack(
        [
            np.asarray(registration.anchors_by_id[aid].board_corners_xyz_m, dtype=float)
            for aid in sorted(found_anchors.keys())
        ]
    )
    img_2d_corners = np.vstack(
        [
            np.asarray(found_anchors[aid].corners_uv, dtype=float)
            for aid in sorted(found_anchors.keys())
        ]
    )

    pose_rvec, pose_tvec, cam_t_board_tuple, pose_rmse_px = _solve_board_pose_pnp(
        obj_3d_corners,
        img_2d_corners,
        intrinsics,
        undistortion_applied=undistortion_applied,
        max_reprojection_error_px=max_reprojection_error_px,
    )

    active_layout = board_layout or registration.board_layout
    bg = active_layout.board_geometry

    if pose_rvec is not None and pose_tvec is not None and intrinsics is not None and cv2 is not None:
        # Derive exact z_board=0 planar homography from the 6-DOF pose on the board surface
        board_span = 4.0 * bg.square_size
        plane_pts_3d = np.array(
            [
                [-board_span, -board_span, 0.0],
                [board_span, -board_span, 0.0],
                [board_span, board_span, 0.0],
                [-board_span, board_span, 0.0],
            ],
            dtype=np.float64,
        )
        k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=np.float64)
        d_vec = (
            np.zeros(5, dtype=np.float64)
            if undistortion_applied
            else np.asarray(intrinsics.distortion_coeffs, dtype=np.float64)
        )
        proj_plane_uv, _ = cv2.projectPoints(
            plane_pts_3d,
            np.asarray(pose_rvec, dtype=np.float64),
            np.asarray(pose_tvec, dtype=np.float64),
            k_mat,
            d_vec,
        )
        plane_uv = proj_plane_uv.reshape(4, 2)
        h_b2i = estimate_homography(plane_pts_3d[:, :2], plane_uv)
        h_i2b = estimate_homography(plane_uv, plane_pts_3d[:, :2])
        proj_corners_uv, _ = cv2.projectPoints(
            obj_3d_corners.astype(np.float64),
            np.asarray(pose_rvec, dtype=np.float64),
            np.asarray(pose_tvec, dtype=np.float64),
            k_mat,
            d_vec,
        )
        err_px_arr = np.linalg.norm(proj_corners_uv.reshape(-1, 2) - img_2d_corners, axis=1)
    else:
        h_b2i = estimate_homography(obj_3d_corners[:, :2], img_2d_corners)
        h_i2b = estimate_homography(img_2d_corners, obj_3d_corners[:, :2])
        proj_uv = project_points_2d(h_b2i, obj_3d_corners[:, :2])
        err_px_arr = np.linalg.norm(proj_uv - img_2d_corners, axis=1)

    rmse_px = float(math.sqrt(float(np.mean(err_px_arr ** 2))))
    max_err_px = float(err_px_arr.max())
    if max_err_px > float(max_reprojection_error_px) * 1.5:
        raise SafetyFault(
            f"External anchor localization reprojection error {max_err_px:.3f} px exceeds limit"
        )

    loc = BoardLocalization(
        marker_centers_uv={
            f"anchor_{aid}": (
                float(found_anchors[aid].center_uv[0]),
                float(found_anchors[aid].center_uv[1]),
            )
            for aid in sorted(found_anchors.keys())
        },
        h_board_to_image=h_b2i,
        h_image_to_board=h_i2b,
        max_reprojection_error_m=0.003,
    )
    all_64_uv = {
        f"{f}{r}": square_to_image_uv(loc, bg, f"{f}{r}")
        for f in "abcdefgh"
        for r in "12345678"
    }
    return AprilTag32BoardObservation(
        timestamp_s=float(timestamp_s),
        frame_index=int(frame_index),
        marker_family=registration.layout.marker_family,
        stage="external_anchor_fallback",
        expected_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
        detected_board_tag_ids=(),
        missing_board_tag_ids=APRILTAG_32_BOARD_TAG_IDS,
        non_board_piece_or_other_tag_ids=(),
        square_by_tag_id={},
        tag_id_by_square={},
        tag_centers_uv={
            aid: (float(found_anchors[aid].center_uv[0]), float(found_anchors[aid].center_uv[1]))
            for aid in sorted(found_anchors.keys())
        },
        tag_orientations_deg={
            aid: float(found_anchors[aid].orientation_deg)
            for aid in sorted(found_anchors.keys())
        },
        circular_mean_orientation_deg=0.0,
        max_orientation_deviation_deg=0.0,
        orientation_verified=True,
        localization=loc,
        reprojection_rmse_px=rmse_px,
        max_reprojection_error_px=max_err_px,
        per_tag_reprojection_error_px={},
        per_tag_reprojection_error_mm={},
        all_64_squares_uv=all_64_uv,
        undistortion_applied=undistortion_applied,
        pose_rvec_rad=pose_rvec,
        pose_tvec_m=pose_tvec,
        camera_T_board=cam_t_board_tuple,
        pose_reprojection_rmse_px=pose_rmse_px,
        detected_markers=tuple(found_anchors[aid] for aid in sorted(found_anchors.keys())),
        detected_external_anchor_tag_ids=tuple(sorted(found_anchors.keys())),
    )


def draw_external_anchors_overlay(
    image: np.ndarray,
    anchors: tuple[ExternalAnchorMeasurement, ...] | list[ExternalAnchorMeasurement],
) -> np.ndarray:
    """Draw external corner AprilTag anchors (`A40`..`A43`) and board mm coordinates onto an image."""
    canvas = np.asarray(image)
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    else:
        canvas = canvas.copy()
    if canvas.ndim == 2:
        canvas = np.stack([canvas, canvas, canvas], axis=2)
    if cv2 is None:
        return canvas
    for anc in anchors:
        pts = np.asarray(anc.corners_uv, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (255, 0, 255), 2)
        u, v = int(round(anc.center_uv[0])), int(round(anc.center_uv[1]))
        cv2.circle(canvas, (u, v), 5, (255, 0, 255), -1)
        label = (
            f"A{anc.tag_id}({anc.board_xy_mm[0]:.1f},{anc.board_xy_mm[1]:.1f}mm "
            f"{anc.mean_measured_tag_size_mm:.1f}mm)"
        )
        cv2.putText(
            canvas,
            label,
            (max(4, u - 65), max(18, v - 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 0, 255),
            2,
        )
    return canvas



