"""Overhead camera pipeline: AprilTag tag36h11 / ArUco localization, 64-square extraction, piece recognition and robot calibration.

Uses cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11) when OpenCV
is available, and includes the exact DICT_APRILTAG_36h11 6x6 bit dictionary plus a
pure-Python/NumPy PNG & grid decoder so offline environments without C++ cv2
produce identical tag36h11 decoding across all rotations.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import struct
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
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector.detectMarkers(gray_u8)
    return cv2.aruco.detectMarkers(gray_u8, aruco_dict, parameters=params)


def _opencv_detect_apriltag_36h11(gray_u8: np.ndarray):
    """Run cv2.aruco DICT_APRILTAG_36h11 across OpenCV 4.6 (detectMarkers) and 4.7+ (ArucoDetector).

    Performs primary detection with default parameters, followed by a wide-window CLAHE /
    multi-scale recovery pass so tags under illumination gradients, perspective tilt,
    inverted polarity, or high-resolution (2592x1944) large cell sizes are not missed.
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

    # Secondary pass: wide adaptive threshold window + CLAHE contrast normalization + inverted marker support
    try:
        if hasattr(cv2, "createCLAHE"):
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enh_u8 = clahe.apply(gray_u8)
        else:
            enh_u8 = gray_u8
        c_enh, ids_enh, _ = _opencv_detect_apriltag_36h11_single_pass(
            enh_u8, win_max=73, win_step=10, detect_inverted=True
        )
        if ids_enh is not None:
            for c, mid in zip(c_enh, ids_enh.flatten()):
                mid_int = int(mid)
                pts = np.asarray(c, dtype=np.float32).reshape(4, 2)
                if mid_int not in seen_ids and not _AlreadyNearExisting(pts):
                    merged_corners.append(c)
                    merged_ids.append(mid_int)
                    seen_ids.add(mid_int)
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
                half_u8, win_max=53, win_step=10, detect_inverted=True
            )
            if ids_half is not None:
                for c, mid in zip(c_half, ids_half.flatten()):
                    mid_int = int(mid)
                    pts_full = np.asarray(c, dtype=np.float32).reshape(4, 2) * 2.0
                    if mid_int not in seen_ids and not _AlreadyNearExisting(pts_full):
                        merged_corners.append(pts_full.reshape(1, 4, 2))
                        merged_ids.append(mid_int)
                        seen_ids.add(mid_int)
        except Exception:
            pass

    if not merged_ids:
        return (), None, rejected
    return tuple(merged_corners), np.array(merged_ids, dtype=np.int32).reshape(-1, 1), rejected


def _sample_binary_grid_raw(
    patch: np.ndarray, n_cells: int, *, low_ambig: float = 95.0, high_ambig: float = 160.0, thresh: float = 127.5
) -> np.ndarray | None:
    h, w = patch.shape
    bits = np.zeros((n_cells, n_cells), dtype=np.uint8)
    for gr in range(n_cells):
        y_start = int(round((gr + 0.2) * h / float(n_cells)))
        y_end = max(y_start + 1, int(round((gr + 0.8) * h / float(n_cells))))
        for gc in range(n_cells):
            x_start = int(round((gc + 0.2) * w / float(n_cells)))
            x_end = max(x_start + 1, int(round((gc + 0.8) * w / float(n_cells))))
            cell_mean = float(patch[y_start:y_end, x_start:x_end].mean())
            if low_ambig < cell_mean < high_ambig:
                return None
            bits[gr, gc] = 1 if cell_mean >= thresh else 0
    return bits


def _sample_binary_grid(patch: np.ndarray, n_cells: int) -> np.ndarray | None:
    bits = _sample_binary_grid_raw(patch, n_cells)
    if bits is not None:
        return bits
    # Local contrast normalization fallback for dimly lit or shadowed rank bands
    p10 = float(np.percentile(patch, 10))
    p90 = float(np.percentile(patch, 90))
    if p90 - p10 < 45.0:
        return None
    norm_patch = np.clip((patch - p10) * (255.0 / (p90 - p10)), 0.0, 255.0)
    return _sample_binary_grid_raw(
        norm_patch, n_cells, low_ambig=90.0, high_ambig=165.0, thresh=127.5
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
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        if arr.shape[2] not in (1, 3, 4):
            raise SafetyFault("Invalid overhead camera image channels for AprilTag detection")
        arr = arr[:, :, :3].mean(axis=2)
    if (
        arr.ndim != 2
        or arr.shape[0] < 16
        or arr.shape[1] < 16
        or not np.isfinite(arr).all()
    ):
        raise SafetyFault("Invalid overhead camera image array for AprilTag detection")

    found_by_id: dict[int, DetectedMarker] = {}

    # 1. OpenCV DICT_APRILTAG_36h11 detector when cv2.aruco is available
    if cv2 is not None and hasattr(cv2, "aruco"):
        gray_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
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
            s0 = float(np.linalg.norm(pts[1] - pts[0]))
            s1 = float(np.linalg.norm(pts[2] - pts[1]))
            if s0 < 16.0 or s1 < 16.0 or not (0.5 <= s0 / max(s1, 1e-6) <= 2.0):
                continue
            rcx = float(pts[:, 0].mean())
            rcy = float(pts[:, 1].mean())
            if any(
                math.hypot(rcx - m.center_uv[0], rcy - m.center_uv[1])
                <= max(s0, s1) * 0.35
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
            c2, ids2, _ = _opencv_detect_apriltag_36h11_single_pass(cleaned)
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
        labeled, num_features = _label_connected_dark(dark)

        for label_idx in range(1, num_features + 1):
            ys, xs = np.where(labeled == label_idx)
            if len(xs) < 64:
                continue
            r0, r1 = int(ys.min()), int(ys.max()) + 1
            c0, c1 = int(xs.min()), int(xs.max()) + 1
            h, w = r1 - r0, c1 - c0
            if h < 16 or w < 16 or abs(h - w) > max(6, int(0.25 * max(h, w))):
                continue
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
    labeled, num_features = _label_connected_dark(dark)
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


def draw_apriltag_overlay(
    image: np.ndarray, report: FrameDetectionReport
) -> np.ndarray:
    """Draw visible marker outlines, corner indices, centers, IDs, and status banner on a frame."""
    arr = np.clip(np.round(np.asarray(image, dtype=float)), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        canvas = np.stack([arr, arr, arr], axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        canvas = arr[:, :, :3].copy()
    else:
        raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")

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
        exposure_time_us: float | None = 20000.0,
        gain_db: float | None = 8.0,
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
                pixel_format=_get_enum("PixelFormat"),
                exposure_auto=_get_enum("ExposureAuto"),
                exposure_time_us=_get_float("ExposureTime"),
                gain_auto=_get_enum("GainAuto"),
                gain_db=_get_float("Gain"),
                acquisition_frame_rate_fps=_get_float("AcquisitionFrameRate"),
            )

            cam.MV_CC_SetEnumValue("AcquisitionMode", 2)  # Continuous
            cam.MV_CC_SetEnumValue("TriggerMode", 0)  # Off
            if hasattr(cam, "MV_CC_SetImageNodeNum"):
                cam.MV_CC_SetImageNodeNum(8)
            if self.requested_exposure_us is not None:
                cam.MV_CC_SetEnumValue("ExposureAuto", 0)
                cam.MV_CC_SetFloatValue(
                    "ExposureTime", float(self.requested_exposure_us)
                )
            if self.requested_gain_db is not None:
                cam.MV_CC_SetEnumValue("GainAuto", 0)
                cam.MV_CC_SetFloatValue("Gain", float(self.requested_gain_db))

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

    # Check if reversing the entire corner order (180-deg flip) is needed for canonical +u/+v direction
    row_vec = grid[0, -1] - grid[0, 0]
    if row_vec[0] < -1e-6 or (abs(row_vec[0]) <= 1e-6 and row_vec[1] < 0.0):
        grid = grid[::-1, ::-1, :].copy()
        row_vec = grid[0, -1] - grid[0, 0]

    # For symmetric square grids (rows == cols), ensure right-handed 2D image basis (det([row_vec, col_vec]) > 0)
    col_vec = grid[-1, 0] - grid[0, 0]
    cross_z = float(row_vec[0] * col_vec[1] - row_vec[1] * col_vec[0])
    if cross_z < 0.0 and rows == cols:
        grid = np.transpose(grid, (1, 0, 2)).copy()
        row_vec = grid[0, -1] - grid[0, 0]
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
                    cv2.imshow(win_name, overlay)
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

        object.__setattr__(self, "square_size_mm", sq_mm)
        object.__setattr__(self, "board_width_mm", bw_mm)
        object.__setattr__(self, "tag_size_mm", tg_mm)
        object.__setattr__(self, "thickness_mm", th_mm)
        object.__setattr__(self, "tag_to_square", dict(raw_map))
        object.__setattr__(self, "movable_piece_tag_ids", piece_ids)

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
            # 1) Try standard + multi-pass detector on the rectified square patch
            sub_markers = detect_apriltag_36h11_markers(patch)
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
        else:
            if (
                reject_unregistered_non_board_tags
                and mid not in layout.movable_piece_tag_ids
            ):
                raise SafetyFault(
                    f"Unrecognized non-board AprilTag ID {mid} detected during board localization "
                    "(not in board tags 0..31 or registered movable_piece_tag_ids)"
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
        obj_3d = np.vstack(obj_3d_list)
        img_2d = np.vstack(img_2d_list)
        k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=np.float64)
        d_vec = (
            np.zeros(5, dtype=np.float64)
            if undist_applied
            else np.asarray(intrinsics.distortion_coeffs, dtype=np.float64)
        )
        ok_pnp, rvec_sol, tvec_sol = cv2.solvePnP(
            obj_3d,
            img_2d,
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
        proj_pnp, _ = cv2.projectPoints(obj_3d, rvec_sol, tvec_sol, k_mat, d_vec)
        pnp_diff = proj_pnp.reshape(-1, 2) - img_2d
        pose_rmse_px = float(math.sqrt(float(np.mean(np.sum(pnp_diff * pnp_diff, axis=1)))))
        if pose_rmse_px > float(max_reprojection_error_px) * 1.5:
            raise SafetyFault(
                f"solvePnP 3D pose reprojection RMSE {pose_rmse_px:.3f} px exceeds safe bound"
            )
        t_4x4 = np.eye(4, dtype=float)
        t_4x4[:3, :3] = r_mat
        t_4x4[:3, 3] = t_flat
        pose_rvec = tuple(float(x) for x in rvec_sol.flatten())  # type: ignore[assignment]
        pose_tvec = tuple(float(x) for x in t_flat)  # type: ignore[assignment]
        cam_t_board_tuple = tuple(tuple(float(v) for v in row) for row in t_4x4)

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
    )


def draw_apriltag_32_board_overlay(
    image: np.ndarray,
    observation: AprilTag32BoardObservation,
) -> np.ndarray:
    """Draw annotated evidence image for the 32-AprilTag chessboard localization."""
    canvas = _ensure_bgr_uint8(image)
    if cv2 is None:
        return canvas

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
        sq = observation.square_by_tag_id.get(m.marker_id, "?")
        cv2.putText(
            canvas,
            f"{m.marker_id}:{sq}",
            (cx - 18, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (50, 255, 255),
            1,
        )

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

    def __post_init__(self):
        tid = int(self.tag_id)
        if tid in APRILTAG_32_BOARD_TAG_IDS:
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
            if spec.tag_id in APRILTAG_32_BOARD_TAG_IDS:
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
    def default_32_pieces(cls, *, default_tag_height_mm: float = 0.0) -> "AprilTag32PieceRegistry":
        """Create standard 32-piece registry using tag IDs 32..63 (White 32..47 on ranks 1..2, Black 48..63 on ranks 7..8)."""
        back_rank_white = ["R", "N", "B", "Q", "K", "B", "N", "R"]
        back_rank_black = ["r", "n", "b", "q", "k", "b", "n", "r"]
        specs: dict[int, AprilTag32PieceSpec] = {}
        tid = 32
        # White rank 1 (a1..h1): 32..39
        for f_idx, f in enumerate("abcdefgh"):
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol=back_rank_white[f_idx],
                starting_square=f"{f}1",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # White rank 2 (a2..h2): 40..47
        for f in "abcdefgh":
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol="P",
                starting_square=f"{f}2",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # Black rank 7 (a7..h7): 48..55
        for f in "abcdefgh":
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol="p",
                starting_square=f"{f}7",
                tag_height_mm=default_tag_height_mm,
            )
            tid += 1
        # Black rank 8 (a8..h8): 56..63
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

    def to_dict(self) -> dict:
        return {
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
        }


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

    def to_dict(self) -> dict:
        return {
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

    def to_dict(self) -> dict:
        return {
            "status": "APRILTAG_32_BOARD_AND_PIECE_FRAME",
            "timestamp_s": round(float(self.timestamp_s), 6),
            "frame_index": int(self.frame_index),
            "using_cached_board_reference": bool(self.using_cached_board_reference),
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

    def to_jsonl_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


class AprilTagBoardAndPieceTracker:
    """Real-time tracker for the stationary 32-AprilTag chessboard and movable piece AprilTags (>= 32).

    Enforces:
      - Strict separation between board square tags (0..31) and piece tags (>= 32).
      - Stationary board 6-DOF pose and homography updates (with safe fallback to the last verified
        stationary board reference when pieces partially occlude board rank tags during play).
      - Calibrated piece position mapping in millimetres to chess squares (a1..h8) with border
        ambiguity rejection (`max_square_radius_ratio`).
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
        max_occlusion_frames: int = 30,
        max_frame_gap_s: float = 2.0,
        min_board_tags_during_play: int = 4,
        require_both_rank_bands: bool = True,
    ) -> None:
        self.piece_registry = (
            piece_registry
            if piece_registry is not None
            else AprilTag32PieceRegistry.default_32_pieces()
        )
        # Ensure layout registers the movable piece tag IDs so board localization recognizes them
        merged_piece_ids = frozenset(layout.movable_piece_tag_ids | self.piece_registry.tag_ids)
        self.layout = AprilTag32ChessboardLayout(
            square_size_mm=layout.square_size_mm,
            tag_size_mm=layout.tag_size_mm,
            thickness_mm=layout.thickness_mm,
            tag_to_square=layout.tag_to_square,
            marker_family=layout.marker_family,
            movable_piece_tag_ids=merged_piece_ids,
            board_width_mm=layout.board_width_mm,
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

        self._last_board_obs: AprilTag32BoardObservation | None = None
        self._last_timestamp_s: float | None = None
        self._frame_counter: int = 0
        self._tracks: dict[int, PieceTrackState] = {}
        self._transition_history: list[DetectedChessTransition] = []

    @property
    def transition_history(self) -> tuple[DetectedChessTransition, ...]:
        return tuple(self._transition_history)

    @property
    def tracks(self) -> dict[int, PieceTrackState]:
        return dict(self._tracks)

    def _map_board_xy_m_to_square(
        self, x_m: float, y_m: float
    ) -> tuple[str | None, float, bool]:
        """Map board coordinates `(x_m, y_m)` to `(square, dist_to_center_mm, is_ambiguous)`."""
        sq_m = self.layout.square_size_m
        col_f = x_m / sq_m + 3.5
        row_f = y_m / sq_m + 3.5
        col_idx = int(round(col_f))
        row_idx = int(round(row_f))
        if col_idx < 0 or col_idx > 7 or row_idx < 0 or row_idx > 7:
            dist_mm = math.hypot(col_f - max(0, min(7, col_idx)), row_f - max(0, min(7, row_idx))) * sq_m * 1000.0
            return None, float(dist_mm), True
        sq = f"{'abcdefgh'[col_idx]}{row_idx + 1}"
        cx_m, cy_m, _ = square_position(sq, self.layout.board_geometry)
        dist_m = math.hypot(x_m - cx_m, y_m - cy_m)
        dist_mm = dist_m * 1000.0
        max_radius_m = self.max_square_radius_ratio * sq_m
        is_ambiguous = dist_m > max_radius_m
        return (None if is_ambiguous else sq), float(dist_mm), bool(is_ambiguous)

    def _estimate_marker_reproj_error_px(
        self, marker: DetectedMarker, h_board_to_img: np.ndarray, h_img_to_board: np.ndarray
    ) -> float:
        """Compute round-trip homography consistency residual in pixels for a piece marker."""
        corners_uv = np.array(marker.corners_uv, dtype=float)
        corners_b = project_points_2d(h_img_to_board, corners_uv)
        reproj_uv = project_points_2d(h_board_to_img, corners_b)
        err = np.linalg.norm(reproj_uv - corners_uv, axis=1)
        return float(math.sqrt(float(np.mean(err ** 2))))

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

        # Check for duplicate marker IDs in the same frame
        seen_ids: set[int] = set()
        for m in all_markers:
            mid = int(m.marker_id)
            if mid in seen_ids:
                raise SafetyFault(
                    f"Duplicate AprilTag marker ID {mid} detected in tracking frame {f_idx}"
                )
            seen_ids.add(mid)
            if (
                reject_unregistered_tags
                and mid not in APRILTAG_32_BOARD_TAG_IDS
                and mid not in self.piece_registry.tag_ids
            ):
                raise SafetyFault(
                    f"Unregistered AprilTag ID {mid} detected: neither a board tag (0..31) "
                    "nor a registered movable piece tag"
                )

        using_cached_board = False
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
            )
            self._last_board_obs = board_obs
        except SafetyFault:
            if self._last_board_obs is None:
                raise
            board_obs = self._last_board_obs
            using_cached_board = True

        h_i2b = board_obs.localization.h_image_to_board
        h_b2i = board_obs.localization.h_board_to_image

        piece_obs_list: list[TrackedPieceObservation] = []
        rejected_ambiguous: list[int] = []
        observed_piece_map: dict[int, TrackedPieceObservation] = {}

        for m in all_markers:
            mid = int(m.marker_id)
            if mid in APRILTAG_32_BOARD_TAG_IDS:
                continue
            if mid not in self.piece_registry.tag_ids:
                rejected_ambiguous.append(mid)
                continue

            spec = self.piece_registry.pieces_by_tag_id[mid]
            pt_uv = np.array([[m.center_uv[0], m.center_uv[1]]], dtype=float)
            pt_b_m = project_points_2d(h_i2b, pt_uv)[0]
            x_m, y_m = float(pt_b_m[0]), float(pt_b_m[1])

            # Optional 3D height parallax correction when camera 6-DOF pose and piece tag_height_mm > 0 are known
            if (
                spec.tag_height_mm > 0.0
                and board_obs.camera_T_board is not None
                and self.intrinsics is not None
            ):
                # Ray-plane intersection at z_board = tag_height_m
                z_h = spec.tag_height_mm / 1000.0
                t_cb = np.asarray(board_obs.camera_T_board, dtype=float)
                r_cb = t_cb[:3, :3]
                p_cb = t_cb[:3, 3]
                k_mat = np.asarray(self.intrinsics.camera_matrix_K, dtype=float)
                ray_cam = np.linalg.inv(k_mat) @ np.array([m.center_uv[0], m.center_uv[1], 1.0], dtype=float)
                ray_b = r_cb.T @ ray_cam
                cam_orig_b = -r_cb.T @ p_cb
                if abs(float(ray_b[2])) > 1e-6:
                    lam = (z_h - float(cam_orig_b[2])) / float(ray_b[2])
                    if lam > 0.0:
                        hit_b = cam_orig_b + lam * ray_b
                        x_m, y_m = float(hit_b[0]), float(hit_b[1])

            x_mm, y_mm = x_m * 1000.0, y_m * 1000.0
            sq, dist_mm, is_ambig = self._map_board_xy_m_to_square(x_m, y_m)
            reproj_px = self._estimate_marker_reproj_error_px(m, h_b2i, h_i2b)
            conf = float(getattr(m, "confidence", 1.0))
            if is_ambig or sq is None:
                rejected_ambiguous.append(mid)

            p_obs = TrackedPieceObservation(
                tag_id=mid,
                piece_symbol=spec.piece_symbol,
                piece_color=spec.color,
                center_uv=(float(m.center_uv[0]), float(m.center_uv[1])),
                board_xy_mm=(x_mm, y_mm),
                square=sq,
                distance_to_square_center_mm=dist_mm,
                confidence=conf,
                reprojection_error_px=reproj_px,
                orientation_deg=float(m.orientation_deg),
                ambiguous_square=is_ambig,
            )
            piece_obs_list.append(p_obs)
            observed_piece_map[mid] = p_obs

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
                    consec = 1 if (cand_sq is not None and not obs.ambiguous_square) else 0
                    is_stable = consec >= self.min_stable_frames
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
                        disp_mm <= self.movement_threshold_mm
                        and obs.square is not None
                        and not obs.ambiguous_square
                        and obs.square == prev.candidate_square
                    )
                    if is_step_stationary:
                        consec = prev.consecutive_stable_frames + 1
                        cand_sq = obs.square
                    elif obs.square is not None and not obs.ambiguous_square:
                        consec = 1
                        cand_sq = obs.square
                    else:
                        consec = 0
                        cand_sq = None

                    prev_stable_sq = prev.stable_square
                    if consec >= self.min_stable_frames and cand_sq is not None:
                        new_status = "STABLE"
                        new_stable_sq = cand_sq
                        if prev_stable_sq is not None and new_stable_sq != prev_stable_sq:
                            # Verified transition prev_stable_sq -> new_stable_sq!
                            bx0, by0, _ = square_position(prev_stable_sq, self.layout.board_geometry)
                            bx1, by1, _ = square_position(new_stable_sq, self.layout.board_geometry)
                            move_disp_mm = math.hypot(bx1 - bx0, by1 - by0) * 1000.0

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
        )


def draw_apriltag_board_and_piece_tracking_overlay(
    image: np.ndarray,
    report: AprilTag32BoardAndPieceFrameReport,
) -> np.ndarray:
    """Render an annotated camera preview showing board localization, piece tracks, and transitions."""
    canvas = draw_apriltag_32_board_overlay(image, report.board_observation)
    if cv2 is None:
        return canvas

    for p_obs in report.piece_observations:
        u, v = int(round(p_obs.center_uv[0])), int(round(p_obs.center_uv[1]))
        tr = report.piece_tracks.get(p_obs.tag_id)
        status = tr.status if tr is not None else "MOVING"
        if p_obs.ambiguous_square:
            color = (0, 0, 255)
        elif status == "STABLE":
            color = (255, 180, 0)
        else:
            color = (0, 165, 255)
        cv2.circle(canvas, (u, v), 10, color, 2)
        sq_label = p_obs.square or "?"
        label = f"P{p_obs.tag_id}({p_obs.piece_symbol}@{sq_label}:{status})"
        cv2.putText(
            canvas,
            label,
            (u - 28, v + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
        )

    if report.detected_transitions:
        last_tr = report.detected_transitions[-1]
        move_banner = (
            f"Move: {last_tr.piece_symbol} {last_tr.from_square}->{last_tr.to_square} "
            f"({last_tr.board_displacement_mm:.1f}mm)"
        )
        cv2.putText(
            canvas,
            move_banner,
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 220, 255),
            2,
        )
    return canvas


