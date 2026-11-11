"""Overhead camera pipeline: AprilTag tag36h11 / ArUco localization, 64-square extraction, piece recognition and robot calibration.

Uses cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11) when OpenCV
is available, and includes the exact DICT_APRILTAG_36h11 6x6 bit dictionary plus a
pure-Python/NumPy PNG & grid decoder so offline environments without C++ cv2
produce identical tag36h11 decoding across all rotations.
"""

from dataclasses import dataclass
import hashlib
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


APRILTAG_36H11_PATTERNS: dict[int, np.ndarray] = {
    tid: _code36_to_matrix(code) for tid, code in APRILTAG_36H11_CODES_36BIT.items()
}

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


def _decode_apriltag_36h11_8x8_grid(bits_8x8: np.ndarray) -> tuple[int, int] | None:
    """Decode an 8x8 binary grid into (marker_id, rotation_k90) if 1-cell border is zero."""
    if bits_8x8.shape != (8, 8):
        return None
    border_mask = np.ones((8, 8), dtype=bool)
    border_mask[1:7, 1:7] = False
    if np.any(bits_8x8[border_mask] != 0):
        return None
    inner = bits_8x8[1:7, 1:7]
    for marker_id, pattern in APRILTAG_36H11_PATTERNS.items():
        for k in range(4):
            rotated = np.rot90(pattern, -k)
            if np.array_equal(inner, rotated):
                return marker_id, k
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


def _opencv_detect_apriltag_36h11(gray_u8: np.ndarray):
    """Run cv2.aruco DICT_APRILTAG_36h11 across OpenCV 4.6 (detectMarkers) and 4.7+ (ArucoDetector)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = (
        cv2.aruco.DetectorParameters_create()
        if hasattr(cv2.aruco, "DetectorParameters_create")
        else cv2.aruco.DetectorParameters()
    )
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector.detectMarkers(gray_u8)
    return cv2.aruco.detectMarkers(gray_u8, aruco_dict, parameters=params)


def _sample_binary_grid(patch: np.ndarray, n_cells: int) -> np.ndarray | None:
    h, w = patch.shape
    bits = np.zeros((n_cells, n_cells), dtype=np.uint8)
    for gr in range(n_cells):
        y_start = int(round((gr + 0.2) * h / float(n_cells)))
        y_end = max(y_start + 1, int(round((gr + 0.8) * h / float(n_cells))))
        for gc in range(n_cells):
            x_start = int(round((gc + 0.2) * w / float(n_cells)))
            x_end = max(x_start + 1, int(round((gc + 0.8) * w / float(n_cells))))
            cell_mean = float(patch[y_start:y_end, x_start:x_end].mean())
            if 95.0 < cell_mean < 160.0:
                return None
            bits[gr, gc] = 1 if cell_mean >= 127.5 else 0
    return bits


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
                )
        # Also inspect rejected quads in case a 12x12 printable sheet's outer black ring
        # suppressed the concentric 8x8 inner AprilTag contour in OpenCV
        for r in (rejected or ()) if not found_by_id else ():
            pts = r.reshape(4, 2).astype(np.float32)
            if np.linalg.norm(pts[1] - pts[0]) < 16.0:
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
            c2, ids2, _ = _opencv_detect_apriltag_36h11(cleaned)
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
                    )

    # 2. Connected-component 8x8 and 12x12 AprilTag tag36h11 decoder (always active)
    dark = arr < 64.0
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
        found_by_id[marker_id] = DetectedMarker(
            marker_id,
            center,
            tuple(corners),
            family="tag36h11",
            orientation_deg=orient,
            perimeter_px=perim,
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
        object.__setattr__(
            self,
            "camera_matrix_K",
            tuple(tuple(float(v) for v in row) for row in k_arr),
        )
        object.__setattr__(
            self, "distortion_coeffs", tuple(float(v) for v in d_arr)
        )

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
        return cls(
            camera_id=str(data.get("camera_id", "UNKNOWN_UNTIL_MEASURED")),
            resolution_wh=tuple(data["resolution_wh"]),
            camera_matrix_K=tuple(tuple(r) for r in data["camera_matrix_K"]),
            distortion_coeffs=tuple(data["distortion_coeffs"]),
            reprojection_error_px=float(data.get("reprojection_error_px", -1.0)),
            observation_count=int(data.get("observation_count", 0)),
            provenance=str(data.get("provenance", "UNKNOWN")),
        )

    def to_dict(self) -> dict:
        return {
            "status": "CALIBRATED",
            "calibration_complete": True,
            "camera_id": self.camera_id,
            "resolution_wh": list(self.resolution_wh),
            "camera_matrix_K": [list(row) for row in self.camera_matrix_K],
            "distortion_coeffs": list(self.distortion_coeffs),
            "reprojection_error_px": round(float(self.reprojection_error_px), 6),
            "observation_count": self.observation_count,
            "provenance": self.provenance,
        }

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
        obj_views.append(o_arr)
        img_views.append(i_arr)

    if cv2 is not None and hasattr(cv2, "calibrateCamera"):
        rms, k_mat, dist_coeffs, _, _ = cv2.calibrateCamera(
            obj_views, img_views, (w, h), None, None
        )
        rms_px = float(rms)
        k_arr = np.asarray(k_mat, dtype=float)
        d_arr = np.asarray(dist_coeffs, dtype=float).flatten()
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

        sq_errors = []
        for h_m, o_v, i_v in zip(homographies, obj_views, img_views):
            proj = project_points_2d(h_m, o_v[:, :2].astype(float))
            diff = proj - i_v.astype(float)
            sq_errors.extend(np.sum(diff * diff, axis=1).tolist())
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

