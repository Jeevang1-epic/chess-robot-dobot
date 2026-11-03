"""Measured rigid calibration; the existing board-center convention is reused."""

from dataclasses import dataclass
import numpy as np
from chess_robot_core import BoardGeometry, square_position


def vector(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite values")
    return a


def transform(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError("Expected finite homogeneous transform")
    r = a[:3, :3]
    if (
        not np.allclose(a[3], [0, 0, 0, 1], atol=1e-12, rtol=0)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-9, rtol=0)
        or abs(np.linalg.det(r) - 1) > 1e-9
    ):
        raise ValueError("Transform must be rigid, right-handed and unscaled")
    return a


def fit_rigid(board_points, base_points, *, max_error_m):
    """No scale fitting. Require at least four distributed, paired measurements."""
    a, b = np.asarray(board_points, float), np.asarray(base_points, float)
    if (
        a.ndim != 2
        or a.shape[1:] != (3,)
        or len(a) < 4
        or b.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.isfinite(max_error_m)
        or max_error_m <= 0
    ):
        raise ValueError("Malformed calibration measurements")
    ac, bc = a - a.mean(0), b - b.mean(0)
    if min(np.linalg.matrix_rank(ac), np.linalg.matrix_rank(bc)) < 2:
        raise ValueError("Calibration points are collinear")
    u, _, vt = np.linalg.svd(ac.T @ bc)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ correction @ u.T
    t = b.mean(0) - r @ a.mean(0)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = r, t
    residuals = np.linalg.norm(a @ r.T + t - b, axis=1)
    if float(residuals.max()) > max_error_m:
        raise ValueError("Calibration residual exceeds requested limit")
    return transform(result), residuals.tolist()


@dataclass(frozen=True)
class BoardCalibration:
    square_size_m: float
    thickness_m: float
    base_T_board: tuple
    provenance: str

    def __post_init__(self):
        BoardGeometry(self.square_size_m, self.thickness_m)
        matrix = transform(self.base_T_board).copy()
        matrix.setflags(write=False)
        object.__setattr__(self, "_matrix", matrix)
        object.__setattr__(self, "base_T_board", tuple(map(tuple, matrix)))
        if self.provenance not in (
            "synthetic_test_fixture",
            "measured_unqualified",
            "measured_reviewed",
        ):
            raise ValueError("Calibration provenance required")

    def square(self, name, height=0.0):
        if not np.isfinite(height):
            raise ValueError("Nonfinite height")
        local = np.array(
            square_position(name, BoardGeometry(self.square_size_m, self.thickness_m))
        )
        local[2] += height
        t = self._matrix
        return t[:3, :3] @ local + t[:3, 3]

    def raised(self, base_point, height):
        return vector(base_point, 3) + self._matrix[:3, 2] * height

    def board_point(self, base_point):
        t = self._matrix
        return t[:3, :3].T @ (vector(base_point, 3) - t[:3, 3])
