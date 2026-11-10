"""Explicit configured limits; these are not inherited from the FR3."""

from dataclasses import dataclass
import numpy as np
from .geometry import vector

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class SafetyFault(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    lower: tuple
    upper: tuple
    velocity: tuple
    acceleration: tuple
    tracking: tuple
    max_age_s: float = 0.5
    period_s: float = 0.02

    def __post_init__(self):
        for name in ("lower", "upper", "velocity", "acceleration", "tracking"):
            object.__setattr__(self, name, tuple(vector(getattr(self, name), 6)))
        lo, hi, v, a, tr = [
            vector(x, 6)
            for x in (
                self.lower,
                self.upper,
                self.velocity,
                self.acceleration,
                self.tracking,
            )
        ]
        if np.any(lo >= hi) or np.any(v <= 0) or np.any(a <= 0) or np.any(tr <= 0):
            raise ValueError("Invalid joint limits")
        if not (
            np.isfinite([self.max_age_s, self.period_s]).all()
            and 0 < self.period_s < self.max_age_s <= 0.5
        ):
            raise ValueError("Invalid freshness/period limits")

    def position(self, q):
        q = vector(q, 6)
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise SafetyFault("Joint position outside configured bounds")
        return q

    def trajectory(self, start, target):
        """Rest-to-rest quintic; analytic v/a peaks plus every sampled q checked."""
        q0, q1 = self.position(start), self.position(target)
        delta = np.abs(q1 - q0)
        duration = max(
            self.period_s * 2,
            float(np.max(1.875 * delta / self.velocity)),
            float(np.max(np.sqrt((10 / np.sqrt(3)) * delta / self.acceleration))),
        )
        # Round up to a scheduler tick; no rounding down to bypass extrema.
        count = int(np.ceil(duration / self.period_s)) + 1
        duration = count * self.period_s
        result = []
        for i in range(count + 1):
            t = i * self.period_s
            u = i / count
            q = q0 + (q1 - q0) * (10 * u**3 - 15 * u**4 + 6 * u**5)
            self.position(q)
            result.append((t, q))
        return result


@dataclass(frozen=True)
class Feedback:
    sequence: int
    stamp: float
    positions: tuple
    velocity: tuple
    held_piece: str | None
    supported: bool
    board: dict
    fault: str | None = None


class FeedbackGuard:
    def __init__(self, limits):
        self.limits, self.previous = limits, None

    def check(self, sample, now, desired=None):
        if sample.fault:
            raise SafetyFault(sample.fault)
        if (
            not np.isfinite([sample.stamp, now]).all()
            or not 0 <= now - sample.stamp <= self.limits.max_age_s
        ):
            raise SafetyFault("Missing, future or stale feedback")
        q = self.limits.position(sample.positions)
        v = vector(sample.velocity, 6)
        if np.any(np.abs(v) > self.limits.velocity):
            raise SafetyFault("Measured velocity limit")
        if self.previous:
            old = self.previous
            dt = sample.stamp - old.stamp
            if sample.sequence <= old.sequence or not 0 < dt <= self.limits.max_age_s:
                raise SafetyFault("Nonadvancing or interrupted feedback")
            if np.any(np.abs(q - old.positions) / dt > self.limits.velocity):
                raise SafetyFault("Position-derived velocity limit")
            if np.any(np.abs(v - old.velocity) / dt > self.limits.acceleration):
                raise SafetyFault("Measured acceleration limit")
        if desired is not None and np.any(np.abs(q - desired) > self.limits.tracking):
            raise SafetyFault("Joint tracking error")
        self.previous = sample
        return q
