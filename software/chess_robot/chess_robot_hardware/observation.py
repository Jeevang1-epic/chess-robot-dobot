"""Camera/board observation boundary. No detector or camera data is invented."""

from dataclasses import dataclass
from typing import Protocol
import math
from .safety import SafetyFault


def _is_valid_algebraic_square(square: str) -> bool:
    return (
        isinstance(square, str)
        and len(square) == 2
        and square[0] in "abcdefgh"
        and square[1] in "12345678"
    )


@dataclass(frozen=True)
class BoardObservation:
    stamp: float
    pieces: dict[str, str]
    source: str
    confidence: float

    def verify(self, expected, *, now, max_age=0.5, minimum_confidence=0.99):
        if not (
            math.isfinite(self.stamp)
            and math.isfinite(now)
            and 0 < max_age <= 0.5
            and 0 <= now - self.stamp <= max_age
            and self.source
        ):
            raise SafetyFault("Missing/stale board observation")
        if not (
            math.isfinite(self.confidence)
            and 0 <= minimum_confidence <= self.confidence <= 1
        ):
            raise SafetyFault("Uncertain board observation")
        for square, piece in self.pieces.items():
            if not _is_valid_algebraic_square(square):
                raise ValueError(f"Invalid square name: {square!r}")
            if piece not in "PNBRQKpnbrqk" or len(piece) != 1:
                raise SafetyFault("Unknown observed piece")
        if self.pieces != expected:
            raise SafetyFault("Observed board disagrees with expected state")


class BoardObserver(Protocol):
    def observe(self) -> BoardObservation: ...


@dataclass(frozen=True)
class CameraFrame:
    """Frame metadata for later dataset alignment; image remains in a local file."""

    camera_id: str
    acquired_monotonic_s: float
    file: str
    calibration_sha256: str
