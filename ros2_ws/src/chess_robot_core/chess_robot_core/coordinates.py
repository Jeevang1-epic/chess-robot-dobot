"""Positions in metres, expressed in the board's geometric-center frame."""

from dataclasses import dataclass
from math import isfinite
import re


@dataclass(frozen=True)
class BoardGeometry:
    square_size: float
    thickness: float

    def __post_init__(self) -> None:
        for name in ('square_size', 'thickness'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{name} must be a finite positive number')
            if not isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a finite positive number')

    @property
    def width(self) -> float:
        return 8 * self.square_size

    @property
    def surface_z(self) -> float:
        return self.thickness / 2


def square_indices(square: str) -> tuple[int, int]:
    """Accept exactly a1..h8; reject uppercase, whitespace and malformed input."""
    if not isinstance(square, str) or re.fullmatch(r'[a-h][1-8]', square) is None:
        raise ValueError(f'Invalid chess square {square!r}; expected a1 through h8')
    return ord(square[0]) - ord('a'), int(square[1]) - 1


def square_position(square: str, board: BoardGeometry) -> tuple[float, float, float]:
    """Return the square center on the top surface, in board_link coordinates."""
    file_index, rank_index = square_indices(square)
    return (
        (file_index - 3.5) * board.square_size,
        (rank_index - 3.5) * board.square_size,
        board.surface_z,
    )
