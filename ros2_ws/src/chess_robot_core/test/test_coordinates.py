from itertools import product

import pytest

from chess_robot_core import BoardGeometry, square_indices, square_position


@pytest.fixture
def board():
    return BoardGeometry(square_size=0.05, thickness=0.02)


@pytest.mark.parametrize('square, expected', [
    ('a1', (-0.175, -0.175, 0.01)),
    ('h1', (0.175, -0.175, 0.01)),
    ('a8', (-0.175, 0.175, 0.01)),
    ('h8', (0.175, 0.175, 0.01)),
    ('e2', (0.025, -0.125, 0.01)),
    ('d5', (-0.025, 0.025, 0.01)),
])
def test_known_centers(board, square, expected):
    assert square_position(square, board) == pytest.approx(expected)


@pytest.mark.parametrize('square', ['a0', 'i4', 'z9', 'e', 'e22', '', 'E2',
                                  ' e2', 'e2 ', 'e2\n', None, 42])
def test_invalid_square(board, square):
    with pytest.raises(ValueError, match='Invalid chess square'):
        square_position(square, board)


@pytest.mark.parametrize('first, second', [('a1', 'h8'), ('a8', 'h1')])
def test_corner_symmetry(board, first, second):
    a, b = square_position(first, board), square_position(second, board)
    assert a[:2] == pytest.approx((-b[0], -b[1]))
    assert a[2] == b[2] == board.surface_z


def test_all_squares_deterministic_distinct_and_evenly_spaced(board):
    positions = {f'{file}{rank}': square_position(f'{file}{rank}', board)
                 for file, rank in product('abcdefgh', range(1, 9))}
    assert len(set(positions.values())) == 64
    for square, position in positions.items():
        assert position == square_position(square, board)
        file_index, rank_index = square_indices(square)
        assert all(abs(value) < board.width / 2 for value in position[:2])
        if file_index < 7:
            neighbor = positions[f'{chr(ord(square[0]) + 1)}{square[1]}']
            assert neighbor[0] - position[0] == pytest.approx(board.square_size)
            assert neighbor[1:] == position[1:]
        if rank_index < 7:
            neighbor = positions[f'{square[0]}{int(square[1]) + 1}']
            assert neighbor[1] - position[1] == pytest.approx(board.square_size)
            assert (neighbor[0], neighbor[2]) == (position[0], position[2])


@pytest.mark.parametrize('size', [0.03, 0.05, 0.06])
def test_geometry_is_configurable(size):
    board = BoardGeometry(size, 0.04)
    assert square_position('e2', board) == pytest.approx((size / 2, -2.5 * size, 0.02))


@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan'), True, '0.05'])
@pytest.mark.parametrize('field', ['square_size', 'thickness'])
def test_invalid_geometry(value, field):
    arguments = {'square_size': 0.05, 'thickness': 0.02, field: value}
    with pytest.raises(ValueError):
        BoardGeometry(**arguments)
