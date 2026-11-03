import os
import chess
import pytest
from chess_robot_hardware.chess_logic import (
    legal_intent,
    UnsupportedMove,
    stockfish_move,
    occupancy,
)
from chess_robot_hardware.mock import MockDriver
from chess_robot_hardware.execution import Session, EpisodeLog
from chess_robot_hardware.safety import SafetyFault


def make_session(fixture, board=None, faults=()):
    planner, limits = fixture
    board = board or chess.Board()
    driver = MockDriver(board, planner, faults=faults)
    return Session(board, planner, driver, limits), driver


@pytest.mark.parametrize("move", ["e2e4", "d2d4", "g1f3", "b1c3", "a2a3", "h2h4"])
def test_legal_move_complete(fixture, move):
    session, driver = make_session(fixture)
    result = session.run(move)
    assert result["status"] == "MOCK_MOVE_VERIFIED"
    assert result["stages"] == 12 and result["hardware_commands"] == 0
    assert driver.world == occupancy(session.board)
    assert driver.held is None and driver.q[5] == 100
    assert [r["stage"] for r in session.log.rows if r["event"] == "stage_complete"] == [
        "approach",
        "open",
        "descend",
        "grasp",
        "verify_grasp",
        "lift",
        "transfer",
        "lower",
        "verify_support",
        "release",
        "verify_release",
        "retreat",
    ]


def test_sequence_and_capture(fixture):
    session, driver = make_session(fixture)
    for move in ["e2e4", "d7d5", "e4d5"]:
        result = session.run(move)
    assert result["stages"] == 24
    assert driver.world["capture_1"] == "p"
    assert driver.world["d5"] == "P"


def test_en_passant(fixture):
    session, driver = make_session(fixture)
    for move in ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]:
        result = session.run(move)
    assert "d5" not in driver.world
    assert driver.world["d6"] == "P" and driver.world["capture_1"] == "p"
    assert result["stages"] == 24


@pytest.mark.parametrize("uci", ["e1g1", "e1c1"])
def test_castling(fixture, uci):
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    session, driver = make_session(fixture, board)
    assert session.run(uci)["stages"] == 24
    assert driver.world == occupancy(session.board)


@pytest.mark.parametrize("uci", ["e2e5", "e7e5", "e2e2", "a1a8", "0000"])
def test_illegal_before_commands(fixture, uci):
    session, driver = make_session(fixture)
    with pytest.raises(ValueError):
        session.run(uci)
    assert driver.commands == 0 and session.board.fen() == chess.STARTING_FEN


def test_promotion_requires_physical_replacement():
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    with pytest.raises(UnsupportedMove, match="Promotion"):
        legal_intent(board, "a7a8q")


def test_capture_slot_required():
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    with pytest.raises(UnsupportedMove):
        legal_intent(board, "e4d5")


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "disconnect",
        "tracking",
        "grasp",
        "support",
        "collision",
        "command_mismatch",
    ],
)
def test_failure_never_commits_or_retries(fixture, fault):
    session, driver = make_session(fixture, faults=[fault])
    with pytest.raises(SafetyFault):
        session.run("e2e4")
    assert session.board.fen() == chess.STARTING_FEN
    count = driver.commands
    assert driver.stopped and session.blocked
    assert session.log.rows[-1]["event"] == "fault"
    with pytest.raises(SafetyFault, match="reconcile"):
        session.run("e2e4")
    assert driver.commands == count


def test_observed_board_mismatch(fixture):
    session, driver = make_session(fixture)
    driver.world.pop("a2")
    with pytest.raises(SafetyFault, match="board disagreement"):
        session.run("e2e4")
    assert driver.commands == 0


def test_delayed_feedback_latches_recovery(fixture):
    session, driver = make_session(fixture)
    original = driver.read

    def delayed_read():
        if driver.commands:
            driver.time += 0.6
        return original()

    driver.read = delayed_read
    with pytest.raises(SafetyFault, match="interrupted feedback"):
        session.run("e2e4")
    assert driver.stopped and session.blocked
    assert session.board.fen() == chess.STARTING_FEN


def test_keyboard_interruption_stops_without_release(fixture):
    session, driver = make_session(fixture)
    driver.command = lambda point: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        session.run("e2e4")
    assert driver.stopped and session.blocked and driver.commands == 0


def test_no_hardware_execution(fixture):
    session, driver = make_session(fixture)
    driver.mode = "hardware"
    with pytest.raises(SafetyFault, match="Physical chess execution unavailable"):
        session.run("e2e4")
    assert driver.commands == 0


def test_append_only_log(tmp_path):
    path = tmp_path / "episode.jsonl"
    log = EpisodeLog(path)
    log.append("test", value=1)
    log.close()
    with pytest.raises(FileExistsError):
        EpisodeLog(path)
    assert '"value": 1' in path.read_text()


@pytest.mark.skipif(
    not os.environ.get("STOCKFISH_EXECUTABLE"),
    reason="Set explicit real UCI engine path",
)
def test_real_stockfish_to_verified_mock(fixture):
    move, identity = stockfish_move(chess.Board(), os.environ["STOCKFISH_EXECUTABLE"])
    assert "Stockfish" in identity["name"]
    session, _ = make_session(fixture)
    assert session.run(move)["status"] == "MOCK_MOVE_VERIFIED"


def test_no_engine_fallback():
    with pytest.raises(FileNotFoundError):
        stockfish_move(chess.Board(), "/does/not/exist")
