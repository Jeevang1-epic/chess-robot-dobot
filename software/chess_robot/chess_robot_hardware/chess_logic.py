"""Chess state changes only after independently observed manipulation succeeds."""

from dataclasses import dataclass
from pathlib import Path
import chess
import chess.engine


class UnsupportedMove(ValueError):
    pass


@dataclass(frozen=True)
class Transfer:
    source: str
    destination: str
    piece: str


@dataclass(frozen=True)
class MoveIntent:
    before_fen: str
    after_fen: str
    uci: str
    transfers: tuple[Transfer, ...]


def occupancy(board):
    return {chess.square_name(k): v.symbol() for k, v in board.piece_map().items()}


def legal_intent(board, uci, *, capture_slot=None):
    if not board.is_valid() or board.chess960:
        raise ValueError("Valid standard chess position required")
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move: {uci}")
    if move.promotion:
        raise UnsupportedMove(
            "Promotion needs a reviewed physical replacement-piece operation"
        )
    transfers = []
    if board.is_capture(move):
        if not capture_slot or not capture_slot.startswith("capture_"):
            raise UnsupportedMove("Capture needs a calibrated empty capture slot")
        victim = move.to_square
        if board.is_en_passant(move):
            victim += -8 if board.turn == chess.WHITE else 8
        transfers.append(
            Transfer(
                chess.square_name(victim), capture_slot, board.piece_at(victim).symbol()
            )
        )
    transfers.append(
        Transfer(
            chess.square_name(move.from_square),
            chess.square_name(move.to_square),
            board.piece_at(move.from_square).symbol(),
        )
    )
    if board.is_castling(move):
        rank = 0 if board.turn == chess.WHITE else 7
        rook_file, dest_file = (7, 5) if board.is_kingside_castling(move) else (0, 3)
        transfers.append(
            Transfer(
                chess.square_name(chess.square(rook_file, rank)),
                chess.square_name(chess.square(dest_file, rank)),
                "R" if board.turn else "r",
            )
        )
    after = board.copy(stack=True)
    after.push(move)
    return MoveIntent(board.fen(), after.fen(), uci, tuple(transfers))


def stockfish_move(board, executable, *, seconds=0.1):
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Engine requires a valid nonterminal board")
    if not 0 < seconds <= 10:
        raise ValueError("Engine think time must be in (0, 10] seconds")
    path = Path(executable).expanduser().resolve(strict=True)
    with chess.engine.SimpleEngine.popen_uci(str(path), timeout=5.0) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        result = engine.play(board, chess.engine.Limit(time=seconds))
        if result.move not in board.legal_moves:
            raise ValueError("Engine produced no legal move")
        return result.move.uci(), dict(engine.id)
