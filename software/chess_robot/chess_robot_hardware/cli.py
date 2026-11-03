"""Only offline commands are exposed. There is no hardware execution subcommand."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import chess
from .geometry import BoardCalibration, fit_rigid
from .planning import Planner, PieceSpec
from .safety import Limits
from .chess_logic import legal_intent, stockfish_move
from .mock import MockDriver
from .execution import Session, EpisodeLog


def load_fixture(path):
    data = json.loads(Path(path).read_text())
    if data["purpose"] != "synthetic_test_fixture_not_hardware_calibration":
        raise ValueError("Mock command requires an explicitly synthetic fixture")
    planner = Planner(
        BoardCalibration(**data["board"]),
        {k: PieceSpec(**v) for k, v in data["pieces"].items()},
        data["clearance_m"],
        data["capture_slots"],
    )
    if planner.calibration.provenance != "synthetic_test_fixture":
        raise ValueError("Do not relabel measured calibration as a mock certificate")
    return planner, Limits(**data["limits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("mock", "plan", "engine"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--fen", default=chess.STARTING_FEN)
        p.add_argument("--output", type=Path, required=True)
        if name == "engine":
            p.add_argument("--stockfish", required=True)
        else:
            p.add_argument("--moves", nargs="+", default=["e2e4"])
    cal = commands.add_parser("calibrate-board")
    cal.add_argument("--measurements", type=Path, required=True)
    cal.add_argument("--max-error-m", type=float, required=True)
    cal.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "calibrate-board":
        inputs = json.loads(args.measurements.read_text())
        t, residual = fit_rigid(
            inputs["board_points_m"],
            inputs["base_points_m"],
            max_error_m=args.max_error_m,
        )
        # Independent held-out check is mandatory, not the fitted-point residual alone.
        import numpy as np

        a, b = (
            np.asarray(inputs["heldout_board_m"], float),
            np.asarray(inputs["heldout_base_m"], float),
        )
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1:] != (3,)
            or len(a) < 2
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("At least two finite held-out points required")
        errors = np.linalg.norm(a @ t[:3, :3].T + t[:3, 3] - b, axis=1)
        if max(errors) > args.max_error_m:
            raise ValueError("Held-out calibration check failed")
        result = {
            "base_T_board": t.tolist(),
            "fit_residual_m": residual,
            "heldout_error_m": errors.tolist(),
            "status": "MEASURED_UNQUALIFIED",
            "hardware_commands": 0,
        }
    else:
        planner, limits = load_fixture(args.config)
        board = chess.Board(args.fen)
        moves = (
            args.moves
            if args.command != "engine"
            else [stockfish_move(board, args.stockfish)[0]]
        )
        if args.command == "plan":
            if len(moves) != 1:
                raise ValueError("Plan one move per reviewed board state")
            result = asdict(
                planner.plan(
                    legal_intent(
                        board,
                        moves[0],
                        capture_slot=next(iter(planner.capture_slots), None),
                    )
                )
            )
            result["status"] = "TASK_SPECIFICATION_ONLY"
        else:
            log = EpisodeLog(args.output / "episode.jsonl")
            try:
                driver = MockDriver(board, planner)
                session = Session(board, planner, driver, limits, log)
                result = {
                    "status": "MOCK_ONLY",
                    "results": [session.run(move) for move in moves],
                    "mock_commands": driver.commands,
                    "hardware_commands": 0,
                }
            finally:
                log.close()
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
