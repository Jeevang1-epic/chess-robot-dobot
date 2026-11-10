import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).parents[1]


def test_mock_cli(tmp_path):
    output = tmp_path / "trial"
    args = [
        sys.executable,
        "-m",
        "chess_robot_hardware.cli",
        "mock",
        "--config",
        str(ROOT / "config/mock.json"),
        "--moves",
        "e2e4",
        "e7e5",
        "g1f3",
        "--output",
        str(output),
    ]
    completed = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    result = json.loads((output / "result.json").read_text())
    assert len(result["results"]) == 3 and result["hardware_commands"] == 0
    assert (output / "episode.jsonl").stat().st_size > 0
    again = subprocess.run(args, capture_output=True, text=True, timeout=10)
    assert again.returncode != 0


def test_calibration_cli_and_heldout(tmp_path):
    data = {
        "board_points_m": [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]],
        "base_points_m": [[0, 0, 0.2], [0.1, 0, 0.2], [0, 0.1, 0.2], [0.1, 0.1, 0.2]],
        "heldout_board_m": [[0.02, 0.03, 0], [0.06, 0.07, 0]],
        "heldout_base_m": [[0.02, 0.03, 0.2], [0.06, 0.07, 0.2]],
    }
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(data))
    args = [
        sys.executable,
        "-m",
        "chess_robot_hardware.cli",
        "calibrate-board",
        "--measurements",
        str(path),
        "--max-error-m",
        ".001",
        "--output",
        str(tmp_path / "good"),
    ]
    assert subprocess.run(args, capture_output=True, timeout=15).returncode == 0
    data["heldout_base_m"][0][2] = 0.3
    path.write_text(json.dumps(data))
    args[-1] = str(tmp_path / "bad")
    assert subprocess.run(args, capture_output=True, timeout=15).returncode != 0


def test_no_hardware_cli():
    result = subprocess.run(
        [sys.executable, "-m", "chess_robot_hardware.cli", "execute"],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0
