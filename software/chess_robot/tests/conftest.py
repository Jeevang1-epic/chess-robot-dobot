from pathlib import Path
import pytest
from chess_robot_hardware.cli import load_fixture


@pytest.fixture
def fixture():
    return load_fixture(Path(__file__).parents[1] / "config/mock.json")
