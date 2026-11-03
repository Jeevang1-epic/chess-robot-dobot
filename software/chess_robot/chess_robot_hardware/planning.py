"""Tool-space tasks, independent of FR3 trajectories or SO-101 dimensions."""

from dataclasses import dataclass
import hashlib
import json
import numpy as np
from .chess_logic import MoveIntent
from .geometry import BoardCalibration, vector


@dataclass(frozen=True)
class PieceSpec:
    height_m: float
    radius_m: float
    grasp_height_m: float
    closed_percent: float

    def __post_init__(self):
        values = (
            self.height_m,
            self.radius_m,
            self.grasp_height_m,
            self.closed_percent,
        )
        if not np.isfinite(values).all() or not (
            0 < self.grasp_height_m < self.height_m
            and self.radius_m > 0
            and 0 <= self.closed_percent < 100
        ):
            raise ValueError("Invalid measured piece/grasp specification")


@dataclass(frozen=True)
class Stage:
    name: str
    transfer: int
    xyz: tuple | None = None
    gripper_percent: float | None = None


@dataclass(frozen=True)
class TaskPlan:
    intent: MoveIntent
    stages: tuple[Stage, ...]
    configuration_hash: str


@dataclass
class Planner:
    calibration: BoardCalibration
    pieces: dict[str, PieceSpec]
    clearance_m: float
    capture_slots: dict[str, tuple]

    def __post_init__(self):
        if set(self.pieces) != set("pnbrqk"):
            raise ValueError("Specifications for all six piece types required")
        if not np.isfinite(self.clearance_m) or self.clearance_m <= max(
            p.height_m for p in self.pieces.values()
        ):
            raise ValueError("Travel clearance must exceed every piece height")
        for name, xyz in self.capture_slots.items():
            if not name.startswith("capture_"):
                raise ValueError("Invalid capture slot name")
            vector(xyz, 3)

    def surface(self, location):
        return (
            vector(self.capture_slots[location], 3)
            if location.startswith("capture_")
            else self.calibration.square(location)
        )

    def tool_at(self, location, piece):
        return self.calibration.raised(
            self.surface(location), self.pieces[piece.lower()].grasp_height_m
        )

    def signature(self):
        from dataclasses import asdict

        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def plan(self, intent):
        stages = []
        for i, transfer in enumerate(intent.transfers):
            spec = self.pieces[transfer.piece.lower()]
            source, dest = (
                self.tool_at(transfer.source, transfer.piece),
                self.tool_at(transfer.destination, transfer.piece),
            )
            high_source = self.calibration.raised(
                self.surface(transfer.source), self.clearance_m + spec.grasp_height_m
            )
            high_dest = self.calibration.raised(
                self.surface(transfer.destination),
                self.clearance_m + spec.grasp_height_m,
            )
            stages.extend(
                [
                    Stage("approach", i, tuple(high_source)),
                    Stage("open", i, gripper_percent=100.0),
                    Stage("descend", i, tuple(source)),
                    Stage("grasp", i, gripper_percent=spec.closed_percent),
                    Stage("verify_grasp", i),
                    Stage("lift", i, tuple(high_source)),
                    Stage("transfer", i, tuple(high_dest)),
                    Stage("lower", i, tuple(dest)),
                    Stage("verify_support", i),
                    Stage("release", i, gripper_percent=100.0),
                    Stage("verify_release", i),
                    Stage("retreat", i, tuple(high_dest)),
                ]
            )
        return TaskPlan(intent, tuple(stages), self.signature())
