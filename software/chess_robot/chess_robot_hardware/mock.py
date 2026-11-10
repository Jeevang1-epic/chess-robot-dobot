"""Deterministic software driver. NOT a SO-101 dynamics or collision simulator."""

import numpy as np
from .chess_logic import occupancy
from .geometry import vector
from .safety import Feedback, SafetyFault


class CartesianTestKinematics:
    """Deliberately synthetic Cartesian joints for testing the task pipeline."""

    def fk(self, q):
        return vector(q, 6)[:3] / 100.0

    def ik(self, xyz, seed):
        xyz = vector(xyz, 3)
        if np.any(xyz < [-0.6, -0.6, 0]) or np.any(xyz > [0.6, 0.6, 0.8]):
            raise SafetyFault("Synthetic test workspace unreachable")
        q = vector(seed, 6).copy()
        q[:3] = xyz * 100.0
        return q


class MockDriver:
    mode = "mock"

    def __init__(self, board, planner, *, faults=()):
        self.planner, self.kinematics = planner, CartesianTestKinematics()
        self.world = occupancy(board)
        self.q = np.array([0.0, 0.0, 30.0, 0.0, 0.0, 100.0])
        self.last_q = self.q.copy()
        self.time, self.sequence, self.commands = 1.0, 0, 0
        self.held, self.stopped = None, False
        self.faults = set(faults)
        locations = [f"{f}{r}" for f in "abcdefgh" for r in "12345678"] + list(
            planner.capture_slots
        )
        self.surfaces = {
            k: planner.calibration.board_point(planner.surface(k)) for k in locations
        }

    def now(self):
        return self.time

    def supported_location(self):
        if self.held is None or "support" in self.faults:
            return None
        locations = [f"{f}{r}" for f in "abcdefgh" for r in "12345678"] + list(
            self.planner.capture_slots
        )
        for location in locations:
            if (
                np.linalg.norm(
                    self.kinematics.fk(self.q)
                    - self.planner.tool_at(location, self.held)
                )
                < 1e-6
            ):
                return location
        return None

    def command(self, q):
        if self.stopped or "disconnect" in self.faults:
            raise SafetyFault("Mock driver disconnected/stopped")
        self.commands += 1
        if "tracking" not in self.faults:
            self.q = vector(q, 6).copy()
        if self.held is None:
            for location, piece in list(self.world.items()):
                spec = self.planner.pieces[piece.lower()]
                if (
                    self.q[5] <= spec.closed_percent + 1e-9
                    and "grasp" not in self.faults
                    and np.linalg.norm(
                        self.kinematics.fk(self.q)
                        - self.planner.tool_at(location, piece)
                    )
                    < 1e-6
                ):
                    self.held = self.world.pop(location)
                    break
        elif self.q[5] > self.planner.pieces[self.held.lower()].closed_percent + 5:
            location = self.supported_location()
            if location is None or location in self.world:
                raise SafetyFault("Release without empty supported location")
            self.world[location], self.held = self.held, None
        return tuple(q) if "command_mismatch" not in self.faults else tuple(np.zeros(6))

    def read(self):
        if "disconnect" in self.faults:
            raise SafetyFault("Mock feedback disconnected")
        self.time += 0.02
        self.sequence += 1
        velocity = (self.q - self.last_q) / 0.02
        self.last_q = self.q.copy()
        stamp = self.time - (1.0 if "stale" in self.faults else 0.0)
        return Feedback(
            self.sequence,
            stamp,
            tuple(self.q),
            tuple(velocity),
            self.held,
            self.supported_location() is not None,
            dict(self.world),
        )

    def collision_check(self, q, stage, transfer):
        """Tool/occupancy checks only. A real adapter needs all-link collision checks."""
        xyz = self.kinematics.fk(q)
        local = self.planner.calibration.board_point(xyz)
        if local[2] < self.planner.calibration.thickness_m / 2:
            raise SafetyFault("Tool below board support plane")
        for location, piece in self.world.items():
            if location == transfer.source and stage.name in (
                "approach",
                "open",
                "descend",
                "grasp",
            ):
                continue
            # The schematic tool point lies between the open jaws at release.
            # This is an intended object/tool contact, not an all-link clearance claim.
            if location == transfer.destination and stage.name in (
                "release",
                "retreat",
            ):
                continue
            offset = local - self.surfaces[location]
            spec = self.planner.pieces[piece.lower()]
            if (
                np.linalg.norm(offset[:2]) < spec.radius_m + 0.005
                and offset[2] < spec.height_m
            ):
                raise SafetyFault("Mock tool/piece collision")
        if "collision" in self.faults:
            raise SafetyFault("Injected collision")

    def stop(self):
        # No automatic retreat, release, rewind or restoration after failure.
        self.stopped = True
