"""Transactional mock orchestration; physical execution deliberately unavailable."""

import json
from pathlib import Path
import chess
import numpy as np
from .chess_logic import legal_intent, occupancy
from .safety import FeedbackGuard, SafetyFault


class EpisodeLog:
    """Append observations and commands to a NEW local episode, no cloud upload."""

    def __init__(self, path=None):
        self.rows = []
        self.file = Path(path).open("x", encoding="utf-8") if path else None

    def append(self, event, **data):
        row = {"event": event, **data}
        encoded = json.dumps(row, allow_nan=False)
        if self.file:
            self.file.write(encoded + "\n")
            self.file.flush()
        self.rows.append(row)

    def close(self):
        if self.file:
            self.file.close()


class Session:
    def __init__(self, board, planner, driver, limits, log=None):
        self.board = board.copy(stack=True)
        self.planner, self.driver, self.limits = planner, driver, limits
        self.log = log or EpisodeLog()
        self.blocked = False

    def run(self, uci):
        if self.blocked:
            raise SafetyFault(
                "Session blocked: reconcile the physical board before a new session"
            )
        if self.driver.mode != "mock":
            raise SafetyFault(
                "Physical chess execution unavailable: model/collision/contact commissioning required"
            )
        capture_slot = next(
            (x for x in self.planner.capture_slots if x not in self.driver.world), None
        )
        intent = legal_intent(self.board, uci, capture_slot=capture_slot)
        plan = self.planner.plan(intent)
        guard = FeedbackGuard(self.limits)
        expected = dict(self.driver.world)
        stage_name = "initial_observation"
        count = 0
        try:
            obs = self.driver.read()
            q = guard.check(obs, self.driver.now())
            if {
                k: v for k, v in obs.board.items() if not k.startswith("capture_")
            } != occupancy(self.board):
                raise SafetyFault("Logical/observed board disagreement")
            if obs.held_piece is not None or np.max(np.abs(obs.velocity)) > 1e-9:
                raise SafetyFault("Stationary empty-hand start required")
            for stage in plan.stages:
                stage_name = stage.name
                transfer = intent.transfers[stage.transfer]
                if stage.xyz is not None or stage.gripper_percent is not None:
                    target = (
                        self.driver.kinematics.ik(stage.xyz, q)
                        if stage.xyz is not None
                        else q.copy()
                    )
                    if stage.gripper_percent is not None:
                        target[5] = stage.gripper_percent
                    path = self.limits.trajectory(q, target)
                    # Validate the entire segment before its first mock command.
                    for _, point in path:
                        self.driver.collision_check(point, stage, transfer)
                    deadline = self.driver.now() + path[-1][0] + 0.5
                    for _, point in path[1:]:
                        if self.driver.now() > deadline:
                            raise SafetyFault("Stage deadline")
                        applied = self.driver.command(point)
                        if not np.array_equal(applied, point):
                            raise SafetyFault("Driver altered command")
                        obs = self.driver.read()
                        q = guard.check(obs, self.driver.now(), point)
                        self.driver.collision_check(q, stage, transfer)
                        self.log.append(
                            "sample",
                            stage=stage.name,
                            transfer=stage.transfer,
                            stamp=obs.stamp,
                            sequence=obs.sequence,
                            desired=list(point),
                            actual=list(obs.positions),
                            velocity=list(obs.velocity),
                            held=obs.held_piece,
                            support=obs.supported,
                        )
                    # Rest-to-rest commanded path must end at a measured rest.
                    obs = self.driver.read()
                    q = guard.check(obs, self.driver.now(), target)
                    if np.max(np.abs(obs.velocity)) > 1e-9:
                        raise SafetyFault("Stage did not settle")
                else:
                    obs = self.driver.read()
                    q = guard.check(obs, self.driver.now())
                    if (
                        stage.name == "verify_grasp"
                        and obs.held_piece != transfer.piece
                    ):
                        raise SafetyFault("Independent grasp evidence missing")
                    if stage.name == "verify_support" and (
                        not obs.supported or obs.held_piece != transfer.piece
                    ):
                        raise SafetyFault("Independent support evidence missing")
                    if stage.name == "verify_release":
                        expected.pop(transfer.source)
                        expected[transfer.destination] = transfer.piece
                        if obs.held_piece is not None or obs.board != expected:
                            raise SafetyFault(
                                "Release/placement/board evidence mismatch"
                            )
                count += 1
                self.log.append(
                    "stage_complete",
                    stage=stage.name,
                    transfer=stage.transfer,
                    tcp=self.driver.kinematics.fk(q).tolist(),
                    gripper=float(q[5]),
                )
            after = chess.Board(intent.after_fen)
            if {
                k: v for k, v in obs.board.items() if not k.startswith("capture_")
            } != occupancy(after):
                raise SafetyFault("Final board mismatch")
            self.board.push_uci(uci)
            result = {
                "status": "MOCK_MOVE_VERIFIED",
                "move": uci,
                "stages": count,
                "fen": self.board.fen(),
                "hardware_commands": 0,
                "configuration_sha256": plan.configuration_hash,
            }
            self.log.append("committed", **result)
            return result
        except (Exception, KeyboardInterrupt) as exc:
            self.blocked = True
            self.driver.stop()
            self.log.append(
                "fault",
                stage=stage_name,
                completed=count,
                reason=str(exc),
                recovery="Inspect and reconcile board, held object and joints; no automatic retry",
            )
            raise
