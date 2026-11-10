"""Autonomous chess execution coordinator: Observe -> Validate -> Decide -> Plan -> Execute -> Verify.

Connects the overhead ArUco camera observer, python-chess state validation,
Stockfish UCI move selection, hardware-independent task planner, and Dobot
Magician adapter. Stops safely without updating chess state on any uncertainty
or fault.
"""

from dataclasses import asdict
from pathlib import Path
import chess

from .chess_logic import legal_intent, occupancy, stockfish_move
from .dobot_adapter import DobotDriver
from .execution import EpisodeLog
from .observation import BoardObserver
from .planning import Planner
from .safety import SafetyFault


class AutonomousCoordinator:
    """Closed-loop autonomous chess turn coordinator."""

    def __init__(
        self,
        board: chess.Board,
        observer: BoardObserver,
        planner: Planner,
        driver: DobotDriver,
        *,
        stockfish_path: str | Path | None = None,
        log: EpisodeLog | None = None,
        max_observation_age_s: float = 0.5,
        minimum_confidence: float = 0.99,
    ):
        self.board = board.copy(stack=True)
        self.observer = observer
        self.planner = planner
        self.driver = driver
        self.stockfish_path = stockfish_path
        self.log = log or EpisodeLog()
        self.max_observation_age_s = float(max_observation_age_s)
        self.minimum_confidence = float(minimum_confidence)
        self.blocked = False

    def run_turn(self, *, uci_override: str | None = None) -> dict:
        if self.blocked:
            raise SafetyFault(
                "Coordinator blocked: inspect and reconcile physical board before a new session"
            )
        if self.driver.mode != "dry_run":
            raise SafetyFault(
                "Physical Dobot autonomous execution unavailable: robot is unpowered and physical calibration is pending"
            )

        phase = "observe"
        stage_name = "pre_move_observation"
        completed_stages = 0

        try:
            # 1. OBSERVE (Pre-move overhead camera capture & ArUco/square recognition)
            pre_obs = self.observer.observe()
            self.log.append(
                "phase_observe",
                stamp=pre_obs.stamp,
                source=pre_obs.source,
                confidence=pre_obs.confidence,
                observed_piece_count=len(pre_obs.pieces),
            )

            # 2. VALIDATE (Verify camera observation matches logical chess state & robot is ready)
            phase = "validate"
            stage_name = "pre_move_validation"
            pre_obs.verify(
                occupancy(self.board),
                now=self.driver.now(),
                max_age=self.max_observation_age_s,
                minimum_confidence=self.minimum_confidence,
            )
            if not self.board.is_valid() or self.board.is_game_over():
                raise SafetyFault("Logical chess board is invalid or game is over")
            fb = self.driver.read()
            if fb.fault is not None or fb.held_piece is not None:
                raise SafetyFault("Robot must start turn fault-free with an empty tool")
            self.log.append(
                "phase_validate",
                fen=self.board.fen(),
                robot_stamp=fb.stamp,
            )

            # 3. DECIDE (Select move via Stockfish UCI or explicit override)
            phase = "decide"
            stage_name = "move_selection"
            if uci_override is not None:
                uci = uci_override
                engine_meta = {"source": "supervised_override"}
            else:
                if self.stockfish_path is None:
                    raise SafetyFault(
                        "Stockfish executable path required for autonomous move selection"
                    )
                uci, engine_meta = stockfish_move(self.board, self.stockfish_path)

            capture_slot = next(
                (s for s in self.planner.capture_slots if s not in self.driver.world),
                None,
            )
            intent = legal_intent(self.board, uci, capture_slot=capture_slot)
            self.log.append(
                "phase_decide",
                uci=uci,
                engine=engine_meta,
                transfers=[asdict(t) for t in intent.transfers],
            )

            # 4. PLAN (Generate 12-stage per-transfer TaskPlan & pre-validate all waypoints)
            phase = "plan"
            stage_name = "trajectory_precheck"
            plan = self.planner.plan(intent)
            simulated_world = dict(self.driver.world)
            current_transfer_idx = 0
            for stg in plan.stages:
                if stg.transfer != current_transfer_idx:
                    prev_t = intent.transfers[current_transfer_idx]
                    simulated_world[prev_t.destination] = simulated_world.pop(
                        prev_t.source
                    )
                    current_transfer_idx = stg.transfer
                transfer = intent.transfers[stg.transfer]
                if stg.xyz is not None:
                    self.driver.validate_waypoint_xyz(
                        stg.xyz, stg, transfer, world_override=simulated_world
                    )
            self.log.append(
                "phase_plan",
                uci=uci,
                total_stages=len(plan.stages),
                configuration_hash=plan.configuration_hash,
            )

            # 5. EXECUTE (Sequentially execute each planned stage with feedback & postcondition checks)
            phase = "execute"
            expected_world = dict(self.driver.world)
            for stg in plan.stages:
                stage_name = stg.name
                transfer = intent.transfers[stg.transfer]
                if stg.xyz is not None or stg.gripper_percent is not None:
                    if stg.xyz is not None:
                        self.driver.validate_waypoint_xyz(stg.xyz, stg, transfer)
                    pose = self.driver.execute_stage_point(
                        stg.xyz, stg.gripper_percent
                    )
                    fb = self.driver.read()
                    self.log.append(
                        "stage_sample",
                        stage=stg.name,
                        transfer=stg.transfer,
                        stamp=fb.stamp,
                        sequence=fb.sequence,
                        xyz_m=pose.xyz_m.tolist(),
                        joints_deg=list(pose.joints_deg),
                        gripper_percent=self.driver.gripper_percent,
                        held=fb.held_piece,
                        supported=fb.supported,
                    )
                else:
                    fb = self.driver.read()
                    if stg.name == "verify_grasp" and fb.held_piece != transfer.piece:
                        raise SafetyFault(
                            f"Grasp verification failed for piece '{transfer.piece}' at {transfer.source}"
                        )
                    if stg.name == "verify_support" and (
                        not fb.supported or fb.held_piece != transfer.piece
                    ):
                        raise SafetyFault(
                            f"Support verification failed at {transfer.destination}"
                        )
                    if stg.name == "verify_release":
                        expected_world.pop(transfer.source)
                        expected_world[transfer.destination] = transfer.piece
                        if fb.held_piece is not None or fb.board != expected_world:
                            raise SafetyFault(
                                "Release verification failed: piece still held or board mismatch"
                            )
                completed_stages += 1
                self.log.append(
                    "stage_complete",
                    stage=stg.name,
                    transfer=stg.transfer,
                    completed_stages=completed_stages,
                )

            # 6. VERIFY (Post-move overhead camera verification before updating game state)
            phase = "verify"
            stage_name = "post_move_camera_verification"
            after_board = chess.Board(intent.after_fen)
            post_obs = self.observer.observe()
            post_obs.verify(
                occupancy(after_board),
                now=self.driver.now(),
                max_age=self.max_observation_age_s,
                minimum_confidence=self.minimum_confidence,
            )
            self.log.append(
                "phase_verify",
                stamp=post_obs.stamp,
                confidence=post_obs.confidence,
                verified_fen=after_board.fen(),
            )

            # 7. COMMIT GAME STATE
            self.board.push_uci(uci)
            result = {
                "status": "DRY_RUN_AUTONOMOUS_TURN_VERIFIED",
                "move": uci,
                "engine": engine_meta,
                "stages": completed_stages,
                "fen": self.board.fen(),
                "pre_observation_confidence": pre_obs.confidence,
                "post_observation_confidence": post_obs.confidence,
                "dobot_commands": self.driver.commands,
                "hardware_commands": 0,
                "configuration_sha256": plan.configuration_hash,
            }
            self.log.append("turn_committed", **result)
            return result
        except (Exception, KeyboardInterrupt) as exc:
            self.blocked = True
            self.driver.stop()
            self.log.append(
                "fault",
                phase=phase,
                stage=stage_name,
                completed_stages=completed_stages,
                reason=str(exc),
                board_fen_preserved=self.board.fen(),
                recovery="Stop safely, inspect board and Dobot state; chess state was NOT updated",
            )
            raise
