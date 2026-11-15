"""Autonomous chess execution coordinator: Observe -> Validate -> Decide -> Plan -> Execute -> Verify.

Connects the overhead ArUco camera observer, python-chess state validation,
Stockfish UCI move selection, hardware-independent task planner, and Dobot
Magician adapter. Stops safely without updating chess state on any uncertainty
or fault.
"""

from dataclasses import asdict
import math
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
        self.hardware_commands = 0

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
                import os
                import shutil

                sf_path = (
                    self.stockfish_path
                    or os.environ.get("STOCKFISH_EXECUTABLE")
                    or shutil.which("stockfish")
                )
                if sf_path is None:
                    raise SafetyFault(
                        "Stockfish executable path required for autonomous move selection"
                    )
                uci, engine_meta = stockfish_move(self.board, sf_path)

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


class DualDobotAutonomousCoordinator:
    """End-to-end dual-Dobot + AprilTag identity registry autonomous turn coordinator.

    Closed-loop pipeline:
      1. OBSERVE: Overhead camera detects 4 fixed corner AprilTags + movable piece AprilTags
         and reconstructs the board via AprilTagIdentityRegistry.
      2. VALIDATE: Verify observation freshness/confidence against python-chess state,
         verify both Left (598C001199) and Right (58E9040942) arms are in dry_run mode,
         fault-free, empty-handed, and parked at their safe park poses.
      3. DECIDE: Select legal move via Stockfish UCI or explicit override (`legal_intent`).
      4. PLAN: Allocate Left/Right arm(s) via DualDobotPlanner, enforcing calibration,
         workspace ownership, shared-zone mutual exclusion, 4-DOF IK, and obstacle clearance.
      5. EXECUTE: Sequentially execute each transfer assignment under SharedWorkspaceMutex,
         recording stage feedback and returning the active arm to its safe park pose.
      6. VERIFY: Re-observe the board with the overhead AprilTag camera and verify that
         all pieces (including the destination square) match `intent.after_fen`.
      7. COMMIT: Push the move to `self.board` ONLY after post-move camera verification succeeds.
    """

    def __init__(
        self,
        board: chess.Board,
        observer: BoardObserver,
        dual_planner,
        left_driver: DobotDriver,
        right_driver: DobotDriver,
        *,
        shared_mutex=None,
        square_to_tag_id: dict[str, int] | None = None,
        stockfish_path: str | Path | None = None,
        log: EpisodeLog | None = None,
        max_observation_age_s: float = 0.5,
        minimum_confidence: float = 0.99,
        move_selector=None,
    ):
        self.board = board.copy(stack=True)
        self.observer = observer
        self.dual_planner = dual_planner
        # Optional callable board -> (uci, meta); used by dual_game.DualStockfishPlayers so each
        # colour has its own engine configuration. Falls back to single Stockfish below.
        self.move_selector = move_selector
        self.left_driver = left_driver
        self.right_driver = right_driver
        from .dobot_adapter import SharedWorkspaceMutex

        self.shared_mutex = shared_mutex or SharedWorkspaceMutex()
        self.square_to_tag_id = (
            dict(square_to_tag_id) if square_to_tag_id is not None else {}
        )
        self.stockfish_path = stockfish_path
        self.log = log or EpisodeLog()
        self.max_observation_age_s = float(max_observation_age_s)
        self.minimum_confidence = float(minimum_confidence)
        self.blocked = False
        self.hardware_commands = 0

    def _driver_for(self, arm_side: str) -> DobotDriver:
        return self.left_driver if arm_side == "left" else self.right_driver

    def _park_xyz_m_for(self, arm_side: str):
        import numpy as np

        ws = self.dual_planner.workspace
        park_mm = (
            ws.left_safe_park_xyz_mm
            if arm_side == "left"
            else ws.right_safe_park_xyz_mm
        )
        if park_mm is None:
            raise SafetyFault(
                f"NOT CALIBRATED: safe park pose for '{arm_side}' Dobot arm is UNKNOWN / unconfigured"
            )
        return np.asarray(park_mm, dtype=float) / 1000.0

    def _is_arm_at_park(self, arm_side: str, tol_m: float = 0.005) -> bool:
        import numpy as np

        drv = self._driver_for(arm_side)
        pose = drv.transport.get_pose()
        park_m = self._park_xyz_m_for(arm_side)
        return float(np.linalg.norm(pose.xyz_m - park_m)) <= tol_m

    def _arm_board_xyz_m(self, arm_side: str):
        drv = self._driver_for(arm_side)
        pose = drv.transport.latest_pose or drv.transport.get_pose()
        return drv.planner.calibration.board_point(pose.xyz_m)

    def run_turn(self, *, uci_override: str | None = None) -> dict:
        import numpy as np

        if self.blocked:
            raise SafetyFault(
                "DualDobotAutonomousCoordinator blocked: inspect and reconcile board before continuing"
            )
        for side, drv in (("left", self.left_driver), ("right", self.right_driver)):
            if drv.mode != "dry_run":
                raise SafetyFault(
                    f"Physical Dobot execution unavailable on '{side}' arm: mode={drv.mode!r}"
                )

        phase = "observe"
        stage_name = "pre_move_observation"
        completed_stages = 0

        try:
            # 1. OBSERVE
            pre_obs = self.observer.observe()
            self.log.append(
                "phase_observe",
                stamp=pre_obs.stamp,
                source=pre_obs.source,
                confidence=pre_obs.confidence,
                observed_piece_count=len(pre_obs.pieces),
            )

            # 2. VALIDATE
            phase = "validate"
            stage_name = "pre_move_validation"
            now_s = max(self.left_driver.now(), self.right_driver.now())
            pre_obs.verify(
                occupancy(self.board),
                now=now_s,
                max_age=self.max_observation_age_s,
                minimum_confidence=self.minimum_confidence,
            )
            if not self.board.is_valid() or self.board.is_game_over():
                raise SafetyFault("Logical chess board is invalid or game is over")

            for side, drv in (("left", self.left_driver), ("right", self.right_driver)):
                fb = drv.read()
                if fb.fault is not None or fb.held_piece is not None:
                    raise SafetyFault(
                        f"Dobot '{side}' arm must start turn fault-free with an empty tool"
                    )
                if not self._is_arm_at_park(side):
                    raise SafetyFault(
                        f"Robot collision risk: '{side}' Dobot arm is not at its configured safe park pose at turn start"
                    )

            self.log.append("phase_validate", fen=self.board.fen())

            # 3. DECIDE
            phase = "decide"
            stage_name = "move_selection"
            if uci_override is not None:
                uci = uci_override
                engine_meta = {"source": "supervised_override"}
            elif self.move_selector is not None:
                uci, engine_meta = self.move_selector(self.board.copy(stack=True))
            else:
                import os
                import shutil

                sf_path = (
                    self.stockfish_path
                    or os.environ.get("STOCKFISH_EXECUTABLE")
                    or shutil.which("stockfish")
                )
                if sf_path is None:
                    raise SafetyFault(
                        "Stockfish executable path required for autonomous move selection"
                    )
                uci, engine_meta = stockfish_move(self.board, sf_path)

            all_slots = list(self.left_driver.planner.capture_slots) + [
                s
                for s in self.right_driver.planner.capture_slots
                if s not in self.left_driver.planner.capture_slots
            ]
            capture_slot = next(
                (s for s in all_slots if s not in self.left_driver.world),
                None,
            )
            intent = legal_intent(self.board, uci, capture_slot=capture_slot)
            self.log.append(
                "phase_decide",
                uci=uci,
                engine=engine_meta,
                transfers=[asdict(t) for t in intent.transfers],
            )

            # 4. PLAN (Separate from execution; validates calibration, ownership, IK, and obstacles)
            phase = "plan"
            stage_name = "dual_arm_planning"
            dual_plan = self.dual_planner.plan_turn(
                intent, dict(self.left_driver.world)
            )
            self.log.append(
                "phase_plan",
                uci=uci,
                assignments=[
                    {
                        "schedule_index": a.schedule_index,
                        "assigned_arm": a.assigned_arm,
                        "standby_arm": a.standby_arm,
                        "source": a.transfer.source,
                        "destination": a.transfer.destination,
                        "piece": a.transfer.piece,
                        "enters_shared_region": a.enters_shared_region,
                        "is_relay_subtransfer": a.is_relay_subtransfer,
                        "stage_count": len(a.stages),
                    }
                    for a in dual_plan.assignments
                ],
                configuration_hash=dual_plan.configuration_hash,
            )

            # 5. EXECUTE
            phase = "execute"
            expected_world = dict(self.left_driver.world)
            executed_assignments = []

            for assign in dual_plan.assignments:
                active_side = assign.assigned_arm
                standby_side = assign.standby_arm
                active_drv = self._driver_for(active_side)
                standby_drv = self._driver_for(standby_side)
                transfer = assign.transfer

                # Synchronize world state across both drivers before transfer
                active_drv.world = dict(expected_world)
                standby_drv.world = dict(expected_world)

                standby_parked = self._is_arm_at_park(standby_side)
                if assign.standby_must_be_parked and not standby_parked:
                    raise SafetyFault(
                        f"Robot collision risk: standby '{standby_side}' arm left safe park before '{active_side}' execution"
                    )

                # If transfer enters shared_mutex, acquire SharedWorkspaceMutex
                if assign.enters_shared_region:
                    first_xyz_Stage = next(
                        (s.xyz for s in assign.stages if s.xyz is not None), None
                    )
                    active_target_board_m = (
                        active_drv.planner.calibration.board_point(first_xyz_Stage)
                        if first_xyz_Stage is not None
                        else self._arm_board_xyz_m(active_side)
                    )
                    self.shared_mutex.acquire(
                        active_side,
                        standby_arm_parked=standby_parked,
                        active_board_xyz_m=active_target_board_m,
                        standby_board_xyz_m=self._arm_board_xyz_m(standby_side),
                    )

                for stg in assign.stages:
                    stage_name = f"{active_side}:{stg.name}"
                    if stg.xyz is not None or stg.gripper_percent is not None:
                        if stg.xyz is not None:
                            active_drv.validate_waypoint_xyz(stg.xyz, stg, transfer)
                        pose = active_drv.execute_stage_point(
                            stg.xyz, stg.gripper_percent
                        )
                        fb = active_drv.read()
                        self.log.append(
                            "stage_sample",
                            arm=active_side,
                            stage=stg.name,
                            schedule_index=assign.schedule_index,
                            stamp=fb.stamp,
                            sequence=fb.sequence,
                            xyz_m=pose.xyz_m.tolist(),
                            joints_deg=list(pose.joints_deg),
                            gripper_percent=active_drv.gripper_percent,
                            held=fb.held_piece,
                            supported=fb.supported,
                        )
                    else:
                        fb = active_drv.read()
                        if (
                            stg.name == "verify_grasp"
                            and fb.held_piece != transfer.piece
                        ):
                            raise SafetyFault(
                                f"Grasp verification failed on '{active_side}' arm for piece '{transfer.piece}' at {transfer.source}"
                            )
                        if stg.name == "verify_support" and (
                            not fb.supported or fb.held_piece != transfer.piece
                        ):
                            raise SafetyFault(
                                f"Support verification failed on '{active_side}' arm at {transfer.destination}"
                            )
                        if stg.name == "verify_release":
                            expected_world.pop(transfer.source)
                            expected_world[transfer.destination] = transfer.piece
                            if fb.held_piece is not None or fb.board != expected_world:
                                raise SafetyFault(
                                    f"Release verification failed on '{active_side}' arm at {transfer.destination}"
                                )
                            # Update physical AprilTag square map when piece is released at destination
                            if transfer.source in self.square_to_tag_id:
                                moved_tag = self.square_to_tag_id.pop(transfer.source)
                                self.square_to_tag_id[transfer.destination] = moved_tag
                    completed_stages += 1

                # Retreat active arm back to its safe park pose and release mutex
                park_m = self._park_xyz_m_for(active_side)
                active_drv.execute_stage_point(park_m, None)
                if assign.enters_shared_region:
                    self.shared_mutex.release(
                        active_side,
                        active_arm_parked=self._is_arm_at_park(active_side),
                    )
                active_drv.world = dict(expected_world)
                standby_drv.world = dict(expected_world)
                executed_assignments.append(
                    {
                        "schedule_index": assign.schedule_index,
                        "arm": active_side,
                        "source": transfer.source,
                        "destination": transfer.destination,
                        "piece": transfer.piece,
                        "is_relay": assign.is_relay_subtransfer,
                    }
                )

            # Advance mock clocks slightly so post-move observation timestamp is fresh relative to robot readback
            # 6. VERIFY (Post-move overhead AprilTag camera verification)
            phase = "verify"
            stage_name = "post_move_camera_verification"
            after_board = chess.Board(intent.after_fen)
            post_obs = self.observer.observe()
            now_after = max(self.left_driver.now(), self.right_driver.now())
            post_obs.verify(
                occupancy(after_board),
                now=now_after,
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
                "status": "DRY_RUN_DUAL_DOBOT_TURN_VERIFIED",
                "milestone": "SOFTWARE_INTEGRATED_AND_DRY_RUN_VERIFIED",
                "move": uci,
                "engine": engine_meta,
                "assignments": executed_assignments,
                "stages": completed_stages,
                "fen": self.board.fen(),
                "pre_observation_confidence": pre_obs.confidence,
                "post_observation_confidence": post_obs.confidence,
                "left_dobot_commands": self.left_driver.commands,
                "right_dobot_commands": self.right_driver.commands,
                "hardware_commands": 0,
                "configuration_sha256": dual_plan.configuration_hash,
            }
            self.log.append("turn_committed", **result)
            return result
        except (Exception, KeyboardInterrupt) as exc:
            self.blocked = True
            self.left_driver.stop()
            self.right_driver.stop()
            self.log.append(
                "fault",
                phase=phase,
                stage=stage_name,
                completed_stages=completed_stages,
                reason=str(exc),
                board_fen_preserved=self.board.fen(),
                recovery="Stop safely, inspect board and dual Dobot state; chess state was NOT updated",
            )
            raise


def rank_split_ownership(*, black_arm_side: str = "left", capture_slots=None):
    """Rank-based ownership for arms placed behind rank 8 (Black arm) and rank 1 (White arm).

    Ranks 1-3 belong to the White arm, ranks 6-8 to the Black arm, ranks 4-5 are the shared
    mutex zone used for relays (no single Dobot reaches all 64 squares with the suction tool)."""
    from .dobot_adapter import DualDobotWorkspaceOwnership

    if black_arm_side not in ("left", "right"):
        raise ValueError("black_arm_side must be 'left' or 'right'")
    white_arm_side = "right" if black_arm_side == "left" else "left"
    zones = {
        black_arm_side: frozenset(f"{f}{r}" for f in "abcdefgh" for r in "678"),
        white_arm_side: frozenset(f"{f}{r}" for f in "abcdefgh" for r in "123"),
    }
    slots = dict(capture_slots or {})
    return DualDobotWorkspaceOwnership(
        left_exclusive_squares=zones["left"],
        right_exclusive_squares=zones["right"],
        shared_mutex_squares=frozenset(f"{f}{r}" for f in "abcdefgh" for r in "45"),
        left_capture_slots=frozenset(k for k in slots if k.startswith("capture_left_")),
        right_capture_slots=frozenset(k for k in slots if k.startswith("capture_right_")),
    )


def _rank_split_lab_profile(registry) -> dict:
    """Synthetic (assumed, NOT measured) geometry resembling the lab: see build_synthetic_... docs."""
    import numpy as np
    from .camera_pipeline import AprilTagBoardLayout
    from .dobot_adapter import DobotLimits, ToolCenterPointOffset
    from .geometry import BoardCalibration
    from .planning import PieceSpec

    sq = 0.034875
    thick = 0.010
    d_center = 0.2645  # base -> board centre (125 mm to the near edge + half board)
    z0 = -0.055  # board underside in the robot frame (assumed)
    # White (right) arm behind rank 1: base x = board y + D, base y = -board x.
    t_right = np.array([[0.0, 1.0, 0.0, d_center], [-1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, z0], [0.0, 0.0, 0.0, 1.0]])
    # Black (left) arm behind rank 8: base x = -board y + D, base y = board x.
    t_left = np.array([[0.0, -1.0, 0.0, d_center], [1.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, z0], [0.0, 0.0, 0.0, 1.0]])
    left_cal = BoardCalibration(sq, thick, t_left, "synthetic_test_fixture")
    right_cal = BoardCalibration(sq, thick, t_right, "synthetic_test_fixture")
    cube = PieceSpec(0.025, 0.011, 0.020, 30.0)  # ~22 mm cube, tag on top (camera estimate 24-25 mm)
    pieces = {k: cube for k in "pnbrqk"}
    slots = {}
    i = 0
    for bx in (0.170, 0.195, -0.170, -0.195):
        for k in range(4):
            i += 1
            by = -0.120 + 0.025 * k  # beside ranks 1-3, i.e. in the White arm's reach
            slots[f"capture_right_{i}"] = (bx, by, thick)  # board frame (z = board top)
            slots[f"capture_left_{i}"] = (bx, -by, thick)
    # max_step 500 mm: synthetic only; real moves need via-point segmentation (default limit 150 mm)
    limits = DobotLimits(min_safe_z_mm=-40.0, max_step_xyz_mm=500.0, tool_offset_r_mm=59.7, tool_offset_z_mm=0.0)
    tcp = ToolCenterPointOffset(end_effector_type="gripper", radial_offset_mm=59.7, z_offset_mm=0.0,
                                wrist_r_offset_deg=0.0, provenance="synthetic_test_fixture")
    layout = AprilTagBoardLayout(corner_tag_ids=registry.board_corner_ids, square_size_m=sq,
                                 thickness_m=thick, margin_m=0.025)
    def _in_base(t, board_xyz):  # Planner capture slots are expressed in that arm's BASE frame
        return tuple(float(v) for v in (t[:3, :3] @ np.asarray(board_xyz) + t[:3, 3]))

    return {
        "layout": layout, "left_cal": left_cal, "right_cal": right_cal, "pieces": pieces,
        "clearance_m": 0.035, "capture_slots": slots, "limits": limits, "tcp": tcp,
        "left_capture_slots_base": {k: _in_base(t_left, v) for k, v in slots.items()},
        "right_capture_slots_base": {k: _in_base(t_right, v) for k, v in slots.items()},
        "t_left": t_left, "t_right": t_right,
        "left_park_mm": (40.0, 175.0, 60.0), "right_park_mm": (40.0, -175.0, 60.0),
        "ownership": rank_split_ownership(black_arm_side="left", capture_slots=slots),
    }


def build_synthetic_dual_dobot_demo_system(
    *,
    fen: str = chess.STARTING_FEN,
    stockfish_path: str | Path | None = None,
    left_faults: tuple[str, ...] = (),
    right_faults: tuple[str, ...] = (),
    workspace_override=None,
    ownership_override=None,
    obstacles=(),
    omit_pre_tags: tuple[int, ...] = (),
    omit_post_tags: tuple[int, ...] = (),
    extra_pre_tags_uv: list[tuple[int, float, float]] | None = None,
    pre_square_xy_offsets_m: dict[str, tuple[float, float]] | None = None,
    pre_corner_uv_offsets_px: dict[str, tuple[float, float]] | None = None,
    stale_frame_lag_s: float = 0.0,
    corrupt_post_move_Revert_source: bool = False,
    unpark_right_arm: bool = False,
    log: EpisodeLog | None = None,
    capture_slots_per_arm: int | None = None,
    move_selector=None,
    layout_profile: str = "legacy",
):
    """Build a complete synthetic dual-Dobot + 36-AprilTag autonomous demonstration system.

    `capture_slots_per_arm`: replace the 6 legacy synthetic capture slots with a grid of N slots per
    arm (``capture_left_<i>`` / ``capture_right_<i>``) so a complete game can be dry-run.
    `move_selector`: forwarded to `DualDobotAutonomousCoordinator` (per-colour engines).
    `layout_profile`: ``"legacy"`` (original 20 mm fixture) or ``"rank_split_lab"``: a SYNTHETIC
    stand-in for the lab layout (34.875 mm squares, White/right arm behind rank 1, Black/left arm
    behind rank 8, ranks 4-5 shared, 16 off-board capture slots per arm). Its numbers are design
    assumptions for dry-run only, never measured calibration."""
    import numpy as np
    from chess_robot_core import BoardGeometry
    from .camera_pipeline import (
        AprilTagBoardLayout,
        AprilTagBoardStateObserver,
        build_synthetic_starting_apriltag_registry,
        render_synthetic_apriltag_chessboard,
    )
    from .dobot_adapter import (
        DobotLimits,
        DobotUSBTransport,
        DualDobotPlanner,
        DualDobotWorkspaceConfig,
        DualDobotWorkspaceOwnership,
        MockDobotSerial,
        ToolCenterPointOffset,
    )
    from .geometry import BoardCalibration
    from .planning import PieceSpec, Planner

    board = chess.Board(fen)
    registry, initial_sq_to_tag = build_synthetic_starting_apriltag_registry()
    # Keep only tags for pieces present in `board` if a custom FEN was supplied
    occ = occupancy(board)
    if fen == chess.STARTING_FEN:
        sq_to_tag = dict(initial_sq_to_tag)
    else:
        sq_to_tag = {}
        used_tids: set[int] = set()
        for sq, sym in sorted(occ.items()):
            if sq in initial_sq_to_tag and registry.piece_tags[initial_sq_to_tag[sq]].symbol == sym:
                tid = initial_sq_to_tag[sq]
                sq_to_tag[sq] = tid
                used_tids.add(tid)
            else:
                for tid, rec in sorted(registry.piece_tags.items()):
                    if tid not in used_tids and rec.symbol == sym:
                        sq_to_tag[sq] = tid
                        used_tids.add(tid)
                        break

    square_size_m = 0.02
    thickness_m = 0.01
    layout = AprilTagBoardLayout(
        corner_tag_ids=registry.board_corner_ids,
        square_size_m=square_size_m,
        thickness_m=thickness_m,
        margin_m=0.025,
    )

    t_left = np.array(
        [
            [1.0, 0.0, 0.0, 0.230],
            [0.0, 1.0, 0.0, 0.015],
            [0.0, 0.0, 1.0, -0.025],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    t_right = np.array(
        [
            [1.0, 0.0, 0.0, 0.230],
            [0.0, 1.0, 0.0, -0.015],
            [0.0, 0.0, 1.0, -0.025],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    left_cal = BoardCalibration(
        square_size_m=square_size_m,
        thickness_m=thickness_m,
        base_T_board=t_left,
        provenance="synthetic_test_fixture",
    )
    right_cal = BoardCalibration(
        square_size_m=square_size_m,
        thickness_m=thickness_m,
        base_T_board=t_right,
        provenance="synthetic_test_fixture",
    )
    pieces_spec = {
        "p": PieceSpec(0.028, 0.006, 0.012, 30.0),
        "n": PieceSpec(0.034, 0.006, 0.014, 30.0),
        "b": PieceSpec(0.036, 0.006, 0.014, 30.0),
        "r": PieceSpec(0.032, 0.006, 0.014, 30.0),
        "q": PieceSpec(0.042, 0.007, 0.016, 30.0),
        "k": PieceSpec(0.048, 0.007, 0.016, 30.0),
    }
    capture_slots = {
        "capture_left_1": (0.18, -0.11, -0.015),
        "capture_left_2": (0.21, -0.11, -0.015),
        "capture_1": (0.18, -0.11, -0.015),
        "capture_right_1": (0.18, 0.11, -0.015),
        "capture_right_2": (0.21, 0.11, -0.015),
        "capture_2": (0.21, 0.11, -0.015),
    }
    if capture_slots_per_arm is not None:
        n_slots = int(capture_slots_per_arm)
        if not 1 <= n_slots <= 16:
            raise ValueError("capture_slots_per_arm must be in 1..16")
        capture_slots = {}
        for i in range(n_slots):
            col, row = divmod(i, 4)
            x = 0.150 + 0.020 * row
            capture_slots[f"capture_left_{i + 1}"] = (x, -0.050 - 0.020 * col, -0.015)
            capture_slots[f"capture_right_{i + 1}"] = (x, 0.210 + 0.020 * col, -0.015)
        if ownership_override is None:
            ownership_override = DualDobotWorkspaceOwnership(
                left_capture_slots=frozenset(k for k in capture_slots if k.startswith("capture_left_")),
                right_capture_slots=frozenset(k for k in capture_slots if k.startswith("capture_right_")),
            )
    left_planner = Planner(left_cal, pieces_spec, 0.055, capture_slots)
    right_planner = Planner(right_cal, pieces_spec, 0.055, capture_slots)

    limits = DobotLimits(
        min_safe_z_mm=-35.0,
        max_step_xyz_mm=280.0,
        tool_offset_r_mm=59.7,
        tool_offset_z_mm=0.0,
    )
    tcp = ToolCenterPointOffset(
        end_effector_type="gripper",
        radial_offset_mm=59.7,
        z_offset_mm=0.0,
        wrist_r_offset_deg=0.0,
        provenance="synthetic_test_fixture",
    )
    left_park_mm = (120.0, -155.0, 65.0)
    right_park_mm = (120.0, 155.0, 65.0)

    if layout_profile == "rank_split_lab":
        lab = _rank_split_lab_profile(registry)
        layout = lab["layout"]
        left_planner = Planner(lab["left_cal"], lab["pieces"], lab["clearance_m"], lab["left_capture_slots_base"])
        right_planner = Planner(lab["right_cal"], lab["pieces"], lab["clearance_m"], lab["right_capture_slots_base"])
        limits, tcp = lab["limits"], lab["tcp"]
        t_left, t_right = lab["t_left"], lab["t_right"]
        left_park_mm, right_park_mm = lab["left_park_mm"], lab["right_park_mm"]
        if ownership_override is None:
            ownership_override = lab["ownership"]
    elif layout_profile != "legacy":
        raise ValueError(f"Unknown layout_profile {layout_profile!r}")

    ws_cfg = workspace_override or DualDobotWorkspaceConfig(
        left_port="COM5",
        left_serial_number="598C001199",
        right_port="COM6",
        right_serial_number="58E9040942",
        base_left_T_board=t_left,
        base_right_T_board=t_right,
        left_tcp_offset=tcp,
        right_tcp_offset=tcp,
        left_safe_park_xyz_mm=left_park_mm,
        right_safe_park_xyz_mm=right_park_mm,
        provenance="synthetic_test_fixture",
    )

    dual_planner = DualDobotPlanner(
        left_planner,
        right_planner,
        ws_cfg,
        left_limits=limits,
        right_limits=limits,
        ownership=ownership_override or DualDobotWorkspaceOwnership(),
        obstacles=tuple(obstacles),
    )

    left_serial = MockDobotSerial(
        limits, initial_xyz_mm=left_park_mm, initial_r_deg=0.0
    )
    right_init_mm = (215.0, 0.0, 40.0) if unpark_right_arm else right_park_mm
    right_serial = MockDobotSerial(
        limits, initial_xyz_mm=right_init_mm, initial_r_deg=0.0
    )
    left_transport = DobotUSBTransport(
        left_serial, limits, allow_writes=True, mode="dry_run", clock=left_serial.clock
    )
    right_transport = DobotUSBTransport(
        right_serial,
        limits,
        allow_writes=True,
        mode="dry_run",
        clock=right_serial.clock,
    )
    left_driver = DobotDriver(
        left_transport,
        board,
        left_planner,
        end_effector_type="gripper",
        mode="dry_run",
        faults=left_faults,
    )
    right_driver = DobotDriver(
        right_transport,
        board,
        right_planner,
        end_effector_type="gripper",
        mode="dry_run",
        faults=right_faults,
    )

    obs_call = {"count": 0}
    initial_sq_snapshot = dict(sq_to_tag)

    def _frame_provider():
        obs_call["count"] += 1
        now_clock = max(left_driver.now(), right_driver.now())
        stamp = now_clock - float(stale_frame_lag_s)
        is_pre = obs_call["count"] == 1
        active_map = (
            dict(initial_sq_snapshot)
            if (not is_pre and corrupt_post_move_Revert_source)
            else dict(coordinator.square_to_tag_id)
        )
        img = render_synthetic_apriltag_chessboard(
            active_map,
            registry,
            layout,
            omit_tag_ids=omit_pre_tags if is_pre else omit_post_tags,
            square_xy_offsets_m=pre_square_xy_offsets_m if is_pre else None,
            corner_uv_offsets_px=pre_corner_uv_offsets_px if is_pre else None,
            extra_tags_uv=extra_pre_tags_uv if is_pre else None,
        )
        return stamp, img

    observer = AprilTagBoardStateObserver(
        layout,
        registry,
        _frame_provider,
        expected_piece_tag_ids_provider=lambda: {
            tid
            for sq, tid in coordinator.square_to_tag_id.items()
            if not sq.startswith("capture_")
        },
    )

    coordinator = DualDobotAutonomousCoordinator(
        board,
        observer,
        dual_planner,
        left_driver,
        right_driver,
        square_to_tag_id=sq_to_tag,
        stockfish_path=stockfish_path,
        log=log,
        move_selector=move_selector,
    )
    return {
        "coordinator": coordinator,
        "observer": observer,
        "registry": registry,
        "layout": layout,
        "dual_planner": dual_planner,
        "left_driver": left_driver,
        "right_driver": right_driver,
        "left_serial": left_serial,
        "right_serial": right_serial,
    }


# =============================================================================
# Phase 3: 32-AprilTag Board & Piece Tracking -> Chess Engine Integration
# =============================================================================


class AprilTag32ChessEngineWorkflow:
    """Verified workflow: Camera observation -> board state -> legal move validation -> Stockfish -> next move proposal.

    Reuses `chess_logic.py` (`occupancy`, `legal_intent`, `stockfish_move`) and `AprilTagBoardAndPieceTracker`.
    Enforces:
      - Explicit initial board-state registration before move reconciliation.
      - Rejection of frames with moving pieces, ambiguous square placements, or unregistered tags.
      - Exact reconciliation between observed stable piece identities/squares and legal `python-chess` moves
        (including quiet moves, captures, en-passant, and castling).
      - Turn verification and fail-closed state preservation on illegal or inconsistent observations.
      - Next-move proposal via Stockfish UCI (or deterministic mock engine in simulator mode).
    """

    def __init__(
        self,
        tracker: "AprilTagBoardAndPieceTracker",
        *,
        board: chess.Board | None = None,
        stockfish_path: str | Path | None = None,
        allow_mock_engine_fallback: bool = False,
        capture_slots: tuple[str, ...] = (
            "capture_0",
            "capture_1",
            "capture_2",
            "capture_3",
            "capture_4",
            "capture_5",
            "capture_6",
            "capture_7",
        ),
        log: EpisodeLog | None = None,
    ) -> None:
        self.tracker = tracker
        self.board = (board or chess.Board()).copy(stack=True)
        self.stockfish_path = stockfish_path
        self.allow_mock_engine_fallback = bool(allow_mock_engine_fallback)
        self.capture_slots = tuple(capture_slots)
        self.occupied_capture_slots: dict[str, str] = {}
        self.log = log or EpisodeLog()
        self.registered = False
        self.square_to_piece_tag_id: dict[str, int] = {}

    def _require_settled_report(self, report: "AprilTag32BoardAndPieceFrameReport") -> None:
        if report.rejected_ambiguous_tag_ids:
            raise SafetyFault(
                f"Cannot reconcile chess state: ambiguous or out-of-bounds piece tag IDs {list(report.rejected_ambiguous_tag_ids)}"
            )
        moving = [
            tid
            for tid, tr in sorted(report.piece_tracks.items())
            if tr.status == "MOVING"
        ]
        if moving:
            raise SafetyFault(
                f"Cannot reconcile chess state while piece markers are still MOVING: tag IDs {moving}"
            )

    def register_initial_board_state(
        self, report: "AprilTag32BoardAndPieceFrameReport"
    ) -> dict:
        """Verify and register the initial board state against `self.board`."""
        self._require_settled_report(report)
        expected_occ = occupancy(self.board)
        observed_occ = dict(report.stable_square_pieces)

        if observed_occ != expected_occ:
            missing_sq = {
                sq: sym
                for sq, sym in expected_occ.items()
                if observed_occ.get(sq) != sym
            }
            extra_sq = {
                sq: sym
                for sq, sym in observed_occ.items()
                if expected_occ.get(sq) != sym
            }
            raise SafetyFault(
                f"Initial board state registration mismatch against FEN {self.board.fen()!r}: "
                f"missing_or_mismatched={missing_sq}, unexpected={extra_sq}"
            )

        self.square_to_piece_tag_id = dict(report.stable_square_occupancy)
        self.registered = True
        res = {
            "status": "INITIAL_BOARD_STATE_REGISTERED",
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "registered_piece_count": len(self.square_to_piece_tag_id),
            "square_to_piece_tag_id": dict(sorted(self.square_to_piece_tag_id.items())),
            "timestamp_s": report.timestamp_s,
            "frame_index": report.frame_index,
        }
        self.log.append("initial_board_registered", **res)
        return res

    def reconcile_observed_move(
        self, report: "AprilTag32BoardAndPieceFrameReport"
    ) -> dict:
        """Reconcile a settled camera frame report against legal moves from the current `self.board`.

        Returns a dict with `reconciled_move_uci` (`None` if board is unchanged) and updated board state.
        Raises `SafetyFault` without mutating `self.board` if the observed board does not match either
        the current state or exactly one legal move.
        """
        if not self.registered:
            raise SafetyFault(
                "Initial board state must be registered before reconciling moves"
            )
        self._require_settled_report(report)

        current_occ = occupancy(self.board)
        observed_occ = dict(report.stable_square_pieces)
        observed_tags_by_sq = dict(report.stable_square_occupancy)

        # Case 1: No change in board occupancy and same tag identities on each square
        if observed_occ == current_occ and observed_tags_by_sq == self.square_to_piece_tag_id:
            return {
                "status": "NO_MOVE_DETECTED",
                "reconciled_move_uci": None,
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
            }

        # Case 2: Search legal moves on `self.board` for a unique state & piece-tag identity match
        matching_moves: list[tuple[chess.Move, dict[str, int], int | None, str | None]] = []
        for candidate_move in self.board.legal_moves:
            if candidate_move.promotion is not None and candidate_move.promotion != chess.QUEEN:
                # Avoid duplicate promotion matches when testing occupancy of a queen promotion
                pass
            sim_board = self.board.copy(stack=False)
            sim_board.push(candidate_move)
            if occupancy(sim_board) != observed_occ:
                continue

            # Verify that the specific physical piece tag IDs moved consistently
            expected_tags = dict(self.square_to_piece_tag_id)
            from_sq = chess.square_name(candidate_move.from_square)
            to_sq = chess.square_name(candidate_move.to_square)
            moving_tag = expected_tags.pop(from_sq, None)
            if moving_tag is None:
                continue

            captured_tag: int | None = None
            captured_sym: str | None = None
            if self.board.is_capture(candidate_move):
                victim_sq_idx = candidate_move.to_square
                if self.board.is_en_passant(candidate_move):
                    victim_sq_idx += -8 if self.board.turn == chess.WHITE else 8
                victim_sq = chess.square_name(victim_sq_idx)
                captured_tag = expected_tags.pop(victim_sq, None)
                victim_piece = self.board.piece_at(victim_sq_idx)
                captured_sym = victim_piece.symbol() if victim_piece is not None else None

            expected_tags[to_sq] = moving_tag

            if self.board.is_castling(candidate_move):
                rank = "1" if self.board.turn == chess.WHITE else "8"
                rook_from, rook_to = (
                    (f"h{rank}", f"f{rank}")
                    if self.board.is_kingside_castling(candidate_move)
                    else (f"a{rank}", f"d{rank}")
                )
                rook_tag = expected_tags.pop(rook_from, None)
                if rook_tag is None:
                    continue
                expected_tags[rook_to] = rook_tag

            if expected_tags == observed_tags_by_sq:
                matching_moves.append(
                    (candidate_move, expected_tags, captured_tag, captured_sym)
                )

        if len(matching_moves) != 1:
            raise SafetyFault(
                f"Illegal or irreconcilable board state observation from FEN {self.board.fen()!r}: "
                f"matched {len(matching_moves)} legal moves for observed occupancy {observed_occ}"
            )

        move, updated_tags, cap_tag, cap_sym = matching_moves[0]
        before_fen = self.board.fen()
        moved_color = "white" if self.board.turn == chess.WHITE else "black"
        self.board.push(move)
        self.square_to_piece_tag_id = updated_tags
        if cap_sym is not None:
            free_slot = next(
                (s for s in self.capture_slots if s not in self.occupied_capture_slots),
                None,
            )
            if free_slot is not None:
                self.occupied_capture_slots[free_slot] = cap_sym

        res = {
            "status": "LEGAL_MOVE_RECONCILED",
            "reconciled_move_uci": move.uci(),
            "moved_color": moved_color,
            "before_fen": before_fen,
            "fen": self.board.fen(),
            "next_turn": "white" if self.board.turn == chess.WHITE else "black",
            "is_capture": cap_sym is not None,
            "captured_piece_tag_id": cap_tag,
            "captured_piece_symbol": cap_sym,
            "timestamp_s": report.timestamp_s,
            "frame_index": report.frame_index,
        }
        self.log.append("move_reconciled", **res)
        return res

    def propose_next_move(
        self,
        *,
        uci_override: str | None = None,
        think_time_s: float = 0.1,
    ) -> dict:
        """Propose the next legal move and physical transfer intent for `self.board` via Stockfish."""
        if not self.registered:
            raise SafetyFault(
                "Initial board state must be registered before proposing a robot move"
            )
        if not self.board.is_valid() or self.board.is_game_over():
            raise SafetyFault("Cannot propose move: chess board is invalid or game is over")

        if uci_override is not None:
            uci = str(uci_override)
            engine_meta = {"source": "supervised_override"}
        else:
            import os
            import shutil

            sf_path = (
                self.stockfish_path
                or os.environ.get("STOCKFISH_EXECUTABLE")
                or shutil.which("stockfish")
            )
            if sf_path is not None:
                uci, engine_meta = stockfish_move(
                    self.board, sf_path, seconds=float(think_time_s)
                )
            elif self.allow_mock_engine_fallback:
                # Deterministic legal move selection for offline environments without Stockfish binary
                preferred = ("e7e5", "c7c5", "g8f6", "b8c6", "d7d5", "e2e4", "d2d4", "g1f3")
                legal_ucis = [m.uci() for m in self.board.legal_moves]
                uci = next((p for p in preferred if p in legal_ucis), sorted(legal_ucis)[0])
                engine_meta = {"name": "mock_deterministic_uci_fallback", "mode": "simulator"}
            else:
                raise SafetyFault(
                    "Stockfish executable path required for next-move proposal (set STOCKFISH_EXECUTABLE or pass stockfish_path)"
                )

        free_capture_slot = next(
            (s for s in self.capture_slots if s not in self.occupied_capture_slots),
            "capture_0",
        )
        intent = legal_intent(self.board, uci, capture_slot=free_capture_slot)
        proposal = {
            "status": "NEXT_MOVE_PROPOSED",
            "proposed_uci": uci,
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "before_fen": intent.before_fen,
            "after_fen": intent.after_fen,
            "engine": engine_meta,
            "transfers": [asdict(t) for t in intent.transfers],
            "hardware_commands": 0,
        }
        self.log.append("next_move_proposed", **proposal)
        return proposal

    def observe_and_propose_next_move(
        self,
        image,
        *,
        timestamp_s: float,
        now_s: float | None = None,
        frame_index: int | None = None,
        uci_override: str | None = None,
        think_time_s: float = 0.1,
    ) -> dict:
        """Run end-to-end single-frame step: Camera observation -> state reconciliation -> Stockfish proposal."""
        report = self.tracker.process_frame(
            image, timestamp_s=timestamp_s, now_s=now_s, frame_index=frame_index
        )
        if not self.registered:
            reg = self.register_initial_board_state(report)
            proposal = self.propose_next_move(
                uci_override=uci_override, think_time_s=think_time_s
            )
            return {
                "step": "initial_registration_and_proposal",
                "frame_report": report.to_dict(),
                "registration": reg,
                "reconciliation": None,
                "proposal": proposal,
                "hardware_commands": 0,
            }
        reconciled = self.reconcile_observed_move(report)
        proposal = None
        if reconciled["reconciled_move_uci"] is not None and not self.board.is_game_over():
            proposal = self.propose_next_move(
                uci_override=uci_override, think_time_s=think_time_s
            )
        return {
            "step": "move_reconciliation_and_proposal",
            "frame_report": report.to_dict(),
            "registration": None,
            "reconciliation": reconciled,
            "proposal": proposal,
            "hardware_commands": 0,
        }


def run_simulated_apriltag_32_chess_workflow(
    *,
    square_size_mm: float = 34.875,
    tag_size_mm: float = 22.0,
    stockfish_path: str | Path | None = None,
) -> dict:
    """Run an offline end-to-end simulated chess workflow (Phase 2 + Phase 3) without hardware.

    Simulates:
      1. A 4-piece starting position (`Ke1`, `Pe2`, `pd5`, `ke8`) on the 32-AprilTag chessboard.
      2. Multi-frame initial stability confirmation and initial board-state registration.
      3. White pawn advancing `e2 -> e4` (with an intermediate in-transit frame and 3 settled frames).
      4. Legal move reconciliation (`e2e4`) and Stockfish/mock Black response proposal (`d5e4` capture).
      5. Black pawn capturing `d5 -> e4` over 3 settled frames and White response proposal.
    """
    from .camera_pipeline import (
        AprilTag32ChessboardLayout,
        AprilTag32PieceRegistry,
        AprilTag32PieceSpec,
        AprilTagBoardAndPieceTracker,
        render_synthetic_apriltag_32_chessboard,
    )

    board = chess.Board(None)
    board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(chess.E2, chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.BLACK))
    board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    board.turn = chess.WHITE

    registry = AprilTag32PieceRegistry(
        pieces_by_tag_id={
            36: AprilTag32PieceSpec(tag_id=36, piece_symbol="K", starting_square="e1"),
            44: AprilTag32PieceSpec(tag_id=44, piece_symbol="P", starting_square="e2"),
            51: AprilTag32PieceSpec(tag_id=51, piece_symbol="p", starting_square="d5"),
            60: AprilTag32PieceSpec(tag_id=60, piece_symbol="k", starting_square="e8"),
        }
    )
    layout = AprilTag32ChessboardLayout(
        square_size_mm=square_size_mm,
        tag_size_mm=tag_size_mm,
        movable_piece_tag_ids=registry.tag_ids,
    )
    tracker = AprilTagBoardAndPieceTracker(
        layout,
        registry,
        min_stable_frames=3,
    )
    workflow = AprilTag32ChessEngineWorkflow(
        tracker,
        board=board,
        stockfish_path=stockfish_path,
        allow_mock_engine_fallback=True,
    )

    t_s = 1.0
    # 1. Observe 3 stable frames of initial position and register
    init_map = {"e1": 36, "e2": 44, "d5": 51, "e8": 60}
    init_report = None
    for _ in range(3):
        img = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square=init_map
        )
        init_report = tracker.process_frame(img, timestamp_s=t_s)
        t_s += 0.1
    assert init_report is not None
    reg_result = workflow.register_initial_board_state(init_report)

    # 2. Simulate White moving e2 -> e4 (3 settled frames on e4)
    after_e4_map = {"e1": 36, "e4": 44, "d5": 51, "e8": 60}
    e4_report = None
    for _ in range(3):
        img = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square=after_e4_map
        )
        e4_report = tracker.process_frame(img, timestamp_s=t_s)
        t_s += 0.1
    assert e4_report is not None
    reconcile_1 = workflow.reconcile_observed_move(e4_report)
    proposal_black = workflow.propose_next_move(uci_override="d5e4" if stockfish_path is None else None)

    # 3. Simulate Black capturing d5 -> e4 (piece 44 removed, piece 51 on e4)
    after_capture_map = {"e1": 36, "e4": 51, "e8": 60}
    cap_report = None
    for _ in range(3):
        img = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square=after_capture_map
        )
        cap_report = tracker.process_frame(img, timestamp_s=t_s)
        t_s += 0.1
    assert cap_report is not None
    reconcile_2 = workflow.reconcile_observed_move(cap_report)
    proposal_white = workflow.propose_next_move()

    return {
        "status": "SIMULATED_CHESS_WORKFLOW_VERIFIED",
        "initial_registration": reg_result,
        "white_move_reconciliation": reconcile_1,
        "black_counter_proposal": proposal_black,
        "black_capture_reconciliation": reconcile_2,
        "white_counter_proposal": proposal_white,
        "transition_history": [tr.to_dict() for tr in tracker.transition_history],
        "final_fen": workflow.board.fen(),
        "hardware_commands": 0,
    }


class CameraChessGameSession:
    """Camera-only human-operated game: the human moves every piece, Stockfish proposes replies.

    Robot commands are not reachable from this class (no driver, no transport).

    Authority: `workflow.board` (python-chess) is advanced ONLY by
    `AprilTag32ChessEngineWorkflow.reconcile_observed_move`, and only on frames that pass
    `piece_identity.evaluate_settle_state`. When it is the engine's turn, the observed move
    must equal the proposed UCI; otherwise the reconciliation is rolled back and the operator
    is asked to restore the board. Promotions fail closed (no tagged replacement procedure yet).
    """

    def __init__(
        self,
        tracker: "AprilTagBoardAndPieceTracker",
        *,
        stockfish_path: str | Path | None = None,
        human_color: str = "white",
        engine_think_time_s: float = 0.2,
        removed_after_unseen_frames: int = 15,
        allow_mock_engine: bool = False,
        starting_fen: str = chess.STARTING_FEN,
        engine_skill_level: int | None = None,
        engine_multipv: int = 3,
        require_start_confirmation: bool = False,
    ) -> None:
        from .piece_identity import validate_piece_registry_namespace

        if engine_skill_level is not None and not 0 <= int(engine_skill_level) <= 20:
            raise SafetyFault("engine_skill_level must be within Stockfish's 0..20 range")

        if human_color not in ("white", "black", "both"):
            raise SafetyFault("human_color must be 'white', 'black' or 'both'")
        validate_piece_registry_namespace(tracker.piece_registry)
        self.tracker = tracker
        self._starting_fen = starting_fen
        self.workflow = AprilTag32ChessEngineWorkflow(
            tracker,
            board=chess.Board(starting_fen),
            stockfish_path=stockfish_path,
            allow_mock_engine_fallback=allow_mock_engine,
        )
        self.archived_games: list[dict] = []
        self.resumed_from: str | None = None
        self.human_color = human_color
        self.engine_think_time_s = float(engine_think_time_s)
        self.removed_after_unseen_frames = int(removed_after_unseen_frames)
        self.allow_mock_engine = bool(allow_mock_engine)
        self.stockfish_path = stockfish_path
        self.engine_id: dict | None = None
        self.pending_engine_uci: str | None = None
        self.removed_tag_ids: set[int] = set()
        self.moves: list[dict] = []
        self.events: list[dict] = []
        self.last_status: dict = {}
        self.game_over: dict | None = None
        self.engine_skill_level = None if engine_skill_level is None else int(engine_skill_level)
        self.engine_multipv = max(1, int(engine_multipv))
        # Board state is registered only after the operator has reviewed the overlay.
        self.operator_start_confirmed = not bool(require_start_confirmation)
        self.analysis: dict | None = None
        self._engine = None
        self._settled_xy_mm: dict[int, tuple[float, float]] = {}

    @property
    def engine_config(self) -> dict:
        return {
            "think_time_s": self.engine_think_time_s,
            "skill_level": self.engine_skill_level,
            "multipv": self.engine_multipv,
            "threads": 1,
            "hash_mb": 32,
            "engine_id": self.engine_id,
            "executable": None if self.stockfish_path is None else str(self.stockfish_path),
            "role": "move suggestions only; no robot command path",
        }

    def _stockfish_executable(self):
        import os
        import shutil

        return (
            self.stockfish_path
            or os.environ.get("STOCKFISH_EXECUTABLE")
            or shutil.which("stockfish")
        )

    def _open_engine(self):
        """One persistent UCI process per session (closed by `close()`)."""
        import chess.engine

        if self._engine is None:
            sf_path = self._stockfish_executable()
            if sf_path is None:
                return None
            eng = chess.engine.SimpleEngine.popen_uci(
                str(Path(sf_path).expanduser().resolve(strict=True)), timeout=10.0
            )
            opts = {"Threads": 1, "Hash": 32}
            if self.engine_skill_level is not None and "Skill Level" in eng.options:
                opts["Skill Level"] = self.engine_skill_level
            eng.configure(opts)
            self.engine_id = dict(eng.id)
            self._engine = eng
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def _analyse(self) -> dict | None:
        """Stockfish evaluation of the verified position (best + alternative legal moves)."""
        import chess.engine

        board = self.workflow.board
        if board.is_game_over():
            return None
        eng = self._open_engine()
        if eng is None:
            return None
        infos = eng.analyse(
            board,
            chess.engine.Limit(time=self.engine_think_time_s),
            multipv=self.engine_multipv,
        )
        if isinstance(infos, dict):
            infos = [infos]
        lines = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv or pv[0] not in board.legal_moves:
                continue
            score = info.get("score")
            white = score.white() if score is not None else None
            lines.append(
                {
                    "uci": pv[0].uci(),
                    "san": board.san(pv[0]),
                    "score_cp_white": None if white is None or white.is_mate() else white.score(),
                    "mate_in_white": None if white is None or not white.is_mate() else white.mate(),
                    "depth": info.get("depth"),
                }
            )
        return {
            "fen": board.fen(),
            "side_to_move": "white" if board.turn == chess.WHITE else "black",
            "lines": lines,
            "think_time_s": self.engine_think_time_s,
        }

    # -- engine -------------------------------------------------------------
    def _engine_side_to_move(self) -> bool:
        if self.human_color == "both":
            return False
        side = "white" if self.workflow.board.turn == chess.WHITE else "black"
        return side != self.human_color

    def _engine_move(self) -> str:
        import chess.engine

        board = self.workflow.board
        eng = self._open_engine()
        if eng is not None:
            result = eng.play(board, chess.engine.Limit(time=self.engine_think_time_s))
            if result.move is None or result.move not in board.legal_moves:
                raise SafetyFault("Stockfish produced no legal move for the verified position")
            return result.move.uci()
        if not self.allow_mock_engine:
            raise SafetyFault(
                "Stockfish executable required (pass --stockfish or set STOCKFISH_EXECUTABLE)"
            )
        preferred = ("e7e5", "g8f6", "b8c6", "d7d5", "e2e4", "d2d4", "g1f3")
        legal = sorted(m.uci() for m in board.legal_moves)
        self.engine_id = {"name": "mock_deterministic_uci_fallback", "mode": "simulator"}
        return next((p for p in preferred if p in legal), legal[0])

    def _check_game_over(self) -> bool:
        board = self.workflow.board
        if board.is_game_over():
            outcome = board.outcome()
            self.game_over = {
                "result": board.result(),
                "termination": outcome.termination.name if outcome else None,
            }
            return True
        return False

    def _maybe_propose(self) -> dict | None:
        board = self.workflow.board
        if self._check_game_over():
            self.analysis = None
            return None
        try:
            self.analysis = self._analyse()
        except Exception as exc:  # advisory only; the legal-move gate does not depend on it
            self.analysis = {"error": str(exc)[:200]}
        if not self._engine_side_to_move():
            self.pending_engine_uci = None
            return None
        uci = self._engine_move()
        move = chess.Move.from_uci(uci)
        ev = {
            "event": "engine_move_proposed",
            "uci": uci,
            "san": board.san(move),
            "fen": board.fen(),
            "engine": self.engine_id,
            "is_promotion": move.promotion is not None,
        }
        if move.promotion is not None:
            ev["operator_note"] = (
                "PROMOTION: no tagged replacement-piece procedure yet; the session stops here"
            )
        self.pending_engine_uci = uci
        self.events.append(ev)
        return ev

    # -- per frame ----------------------------------------------------------
    def _snapshot(self) -> tuple:
        wf = self.workflow
        return (
            wf.board.copy(stack=True),
            dict(wf.square_to_piece_tag_id),
            dict(wf.occupied_capture_slots),
        )

    def _restore(self, snap: tuple) -> None:
        wf = self.workflow
        wf.board = snap[0]
        wf.square_to_piece_tag_id = snap[1]
        wf.occupied_capture_slots = snap[2]

    def _status(self, status: str, **extra) -> dict:
        board = self.workflow.board
        out = {
            "status": status,
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "ply_count": len(self.moves),
            "pending_engine_uci": self.pending_engine_uci,
            "game_over": self.game_over,
            "is_check": board.is_check(),
            "can_claim_draw": bool(self.workflow.registered and board.can_claim_draw()),
            "legal_move_count": board.legal_moves.count(),
            "operator_start_confirmed": self.operator_start_confirmed,
            "last_move": self.moves[-1] if self.moves else None,
            "hardware_commands": 0,
            **extra,
        }
        self.last_status = out
        return out

    def start_position_diff(self, report: "AprilTag32BoardAndPieceFrameReport") -> dict:
        """Settled observed occupancy vs the expected start FEN (no state change)."""
        expected = occupancy(self.workflow.board)
        observed = dict(report.stable_square_pieces)
        return {
            "expected_count": len(expected),
            "observed_count": len(observed),
            "missing_or_mismatched": {
                sq: sym for sq, sym in sorted(expected.items()) if observed.get(sq) != sym
            },
            "unexpected": {
                sq: sym for sq, sym in sorted(observed.items()) if expected.get(sq) != sym
            },
        }

    def _remember_settled_positions(self, report) -> None:
        for tid, tr in report.piece_tracks.items():
            if tr.status == "STABLE" and tr.stable_square is not None:
                self._settled_xy_mm[int(tid)] = (
                    float(tr.last_board_xy_mm[0]),
                    float(tr.last_board_xy_mm[1]),
                )

    def _camera_displacement(self, tag_id, from_sq: str, to_sq: str, report) -> dict:
        layout = getattr(self.tracker, "layout", None)
        sq_mm = getattr(layout, "square_size_mm", None)
        df = abs("abcdefgh".index(to_sq[0]) - "abcdefgh".index(from_sq[0]))
        dr = abs(int(to_sq[1]) - int(from_sq[1]))
        out = {
            "tag_id": None if tag_id is None else int(tag_id),
            "from_square": from_sq,
            "to_square": to_sq,
            "nominal_displacement_mm": (
                None if sq_mm is None else round(math.hypot(df, dr) * float(sq_mm), 2)
            ),
            "camera_displacement_mm": None,
        }
        tr = report.piece_tracks.get(int(tag_id)) if tag_id is not None else None
        before = self._settled_xy_mm.get(int(tag_id)) if tag_id is not None else None
        if tr is not None and before is not None:
            after = (float(tr.last_board_xy_mm[0]), float(tr.last_board_xy_mm[1]))
            d = math.hypot(after[0] - before[0], after[1] - before[1])
            out.update(
                {
                    "before_board_xy_mm": [round(before[0], 2), round(before[1], 2)],
                    "after_board_xy_mm": [round(after[0], 2), round(after[1], 2)],
                    "camera_displacement_mm": round(d, 2),
                    "camera_minus_nominal_mm": (
                        None
                        if out["nominal_displacement_mm"] is None
                        else round(d - out["nominal_displacement_mm"], 2)
                    ),
                }
            )
        return out

    def process_report(self, report: "AprilTag32BoardAndPieceFrameReport") -> dict:
        from .piece_identity import evaluate_settle_state

        if self.game_over is not None:
            return self._status("GAME_OVER")
        settle = evaluate_settle_state(
            report,
            self.tracker.piece_registry,
            removed_after_unseen_frames=self.removed_after_unseen_frames,
            known_removed_tag_ids=self.removed_tag_ids,
        )
        if not settle["settled"]:
            return self._status("HOLD", hold_reasons=settle["hold_reasons"])

        wf = self.workflow
        if not wf.registered and not self.operator_start_confirmed:
            diff = self.start_position_diff(report)
            ok = not diff["missing_or_mismatched"] and not diff["unexpected"]
            return self._status(
                "START_POSITION_OK_AWAITING_OPERATOR_CONFIRMATION"
                if ok
                else "START_POSITION_MISMATCH",
                start_check=diff,
            )
        if not wf.registered:
            try:
                reg = wf.register_initial_board_state(report)
            except SafetyFault as exc:
                return self._status("START_POSITION_MISMATCH", detail=str(exc))
            self.events.append(
                {"event": "start_registered", "frame_index": report.frame_index, **reg}
            )
            self._remember_settled_positions(report)
            prop = self._maybe_propose()
            return self._status("START_POSITION_REGISTERED", proposal=prop)

        if self.pending_engine_uci is not None and (
            chess.Move.from_uci(self.pending_engine_uci).promotion is not None
        ):
            return self._status("PROMOTION_NOT_SUPPORTED_STOPPED")

        snap = self._snapshot()
        before_board = wf.board.copy(stack=True)
        try:
            res = wf.reconcile_observed_move(report)
        except SafetyFault as exc:
            self._restore(snap)
            plan = self.restore_plan(report)
            return self._status(
                "MOVE_IN_PROGRESS_COMPLETE_IT"
                if plan.get("partial_move_uci")
                else "UNRECONCILED_BOARD_RESTORE_POSITION",
                detail=str(exc),
                restore_plan=plan,
            )
        if res.get("reconciled_move_uci") is None:
            self._remember_settled_positions(report)
            return self._status("WAITING_FOR_MOVE")

        uci = res["reconciled_move_uci"]
        if self.pending_engine_uci is not None and uci != self.pending_engine_uci:
            self._restore(snap)
            return self._status(
                "ENGINE_MOVE_MISMATCH_RESTORE_POSITION",
                observed_uci=uci,
                expected_uci=self.pending_engine_uci,
                restore_plan=self.restore_plan(report),
            )
        move = chess.Move.from_uci(uci)
        mover_tag = snap[1].get(chess.square_name(move.from_square))
        disp = self._camera_displacement(
            mover_tag, chess.square_name(move.from_square), chess.square_name(move.to_square), report
        )
        rook_disp = None
        if before_board.is_castling(move):
            rank = "1" if before_board.turn == chess.WHITE else "8"
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            r_from, r_to = (f"h{rank}", f"f{rank}") if kingside else (f"a{rank}", f"d{rank}")
            rook_disp = self._camera_displacement(snap[1].get(r_from), r_from, r_to, report)
        entry = {
            "ply": len(self.moves) + 1,
            "uci": uci,
            "san": before_board.san(move),
            "mover": "engine" if self.pending_engine_uci is not None else "human",
            "moved_color": res.get("moved_color"),
            "before_fen": res.get("before_fen"),
            "after_fen": res.get("fen"),
            "is_capture": bool(res.get("is_capture")),
            "is_castling": before_board.is_castling(move),
            "is_en_passant": before_board.is_en_passant(move),
            "captured_piece_tag_id": res.get("captured_piece_tag_id"),
            "captured_piece_symbol": res.get("captured_piece_symbol"),
            "frame_index": report.frame_index,
            "timestamp_s": report.timestamp_s,
            "gives_check": wf.board.is_check(),
            "camera_measurement": disp,
            "rook_camera_measurement": rook_disp,
        }
        if res.get("captured_piece_tag_id") is not None:
            self.removed_tag_ids.add(int(res["captured_piece_tag_id"]))
        self.moves.append(entry)
        self.events.append({"event": "move_reconciled", **entry})
        self.pending_engine_uci = None
        self._remember_settled_positions(report)
        prop = self._maybe_propose()
        return self._status("MOVE_RECONCILED", move=entry, proposal=prop)

    # -- restore guidance, new game, resume ---------------------------------
    def restore_plan(self, report) -> dict:
        """Exact per-piece instructions to get from the observed board back to the last verified one.

        Compares tag IDs (not just symbols): expected `square -> tag` from the verified state
        versus the settled observation `square -> tag`. Never changes the game state.
        """
        expected = {sq: int(t) for sq, t in self.workflow.square_to_piece_tag_id.items()}
        observed = {sq: int(t) for sq, t in report.stable_square_occupancy.items()}
        reg = self.tracker.piece_registry.pieces_by_tag_id
        obs_sq_by_tag = {t: sq for sq, t in observed.items()}
        exp_sq_by_tag = {t: sq for sq, t in expected.items()}

        def _name(t):
            spec = reg.get(int(t))
            if spec is None:
                return f"tag {t}"
            col = "White" if spec.piece_symbol.isupper() else "Black"
            kind = {"p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}[
                spec.piece_symbol.lower()
            ]
            return f"{col} {kind} #{int(t)}"

        partial = self._partial_move(expected, observed)
        if partial is not None:
            mv, after = partial
            obs_now = {t: sq for sq, t in observed.items()}
            steps = []
            for sq, t in sorted(after.items()):
                if obs_now.get(t) != sq:
                    src = obs_now.get(t)
                    steps.append({"action": "complete", "tag_id": t, "piece": _name(t), "from_square": src,
                                  "to_square": sq, "text": f"move {_name(t)} from {src} to {sq}"})
            for sq, t in sorted(observed.items()):
                if t not in after.values():
                    steps.append({"action": "remove", "tag_id": t, "piece": _name(t), "from_square": sq,
                                  "text": f"remove captured {_name(t)} from {sq} (out of camera view)"})
            board = self.workflow.board
            return {
                "verified_fen": board.fen(),
                "partial_move_uci": mv.uci(),
                "partial_move_san": board.san(mv),
                "steps": steps,
                "wrong_squares": [],
                "target_squares": sorted({s["to_square"] for s in steps if s.get("to_square")}),
            }

        steps = []
        for t, sq in sorted(exp_sq_by_tag.items(), key=lambda kv: kv[1]):
            o = obs_sq_by_tag.get(t)
            if o == sq:
                continue
            if o is None:
                steps.append({"action": "place", "tag_id": t, "piece": _name(t), "to_square": sq,
                              "text": f"put {_name(t)} back on {sq}"})
            else:
                steps.append({"action": "move", "tag_id": t, "piece": _name(t), "from_square": o,
                              "to_square": sq, "text": f"move {_name(t)} from {o} back to {sq}"})
        for t, o in sorted(obs_sq_by_tag.items(), key=lambda kv: kv[1]):
            if t not in exp_sq_by_tag:
                steps.append({"action": "remove", "tag_id": t, "piece": _name(t), "from_square": o,
                              "text": f"remove {_name(t)} from {o} (it is not on the board in the verified game)"})
        return {
            "verified_fen": self.workflow.board.fen(),
            "steps": steps,
            "wrong_squares": sorted({s.get("from_square") for s in steps if s.get("from_square")}),
            "target_squares": sorted({s.get("to_square") for s in steps if s.get("to_square")}),
        }

    def _partial_move(self, expected: dict[str, int], observed: dict[str, int]):
        """Detect an observation that is a strict, consistent subset of ONE legal multi-piece move
        (castling, en passant): the operator is mid-move. Returns (move, after_square_to_tag) or None.
        Advisory only: state still changes only through `reconcile_observed_move`."""
        board = self.workflow.board
        changed_obs = {sq for sq in set(expected) | set(observed) if expected.get(sq) != observed.get(sq)}
        if not changed_obs:
            return None
        hits = []
        for mv in board.legal_moves:
            if not (board.is_castling(mv) or board.is_en_passant(mv)):
                continue
            after = dict(expected)
            f, t = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
            tag = after.pop(f)
            if board.is_en_passant(mv):
                after.pop(chess.square_name(chess.square(chess.square_file(mv.to_square),
                                                         chess.square_rank(mv.from_square))), None)
            after[t] = tag
            if board.is_castling(mv):
                rank = "1" if board.turn == chess.WHITE else "8"
                kingside = chess.square_file(mv.to_square) > chess.square_file(mv.from_square)
                r_from, r_to = (f"h{rank}", f"f{rank}") if kingside else (f"a{rank}", f"d{rank}")
                after[r_to] = after.pop(r_from)
            changed_m = {sq for sq in set(expected) | set(after) if expected.get(sq) != after.get(sq)}
            if changed_obs < changed_m and all(observed.get(sq) == after.get(sq) for sq in changed_obs):
                hits.append((mv, after))
        return hits[0] if len(hits) == 1 else None

    def start_new_game(self, *, reason: str) -> dict:
        """Archive the current game (moves, PGN, FEN) and start again from the standard position.

        Verified history is never discarded: it moves to `archived_games`. The new game needs
        the full start position on camera and a fresh operator confirmation.
        """
        record = {
            "game_index": len(self.archived_games) + 1,
            "reason": str(reason),
            "moves": list(self.moves),
            "pgn": self.pgn(),
            "final_fen": self.workflow.board.fen(),
            "game_over": self.game_over,
            "resumed_from": self.resumed_from,
        }
        self.archived_games.append(record)
        self.workflow = AprilTag32ChessEngineWorkflow(
            self.tracker,
            board=chess.Board(self._starting_fen),
            stockfish_path=self.stockfish_path,
            allow_mock_engine_fallback=self.allow_mock_engine,
        )
        self.moves = []
        self.removed_tag_ids = set()
        self.pending_engine_uci = None
        self.game_over = None
        self.analysis = None
        self.resumed_from = None
        self._settled_xy_mm = {}
        self.operator_start_confirmed = False
        self.events.append({"event": "game_archived_new_game_started", "game_index": record["game_index"],
                            "reason": record["reason"], "archived_ply_count": len(record["moves"])})
        return record

    def preload_history(self, moves: list[dict], *, source: str) -> None:
        """Resume a saved game: replay its verified UCI moves (legality re-checked by python-chess).

        The camera must then observe exactly the resulting position and the operator must confirm
        before play continues (same gate as a fresh start).
        """
        if self.workflow.registered or self.moves:
            raise SafetyFault("History can only be preloaded before the board is registered")
        board = chess.Board(self._starting_fen)
        for m in moves:
            mv = chess.Move.from_uci(m["uci"])
            if mv not in board.legal_moves:
                raise SafetyFault(f"Saved move {m['uci']} is illegal in {board.fen()}; refusing to resume")
            board.push(mv)
            if m.get("captured_piece_tag_id") is not None:
                self.removed_tag_ids.add(int(m["captured_piece_tag_id"]))
        self.workflow.board = board
        self.moves = [dict(m) for m in moves]
        self.resumed_from = str(source)
        self.operator_start_confirmed = False
        self.events.append({"event": "history_preloaded", "source": str(source), "ply_count": len(moves),
                            "fen": board.fen()})

    def pgn(self) -> str:
        import chess.pgn

        game = chess.pgn.Game()
        game.headers["Event"] = "Camera-observed human-operated game (no robot motion)"
        game.headers["White"] = "Human" if self.human_color in ("white", "both") else "Stockfish"
        game.headers["Black"] = "Human" if self.human_color in ("black", "both") else "Stockfish"
        node = game
        for m in self.moves:
            node = node.add_variation(chess.Move.from_uci(m["uci"]))
        game.headers["Result"] = self.game_over["result"] if self.game_over else "*"
        if self.engine_id:
            game.headers["Annotator"] = str(self.engine_id.get("name", "engine"))
        return str(game)
