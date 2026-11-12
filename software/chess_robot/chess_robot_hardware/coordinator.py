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
    ):
        self.board = board.copy(stack=True)
        self.observer = observer
        self.dual_planner = dual_planner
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
):
    """Build a complete synthetic dual-Dobot + 36-AprilTag autonomous demonstration system."""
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


