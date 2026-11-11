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

