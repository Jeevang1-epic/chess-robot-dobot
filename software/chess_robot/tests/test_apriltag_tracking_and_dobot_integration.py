"""Focused regression tests for AprilTag 32-board localization diagnostics (Phase 1),
real-time board and movable piece tracking (Phase 2), chess engine workflow & state
reconciliation (Phase 3), and DOBOT movement readiness / dry-run trajectory planning (Phase 4).
"""

from __future__ import annotations

import json
from pathlib import Path
import chess
import numpy as np
import pytest

from chess_robot_hardware.camera_pipeline import (
    APRILTAG_32_BOARD_TAG_IDS,
    APRILTAG_36H11_PATTERNS,
    AprilTag32ChessboardLayout,
    AprilTag32PieceRegistry,
    AprilTag32PieceSpec,
    AprilTagBoardAndPieceTracker,
    CameraIntrinsics,
    CameraUndistortionProcessor,
    detect_apriltag_36h11_markers,
    draw_apriltag_board_and_piece_tracking_overlay,
    localize_apriltag_32_chessboard,
    render_synthetic_apriltag_32_chessboard,
    save_png_image,
)
from chess_robot_hardware.coordinator import (
    AprilTag32ChessEngineWorkflow,
    run_simulated_apriltag_32_chess_workflow,
)
from chess_robot_hardware.dobot_adapter import (
    CameraBoardRobotTransformChain,
    DobotCommissioningChecklist,
    DualDobotWorkspaceConfig,
    WorkspaceObstacle,
    plan_supervised_dobot_move_dry_run,
)
from chess_robot_hardware.safety import SafetyFault


EVIDENCE_INTRINSICS_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "docs"
    / "hardware"
    / "evidence"
    / "2026-11-12"
    / "camera_intrinsics.json"
)


# =============================================================================
# Phase 1: Diagnose & Fix AprilTag 32-Board Upper-Rank Band Localization
# =============================================================================


def test_phase1_verified_evidence_intrinsics_preserved_and_valid():
    """Verify the campus calibration evidence artifact is preserved with 29 views and RMSE ~0.8885 px."""
    assert EVIDENCE_INTRINSICS_PATH.is_file()
    intr = CameraIntrinsics.load_file(EVIDENCE_INTRINSICS_PATH)
    assert intr.resolution_wh == (2592, 1944)
    assert intr.observation_count == 29
    assert abs(intr.reprojection_error_px - 0.888493) < 1e-3
    assert intr.provenance == "measured_calibrated"


def test_phase1_layout_supports_measured_279mm_board_width():
    """Verify AprilTag32ChessboardLayout computes square_size_mm = 34.875 mm from board_width_mm = 279.0 mm."""
    layout = AprilTag32ChessboardLayout(board_width_mm=279.0, tag_size_mm=22.0)
    assert abs(layout.square_size_mm - 34.875) < 1e-6
    assert abs(layout.board_width_mm - 279.0) < 1e-6
    d = layout.to_dict()
    assert d["board_width_mm"] == 279.0
    assert d["square_size_mm"] == 34.875


def test_phase1_inner_tag_recovery_when_upper_ranks_have_outer_square_border():
    """Regression test for the bug where `if not found_by_id` skipped rejected inner-quad recovery
    on upper ranks (16..31) whenever lower ranks (0..15) were already detected."""
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img = render_synthetic_apriltag_32_chessboard(
        layout,
        draw_inner_tag_border_box_ids=set(range(16, 32)),
    )
    obs = localize_apriltag_32_chessboard(img, layout, require_both_rank_bands=True)
    assert obs.lower_rank_band_tag_count == 16
    assert obs.upper_rank_band_tag_count == 16
    assert len(obs.detected_board_tag_ids) == 32


def test_phase1_multi_pass_and_homography_roi_recovery_under_upper_rank_attenuation():
    """Verify upper ranks (7..8, IDs 16..31) are recovered under severe illumination/contrast drop."""
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img = render_synthetic_apriltag_32_chessboard(
        layout,
        upper_ranks_contrast_scale=0.18,
    )
    obs = localize_apriltag_32_chessboard(img, layout, require_both_rank_bands=True)
    assert obs.lower_rank_band_tag_count == 16
    assert obs.upper_rank_band_tag_count == 16
    assert len(obs.detected_board_tag_ids) == 32
    assert len(obs.tag_board_positions_mm) == 32
    assert all(0.0 < c <= 1.0 for c in obs.tag_confidences.values())


def test_phase1_opposing_player_180_deg_upper_rank_band_orientation_supported():
    """Verify boards printed with ranks 7..8 rotated 180 deg (facing Black player) pass orientation
    verification while still rejecting single-tag 90-deg or 180-deg outliers."""
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img_opposing = render_synthetic_apriltag_32_chessboard(
        layout,
        rotate_tag_180_ids=set(range(16, 32)),
    )
    obs = localize_apriltag_32_chessboard(img_opposing, layout, require_both_rank_bands=True)
    assert obs.orientation_verified is True
    assert obs.lower_rank_band_tag_count == 16
    assert obs.upper_rank_band_tag_count == 16

    # A single rotated outlier tag must still fail orientation verification
    img_outlier = render_synthetic_apriltag_32_chessboard(
        layout,
        rotate_tag_90_ids={20},
    )
    with pytest.raises(SafetyFault, match="orientation verification failed"):
        localize_apriltag_32_chessboard(img_outlier, layout, require_both_rank_bands=True)


def test_phase1_two_band_validation_enforced_with_clear_diagnostics():
    """Verify `require_both_rank_bands=True` is never bypassed when upper ranks are genuinely absent."""
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img_single_band = render_synthetic_apriltag_32_chessboard(
        layout,
        omit_tag_ids=set(range(16, 32)),
    )
    with pytest.raises(
        SafetyFault,
        match=r"Ambiguous single-band board observation: lower_ranks\(1\.\.2\)=16, upper_ranks\(7\.\.8\)=0",
    ):
        localize_apriltag_32_chessboard(img_single_band, layout, require_both_rank_bands=True)


# =============================================================================
# Phase 2: Real-Time Board and Movable Piece Tracking
# =============================================================================


def test_phase2_piece_registry_prevents_board_tag_id_conflict():
    """Verify movable piece tags cannot use stationary board IDs 0..31 and full 587 tag36h11 codebook is loaded."""
    assert len(APRILTAG_36H11_PATTERNS) >= 64
    reg = AprilTag32PieceRegistry.default_32_pieces()
    assert len(reg.pieces_by_tag_id) == 32
    assert set(reg.tag_ids) == set(range(32, 64))
    assert set(reg.tag_ids).isdisjoint(APRILTAG_32_BOARD_TAG_IDS)

    with pytest.raises(SafetyFault, match="conflicts with stationary board square tag IDs"):
        AprilTag32PieceSpec(tag_id=12, piece_symbol="P", starting_square="e2")


def test_phase2_real_time_piece_tracking_e2_to_e4_and_occlusion_handling():
    """Verify multi-frame piece tracking distinguishes STABLE, MOVING, and OCCLUDED states
    and emits e2 -> e4 transition only after min_stable_frames reliable observations."""
    reg = AprilTag32PieceRegistry(
        pieces_by_tag_id={
            36: AprilTag32PieceSpec(tag_id=36, piece_symbol="K", starting_square="e1"),
            44: AprilTag32PieceSpec(tag_id=44, piece_symbol="P", starting_square="e2"),
            60: AprilTag32PieceSpec(tag_id=60, piece_symbol="k", starting_square="e8"),
        }
    )
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=22.0,
        movable_piece_tag_ids=reg.tag_ids,
    )
    tracker = AprilTagBoardAndPieceTracker(layout, reg, min_stable_frames=3)

    # Frames 0, 1, 2: pieces stationary on e1, e2, e8
    for idx in range(3):
        img = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square={"e1": 36, "e2": 44, "e8": 60}
        )
        rep = tracker.process_frame(img, timestamp_s=1.0 + idx * 0.1)
        if idx < 2:
            assert rep.piece_tracks[44].status == "MOVING"
        else:
            assert rep.piece_tracks[44].status == "STABLE"
            assert rep.piece_tracks[44].stable_square == "e2"
            assert rep.stable_square_pieces["e2"] == "P"

    # Frame 3: Pawn 44 occluded by player's hand during pick-up
    img_occ = render_synthetic_apriltag_32_chessboard(
        layout, piece_tags_by_square={"e1": 36, "e8": 60}
    )
    rep_occ = tracker.process_frame(img_occ, timestamp_s=1.3)
    assert rep_occ.piece_tracks[44].status == "OCCLUDED"
    assert len(rep_occ.detected_transitions) == 0

    # Frame 4: Pawn 44 placed on e3 in transit (only 1 frame -> MOVING, no transition yet)
    img_transit = render_synthetic_apriltag_32_chessboard(
        layout, piece_tags_by_square={"e1": 36, "e3": 44, "e8": 60}
    )
    rep_transit = tracker.process_frame(img_transit, timestamp_s=1.4)
    assert rep_transit.piece_tracks[44].status == "MOVING"
    assert len(rep_transit.detected_transitions) == 0

    # Frames 5, 6: Pawn 44 on e4 for 2 frames (< min_stable_frames=3 -> still MOVING)
    for idx in range(2):
        img_e4 = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square={"e1": 36, "e4": 44, "e8": 60}
        )
        rep_e4 = tracker.process_frame(img_e4, timestamp_s=1.5 + idx * 0.1)
        assert rep_e4.piece_tracks[44].status == "MOVING"
        assert len(rep_e4.detected_transitions) == 0

    # Frame 7: 3rd consecutive stable frame on e4 -> STABLE & transition e2 -> e4 emitted!
    img_e4_final = render_synthetic_apriltag_32_chessboard(
        layout, piece_tags_by_square={"e1": 36, "e4": 44, "e8": 60}
    )
    rep_final = tracker.process_frame(img_e4_final, timestamp_s=1.7)
    assert rep_final.piece_tracks[44].status == "STABLE"
    assert rep_final.piece_tracks[44].stable_square == "e4"
    assert len(rep_final.detected_transitions) == 1
    tr = rep_final.detected_transitions[0]
    assert tr.uci == "e2e4"
    assert tr.from_square == "e2"
    assert tr.to_square == "e4"
    assert tr.piece_tag_id == 44
    assert abs(tr.board_displacement_mm - 2.0 * 34.875) < 1.0

    # Verify overlay rendering and JSONL serialization
    overlay = draw_apriltag_board_and_piece_tracking_overlay(img_e4_final, rep_final)
    assert overlay.shape[:2] == img_e4_final.shape[:2]
    parsed_jsonl = json.loads(rep_final.to_jsonl_line())
    assert parsed_jsonl["detected_transitions"][0]["uci"] == "e2e4"


def test_phase2_rejects_ambiguous_border_and_stale_observations():
    """Verify piece markers on square borders are flagged as ambiguous and stale frames raise SafetyFault."""
    reg = AprilTag32PieceRegistry(
        pieces_by_tag_id={
            44: AprilTag32PieceSpec(tag_id=44, piece_symbol="P", starting_square="e2"),
        }
    )
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=22.0,
        movable_piece_tag_ids=reg.tag_ids,
    )
    tracker = AprilTagBoardAndPieceTracker(layout, reg, min_stable_frames=2)

    # Place tag 44 right on the border between e3 and e4 (x = +0.5*sq, y = 0.0)
    border_x_mm = 0.5 * 34.875
    border_y_mm = 0.0
    img_ambig = render_synthetic_apriltag_32_chessboard(
        layout,
        piece_tags_board_xy_mm=[(44, border_x_mm, border_y_mm)],
    )
    rep = tracker.process_frame(img_ambig, timestamp_s=1.0)
    assert 44 in rep.rejected_ambiguous_tag_ids
    assert rep.piece_observations[0].ambiguous_square is True

    # Stale frame check
    with pytest.raises(SafetyFault, match="Stale camera frame"):
        tracker.process_frame(img_ambig, timestamp_s=1.0, now_s=5.0)


# =============================================================================
# Phase 3: Chess Engine Integration & State Reconciliation
# =============================================================================


def test_phase3_simulated_chess_workflow_e2e4_and_capture():
    """Verify complete camera observation -> board state -> legal move validation -> next move proposal workflow."""
    res = run_simulated_apriltag_32_chess_workflow(square_size_mm=34.875, tag_size_mm=22.0)
    assert res["status"] == "SIMULATED_CHESS_WORKFLOW_VERIFIED"
    assert res["initial_registration"]["status"] == "INITIAL_BOARD_STATE_REGISTERED"
    assert res["white_move_reconciliation"]["reconciled_move_uci"] == "e2e4"
    assert res["black_counter_proposal"]["proposed_uci"] == "d5e4"
    assert res["black_capture_reconciliation"]["reconciled_move_uci"] == "d5e4"
    assert res["black_capture_reconciliation"]["is_capture"] is True
    assert res["black_capture_reconciliation"]["captured_piece_tag_id"] == 44
    assert res["hardware_commands"] == 0


def test_phase3_rejects_illegal_chess_move_without_corrupting_board_state():
    """Verify illegal piece movements (e.g. pawn e2 -> e5) raise SafetyFault and preserve FEN."""
    board = chess.Board(None)
    board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(chess.E2, chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    board.turn = chess.WHITE
    initial_fen = board.fen()

    reg = AprilTag32PieceRegistry(
        pieces_by_tag_id={
            36: AprilTag32PieceSpec(tag_id=36, piece_symbol="K", starting_square="e1"),
            44: AprilTag32PieceSpec(tag_id=44, piece_symbol="P", starting_square="e2"),
            60: AprilTag32PieceSpec(tag_id=60, piece_symbol="k", starting_square="e8"),
        }
    )
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875, tag_size_mm=22.0, movable_piece_tag_ids=reg.tag_ids
    )
    tracker = AprilTagBoardAndPieceTracker(layout, reg, min_stable_frames=2)
    wf = AprilTag32ChessEngineWorkflow(
        tracker, board=board, allow_mock_engine_fallback=True
    )

    t_s = 1.0
    for _ in range(2):
        img = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square={"e1": 36, "e2": 44, "e8": 60}
        )
        rep = tracker.process_frame(img, timestamp_s=t_s)
        t_s += 0.1
    wf.register_initial_board_state(rep)

    # Illegal move: White pawn jumps 3 squares e2 -> e5
    for _ in range(2):
        img_illegal = render_synthetic_apriltag_32_chessboard(
            layout, piece_tags_by_square={"e1": 36, "e5": 44, "e8": 60}
        )
        rep_illegal = tracker.process_frame(img_illegal, timestamp_s=t_s)
        t_s += 0.1

    with pytest.raises(SafetyFault, match="Illegal or irreconcilable board state"):
        wf.reconcile_observed_move(rep_illegal)
    assert wf.board.fen() == initial_fen


# =============================================================================
# Phase 4: DOBOT Movement Readiness & Supervised Dry-Run Planning
# =============================================================================


def _make_synthetic_intrinsics_720() -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_id="synthetic_overhead_720",
        resolution_wh=(720, 720),
        camera_matrix_K=np.array(
            [[900.0, 0.0, 360.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float
        ),
        distortion_coeffs=np.zeros(5, dtype=float),
        reprojection_error_px=0.15,
        observation_count=20,
        provenance="synthetic_test_fixture",
    )


def _make_reachable_workspace_config(provenance: str = "synthetic_test_fixture") -> DualDobotWorkspaceConfig:
    t_left = np.array(
        [
            [1.0, 0.0, 0.0, 0.215],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.010],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return DualDobotWorkspaceConfig(
        left_port="COM5",
        left_serial_number="598C001199",
        base_left_T_board=t_left,
        provenance=provenance,
    )


def test_phase4_camera_board_robot_transform_chain_and_extrinsic_crosscheck():
    """Verify CameraBoardRobotTransformChain round-trip consistency and hand-eye extrinsic validation."""
    t_cb = np.array(
        [
            [1.0, 0.0, 0.0, 0.01],
            [0.0, -1.0, 0.0, -0.02],
            [0.0, 0.0, -1.0, 0.65],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    t_bb = np.array(
        [
            [1.0, 0.0, 0.0, 0.215],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.010],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    t_bc_exact = t_bb @ np.linalg.inv(t_cb)
    chain = CameraBoardRobotTransformChain(
        arm_side="left",
        camera_T_board=t_cb,
        base_T_board=t_bb,
        base_T_camera_extrinsic=t_bc_exact,
    )
    pt_b = np.array([0.034875, -0.034875, 0.025], dtype=float)
    assert chain.verify_point_consistency_m(pt_b) < 1e-12
    pt_roundtrip = chain.camera_to_board_m(chain.board_to_camera_m(pt_b))
    assert np.allclose(pt_roundtrip, pt_b, atol=1e-9)

    # Perturb extrinsic by 25 mm -> must raise SafetyFault
    t_bc_bad = t_bc_exact.copy()
    t_bc_bad[0, 3] += 0.025
    with pytest.raises(SafetyFault, match="Hand-eye extrinsic mismatch"):
        CameraBoardRobotTransformChain(
            arm_side="left",
            camera_T_board=t_cb,
            base_T_board=t_bb,
            base_T_camera_extrinsic=t_bc_bad,
        )


def test_phase4_supervised_dobot_move_dry_run_pickup_lift_transfer_placement_release():
    """Verify supervised dry-run planning for pickup, lift, transfer, placement, and release
    with IK/FK verification, obstacle checks, and strict physical motion lockout."""
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img = render_synthetic_apriltag_32_chessboard(layout)
    intr = _make_synthetic_intrinsics_720()
    ws = _make_reachable_workspace_config()

    # Without allow_synthetic_fixture=True, synthetic calibration must be rejected
    with pytest.raises(SafetyFault, match="SYNTHETIC CALIBRATION REJECTED"):
        plan_supervised_dobot_move_dry_run(
            img,
            intr,
            layout,
            ws,
            from_square="e2",
            to_square="e4",
            allow_synthetic_fixture=False,
        )

    # Normal move e2 -> e4 (9 stages)
    plan_res = plan_supervised_dobot_move_dry_run(
        img,
        intr,
        layout,
        ws,
        from_square="e2",
        to_square="e4",
        piece_symbol="P",
        arm_side="left",
        allow_synthetic_fixture=True,
    )
    assert plan_res["status"] == "SUPERVISED_DOBOT_MOVE_DRY_RUN_VERIFIED_MOTION_LOCKED"
    assert plan_res["hardware_commands"] == 0
    assert plan_res["safety_lockouts"]["physical_motion_locked"] is True
    assert plan_res["stage_count"] == 9
    stage_names = [s["stage"] for s in plan_res["stages"]]
    assert stage_names == [
        "pickup_approach",
        "pickup_open_gripper",
        "pickup_descend",
        "pickup_grasp",
        "lift",
        "transfer",
        "placement_lower",
        "release",
        "retreat",
    ]
    assert all(s["ik_fk_error_mm"] < 1e-3 for s in plan_res["stages"])

    # Capture move d5 -> e4 (18 stages across 2 transfers: capture removal + piece move)
    cap_res = plan_supervised_dobot_move_dry_run(
        img,
        intr,
        layout,
        ws,
        from_square="d5",
        to_square="e4",
        piece_symbol="p",
        arm_side="left",
        is_capture=True,
        capture_slot_board_xyz_m=(-0.015, 0.0, 0.0),
        allow_synthetic_fixture=True,
    )
    assert cap_res["stage_count"] == 18
    assert cap_res["hardware_commands"] == 0

    # Obstacle collision along transfer path must be rejected
    blocking_obs = WorkspaceObstacle(
        name="mid_board_test_obstacle",
        frame="board",
        center_xy_m=(0.017, -0.052),
        z_min_m=0.0,
        z_max_m=0.10,
        radius_m=0.04,
    )
    with pytest.raises(SafetyFault, match="mid_board_test_obstacle"):
        plan_supervised_dobot_move_dry_run(
            img,
            intr,
            layout,
            ws,
            from_square="e2",
            to_square="e4",
            obstacles=(blocking_obs,),
            allow_synthetic_fixture=True,
        )


def test_cli_tracking_simulation_and_dry_run_planning_commands(tmp_path, monkeypatch):
    """Verify CLI subcommands: track-board-and-pieces, simulate-chess-workflow, and plan-dobot-move-dry-run."""
    import sys
    from chess_robot_hardware.cli import main as cli_main

    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img = render_synthetic_apriltag_32_chessboard(
        layout, piece_tags_by_square={"e2": 44, "e7": 52}
    )
    img_path = tmp_path / "board_and_pieces.png"
    save_png_image(img_path, img)

    intr = _make_synthetic_intrinsics_720()
    intr_path = tmp_path / "intrinsics.json"
    intr.save_json(intr_path)

    ws = _make_reachable_workspace_config()
    b2r_path = tmp_path / "board_to_dobot.json"
    b2r_path.write_text(
        json.dumps(
            {
                "provenance": "synthetic_test_fixture",
                "base_left_T_board": ws.base_left_T_board.tolist(),
            }
        ),
        encoding="utf-8",
    )

    # 1. track-board-and-pieces
    out_track = tmp_path / "out_track"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--image",
            str(img_path),
            "--intrinsics",
            str(intr_path),
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "22.0",
            "--headless",
            "--output",
            str(out_track),
        ],
    )
    cli_main()
    track_res = json.loads((out_track / "result.json").read_text(encoding="utf-8"))
    assert track_res["status"] == "APRILTAG_BOARD_AND_PIECE_TRACKING_COMPLETE"
    assert track_res["hardware_commands"] == 0
    assert (out_track / "tracking_events.jsonl").is_file()
    assert (out_track / "annotated_tracking_preview.png").is_file()

    # 2. simulate-chess-workflow
    out_sim = tmp_path / "out_sim"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "simulate-chess-workflow",
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "22.0",
            "--output",
            str(out_sim),
        ],
    )
    cli_main()
    sim_res = json.loads((out_sim / "result.json").read_text(encoding="utf-8"))
    assert sim_res["status"] == "SIMULATED_CHESS_WORKFLOW_VERIFIED"
    assert sim_res["hardware_commands"] == 0

    # 3. plan-dobot-move-dry-run
    img_empty = render_synthetic_apriltag_32_chessboard(layout)
    img_empty_path = tmp_path / "board_empty.png"
    save_png_image(img_empty_path, img_empty)
    out_plan = tmp_path / "out_plan"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "plan-dobot-move-dry-run",
            "--image",
            str(img_empty_path),
            "--intrinsics",
            str(intr_path),
            "--board-to-robot",
            str(b2r_path),
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "22.0",
            "--from-square",
            "e2",
            "--to-square",
            "e4",
            "--allow-synthetic-fixture",
            "--output",
            str(out_plan),
        ],
    )
    cli_main()
    plan_res = json.loads((out_plan / "result.json").read_text(encoding="utf-8"))
    assert plan_res["status"] == "SUPERVISED_DOBOT_MOVE_DRY_RUN_VERIFIED_MOTION_LOCKED"
    assert plan_res["stage_count"] == 9
    assert plan_res["hardware_commands"] == 0

