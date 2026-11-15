"""Focused regression tests for AprilTag 32-board localization diagnostics (Phase 1),
real-time board and movable piece tracking (Phase 2), chess engine workflow & state
reconciliation (Phase 3), and DOBOT movement readiness / dry-run trajectory planning (Phase 4).
"""

from __future__ import annotations

import json
from pathlib import Path
import chess
from chess_robot_core import square_position
import numpy as np
import pytest

from chess_robot_hardware import cli as cli_mod
from chess_robot_hardware.camera_pipeline import (
    APRILTAG_32_BOARD_TAG_IDS,
    APRILTAG_36H11_PATTERNS,
    AprilTag32ChessboardLayout,
    AprilTag32PieceRegistry,
    AprilTag32PieceSpec,
    AprilTagBoardAndPieceTracker,
    CameraInputConfig,
    CameraIntrinsics,
    CameraUndistortionProcessor,
    ExternalAnchorLayout,
    ExternalAnchorRegistration,
    MvsIndustrialCameraCapture,
    _sample_binary_grid,
    _sample_binary_grid_raw,
    cv2,
    detect_apriltag_36h11_markers,
    discover_plain_board_fixed_anchors,
    draw_apriltag_board_and_piece_tracking_overlay,
    draw_external_anchors_overlay,
    draw_plain_chessboard_overlay,
    localize_apriltag_32_chessboard,
    localize_board_from_external_anchors,
    localize_plain_chessboard_8x8,
    register_board_relative_external_anchors,
    register_plain_chessboard_external_anchors,
    render_apriltag_36h11,
    render_synthetic_apriltag_32_chessboard,
    resize_preview_for_display,
    save_png_image,
    summarize_stationary_board_pose_stability,
    summarize_stationary_plain_chessboard_stability,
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
    propose_guarded_vision_target,
    register_measured_board_to_dobot_calibration,
    resolve_board_height_z_sign,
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
    assert set(reg.tag_ids) == set(range(100, 132))
    assert set(reg.tag_ids).isdisjoint({40, 41, 42, 43})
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
        layout, piece_tags_by_square={"e2": 112, "e7": 120}  # default piece block 100..131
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


def _make_duplicate_tag_frame(
    layout: AprilTag32ChessboardLayout,
    *,
    tag_id: int = 27,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid_img, duplicate_tag_img) with an extra printed copy of `tag_id` in the center."""
    valid_img = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=960, square_px=80, tag_cell_px=6
    )
    detections = detect_apriltag_36h11_markers(valid_img)
    target = next(m for m in detections if m.marker_id == tag_id)
    xs = [c[0] for c in target.corners_uv]
    ys = [c[1] for c in target.corners_uv]
    pad = 12
    x0 = max(0, int(np.floor(min(xs))) - pad)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    x1 = min(valid_img.shape[1], int(np.ceil(max(xs))) + pad)
    y1 = min(valid_img.shape[0], int(np.ceil(max(ys))) + pad)
    patch = valid_img[y0:y1, x0:x1].copy()

    dup_img = valid_img.copy()
    cy, cx = dup_img.shape[0] // 2, dup_img.shape[1] // 2
    ph, pw = patch.shape[:2]
    dst_y0 = cy - ph // 2
    dst_x0 = cx - pw // 2
    dup_img[dst_y0 : dst_y0 + ph, dst_x0 : dst_x0 + pw] = patch
    return valid_img, dup_img


class _SequenceCapture:
    """Minimal OpenCV VideoCapture stub yielding a finite list of frames."""

    def __init__(self, frames: list[np.ndarray]):
        self._frames = list(frames)
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id, value) -> bool:
        return True

    def get(self, prop_id) -> float:
        return 0.0

    def read(self):
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        img = self._frames[self._idx]
        self._idx += 1
        return True, img.copy()

    def release(self) -> None:
        self._opened = False


def test_apriltag_detect_duplicate_marker_id_strictly_rejected():
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    valid_img, dup_img = _make_duplicate_tag_frame(layout, tag_id=27)

    # Valid frame still detects all 32 unique board tags cleanly.
    assert len(detect_apriltag_36h11_markers(valid_img)) == 32

    # Genuine duplicate printed tag ID must still be strictly rejected.
    with pytest.raises(
        SafetyFault,
        match=r"Duplicate AprilTag tag36h11 marker ID 27 detected in frame",
    ):
        detect_apriltag_36h11_markers(dup_img)


def test_verify_apriltag_board_live_preview_rejects_invalid_frames_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    valid_img, dup_img = _make_duplicate_tag_frame(layout, tag_id=27)
    blank_img = np.full_like(valid_img, 240)

    shown_frames: list[np.ndarray] = []

    def _forbidden_analyze(*args, **kwargs):
        raise AssertionError(
            "analyze_apriltag_frame must not be called inside SafetyFault live-preview handler"
        )

    monkeypatch.setattr(cli_mod, "analyze_apriltag_frame", _forbidden_analyze)
    monkeypatch.setattr(
        cli_mod.cv2, "imshow", lambda win, img: shown_frames.append(img.copy())
    )
    monkeypatch.setattr(cli_mod.cv2, "waitKey", lambda ms: 255)
    monkeypatch.setattr(cli_mod.cv2, "getWindowProperty", lambda win, prop: 1.0)
    monkeypatch.setattr(cli_mod.cv2, "destroyAllWindows", lambda: None)

    out_dir = tmp_path / "live_verify_out"
    summary = cli_mod.run_apriltag_32_board_verification(
        CameraInputConfig(source_type="webcam", camera_index=0, width=960, height=960),
        layout=layout,
        output_dir=out_dir,
        headless=False,
        max_frames=3,
        require_all_32=True,
        capture_factory=lambda idx: _SequenceCapture([dup_img, blank_img, valid_img]),
    )

    assert summary["status"] == "APRILTAG_32_BOARD_VERIFICATION_COMPLETE"
    assert summary["frames_processed"] == 1
    assert summary["frames_rejected"] == 2
    assert "Duplicate AprilTag tag36h11 marker ID 27" not in (
        summary["last_error"] or ""
    )  # last_error comes from frame 1 (blank_img)
    assert summary["hardware_commands"] == 0
    assert len(shown_frames) == 3

    jsonl_lines = [
        json.loads(line)
        for line in (out_dir / "detections_32board.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    ]
    assert len(jsonl_lines) == 3
    assert jsonl_lines[0]["status"] == "FRAME_REJECTED"
    assert jsonl_lines[0]["accepted"] is False
    assert "Duplicate AprilTag tag36h11 marker ID 27" in jsonl_lines[0]["error"]
    assert jsonl_lines[1]["status"] == "FRAME_REJECTED"
    assert jsonl_lines[1]["accepted"] is False
    assert jsonl_lines[2]["detected_board_tag_count"] == 32


def test_verify_apriltag_board_single_invalid_frame_still_raises_and_logs(
    tmp_path: Path,
):
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    _, dup_img = _make_duplicate_tag_frame(layout, tag_id=27)
    dup_path = tmp_path / "dup27.png"
    save_png_image(dup_path, dup_img)

    out_dir = tmp_path / "single_dup_out"
    with pytest.raises(
        SafetyFault,
        match=r"Duplicate AprilTag tag36h11 marker ID 27 detected in frame",
    ):
        cli_mod.run_apriltag_32_board_verification(
            CameraInputConfig(source_type="image", input_path=dup_path),
            layout=layout,
            output_dir=out_dir,
            headless=True,
        )

    jsonl_lines = [
        json.loads(line)
        for line in (out_dir / "detections_32board.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    ]
    assert len(jsonl_lines) == 1
    assert jsonl_lines[0]["status"] == "FRAME_REJECTED"
    assert "Duplicate AprilTag tag36h11 marker ID 27" in jsonl_lines[0]["error"]


def test_live_preview_scales_display_only_preserving_full_2592x1944_detection_and_intrinsics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    board_patch = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=1200, square_px=100, tag_cell_px=8
    )
    full_gray = np.full((1944, 2592), 245.0, dtype=np.float64)
    y0 = (1944 - 1200) // 2
    x0 = (2592 - 1200) // 2
    full_gray[y0 : y0 + 1200, x0 : x0 + 1200] = board_patch
    full_bgr = np.stack([full_gray, full_gray, full_gray], axis=2).astype(np.uint8)

    # Pure helper fits 2592x1944 to 960x720 while leaving <=1280x720 untouched
    assert resize_preview_for_display(full_bgr).shape == (720, 960, 3)
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert resize_preview_for_display(small) is small

    shown_frames: list[np.ndarray] = []
    monkeypatch.setattr(
        cli_mod.cv2, "imshow", lambda win, img: shown_frames.append(img.copy())
    )
    monkeypatch.setattr(cli_mod.cv2, "waitKey", lambda ms: 255)
    monkeypatch.setattr(cli_mod.cv2, "getWindowProperty", lambda win, prop: 1.0)
    monkeypatch.setattr(cli_mod.cv2, "destroyAllWindows", lambda: None)

    out_dir = tmp_path / "full_res_preview_out"
    summary = cli_mod.run_apriltag_32_board_verification(
        CameraInputConfig(source_type="webcam", camera_index=0, width=2592, height=1944),
        layout=layout,
        output_dir=out_dir,
        intrinsics_path=EVIDENCE_INTRINSICS_PATH,
        headless=False,
        max_frames=1,
        require_all_32=True,
        capture_factory=lambda idx: _SequenceCapture([full_bgr]),
    )

    assert summary["status"] == "APRILTAG_32_BOARD_VERIFICATION_COMPLETE"
    assert summary["intrinsics_loaded"] is True
    assert summary["undistortion_applied"] is True
    assert summary["latest_observation"]["undistortion_applied"] is True
    assert summary["latest_observation"]["detected_board_tag_count"] == 32
    # Displayed preview is scaled to fit 1280x720, while source & saved evidence remain 2592x1944.
    assert full_bgr.shape == (1944, 2592, 3)
    assert len(shown_frames) == 1
    assert shown_frames[0].shape == (720, 960, 3)
    saved_ev = cv2.imread(str(out_dir / "annotated_apriltag_32_board.png"))
    assert saved_ev is not None
    assert saved_ev.shape == (1944, 2592, 3)


def test_mvs_capture_restores_full_sensor_roi_from_cropped_state():
    import ctypes

    class _FakeUsbInfo(ctypes.Structure):
        _fields_ = [
            ("chManufacturerName", ctypes.c_ubyte * 64),
            ("chModelName", ctypes.c_ubyte * 64),
            ("chSerialNumber", ctypes.c_ubyte * 64),
            ("chDeviceVersion", ctypes.c_ubyte * 64),
            ("idVendor", ctypes.c_uint16),
            ("idProduct", ctypes.c_uint16),
        ]

    class _FakeSpec(ctypes.Union):
        _fields_ = [("stUsb3VInfo", _FakeUsbInfo)]

    class _FakeDevInfo(ctypes.Structure):
        _fields_ = [("nTLayerType", ctypes.c_uint32), ("SpecialInfo", _FakeSpec)]

    class _FakeDevList(ctypes.Structure):
        _fields_ = [
            ("nDeviceNum", ctypes.c_uint32),
            ("pDeviceInfo", ctypes.POINTER(_FakeDevInfo) * 4),
        ]

    class _FakeIntVal(ctypes.Structure):
        _fields_ = [("nCurValue", ctypes.c_int64)]

    class _FakeEnumVal(ctypes.Structure):
        _fields_ = [("nCurValue", ctypes.c_uint32)]

    class _FakeFloatVal(ctypes.Structure):
        _fields_ = [("fCurValue", ctypes.c_float)]

    class _FakeFrameInfo(ctypes.Structure):
        _fields_ = [
            ("nWidth", ctypes.c_uint16),
            ("nHeight", ctypes.c_uint16),
            ("enPixelType", ctypes.c_uint64),
            ("nLostPacket", ctypes.c_uint32),
        ]

    dev = _FakeDevInfo()
    dev.nTLayerType = 4
    for field_name, text in (
        ("chManufacturerName", b"Hikrobot"),
        ("chModelName", b"MV-CE050-30UC"),
        ("chSerialNumber", b"00DA8639425"),
        ("chDeviceVersion", b"V3.4.52"),
    ):
        arr = getattr(dev.SpecialInfo.stUsb3VInfo, field_name)
        for i, b in enumerate(text):
            arr[i] = b

    state = {
        "BinningHorizontal": 2,
        "BinningVertical": 2,
        "DecimationHorizontal": 1,
        "DecimationVertical": 1,
        "OffsetX": 656,
        "OffsetY": 492,
        "Width": 1280,
        "Height": 960,
        "WidthMax": 2592,
        "HeightMax": 1944,
        "PayloadSize": 1280 * 960 * 3,
    }
    set_calls: list[tuple[str, int]] = []

    class _FakeMvsModule:
        MV_USB_DEVICE = 4
        MV_GIGE_DEVICE = 1
        MV_ACCESS_Exclusive = 1
        MV_CC_DEVICE_INFO = _FakeDevInfo
        MV_CC_DEVICE_INFO_LIST = _FakeDevList
        MVCC_INTVALUE = _FakeIntVal
        MVCC_ENUMVALUE = _FakeEnumVal
        MVCC_FLOATVALUE = _FakeFloatVal
        MV_FRAME_OUT_INFO_EX = _FakeFrameInfo

        class MvCamera:
            @staticmethod
            def MV_CC_Initialize():
                return 0

            @staticmethod
            def MV_CC_EnumDevices(_mask, dev_list):
                dev_list.nDeviceNum = 1
                dev_list.pDeviceInfo[0] = ctypes.pointer(dev)
                return 0

            def MV_CC_CreateHandle(self, _info):
                return 0

            def MV_CC_OpenDevice(self, _mode, _key):
                return 0

            def MV_CC_GetIntValue(self, name, val):
                val.nCurValue = state.get(name, 0)
                return 0

            def MV_CC_SetIntValue(self, name, value):
                set_calls.append((name, int(value)))
                if name in ("Width", "Height"):
                    ox = state["OffsetX"] if name == "Width" else state["OffsetY"]
                    max_k = "WidthMax" if name == "Width" else "HeightMax"
                    if ox + int(value) > state[max_k]:
                        return 0x80000001  # Reject if offsets were not zeroed first
                state[name] = int(value)
                state["PayloadSize"] = state["Width"] * state["Height"] * 3
                return 0

            def MV_CC_GetEnumValue(self, _name, val):
                val.nCurValue = 0x01080008
                return 0

            def MV_CC_SetEnumValue(self, _name, _val):
                return 0

            def MV_CC_GetFloatValue(self, _name, val):
                val.fCurValue = 10.0
                return 0

            def MV_CC_SetFloatValue(self, _name, _val):
                return 0

            def MV_CC_StartGrabbing(self):
                return 0

            def MV_CC_StopGrabbing(self):
                return 0

            def MV_CC_CloseDevice(self):
                return 0

            def MV_CC_DestroyHandle(self):
                return 0

    cap = MvsIndustrialCameraCapture(
        serial_number="00DA8639425",
        mvs_module=_FakeMvsModule,
    )
    try:
        assert cap.device_info is not None
        assert cap.device_info.width == 2592
        assert cap.device_info.height == 1944
        assert cap.device_info.width_max == 2592
        assert cap.device_info.height_max == 1944
        assert cap.device_info.offset_x == 0
        assert cap.device_info.offset_y == 0
        # Offsets must be cleared before expanding Width/Height to WidthMax/HeightMax
        assert set_calls.index(("OffsetX", 0)) < set_calls.index(("Width", 2592))
        assert set_calls.index(("OffsetY", 0)) < set_calls.index(("Height", 1944))
    finally:
        cap.release()


def test_stationary_board_pose_stability_summary_distinguishes_live_vs_duplicate_frames():
    """Step 3: validate 50-frame stationary pose stats and warn/flag identical timestamps & identical tag centers."""
    base_rec = {
        "frame_index": 0,
        "timestamp_s": 10.0,
        "detected_board_tag_count": 32,
        "pose_reprojection_rmse_px": 1.25,
        "reprojection_rmse_px": 1.10,
        "pose_tvec_m": [0.05, 0.02, 1.32],
        "pose_rvec_rad": [0.01, -0.02, 0.0],
        "tag_centers_uv": {"0": [1264.0, 1356.5], "31": [259.75, 378.75]},
    }
    distinct = []
    for idx in range(50):
        rec = json.loads(json.dumps(base_rec))
        rec["frame_index"] = idx
        rec["timestamp_s"] = 10.0 + idx * 0.05
        rec["pose_reprojection_rmse_px"] = 1.25 + (idx % 3) * 0.01
        rec["pose_tvec_m"][0] = 0.05 + ((idx % 2) - 0.5) * 0.0002
        rec["tag_centers_uv"]["0"] = [1264.0 + ((idx % 2) - 0.5) * 0.05, 1356.5]
        distinct.append(rec)

    summary = summarize_stationary_board_pose_stability(distinct)
    assert summary["frames_analyzed"] == 50
    assert summary["distinct_timestamps_count"] == 50
    assert summary["strictly_increasing_timestamps"] is True
    assert summary["identical_consecutive_tag_center_frames"] == 0
    assert summary["all_32_detected_frames"] == 50
    assert summary["used_for_intrinsics_calibration"] is False
    assert summary["pose_tvec_mm_std"][0] < 0.2

    dup_recs = [dict(base_rec, frame_index=i) for i in range(5)]
    dup_summary = summarize_stationary_board_pose_stability(dup_recs)
    assert dup_summary["distinct_timestamps_count"] == 1
    assert dup_summary["strictly_increasing_timestamps"] is False
    assert dup_summary["identical_consecutive_tag_center_frames"] == 4
    assert dup_summary["used_for_intrinsics_calibration"] is False


def _synthetic_pinhole_intrinsics_for_anchor_test(image_size_px: int = 960) -> CameraIntrinsics:
    c = image_size_px / 2.0
    return CameraIntrinsics(
        camera_id="SYNTH-960",
        resolution_wh=(image_size_px, image_size_px),
        camera_matrix_K=((1500.0, 0.0, c), (0.0, 1500.0, c), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )


def test_step4_external_anchor_registration_cross_validation_and_occlusion_fallback(tmp_path):
    """Step 4: register 4 corner anchors (40..43, 24 mm), verify LOO/board RMSE < 4 mm, and localize during board occlusion."""
    b_layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=21.0,
        thickness_mm=0.2,
        external_anchor_tag_ids=frozenset({40, 41, 42, 43}),
    )
    a_layout = ExternalAnchorLayout(
        anchor_tag_ids=(40, 41, 42, 43),
        tag_size_mm=24.0,
        anchor_height_mm=0.0,
    )
    intrinsics = _synthetic_pinhole_intrinsics_for_anchor_test(960)

    # Board spans center +- 4*72 = +-288 px -> [192, 768]; place 4 anchors outside corners
    anchors_uv = [(40, 128.0, 128.0), (41, 832.0, 128.0), (42, 128.0, 832.0), (43, 832.0, 832.0)]
    frames = []
    for idx in range(3):
        img = render_synthetic_apriltag_32_chessboard(
            b_layout,
            image_size_px=960,
            square_px=72,
            tag_cell_px=6,
            extra_non_board_tags=anchors_uv,
        )
        frames.append((img, 1.0 + idx * 0.1, idx))

    reg_path = tmp_path / "board_external_anchors.json"
    reg = register_board_relative_external_anchors(
        frames,
        b_layout,
        a_layout,
        intrinsics=intrinsics,
        min_detected_board_tags=32,
        require_all_32_board_tags=True,
        max_tag_size_error_mm=3.0,
        max_cross_validation_error_mm=3.0,
        output_json_path=reg_path,
    )
    assert reg.frame_count == 3
    assert reg.anchor_only_board_rmse_mm is not None and reg.anchor_only_board_rmse_mm < 2.0
    assert reg.leave_one_anchor_out_rmse_mm is not None and reg.leave_one_anchor_out_rmse_mm < 2.0
    assert reg.anchors_enclosed_area_mm2 > 279.0 * 279.0
    for aid in (40, 41, 42, 43):
        meas = reg.anchors_by_id[aid]
        assert abs(meas.mean_measured_tag_size_mm - 24.0) < 2.5
        # Verify anchors lie outside the +-139.5 mm playing area
        assert max(abs(meas.board_xy_mm[0]), abs(meas.board_xy_mm[1])) > 139.5

    reloaded = ExternalAnchorRegistration.load_file(reg_path)
    assert set(reloaded.anchors_by_id.keys()) == {40, 41, 42, 43}

    # Occlude ALL 32 printed board tags; localize purely via the 4 external anchors!
    img_all_board_occluded = render_synthetic_apriltag_32_chessboard(
        b_layout,
        image_size_px=960,
        square_px=72,
        tag_cell_px=6,
        omit_tag_ids=set(range(32)),
        extra_non_board_tags=anchors_uv,
    )
    fallback_obs = localize_board_from_external_anchors(
        img_all_board_occluded,
        reloaded,
        intrinsics=intrinsics,
        timestamp_s=2.0,
        frame_index=10,
    )
    assert fallback_obs.stage == "external_anchor_fallback"
    assert set(fallback_obs.detected_external_anchor_tag_ids) == {40, 41, 42, 43}
    overlay = draw_external_anchors_overlay(img_all_board_occluded, list(reloaded.anchors_by_id.values()))
    assert overlay.shape[:2] == (960, 960)


def test_step5_single_piece_e2_e4_displacement_with_external_anchors(tmp_path):
    """Step 5: track a separate movable piece tag with external anchors active and measure e2->e4 mm displacement."""
    b_layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=21.0,
        thickness_mm=0.2,
        external_anchor_tag_ids=frozenset({40, 41, 42, 43}),
    )
    a_layout = ExternalAnchorLayout(anchor_tag_ids=(40, 41, 42, 43), tag_size_mm=24.0)
    intrinsics = _synthetic_pinhole_intrinsics_for_anchor_test(960)
    anchors_uv = [(40, 128.0, 128.0), (41, 832.0, 128.0), (42, 128.0, 832.0), (43, 832.0, 832.0)]

    cal_img = render_synthetic_apriltag_32_chessboard(
        b_layout, image_size_px=960, square_px=72, tag_cell_px=6, extra_non_board_tags=anchors_uv
    )
    reg = register_board_relative_external_anchors(
        [(cal_img, 1.0, 0)],
        b_layout,
        a_layout,
        intrinsics=intrinsics,
    )

    # Conflict check: piece ID 40 overlaps anchor 40 -> SafetyFault
    with pytest.raises(SafetyFault, match="Marker role conflict"):
        AprilTagBoardAndPieceTracker(
            b_layout,
            AprilTag32PieceRegistry.single_piece(tag_id=40, piece_symbol="P", starting_square="e2"),
            external_anchor_registration=reg,
        )

    # Single movable piece tag 44 with all printed board tags occluded during e2 -> e4
    tracker = AprilTagBoardAndPieceTracker(
        b_layout,
        AprilTag32PieceRegistry.single_piece(tag_id=44, piece_symbol="P", starting_square="e2"),
        intrinsics=intrinsics,
        min_stable_frames=2,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
    )
    for f_idx, sq in enumerate(("e2", "e2", "e4", "e4")):
        img = render_synthetic_apriltag_32_chessboard(
            b_layout,
            image_size_px=960,
            square_px=72,
            tag_cell_px=6,
            omit_tag_ids=set(range(32)) if f_idx >= 2 else (),
            extra_non_board_tags=anchors_uv,
            piece_tags_by_square={sq: 44},
        )
        rep = tracker.process_frame(img, timestamp_s=2.0 + f_idx * 0.2)
    assert rep.board_localization_source == "external_anchors"
    assert len(tracker.transition_history) == 1
    tr = tracker.transition_history[0]
    assert (tr.from_square, tr.to_square, tr.uci) == ("e2", "e4", "e2e4")
    assert tr.measured_displacement_mm is not None
    assert abs(tr.measured_displacement_mm - 2.0 * 34.875) < 2.0


def _render_mirrored_xy_apriltag_32_board(
    layout: AprilTag32ChessboardLayout,
    *,
    image_size_px: int = 960,
    square_px: int = 72,
    tag_cell_px: int = 6,
) -> np.ndarray:
    """Render an overhead chessboard with `h` on the left and `a` on the right (`+Z_board` into desk)."""
    board = layout.board_geometry
    img = np.full((image_size_px, image_size_px), 245.0, dtype=float)
    px_per_m = square_px / board.square_size
    center_px = image_size_px / 2.0
    marker_px = 8 * tag_cell_px
    quiet_px = tag_cell_px
    assert layout.tag_to_square is not None
    for tid, sq in layout.tag_to_square.items():
        bx, by, _ = square_position(sq, board)
        u = center_px - bx * px_per_m
        v = center_px - by * px_per_m
        tag_img = render_apriltag_36h11(tid, cell_px=tag_cell_px)
        c0 = int(round(u - marker_px / 2.0))
        r0 = int(round(v - marker_px / 2.0))
        img[r0 - quiet_px : r0 + marker_px + quiet_px, c0 - quiet_px : c0 + marker_px + quiet_px] = 255.0
        img[r0 : r0 + marker_px, c0 : c0 + marker_px] = tag_img
    return img


def test_mirrored_board_orientation_z_sign_correction_and_mismatch_fault(tmp_path):
    """Ensure mirrored XY printouts (`h1` left, `a1` right -> `+Z_board` down) hover UP (+Z_base),
    cross-check camera_T_board vs base_T_board, and catch board-frame obstacles."""
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=21.0,
        thickness_mm=0.2,
    )
    intrinsics = _synthetic_pinhole_intrinsics_for_anchor_test(960)
    mirrored_img = _render_mirrored_xy_apriltag_32_board(layout)
    mirrored_obs = localize_apriltag_32_chessboard(
        mirrored_img,
        layout,
        intrinsics=intrinsics,
        require_all_32=True,
    )
    assert mirrored_obs.camera_T_board is not None
    t_cb_mirrored = np.asarray(mirrored_obs.camera_T_board, dtype=float)
    assert t_cb_mirrored[2, 2] > 0.9

    board_pts = [
        [-0.10, -0.10, 0.0],
        [0.10, -0.10, 0.0],
        [0.10, 0.10, 0.0],
        [-0.10, 0.10, 0.0],
    ]
    base_pts = [[0.215 - x, y, 0.010] for x, y, _ in board_pts]
    ho_board = [[-0.04, 0.04, 0.0], [0.04, -0.04, 0.0]]
    ho_base = [[0.215 - x, y, 0.010] for x, y, _ in ho_board]

    reg = register_measured_board_to_dobot_calibration(
        board_pts,
        base_pts,
        heldout_board_3d_m=ho_board,
        heldout_base_3d_m=ho_base,
        arm_side="left",
        provenance="measured_calibrated",
        require_measured_hardware=True,
        camera_T_board=t_cb_mirrored,
        output_json_path=tmp_path / "mirrored_b2r.json",
    )
    assert reg["board_height_z_sign"] == -1.0
    assert reg["board_normal_z_in_base"] == -1.0
    assert reg["board_xy_handedness"] == "mirrored_xy_z_down"

    t_bb = np.asarray(reg["base_left_T_board"], dtype=float)
    assert resolve_board_height_z_sign(t_bb, t_cb_mirrored) == -1.0

    # Conflicting Z orientation (mirrored robot transform paired with un-mirrored board image) must fault
    unmirrored_img = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=960, square_px=72, tag_cell_px=6
    )
    unmirrored_obs = localize_apriltag_32_chessboard(
        unmirrored_img, layout, intrinsics=intrinsics, require_all_32=True
    )
    assert unmirrored_obs.camera_T_board is not None
    with pytest.raises(SafetyFault, match="Board Z-axis orientation mismatch"):
        resolve_board_height_z_sign(t_bb, np.asarray(unmirrored_obs.camera_T_board, dtype=float))

    ws = DualDobotWorkspaceConfig(
        left_port="COM5",
        left_serial_number="598C001199",
        base_left_T_board=t_bb,
        provenance="measured_calibrated",
    )
    prop = propose_guarded_vision_target(
        mirrored_img,
        camera_intrinsics=CameraIntrinsics(
            camera_id=intrinsics.camera_id,
            resolution_wh=intrinsics.resolution_wh,
            camera_matrix_K=intrinsics.camera_matrix_K,
            distortion_coeffs=intrinsics.distortion_coeffs,
            reprojection_error_px=intrinsics.reprojection_error_px,
            observation_count=intrinsics.observation_count,
            provenance="measured_calibrated",
        ),
        board_layout_32=layout,
        workspace_config=ws,
        target_square="e4",
        arm_side="left",
        hover_clearance_z_mm=35.0,
        allow_synthetic_fixture=False,
    )
    assert prop["board_height_z_sign"] == -1.0
    assert prop["target_board_xyz_m"][2] == pytest.approx(-0.035, abs=1e-6)
    assert prop["proposed_robot_target_mm_deg"]["z_mm"] == pytest.approx(45.0, abs=0.05)

    plan = plan_supervised_dobot_move_dry_run(
        mirrored_img,
        CameraIntrinsics(
            camera_id=intrinsics.camera_id,
            resolution_wh=intrinsics.resolution_wh,
            camera_matrix_K=intrinsics.camera_matrix_K,
            distortion_coeffs=intrinsics.distortion_coeffs,
            reprojection_error_px=intrinsics.reprojection_error_px,
            observation_count=intrinsics.observation_count,
            provenance="measured_calibrated",
        ),
        layout,
        ws,
        from_square="e2",
        to_square="e4",
        hover_clearance_z_mm=45.0,
        grasp_z_mm=12.0,
        allow_synthetic_fixture=False,
    )
    assert plan["board_height_z_sign"] == -1.0
    grasp_zs = [s["robot_base_xyz_mm"][2] for s in plan["stages"] if s["stage"] in ("pickup_grasp", "release")]
    hover_zs = [s["robot_base_xyz_mm"][2] for s in plan["stages"] if s["stage"] in ("pickup_approach", "transfer")]
    assert all(z == pytest.approx(22.0, abs=0.05) for z in grasp_zs)
    assert all(z == pytest.approx(55.0, abs=0.05) for z in hover_zs)

    # Positive-height board obstacle must still trigger even when board_height_z_sign == -1.0
    blocking_obs = WorkspaceObstacle(
        name="mid_board_mirrored_obstacle",
        frame="board",
        center_xy_m=(0.017, -0.052),
        z_min_m=0.0,
        z_max_m=0.10,
        radius_m=0.04,
    )
    with pytest.raises(SafetyFault, match="mid_board_mirrored_obstacle"):
        plan_supervised_dobot_move_dry_run(
            mirrored_img,
            intrinsics,
            layout,
            ws,
            from_square="e2",
            to_square="e4",
            hover_clearance_z_mm=45.0,
            grasp_z_mm=12.0,
            obstacles=(blocking_obs,),
            allow_synthetic_fixture=True,
        )


def test_glare_crease_tag24_roi_recovery_and_cli_exposure_defaults(monkeypatch):
    """Verify median/glare-stretch binary grid decoding recovers creased/glared Tag 24 and CLI defaults are 10ms/0dB."""
    import argparse
    import sys

    # Direct _sample_binary_grid median fallback on dark interior cells scarred by a bright diagonal crease
    expected = (render_apriltag_36h11(24, cell_px=2)[::2, ::2] > 127.5).astype(np.uint8)
    scarred = np.where(expected == 1, 235.0, 65.0).astype(float)
    scarred_big = np.repeat(np.repeat(scarred, 6, axis=0), 6, axis=1)
    for k in range(48):
        scarred_big[k, k] = 255.0
        scarred_big[k, min(47, k + 1)] = 255.0
    assert _sample_binary_grid_raw(scarred_big, 8) is None
    recovered_bits = _sample_binary_grid(scarred_big, 8)
    assert recovered_bits is not None
    assert np.array_equal(recovered_bits, expected)

    # Full board localization recovery when Tag 24 (a8) suffers washed-out glare + crease
    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=21.0, thickness_mm=0.2)
    img = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=960, square_px=72, tag_cell_px=6
    ).astype(np.uint8)
    bx, by, _ = square_position("a8", layout.board_geometry)
    px_per_m = 72.0 / layout.board_geometry.square_size
    u24 = int(round(480.0 + bx * px_per_m))
    v24 = int(round(480.0 - by * px_per_m))
    patch_roi = img[v24 - 30 : v24 + 30, u24 - 30 : u24 + 30].astype(float)
    img[v24 - 30 : v24 + 30, u24 - 30 : u24 + 30] = np.clip(patch_roi * 0.25 + 190.0, 0, 255).astype(np.uint8)
    cv2.line(img, (u24 - 22, v24 - 20), (u24 + 22, v24 + 20), 255, 1)
    obs = localize_apriltag_32_chessboard(img, layout, require_all_32=True)
    assert len(obs.detected_board_tag_ids) == 32
    assert 24 in obs.detected_board_tag_ids

    # CLI MVS commands default to glare-safe 10000 us / 0.0 dB and support external anchors on planning commands
    captured: dict[str, argparse.ArgumentParser] = {}
    orig_parse = argparse.ArgumentParser.parse_args

    class _GotParser(RuntimeError):
        pass

    def _capture_parse(self, args=None, namespace=None):
        captured["parser"] = self
        raise _GotParser()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse)
    monkeypatch.setattr(sys, "argv", ["cli", "verify-camera", "--output", "out"])
    with pytest.raises(_GotParser):
        cli_mod.main()
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", orig_parse)
    parser = captured["parser"]

    for cmd in (
        "verify-apriltag-board --square-size-mm 34.875 --tag-size-mm 21.0 --output out",
        "register-external-anchors --output out",
        "track-board-and-pieces --output out",
        "propose-vision-target --intrinsics i.json --board-to-robot b.json --square-size-mm 34.875 --tag-size-mm 21.0 --output out",
        "verify-camera --output out",
    ):
        ns = parser.parse_args(cmd.split())
        assert ns.exposure_us == 10000.0
        assert ns.gain_db == 0.0

    plan_ns = parser.parse_args(
        [
            "plan-dobot-move-dry-run",
            "--image", "f.png",
            "--intrinsics", "i.json",
            "--board-to-robot", "b.json",
            "--thickness-mm", "0.2",
            "--external-anchor-ids", "40", "41", "42", "43",
            "--output", "out",
        ]
    )
    assert plan_ns.thickness_mm == 0.2
    assert plan_ns.external_anchor_ids == [40, 41, 42, 43]
    import inspect

    mvs_params = inspect.signature(MvsIndustrialCameraCapture.__init__).parameters
    assert mvs_params["exposure_time_us"].default == 10000.0
    assert mvs_params["gain_db"].default == 0.0


def _render_synthetic_plain_board_with_tags(
    *,
    image_size_px: int = 960,
    square_px: int = 64,
    tag_cell_px: int = 5,
    tags_uv: list[tuple[int, float, float]] = (),
    square_tags_a1_origin: dict[str, tuple[int, float, float]] | None = None,
) -> np.ndarray:
    """Render a synthetic 8x8 plain chessboard with optional tag36h11 markers."""
    img = np.full((image_size_px, image_size_px), 245, dtype=np.uint8)
    half_b = 4 * square_px
    x0 = image_size_px // 2 - half_b
    y0 = image_size_px // 2 - half_b
    for r in range(8):
        for c in range(8):
            val = 235 if (r + c) % 2 == 0 else 30
            ry = y0 + r * square_px
            rx = x0 + c * square_px
            img[ry : ry + square_px, rx : rx + square_px] = val

    def _stamp(tid: int, u: float, v: float) -> None:
        tag = render_apriltag_36h11(tid, cell_px=tag_cell_px)
        pad = tag_cell_px
        padded = np.full((tag.shape[0] + 2 * pad, tag.shape[1] + 2 * pad), 255, dtype=np.uint8)
        padded[pad : pad + tag.shape[0], pad : pad + tag.shape[1]] = tag
        th, tw = padded.shape
        tx0 = int(round(u - tw / 2.0))
        ty0 = int(round(v - th / 2.0))
        img[ty0 : ty0 + th, tx0 : tx0 + tw] = padded

    for tid, tu, tv in tags_uv:
        _stamp(tid, tu, tv)
    for sq, (tid, dx_px, dy_px) in (square_tags_a1_origin or {}).items():
        file_idx = "abcdefgh".index(sq[0])
        rank_idx = int(sq[1]) - 1
        cx = x0 + (file_idx + 0.5) * square_px + dx_px
        cy = y0 + (7 - rank_idx + 0.5) * square_px + dy_px
        _stamp(tid, cx, cy)
    return img


def test_plain_chessboard_8x8_localization_repeatability_and_provisional_guards(tmp_path):
    """Verify plain 8x8 corner detection, homography, provisional grid, and non-fabrication guards."""
    intrinsics = CameraIntrinsics(
        camera_id="PLAIN-SYNTH",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    img = _render_synthetic_plain_board_with_tags(image_size_px=960, square_px=64)

    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        localize_plain_chessboard_8x8(img, intrinsics=None, allow_uncalibrated_raw=False)

    obs = localize_plain_chessboard_8x8(
        img,
        intrinsics=intrinsics,
        timestamp_s=1.0,
        frame_index=0,
    )
    assert obs.detected_corner_count == 49
    assert obs.accepted is True
    assert obs.homography_reprojection_rmse_px < 0.5
    assert len(obs.provisional_square_centers_uv) == 64
    assert obs.scale_calibrated_mm is False
    assert obs.board_width_mm is None
    assert obs.square_size_mm is None
    assert obs.orientation_verified is False
    assert obs.orientation_status == "PROVISIONAL_UNVERIFIED_AWAITING_A1_H8"
    assert obs.algebraic_square_centers_uv is None
    assert obs.used_for_intrinsics_calibration is False
    assert abs(obs.mean_square_pitch_px - 64.0) < 0.5
    assert abs(obs.outer_8x8_edge_lengths_px["mean_width_px"] - 512.0) < 2.0

    overlay = draw_plain_chessboard_overlay(img, obs)
    assert overlay.shape == (960, 960, 3)

    records = [
        localize_plain_chessboard_8x8(
            img, intrinsics=intrinsics, timestamp_s=1.0 + i * 0.1, frame_index=i
        ).to_dict()
        for i in range(5)
    ]
    stability = summarize_stationary_plain_chessboard_stability(records)
    assert stability["frames_analyzed"] == 5
    assert stability["all_49_corners_detected_frames"] == 5
    assert stability["used_for_intrinsics_calibration"] is False
    assert stability["scale_calibrated_mm"] is False
    assert stability["orientation_verified"] is False
    assert stability["mean_corner_jitter_px"] < 1e-3

    # Verify all 8 dihedral symmetries of a tilted 7x7 grid canonicalize identically (no 90-deg flip)
    from chess_robot_hardware.camera_pipeline import _canonicalize_and_validate_chessboard_grid

    theta = np.deg2rad(-2.0)
    gx, gy = np.meshgrid(np.arange(7, dtype=float), np.arange(7, dtype=float))
    base = np.stack(
        [
            300.0 + 50.0 * (gx * np.cos(theta) - gy * np.sin(theta)),
            300.0 + 50.0 * (gx * np.sin(theta) + gy * np.cos(theta)),
        ],
        axis=-1,
    )
    canon_ref, ok_ref, _ = _canonicalize_and_validate_chessboard_grid(base.reshape(49, 2), 7, 7)
    assert ok_ref
    for transpose_flag in (False, True):
        cand = np.transpose(base, (1, 0, 2)) if transpose_flag else base
        for k_rot in range(4):
            variant = np.rot90(cand, k_rot, axes=(0, 1)).reshape(49, 2)
            canon_var, ok_var, _ = _canonicalize_and_validate_chessboard_grid(variant, 7, 7)
            assert ok_var
            assert np.allclose(canon_var, canon_ref, atol=1e-6)


def test_plain_chessboard_external_anchors_and_piece_e2_e4_pixel_displacement(tmp_path):
    """Verify plain-board anchor registration (outside board, non-34.875mm width) and pixel+mm e2->e4 tracking."""
    board_width_mm = 320.0  # 40.0 mm squares: explicitly not 34.875 mm!
    square_mm = 40.0
    intrinsics = CameraIntrinsics(
        camera_id="PLAIN-ANCHOR-SYNTH",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    anchor_layout = ExternalAnchorLayout(
        anchor_tag_ids=(40, 41, 42, 43),
        tag_size_mm=24.0,
        anchor_height_mm=0.0,
    )
    # 64 px == 40 mm => 1 mm == 1.6 px. Outer board spans [224, 736].
    # Place 40..43 strictly outside the chessboard at +-190 mm -> +-304 px from center (480).
    px_per_mm = 64.0 / square_mm
    anchor_uv = [
        (40, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),  # (-190, -190) mm BL (a1 side)
        (41, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),  # (+190, -190) mm BR (h1 side)
        (42, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),  # (-190, +190) mm TL (a8 side)
        (43, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),  # (+190, +190) mm TR (h8 side)
    ]
    measured_mm = {
        40: (-190.0, -190.0),
        41: (190.0, -190.0),
        42: (-190.0, 190.0),
        43: (190.0, 190.0),
    }
    inside_anchors_uv = [
        (40, 260.0, 700.0),
        (41, 700.0, 700.0),
        (42, 260.0, 260.0),
        (43, 700.0, 260.0),
    ]
    inside_img = _render_synthetic_plain_board_with_tags(tags_uv=inside_anchors_uv)
    with pytest.raises(SafetyFault, match="inside the chessboard"):
        register_plain_chessboard_external_anchors(
            [(inside_img, 0.0, 0)],
            board_width_mm=board_width_mm,
            a1_grid_corner="grid_0_8",
            h1_grid_corner="grid_8_8",
            anchor_layout=anchor_layout,
            intrinsics=intrinsics,
            require_anchors_outside_board=True,
        )

    cal_img = _render_synthetic_plain_board_with_tags(tags_uv=anchor_uv, tag_cell_px=5)
    # Wrong user-measured coordinates must trigger cross-validation SafetyFault
    bad_meas = dict(measured_mm)
    bad_meas[40] = (-150.0, -150.0)
    with pytest.raises(SafetyFault, match="disagrees with measured"):
        register_plain_chessboard_external_anchors(
            [(cal_img, 0.0, 0)],
            board_width_mm=board_width_mm,
            a1_grid_corner="grid_0_8",
            h1_grid_corner="grid_8_8",
            anchor_layout=anchor_layout,
            intrinsics=intrinsics,
            measured_anchor_coords_mm=bad_meas,
        )

    reg_path = tmp_path / "plain_external_anchors.json"
    reg = register_plain_chessboard_external_anchors(
        [(cal_img, 0.0, 0), (cal_img, 0.1, 1)],
        board_width_mm=board_width_mm,
        a1_grid_corner="grid_0_8",
        h1_grid_corner="grid_8_8",
        anchor_layout=anchor_layout,
        intrinsics=intrinsics,
        measured_anchor_coords_mm=measured_mm,
        output_json_path=reg_path,
    )
    assert reg.provenance == "measured_plain_board_external_anchors"
    assert reg.anchor_only_board_rmse_mm is not None and reg.anchor_only_board_rmse_mm < 1.5
    assert reg_path.is_file()

    # Now track piece ID 44 manually moved e2 -> e4 (with an ambiguous intermediate frame filtered out)
    piece_reg = AprilTag32PieceRegistry.single_piece(
        tag_id=44, piece_symbol="P", starting_square="e2", tag_height_mm=0.0
    )
    tracker = AprilTagBoardAndPieceTracker(
        reg.board_layout,
        piece_reg,
        intrinsics=intrinsics,
        undistort_processor=CameraUndistortionProcessor(intrinsics),
        min_stable_frames=2,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
    )
    sequence = [
        ("e2", 0.0, 0.0),
        ("e2", 0.0, 0.0),
        ("e3", 0.0, 28.0),  # near border between e3/e2 (ambiguous/unstable single frame)
        ("e4", 0.0, 0.0),
        ("e4", 0.0, 0.0),
    ]
    transitions_seen = []
    for idx, (sq, dx, dy) in enumerate(sequence):
        frm = _render_synthetic_plain_board_with_tags(
            tags_uv=anchor_uv,
            square_tags_a1_origin={sq: (44, dx, dy)},
            tag_cell_px=5,
        )
        rep = tracker.process_frame(frm, timestamp_s=10.0 + idx * 0.25, frame_index=idx)
        assert rep.board_localization_source == "external_anchors"
        transitions_seen.extend(rep.detected_transitions)

    assert len(transitions_seen) == 1
    tr = transitions_seen[0]
    assert tr.uci == "e2e4"
    assert tr.from_square == "e2" and tr.to_square == "e4"
    assert tr.piece_tag_id == 44
    assert tr.timestamp_s == pytest.approx(11.0, abs=1e-6)
    assert tr.measured_displacement_mm is not None and abs(tr.measured_displacement_mm - 80.0) < 2.0
    assert tr.pixel_displacement_px is not None and abs(tr.pixel_displacement_px - 128.0) < 2.5
    assert tr.from_center_uv is not None and tr.to_center_uv is not None
    assert tr.confidence > 0.5
    tr_dict = tr.to_dict()
    assert "pixel_displacement_px" in tr_dict


def _build_registered_plain_board_fixture(tmp_path: Path):
    """Build a synthetic 320 mm plain chessboard with registered external anchors 40..43."""
    board_width_mm = 320.0
    square_mm = 40.0
    intrinsics = CameraIntrinsics(
        camera_id="PLAIN-TRACK-REG",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    anchor_layout = ExternalAnchorLayout(
        anchor_tag_ids=(40, 41, 42, 43),
        tag_size_mm=24.0,
        anchor_height_mm=0.0,
    )
    px_per_mm = 64.0 / square_mm
    anchor_uv = [
        (40, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (41, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (42, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
        (43, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
    ]
    measured_mm = {
        40: (-190.0, -190.0),
        41: (190.0, -190.0),
        42: (-190.0, 190.0),
        43: (190.0, 190.0),
    }
    cal_img = _render_synthetic_plain_board_with_tags(tags_uv=anchor_uv, tag_cell_px=5)
    reg = register_plain_chessboard_external_anchors(
        [(cal_img, 0.0, 0), (cal_img, 0.1, 1)],
        board_width_mm=board_width_mm,
        a1_grid_corner="grid_0_8",
        h1_grid_corner="grid_8_8",
        anchor_layout=anchor_layout,
        intrinsics=intrinsics,
        measured_anchor_coords_mm=measured_mm,
        output_json_path=tmp_path / "plain_external_anchors.json",
    )
    return intrinsics, anchor_uv, reg


def test_plain_external_anchor_tracker_mode_isolation_and_frame_rejections(
    tmp_path, monkeypatch
):
    """Verify plain-board tracker isolation, rejection of printed tags/duplicates, and piece quality guards."""
    from dataclasses import replace
    import chess_robot_hardware.camera_pipeline as cam_pipe

    intrinsics, anchor_uv, reg = _build_registered_plain_board_fixture(tmp_path)
    piece_reg = AprilTag32PieceRegistry.single_piece(
        tag_id=44, piece_symbol="P", starting_square="e2", tag_height_mm=0.0
    )

    def _forbid_32(*_args, **_kwargs):
        raise AssertionError("localize_apriltag_32_chessboard must not be called in plain mode")

    monkeypatch.setattr(cam_pipe, "localize_apriltag_32_chessboard", _forbid_32)

    tracker = AprilTagBoardAndPieceTracker(
        reg.board_layout,
        piece_reg,
        intrinsics=intrinsics,
        undistort_processor=CameraUndistortionProcessor(intrinsics),
        min_stable_frames=2,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
        board_localization_mode="auto",
    )
    assert tracker.resolved_board_mode == "plain_external_anchors"

    # 1. Valid in-board piece on e2 should localize strictly via external anchors
    good_e2 = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e2": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    rep_ok = tracker.process_frame(good_e2, timestamp_s=1.0, frame_index=0)
    assert rep_ok.board_localization_source == "external_anchors"
    assert len(rep_ok.piece_observations) == 1
    assert rep_ok.piece_observations[0].square == "e2"
    assert rep_ok.piece_observations[0].rejection_reason is None

    # 2. Stray printed-board tag (ID 0..31) must be rejected in plain-board mode
    stray_32 = _render_synthetic_plain_board_with_tags(
        tags_uv=[*anchor_uv, (0, 320.0, 320.0)],
        square_tags_a1_origin={"e2": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    with pytest.raises(SafetyFault, match="Unexpected 32-board AprilTag ID 0"):
        tracker.process_frame(stray_32, timestamp_s=1.2, frame_index=1)

    # 3. Duplicate movable piece marker ID must raise SafetyFault
    dup_piece = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e2": (44, 0.0, 0.0), "d4": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    with pytest.raises(SafetyFault, match="Duplicate AprilTag tag36h11 marker ID 44 detected in frame"):
        tracker.process_frame(dup_piece, timestamp_s=1.4, frame_index=2)

    # 4. Out-of-board piece tag (outside 320x320 chessboard, but inside image) must be rejected cleanly
    out_of_board = _render_synthetic_plain_board_with_tags(
        tags_uv=[*anchor_uv, (44, 120.0, 480.0)],
        tag_cell_px=5,
    )
    rep_oob = tracker.process_frame(out_of_board, timestamp_s=1.6, frame_index=3)
    assert len(rep_oob.piece_observations) == 1
    oob_obs = rep_oob.piece_observations[0]
    assert oob_obs.out_of_board is True
    assert oob_obs.square is None
    assert oob_obs.ambiguous_square is True
    assert oob_obs.rejection_reason == "out_of_board"
    assert 44 in rep_oob.rejected_ambiguous_tag_ids

    # 5. Low-confidence piece detection must be rejected as unstable_low_confidence
    real_detect = cam_pipe.detect_apriltag_36h11_markers

    def _low_conf_detect(img):
        markers = real_detect(img)
        return tuple(
            replace(m, confidence=0.1) if m.marker_id == 44 else m
            for m in markers
        )

    monkeypatch.setattr(cam_pipe, "detect_apriltag_36h11_markers", _low_conf_detect)
    rep_low = tracker.process_frame(good_e2, timestamp_s=1.8, frame_index=4)
    assert rep_low.piece_observations[0].square is None
    assert rep_low.piece_observations[0].rejection_reason == "unstable_low_confidence"
    assert 44 in rep_low.rejected_ambiguous_tag_ids
    monkeypatch.setattr(cam_pipe, "detect_apriltag_36h11_markers", real_detect)

    # 6. High piece reprojection error must be rejected and prevent settling
    monkeypatch.setattr(tracker, "_estimate_marker_reproj_error_px", lambda *_args, **_kwargs: 25.0)
    rep_reproj = tracker.process_frame(good_e2, timestamp_s=2.0, frame_index=5)
    assert rep_reproj.piece_observations[0].square is None
    assert rep_reproj.piece_observations[0].rejection_reason == "unstable_high_reprojection_error"
    assert 44 in rep_reproj.rejected_ambiguous_tag_ids
    assert rep_reproj.stable_square_occupancy == {}


def test_plain_external_anchor_cached_board_settlement_and_long_occlusion(tmp_path):
    """Verify cached board reference prevents false settling/moves and max_occlusion_frames > 30 works."""
    intrinsics, anchor_uv, reg = _build_registered_plain_board_fixture(tmp_path)
    piece_reg = AprilTag32PieceRegistry.single_piece(
        tag_id=44, piece_symbol="P", starting_square="e2", tag_height_mm=0.0
    )
    tracker = AprilTagBoardAndPieceTracker(
        reg.board_layout,
        piece_reg,
        intrinsics=intrinsics,
        undistort_processor=CameraUndistortionProcessor(intrinsics),
        min_stable_frames=2,
        max_occlusion_frames=40,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
    )

    e2_img = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e2": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    tracker.process_frame(e2_img, timestamp_s=1.0, frame_index=0)
    rep_start = tracker.process_frame(e2_img, timestamp_s=1.2, frame_index=1)
    assert rep_start.stable_square_occupancy == {"e2": 44}

    # Anchors missing while piece sits at e4 -> board uses cache, must NOT confirm or settle move
    e4_no_anchors = _render_synthetic_plain_board_with_tags(
        tags_uv=(),
        square_tags_a1_origin={"e4": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    for i in range(3):
        rep_cached = tracker.process_frame(
            e4_no_anchors, timestamp_s=1.4 + i * 0.2, frame_index=2 + i
        )
        assert rep_cached.using_cached_board_reference is True
        assert rep_cached.detected_transitions == ()
        assert rep_cached.stable_square_occupancy == {}
        assert rep_cached.piece_tracks[44].stable_square == "e2"

    # Piece occluded for 35 frames (> old 30 default, <= 40 configured) with live anchors
    occluded_img = _render_synthetic_plain_board_with_tags(tags_uv=anchor_uv, tag_cell_px=5)
    t_base = 2.0
    for i in range(35):
        rep_occ = tracker.process_frame(
            occluded_img, timestamp_s=t_base + i * 0.1, frame_index=5 + i
        )
        assert rep_occ.board_localization_source == "external_anchors"
        assert rep_occ.piece_tracks[44].status == "OCCLUDED"
        assert rep_occ.piece_tracks[44].stable_square == "e2"

    # Piece reappears stably at e4 -> confirms e2e4 with measured displacement near 80 mm
    e4_img = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e4": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    rep_e4_1 = tracker.process_frame(e4_img, timestamp_s=5.6, frame_index=40)
    assert rep_e4_1.detected_transitions == ()
    rep_e4_2 = tracker.process_frame(e4_img, timestamp_s=5.8, frame_index=41)
    assert len(rep_e4_2.detected_transitions) == 1
    tr = rep_e4_2.detected_transitions[0]
    assert tr.uci == "e2e4"
    assert tr.measured_displacement_mm is not None and abs(tr.measured_displacement_mm - 80.0) < 2.0


def test_shadowed_apriltag_recovery_with_adaptive_thresh_constant(monkeypatch):
    """Recover a dim shadowed anchor (ID 43, max <= 130) near a dark square without false positives."""
    import chess_robot_hardware.camera_pipeline as cam_pipe

    anchor_uv = [
        (40, 175.0, 175.0),
        (41, 785.0, 175.0),
        (42, 175.0, 785.0),
        (43, 770.0, 770.0),
    ]
    img = _render_synthetic_plain_board_with_tags(tags_uv=anchor_uv, tag_cell_px=5)
    # Shadow the top-right/bottom-right anchor 43 region down to max <= 130 with faint paper mottling.
    roi = img[720:830, 720:830].astype(np.float32) * 0.50
    rng = np.random.default_rng(43)
    mottle = rng.integers(-6, 7, size=roi.shape).astype(np.float32)
    shadow_roi = np.clip(roi + mottle, 8.0, 128.0).astype(np.uint8)
    assert int(shadow_roi.max()) <= 130
    img[720:830, 720:830] = shadow_roi

    dets = detect_apriltag_36h11_markers(img)
    detected_ids = sorted(d.marker_id for d in dets)
    assert detected_ids == [40, 41, 42, 43]

    # Verify adaptive_thresh_constant=12.0 single pass decodes the shadowed patch and merges unseen IDs only.
    _, single_ids, _ = cam_pipe._opencv_detect_apriltag_36h11_single_pass(
        shadow_roi, adaptive_thresh_constant=12.0
    )
    assert single_ids is not None and single_ids.flatten().tolist() == [43]

    real_single_pass = cam_pipe._opencv_detect_apriltag_36h11_single_pass

    for expected_c in (12.0, 18.0, 20.0):
        seen_calls: list[tuple[int, int, float | None]] = []

        def _mock_shadow_recovery(gray_u8, *, win_max=23, win_step=10, detect_inverted=False, error_correction_rate=None, adaptive_thresh_constant=None):
            seen_calls.append((int(win_max), int(win_step), adaptive_thresh_constant))
            if adaptive_thresh_constant == expected_c:
                # Return already-seen IDs (40..42) plus newly recovered shadowed ID 43.
                return real_single_pass(
                    gray_u8,
                    win_max=win_max,
                    win_step=win_step,
                    adaptive_thresh_constant=expected_c,
                )
            # Simulate earlier passes missing tag 43 under shadow while preserving image geometry.
            masked = gray_u8.copy()
            if masked.shape == img.shape:
                masked[720:830, 720:830] = 30
            elif masked.shape == (img.shape[0] // 2, img.shape[1] // 2):
                masked[360:415, 360:415] = 30
            return real_single_pass(
                masked,
                win_max=win_max,
                win_step=win_step,
                detect_inverted=detect_inverted,
                error_correction_rate=error_correction_rate,
                adaptive_thresh_constant=adaptive_thresh_constant,
            )

        monkeypatch.setattr(cam_pipe, "_opencv_detect_apriltag_36h11_single_pass", _mock_shadow_recovery)
        recovered_dets = detect_apriltag_36h11_markers(img)
        if expected_c in (18.0, 20.0):
            assert (73, 5, expected_c) in seen_calls
        else:
            assert (23, 10, 12.0) in seen_calls
        assert sorted(d.marker_id for d in recovered_dets) == [40, 41, 42, 43]


def test_discover_plain_board_fixed_anchors_isolates_in_board_markers():
    """Auto-discover outer fixed anchors dynamically without hardcoding IDs, while isolating in-board IDs."""
    intrinsics = CameraIntrinsics(
        camera_id="PLAIN-AUTODISCOVER",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    px_per_mm = 64.0 / 40.0
    custom_outer = [
        (50, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (51, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (52, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
        (53, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
    ]
    img = _render_synthetic_plain_board_with_tags(
        tags_uv=custom_outer,
        square_tags_a1_origin={"e1": (0, 0.0, 0.0)},
        tag_cell_px=5,
    )
    discovered = discover_plain_board_fixed_anchors(
        [(img, 0.0, 0), (img, 0.2, 1)],
        intrinsics=intrinsics,
    )
    assert discovered["fixed_anchor_ids"] == (50, 51, 52, 53)
    assert discovered["in_board_marker_ids"] == (0,)

    too_few = _render_synthetic_plain_board_with_tags(
        tags_uv=custom_outer[:3],
        square_tags_a1_origin={"e1": (0, 0.0, 0.0)},
        tag_cell_px=5,
    )
    with pytest.raises(SafetyFault, match="at least 4 consistent fixed external anchor"):
        discover_plain_board_fixed_anchors([(too_few, 0.0, 0)], intrinsics=intrinsics)


def test_auto_detect_single_piece_tracks_tag0_and_enforces_single_piece_guards(tmp_path):
    """Auto-detect single movable piece (even ID 0 or >=32), preserve slow inter-frame gap, and guard swaps."""
    intrinsics, anchor_uv, reg = _build_registered_plain_board_fixture(tmp_path)

    e2_tag0 = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e2": (0, 0.0, 0.0)},
        tag_cell_px=5,
    )
    e4_tag0 = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e4": (0, 0.0, 0.0)},
        tag_cell_px=5,
    )

    # Strict default mode without auto-detection must still reject unregistered tag 0 in plain-board mode
    strict_tracker = AprilTagBoardAndPieceTracker(
        reg.board_layout,
        AprilTag32PieceRegistry.single_piece(tag_id=44, piece_symbol="P", starting_square="e2"),
        intrinsics=intrinsics,
        undistort_processor=CameraUndistortionProcessor(intrinsics),
        min_stable_frames=2,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
    )
    with pytest.raises(SafetyFault, match="Unexpected 32-board AprilTag ID 0"):
        strict_tracker.process_frame(e2_tag0, timestamp_s=1.0, frame_index=0)

    # Opt-in auto-detect mode discovers tag 0 dynamically and allows dt = 2.5s when max_frame_gap_s = 5.0
    tracker = AprilTagBoardAndPieceTracker(
        reg.board_layout,
        None,
        intrinsics=intrinsics,
        undistort_processor=CameraUndistortionProcessor(intrinsics),
        min_stable_frames=2,
        max_frame_gap_s=5.0,
        external_anchor_registration=reg,
        use_anchor_fallback=True,
        auto_detect_single_piece=True,
        auto_piece_symbol="P",
        auto_piece_starting_square="e2",
        auto_piece_height_mm=0.0,
    )
    rep_0 = tracker.process_frame(e2_tag0, timestamp_s=10.0, frame_index=0)
    assert rep_0.detected_transitions == ()
    assert tracker.auto_detected_piece_tag_id == 0
    rep_1 = tracker.process_frame(e2_tag0, timestamp_s=12.5, frame_index=1)
    assert rep_1.stable_square_occupancy == {"e2": 0}
    rep_2 = tracker.process_frame(e4_tag0, timestamp_s=15.0, frame_index=2)
    assert rep_2.detected_transitions == ()
    rep_3 = tracker.process_frame(e4_tag0, timestamp_s=17.5, frame_index=3)
    assert len(rep_3.detected_transitions) == 1
    tr = rep_3.detected_transitions[0]
    assert tr.piece_tag_id == 0
    assert tr.uci == "e2e4"
    assert tracker.detected_movable_piece_ids == (0,)

    # Reject swapped piece ID mid-run
    e4_tag44 = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e4": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    with pytest.raises(SafetyFault, match="already bound to single test piece ID 0"):
        tracker.process_frame(e4_tag44, timestamp_s=18.0, frame_index=4)

    # Reject multiple simultaneous non-anchor movable tags
    multi_img = _render_synthetic_plain_board_with_tags(
        tags_uv=anchor_uv,
        square_tags_a1_origin={"e2": (0, 0.0, 0.0), "e4": (44, 0.0, 0.0)},
        tag_cell_px=5,
    )
    with pytest.raises(SafetyFault, match="multiple non-anchor marker IDs"):
        tracker.process_frame(multi_img, timestamp_s=18.5, frame_index=5)


def test_cli_auto_detect_anchors_and_single_piece_e2_e4_tag0(tmp_path, monkeypatch):
    """Verify CLI --auto-detect-anchors and --auto-detect-piece --expected-move e2e4 flow with tag ID 0."""
    import sys

    intrinsics = CameraIntrinsics(
        camera_id="CLI-AUTO-DETECT",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)

    px_per_mm = 64.0 / 40.0
    outer_50 = [
        (50, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (51, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (52, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
        (53, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
    ]
    cal_bgr = cv2.cvtColor(
        _render_synthetic_plain_board_with_tags(
            tags_uv=outer_50,
            square_tags_a1_origin={"e1": (0, 0.0, 0.0)},
            tag_cell_px=5,
        ),
        cv2.COLOR_GRAY2BGR,
    )
    cal_png = tmp_path / "cal_auto.png"
    save_png_image(cal_png, cal_bgr)

    reg_out = tmp_path / "reg_auto"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "register-plain-board-anchors",
            "--image",
            str(cal_png),
            "--intrinsics",
            str(intr_path),
            "--board-width-mm",
            "320.0",
            "--a1-corner",
            "grid_0_8",
            "--h1-corner",
            "grid_8_8",
            "--auto-detect-anchors",
            "--headless",
            "--output",
            str(reg_out),
        ],
    )
    cli_mod.main()
    reg_res = json.loads((reg_out / "result.json").read_text(encoding="utf-8"))
    assert reg_res["auto_detect_anchors"] is True
    assert reg_res["detected_fixed_markers"] == [50, 51, 52, 53]
    assert reg_res["detected_in_board_markers"] == [0]

    e2_bgr = cv2.cvtColor(
        _render_synthetic_plain_board_with_tags(
            tags_uv=outer_50,
            square_tags_a1_origin={"e2": (0, 0.0, 0.0)},
            tag_cell_px=5,
        ),
        cv2.COLOR_GRAY2BGR,
    )
    e4_bgr = cv2.cvtColor(
        _render_synthetic_plain_board_with_tags(
            tags_uv=outer_50,
            square_tags_a1_origin={"e4": (0, 0.0, 0.0)},
            tag_cell_px=5,
        ),
        cv2.COLOR_GRAY2BGR,
    )
    vid_path = tmp_path / "auto_e2e4.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        for frm in (e2_bgr, e2_bgr, e4_bgr, e4_bgr):
            writer.write(frm)
    finally:
        writer.release()

    trk_out = tmp_path / "track_auto"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--video",
            str(vid_path),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(reg_out / "board_external_anchors.json"),
            "--auto-detect-piece",
            "--min-stable-frames",
            "2",
            "--max-frames",
            "0",
            "--expected-move",
            "E2->E4",
            "--stop-after-move",
            "--headless",
            "--output",
            str(trk_out),
        ],
    )
    cli_mod.main()
    trk_res = json.loads((trk_out / "result.json").read_text(encoding="utf-8"))
    assert trk_res["auto_detect_single_piece"] is True
    assert trk_res["detected_fixed_markers"] == [50, 51, 52, 53]
    assert trk_res["detected_movable_piece_id"] == 0
    assert trk_res["start_square"] == "e2"
    assert trk_res["end_square"] == "e4"
    assert trk_res["e2_to_e4_recognized"] is True
    assert trk_res["expected_move_uci"] == "e2e4"
    assert trk_res["expected_move_verified"] is True


def test_cli_demo_e2_e4_guided_pass_and_distance_metrics(tmp_path, monkeypatch):
    """Verify guided demo-e2-e4 end-to-end: auto piece ID, E2->E4 screenshots, playable MP4s, and Phase 4 metrics."""
    import sys

    intrinsics, anchor_uv, reg = _build_registered_plain_board_fixture(tmp_path)
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)
    reg_path = tmp_path / "plain_external_anchors.json"

    def _bgr(sq: str | None) -> np.ndarray:
        sq_map = {sq: (8, 0.0, 0.0)} if sq is not None else None
        return cv2.cvtColor(
            _render_synthetic_plain_board_with_tags(
                tags_uv=anchor_uv, square_tags_a1_origin=sq_map, tag_cell_px=5
            ),
            cv2.COLOR_GRAY2BGR,
        )

    e2_bgr = _bgr("e2")
    occ_bgr = _bgr(None)
    e4_bgr = _bgr("e4")

    vid_path = tmp_path / "guided_pass.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        for frm in (e2_bgr, e2_bgr, e2_bgr, occ_bgr, e4_bgr, e4_bgr, e4_bgr):
            writer.write(frm)
    finally:
        writer.release()

    demo_out = tmp_path / "guided_demo_pass"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "demo-e2-e4",
            "--video",
            str(vid_path),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(reg_path),
            "--board-width-mm",
            "320.0",
            "--min-stable-frames",
            "3",
            "--countdown-s",
            "0.0",
            "--post-verify-hold-s",
            "0.0",
            "--headless",
            "--output",
            str(demo_out),
        ],
    )
    cli_mod.main()
    res = json.loads((demo_out / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "GUIDED_DEMO_VERIFIED"
    assert res["demo_passed"] is True
    assert res["failure_reason"] is None
    assert res["detected_fixed_markers"] == [40, 41, 42, 43]
    assert res["detected_movable_piece_id"] == 8
    assert res["e2_to_e4_recognized"] is True
    assert res["start_observation"]["square"] == "e2"
    assert res["end_observation"]["square"] == "e4"

    for key in ("e2_ready", "movement_detected", "e4_end", "final_verified"):
        p = res["screenshots"][key]
        assert p is not None and Path(p).is_file()
    assert res["screenshots"]["final_failed"] is None

    assert res["annotated_video"]["verified_playable"] is True
    assert res["annotated_video"]["frame_count"] >= 7
    assert res["raw_video"]["verified_playable"] is True
    assert res["raw_video"]["frame_count"] == 7

    metrics = res["distance_and_error_metrics"]
    assert metrics["recorded_dimensions"]["expected_displacement_mm"] == pytest.approx(80.0, abs=1e-3)
    assert metrics["recorded_dimensions"]["ruler_verified"] is False
    assert metrics["assumptions"]["piece_marker_height_ruler_verified"] is False
    cde = metrics["camera_derived_estimates"]
    assert abs(cde["actual_planar_displacement_mm"] - 80.0) < 2.5
    assert cde["absolute_distance_error_mm"] < 2.5
    assert res["serial_connections_opened"] == 0
    assert res["hardware_commands"] == 0


def test_cli_demo_e2_e4_rejects_wrong_move_and_saves_failure_evidence(tmp_path, monkeypatch):
    """Verify guided demo-e2-e4 fails closed on E2->E3 and saves failure screenshot + playable video."""
    import sys

    intrinsics, anchor_uv, _ = _build_registered_plain_board_fixture(tmp_path)
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)
    reg_path = tmp_path / "plain_external_anchors.json"

    def _bgr(sq: str) -> np.ndarray:
        return cv2.cvtColor(
            _render_synthetic_plain_board_with_tags(
                tags_uv=anchor_uv, square_tags_a1_origin={sq: (8, 0.0, 0.0)}, tag_cell_px=5
            ),
            cv2.COLOR_GRAY2BGR,
        )

    vid_path = tmp_path / "guided_wrong_e3.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        for frm in (_bgr("e2"), _bgr("e2"), _bgr("e2"), _bgr("e3"), _bgr("e3"), _bgr("e3")):
            writer.write(frm)
    finally:
        writer.release()

    demo_out = tmp_path / "guided_demo_fail"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "demo-e2-e4",
            "--video",
            str(vid_path),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(reg_path),
            "--board-width-mm",
            "320.0",
            "--min-stable-frames",
            "3",
            "--countdown-s",
            "0.0",
            "--post-verify-hold-s",
            "0.0",
            "--headless",
            "--output",
            str(demo_out),
        ],
    )
    cli_mod.main()
    res = json.loads((demo_out / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "GUIDED_DEMO_FAILED"
    assert res["demo_passed"] is False
    assert "E2 -> E3" in (res["failure_reason"] or "")
    assert res["e2_to_e4_recognized"] is False
    assert res["screenshots"]["final_failed"] is not None and Path(res["screenshots"]["final_failed"]).is_file()
    assert res["annotated_video"]["verified_playable"] is True
    assert res["raw_video"]["verified_playable"] is True










def test_guided_demo_countdown_displays_5_to_1_once_and_records_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify CONFIRM_VIEW -> single-trigger 5..1 countdown -> MOVE NOW renders all digits without skipping or repeating."""
    intrinsics, anchor_uv, reg = _build_registered_plain_board_fixture(tmp_path)
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)
    reg_path = tmp_path / "plain_external_anchors.json"

    def _bgr(sq: str | None) -> np.ndarray:
        sq_map = {sq: (8, 0.0, 0.0)} if sq is not None else None
        return cv2.cvtColor(
            _render_synthetic_plain_board_with_tags(
                tags_uv=anchor_uv, square_tags_a1_origin=sq_map, tag_cell_px=5
            ),
            cv2.COLOR_GRAY2BGR,
        )

    e2_bgr = _bgr("e2")
    occ_bgr = _bgr(None)
    e4_bgr = _bgr("e4")

    overlay_events: list[tuple[str, str, float | None]] = []
    real_draw = cli_mod.draw_guided_e2_e4_demo_overlay
    stage_seen_confirm = False
    stage_seen_move_now = False

    def _spy_draw(*args, **kwargs):
        nonlocal stage_seen_confirm, stage_seen_move_now
        slabel = str(kwargs.get("stage_label", ""))
        instr = str(kwargs.get("instruction_text", ""))
        rem = kwargs.get("countdown_remaining_s")
        overlay_events.append((slabel, instr, rem))
        if slabel == "STEP B0: CONFIRM CAMERA":
            stage_seen_confirm = True
        if slabel in ("STEP C: MOVE NOW", "STEP C: AWAITING E4"):
            stage_seen_move_now = True
        return real_draw(*args, **kwargs)

    front_calls: list[str] = []
    real_front = cli_mod.bring_preview_window_to_front

    def _spy_front(win_name: str, *, cv2_mod=None):
        front_calls.append(win_name)
        return real_front(win_name, cv2_mod=cv2_mod)

    shown_frames: list[np.ndarray] = []
    confirm_polls = 0
    fake_now = [1000.0]

    def _fake_monotonic() -> float:
        fake_now[0] += 0.001
        return fake_now[0]

    def _fake_sleep(dt: float) -> None:
        fake_now[0] += max(0.0, float(dt))

    def _fake_wait_key(ms: int = 1) -> int:
        nonlocal confirm_polls
        fake_now[0] += max(0.02, float(ms) / 1000.0)
        if stage_seen_confirm and not stage_seen_move_now:
            confirm_polls += 1
            # Press Enter in CONFIRM_VIEW, then test another Space during COUNTDOWN (must not re-trigger)
            if confirm_polls == 2:
                return 13
            if confirm_polls == 5:
                return 32
        return 255

    monkeypatch.setattr(cli_mod, "draw_guided_e2_e4_demo_overlay", _spy_draw)
    monkeypatch.setattr(cli_mod, "bring_preview_window_to_front", _spy_front)
    monkeypatch.setattr(cli_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(cli_mod.time, "sleep", _fake_sleep)
    monkeypatch.setattr(cli_mod.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod.cv2, "resizeWindow", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod.cv2, "moveWindow", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod.cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod.cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(cli_mod.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cli_mod.cv2, "imshow", lambda _win, img: shown_frames.append(img.copy()))
    monkeypatch.setattr(cli_mod.cv2, "waitKey", _fake_wait_key)

    post_countdown_queue = [occ_bgr, e4_bgr, e4_bgr, e4_bgr, e4_bgr, e4_bgr]

    class _DemoStreamCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            if not stage_seen_move_now:
                return True, e2_bgr.copy()
            if post_countdown_queue:
                return True, post_countdown_queue.pop(0).copy()
            return False, None

        def release(self) -> None:
            return None

    demo_out = tmp_path / "guided_countdown_demo"
    res = cli_mod.run_guided_e2_e4_demo(
        CameraInputConfig(source_type="webcam", camera_index=0, width=960, height=960),
        output_dir=demo_out,
        intrinsics_path=intr_path,
        board_width_mm=320.0,
        external_anchor_registration=reg,
        auto_detect_anchors=False,
        min_stable_frames=3,
        countdown_s=5.0,
        confirm_before_countdown=True,
        post_verify_hold_s=0.0,
        headless=False,
        capture_factory=lambda _idx: _DemoStreamCap(),
    )

    assert res["status"] == "GUIDED_DEMO_VERIFIED"
    assert res["demo_passed"] is True
    assert res["e2_to_e4_recognized"] is True
    assert res["countdown_completed"] is True
    assert res["countdown_triggers"] == 1
    assert res["countdown_numbers_displayed"] == [5, 4, 3, 2, 1]
    assert len(front_calls) >= 1

    # Verify overlay sequence during STEP B: COUNTDOWN rendered 5 -> 4 -> 3 -> 2 -> 1 without skipping/repeating
    cd_seq = [
        (instr, int(round(rem)))
        for slabel, instr, rem in overlay_events
        if slabel == "STEP B: COUNTDOWN" and rem is not None
    ]
    dedup_nums: list[int] = []
    for instr, num in cd_seq:
        assert f"COUNTDOWN {num}:" in instr
        if not dedup_nums or dedup_nums[-1] != num:
            dedup_nums.append(num)
    assert dedup_nums == [5, 4, 3, 2, 1]

    # Verify annotated video exists, is playable, and captured all countdown frames
    assert res["annotated_video"]["verified_playable"] is True
    assert res["annotated_video"]["frame_count"] >= 8
    assert res["hardware_commands"] == 0
    assert res["serial_connections_opened"] == 0
