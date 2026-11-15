"""Only offline commands are exposed. There is no hardware execution subcommand."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from .geometry import BoardCalibration, fit_rigid
from .safety import Limits, SafetyFault
from .camera_pipeline import (
    AprilTag32ChessboardLayout,
    AprilTag32PieceRegistry,
    AprilTagBoardAndPieceTracker,
    AprilTagBoardLayout,
    CameraInputConfig,
    CameraIntrinsics,
    CameraSource,
    CameraUndistortionProcessor,
    DEFAULT_EXTERNAL_ANCHOR_TAG_IDS,
    ExternalAnchorLayout,
    ExternalAnchorRegistration,
    OverheadCameraObserver,
    analyze_apriltag_frame,
    calibrate_camera_intrinsics,
    calibrate_chessboard_dataset,
    cv2,
    compute_guided_move_distance_report,
    detect_apriltag_36h11_markers,
    discover_plain_board_fixed_anchors,
    draw_apriltag_32_board_overlay,
    draw_apriltag_board_and_piece_tracking_overlay,
    draw_guided_e2_e4_demo_overlay,
    draw_apriltag_error_overlay,
    draw_apriltag_overlay,
    draw_external_anchors_overlay,
    draw_plain_chessboard_overlay,
    enumerate_mvs_cameras,
    load_image_file,
    localize_apriltag_32_chessboard,
    localize_board_with_layout,
    localize_plain_chessboard_8x8,
    observe_temporary_apriltag_grid,
    register_board_relative_external_anchors,
    register_plain_chessboard_external_anchors,
    render_synthetic_overhead_board,
    bring_preview_window_to_front,
    run_chessboard_calibration_capture,
    save_png_image,
    show_preview_window,
    summarize_stationary_board_pose_stability,
    summarize_stationary_plain_chessboard_stability,
)
from .dobot_adapter import (
    DobotCommissioningChecklist,
    DobotDriver,
    DobotLimits,
    DobotPose,
    DobotUSBTransport,
    DualDobotPerceptionMapper,
    DualDobotWorkspaceConfig,
    DOBOT_ARM_USB_SERIALS,
    LEFT_DOBOT_USB_SERIAL,
    MockDobotSerial,
    ReadOnlySerialGuard,
    SingleDobotCommissioningController,
    calibrate_arm_from_witness_correspondences,
    check_dobot_readonly_connection,
    discover_dual_dobot_arms,
    estimate_static_arm_calibration_from_tags,
    load_board_to_dobot_calibration_file,
    open_dobot_serial_no_reset,
    plan_supervised_dobot_move_dry_run,
    propose_guarded_vision_target,
    register_measured_board_to_dobot_calibration,
    verify_dobot_port_serial,
)
from chess_robot_core import BoardGeometry, square_position

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _pose_from_mm_deg_dict(p: dict) -> DobotPose:
    return DobotPose(
        float(p["x_mm"]),
        float(p["y_mm"]),
        float(p["z_mm"]),
        float(p["r_deg"]),
        float(p["j1_deg"]),
        float(p["j2_deg"]),
        float(p["j3_deg"]),
        float(p["j4_deg"]),
        0.0,
        0.01,
    )


def _compute_guarded_step_plan_sha256(plan: dict) -> str:
    canonical = {
        "arm_side": plan.get("arm_side"),
        "port": plan.get("port"),
        "serial_number": plan.get("serial_number"),
        "ptp_mode_id": plan.get("ptp_mode_id"),
        "start_pose_mm_deg": plan.get("start_pose_mm_deg"),
        "delta_xyz_mm": plan.get("delta_xyz_mm"),
        "delta_r_deg": plan.get("delta_r_deg"),
        "step_distance_mm": plan.get("step_distance_mm"),
        "target_pose_mm_deg": plan.get("target_pose_mm_deg"),
        "speed_profile": plan.get("speed_profile"),
        "min_safe_z_mm": plan.get("min_safe_z_mm"),
    }
    if plan.get("vertical_lift_only"):
        canonical["vertical_lift_only"] = True
        canonical["controller_tool_bias_mm"] = plan.get("controller_tool_bias_mm")
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _open_com5_serial_for_cli(args, ctrl: SingleDobotCommissioningController, *, readonly: bool):
    """Open either MockDobotSerial or serial-verified live COM5 stream without DTR/RTS reset."""
    if getattr(args, "mock", False):
        from .dobot_adapter import DOBOT_ARM_EEPROM_DEVICE_SN

        side = ctrl.connected_arm_side
        sim = MockDobotSerial(
            ctrl.limits,
            initial_xyz_mm=(200.0, 0.0, 40.0),  # IK-valid simulated pose (J2 within bounds)
            initial_r_deg=0.0,
            device_sn=DOBOT_ARM_EEPROM_DEVICE_SN.get(side) or "UNRECORDED",
            device_name="LeftDobot" if side == "left" else "RightDobot",
        )
        stream = ReadOnlySerialGuard(sim) if readonly else sim
        return stream, sim.clock, {"device": args.port, "serial_number": args.expected_serial, "mock": True}
    port_rec = verify_dobot_port_serial(
        args.port, expected_serial=args.expected_serial
    )
    raw = open_dobot_serial_no_reset(args.port)
    stream = ReadOnlySerialGuard(raw) if readonly else raw
    return stream, None, port_rec


def _resolve_board_touch_off_points_m(
    data: dict,
    *,
    prefix: str,
    default_sq_mm: float = 34.875,
) -> list[list[float]]:
    if f"{prefix}_3d_m" in data:
        return [list(map(float, pt)) for pt in data[f"{prefix}_3d_m"]]
    if f"{prefix}_mm" in data:
        return [[float(c) / 1000.0 for c in pt] for pt in data[f"{prefix}_mm"]]
    if f"{prefix}_squares" in data:
        sq_mm = float(data.get("square_size_mm", default_sq_mm))
        th_mm = float(data.get("thickness_mm", 10.0))
        bg = BoardGeometry(sq_mm / 1000.0, th_mm / 1000.0)
        pts: list[list[float]] = []
        for entry in data[f"{prefix}_squares"]:
            if isinstance(entry, dict):
                sq_name = str(entry["square"])
                z_m = float(entry.get("z_mm", 0.0)) / 1000.0
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                sq_name = str(entry[0])
                z_m = float(entry[1]) / 1000.0
            else:
                sq_name = str(entry)
                z_m = 0.0
            bx, by, _ = square_position(sq_name, bg)
            pts.append([float(bx), float(by), z_m])
        return pts
    raise SafetyFault(
        f"Calibration JSON missing {prefix}_3d_m, {prefix}_mm, or {prefix}_squares"
    )


def _resolve_robot_touch_off_points_m(data: dict, *, prefix: str) -> list[list[float]]:
    if f"{prefix}_3d_m" in data:
        return [list(map(float, pt)) for pt in data[f"{prefix}_3d_m"]]
    if f"{prefix}_mm" in data:
        return [[float(c) / 1000.0 for c in pt] for pt in data[f"{prefix}_mm"]]
    raise SafetyFault(
        f"Calibration JSON missing {prefix}_3d_m or {prefix}_mm"
    )


def _show_and_poll_preview_window(
    win_name: str,
    image,
    *,
    wait_ms: int,
    initialized_windows: set[str],
) -> tuple[str | None, int]:
    """Render a screen-fitted preview window and poll window-close or Q/Esc exit."""
    show_preview_window(
        win_name,
        image,
        cv2_mod=cv2,
        initialized_windows=initialized_windows,
    )
    key_code = int(cv2.waitKey(max(1, int(wait_ms)))) & 0xFF
    if hasattr(cv2, "getWindowProperty"):
        try:
            vis = cv2.getWindowProperty(win_name, getattr(cv2, "WND_PROP_VISIBLE", 1))
            if vis < 1:
                return "window_closed", key_code
        except Exception:
            return "window_closed", key_code
    if key_code in (ord("q"), ord("Q"), 27):
        return "user_quit_key", key_code
    return None, key_code


def run_apriltag_32_board_verification(
    config: CameraInputConfig,
    *,
    layout: AprilTag32ChessboardLayout,
    output_dir: Path,
    intrinsics_path: Path | None = None,
    headless: bool = False,
    max_frames: int = 0,
    require_all_32: bool = False,
    min_detected_board_tags: int = 4,
    capture_factory=None,
) -> dict:
    """Run live or headless 32-AprilTag chessboard localization and verification (tag36h11 IDs 0..31).

    Saves timestamped detection records (`detections_32board.jsonl`), annotated evidence image
    (`annotated_apriltag_32_board.png`), and `result.json`. Cleanly handles Q/Esc, window close,
    and Ctrl+C without touching any robot hardware.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detections_jsonl = output_dir / "detections_32board.jsonl"

    intrinsics: CameraIntrinsics | None = None
    undist_proc: CameraUndistortionProcessor | None = None
    if intrinsics_path is not None:
        intrinsics = CameraIntrinsics.load_file(intrinsics_path)
        undist_proc = CameraUndistortionProcessor(intrinsics)

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 0)
    win_name = "Dobot 32-AprilTag Chessboard Localization (Q/Esc=Quit)"
    completion_status = "COMPLETED"
    termination_reason = "end_of_stream"
    mvs_device_dict: dict | None = None
    records: list[dict] = []
    rejected_records: list[dict] = []
    evidence_images: list[str] = []
    preview_windows: set[str] = set()
    last_fault: SafetyFault | None = None

    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()

    try:
        with detections_jsonl.open("a", encoding="utf-8") as log_fp:
            while True:
                if limit > 0 and source.frames_read >= limit:
                    termination_reason = "max_frames_reached"
                    break
                pkt = source.read_frame()
                if pkt is None:
                    termination_reason = "end_of_stream"
                    break

                vis_base = (
                    undist_proc.undistort_frame(pkt.image)
                    if undist_proc is not None
                    else pkt.image
                )
                try:
                    obs = localize_apriltag_32_chessboard(
                        vis_base,
                        layout,
                        intrinsics=intrinsics,
                        undistort_processor=None,
                        timestamp_s=pkt.timestamp_s,
                        frame_index=pkt.frame_index,
                        require_all_32=require_all_32,
                        min_detected_board_tags=min_detected_board_tags,
                    )
                    if undist_proc is not None:
                        object.__setattr__(obs, "undistortion_applied", True)
                except SafetyFault as exc:
                    last_fault = exc
                    err_text = str(exc)
                    rej_record = {
                        "status": "FRAME_REJECTED",
                        "stage": "board_localization_only",
                        "timestamp_s": pkt.timestamp_s,
                        "frame_index": pkt.frame_index,
                        "undistortion_applied": undist_proc is not None,
                        "accepted": False,
                        "error_type": type(exc).__name__,
                        "error": err_text,
                        "hardware_commands": 0,
                    }
                    rejected_records.append(rej_record)
                    log_fp.write(json.dumps(rej_record, allow_nan=False) + "\n")
                    log_fp.flush()
                    print(
                        f"[verify-apriltag-board] frame={pkt.frame_index} rejected: {err_text}",
                        file=sys.stderr,
                    )
                    if limit == 1 or config.source_type == "image":
                        raise
                    # In multi-frame live preview, display the rejection error directly on the frame without rerunning detection.
                    if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                        diag_img = draw_apriltag_error_overlay(
                            vis_base,
                            err_text,
                            frame_index=pkt.frame_index,
                        )
                        term_reason, _ = _show_and_poll_preview_window(
                            win_name,
                            diag_img,
                            wait_ms=1,
                            initialized_windows=preview_windows,
                        )
                        if term_reason is not None:
                            termination_reason = term_reason
                            break
                    continue

                obs_dict = obs.to_dict()
                records.append(obs_dict)
                log_fp.write(json.dumps(obs_dict, allow_nan=False) + "\n")
                log_fp.flush()

                overlay = draw_apriltag_32_board_overlay(vis_base, obs)
                if len(evidence_images) == 0:
                    ev_path = output_dir / "annotated_apriltag_32_board.png"
                    save_png_image(ev_path, overlay)
                    evidence_images.append(str(ev_path))

                if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                    term_reason, _ = _show_and_poll_preview_window(
                        win_name,
                        overlay,
                        wait_ms=1 if config.source_type != "image" else 50,
                        initialized_windows=preview_windows,
                    )
                    if term_reason is not None:
                        termination_reason = term_reason
                        break
    except KeyboardInterrupt:
        completion_status = "INTERRUPTED"
        termination_reason = "keyboard_interrupt"
    finally:
        source.close()
        if not headless and cv2 is not None and hasattr(cv2, "destroyAllWindows"):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if (
        not records
        and last_fault is not None
        and completion_status == "COMPLETED"
        and termination_reason not in ("user_quit_key", "window_closed")
    ):
        raise last_fault

    pose_stability = summarize_stationary_board_pose_stability(records)
    summary = {
        "status": (
            "APRILTAG_32_BOARD_VERIFICATION_COMPLETE"
            if completion_status == "COMPLETED" and len(records) > 0
            else "APRILTAG_32_BOARD_VERIFICATION_INTERRUPTED"
        ),
        "stage": "board_localization_only",
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "layout": layout.to_dict(),
        "mvs_camera_device": mvs_device_dict,
        "intrinsics_loaded": intrinsics is not None,
        "undistortion_applied": undist_proc is not None,
        "frames_processed": len(records),
        "frames_rejected": len(rejected_records),
        "last_error": str(last_fault) if last_fault is not None else None,
        "pose_stability": pose_stability,
        "latest_observation": records[-1] if records else None,
        "evidence_images": evidence_images,
        "detections_jsonl": str(detections_jsonl),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def _normalize_expected_move_uci(raw_move: str) -> str:
    """Normalize move strings such as 'E2->E4' or 'e2e4' into strict 4-char UCI."""
    cleaned = (
        str(raw_move or "")
        .strip()
        .lower()
        .replace("->", "")
        .replace("→", "")
        .replace("-", "")
        .replace(" ", "")
    )
    if (
        len(cleaned) != 4
        or cleaned[0] not in "abcdefgh"
        or cleaned[1] not in "12345678"
        or cleaned[2] not in "abcdefgh"
        or cleaned[3] not in "12345678"
        or cleaned[:2] == cleaned[2:]
    ):
        raise SafetyFault(
            f"Invalid --expected-move {raw_move!r}; expected algebraic pair like 'e2e4' or 'E2->E4'"
        )
    return cleaned


def run_apriltag_board_and_piece_tracking(
    config: CameraInputConfig,
    *,
    layout: AprilTag32ChessboardLayout,
    piece_registry: AprilTag32PieceRegistry | None = None,
    output_dir: Path,
    intrinsics_path: Path | None = None,
    headless: bool = False,
    max_frames: int = 0,
    min_stable_frames: int = 3,
    min_board_tags_during_play: int = 4,
    max_occlusion_frames: int = 300,
    max_frame_gap_s: float = 5.0,
    external_anchor_ids: tuple[int, ...] = (),
    external_anchor_registration: ExternalAnchorRegistration | None = None,
    use_anchor_fallback: bool = True,
    board_localization_mode: str = "auto",
    auto_detect_single_piece: bool = False,
    auto_piece_symbol: str = "P",
    auto_starting_square: str = "e2",
    auto_piece_height_mm: float = 0.0,
    expected_move: str | None = None,
    stop_after_move: bool = False,
    capture_factory=None,
) -> dict:
    """Run real-time chessboard and movable piece tracking (`tracking_events.jsonl` + preview)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tracking_jsonl = output_dir / "tracking_events.jsonl"
    norm_expected_move = (
        _normalize_expected_move_uci(expected_move) if expected_move is not None else None
    )

    intrinsics: CameraIntrinsics | None = None
    undist_proc: CameraUndistortionProcessor | None = None
    if intrinsics_path is not None:
        intrinsics = CameraIntrinsics.load_file(intrinsics_path)
        undist_proc = CameraUndistortionProcessor(intrinsics)

    tracker = AprilTagBoardAndPieceTracker(
        layout,
        piece_registry,
        intrinsics=intrinsics,
        undistort_processor=undist_proc,
        min_stable_frames=min_stable_frames,
        max_occlusion_frames=max_occlusion_frames,
        max_frame_gap_s=max_frame_gap_s,
        min_board_tags_during_play=min_board_tags_during_play,
        external_anchor_tag_ids=external_anchor_ids,
        external_anchor_registration=external_anchor_registration,
        use_anchor_fallback=use_anchor_fallback,
        board_localization_mode=board_localization_mode,
        auto_detect_single_piece=auto_detect_single_piece,
        auto_piece_symbol=auto_piece_symbol,
        auto_piece_starting_square=auto_starting_square,
        auto_piece_height_mm=auto_piece_height_mm,
    )

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 0)
    is_plain_mode = tracker.resolved_board_mode == "plain_external_anchors"
    win_name = (
        "Dobot Plain-Board + External Anchors Tracking (Q/Esc=Quit)"
        if is_plain_mode
        else "Dobot AprilTag Board & Piece Tracking (Q/Esc=Quit)"
    )
    completion_status = "COMPLETED"
    termination_reason = "end_of_stream"
    mvs_device_dict: dict | None = None
    records: list[dict] = []
    rejected_records: list[dict] = []
    evidence_images: list[str] = []
    preview_windows: set[str] = set()
    last_fault: SafetyFault | None = None
    saved_initial = False
    saved_stable_start = False
    saved_rejected = False
    anchors_seen: set[int] = set()
    observed_piece_ids_seen: set[int] = set()
    first_stable_square: str | None = None
    last_stable_square: str | None = None
    trajectory_squares: list[str] = []
    last_valid_image = None
    last_valid_report = None
    last_preview_frame_index: int | None = None

    def _record_evidence(path: Path, img) -> None:
        save_png_image(path, img)
        s_path = str(path)
        if s_path not in evidence_images:
            evidence_images.append(s_path)

    def _undistort_for_overlay(raw_img):
        return undist_proc.undistort_frame(raw_img) if undist_proc is not None else raw_img

    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()

    try:
        with tracking_jsonl.open("a", encoding="utf-8") as log_fp:
            while True:
                if limit > 0 and source.frames_read >= limit:
                    termination_reason = "max_frames_reached"
                    break
                pkt = source.read_frame()
                if pkt is None:
                    termination_reason = "end_of_stream"
                    break

                try:
                    report = tracker.process_frame(
                        pkt.image,
                        timestamp_s=pkt.timestamp_s,
                        frame_index=pkt.frame_index,
                    )
                except SafetyFault as exc:
                    last_fault = exc
                    err_text = str(exc)
                    rej_record = {
                        "status": "FRAME_REJECTED",
                        "tracking_mode": tracker.resolved_board_mode,
                        "timestamp_s": round(float(pkt.timestamp_s), 6),
                        "frame_index": int(pkt.frame_index),
                        "undistortion_applied": undist_proc is not None,
                        "accepted": False,
                        "error_type": type(exc).__name__,
                        "error": err_text,
                        "hardware_commands": 0,
                    }
                    rejected_records.append(rej_record)
                    log_fp.write(json.dumps(rej_record, allow_nan=False) + "\n")
                    log_fp.flush()
                    print(
                        f"[track-board-and-pieces] frame={pkt.frame_index} rejected: {err_text}",
                        file=sys.stderr,
                    )
                    need_rejected_png = not saved_rejected
                    need_display = not headless and cv2 is not None and hasattr(cv2, "imshow")
                    diag_img = None
                    if need_rejected_png or (
                        need_display and limit != 1 and config.source_type != "image"
                    ):
                        diag_img = draw_apriltag_error_overlay(
                            _undistort_for_overlay(pkt.image),
                            err_text,
                            frame_index=pkt.frame_index,
                            banner_prefix="TRACKING REJECTED",
                        )
                    if need_rejected_png and diag_img is not None:
                        _record_evidence(output_dir / "annotated_rejected_frame.png", diag_img)
                        saved_rejected = True
                    if limit == 1 or config.source_type == "image":
                        raise
                    if need_display and diag_img is not None:
                        term_reason, _ = _show_and_poll_preview_window(
                            win_name,
                            diag_img,
                            wait_ms=1,
                            initialized_windows=preview_windows,
                        )
                        if term_reason is not None:
                            termination_reason = term_reason
                            break
                    continue

                rep_dict = report.to_dict()
                records.append(rep_dict)
                log_fp.write(report.to_jsonl_line() + "\n")
                log_fp.flush()

                anchors_seen.update(report.board_observation.detected_external_anchor_tag_ids)
                for p_obs in report.piece_observations:
                    observed_piece_ids_seen.add(int(p_obs.tag_id))
                    if p_obs.square is not None and not p_obs.ambiguous_square:
                        if not trajectory_squares or trajectory_squares[-1] != p_obs.square:
                            trajectory_squares.append(p_obs.square)
                if len(report.stable_square_occupancy) == 1:
                    only_sq = next(iter(report.stable_square_occupancy.keys()))
                    if first_stable_square is None:
                        first_stable_square = only_sq
                    last_stable_square = only_sq

                need_initial = not saved_initial
                need_stable_start = not saved_stable_start and bool(report.stable_square_occupancy)
                need_transitions = bool(report.detected_transitions)
                need_display = not headless and cv2 is not None and hasattr(cv2, "imshow")
                need_milestone_preview = need_initial or need_stable_start or need_transitions

                last_valid_image = pkt.image.copy() if hasattr(pkt.image, "copy") else pkt.image
                last_valid_report = report

                if need_milestone_preview or need_display:
                    overlay = draw_apriltag_board_and_piece_tracking_overlay(
                        _undistort_for_overlay(pkt.image),
                        report,
                    )
                    if need_milestone_preview:
                        _record_evidence(output_dir / "annotated_tracking_preview.png", overlay)
                        last_preview_frame_index = int(pkt.frame_index)
                    if need_initial:
                        _record_evidence(output_dir / "annotated_tracking_initial.png", overlay)
                        saved_initial = True
                    if need_stable_start:
                        _record_evidence(
                            output_dir / "annotated_tracking_stable_start.png",
                            overlay,
                        )
                        saved_stable_start = True
                    for tr in report.detected_transitions:
                        tr_idx = tracker.transition_history.index(tr) + 1
                        _record_evidence(
                            output_dir / f"annotated_transition_{tr_idx:03d}_{tr.uci}.png",
                            overlay,
                        )
                    if need_display:
                        term_reason, _ = _show_and_poll_preview_window(
                            win_name,
                            overlay,
                            wait_ms=1 if config.source_type != "image" else 50,
                            initialized_windows=preview_windows,
                        )
                        if term_reason is not None:
                            termination_reason = term_reason
                            break

                if stop_after_move and len(tracker.transition_history) > 0:
                    termination_reason = "confirmed_move_recorded"
                    break
    except KeyboardInterrupt:
        completion_status = "INTERRUPTED"
        termination_reason = "keyboard_interrupt"
    finally:
        source.close()
        if (
            last_valid_report is not None
            and last_valid_image is not None
            and last_preview_frame_index != int(last_valid_report.frame_index)
        ):
            final_overlay = draw_apriltag_board_and_piece_tracking_overlay(
                _undistort_for_overlay(last_valid_image),
                last_valid_report,
            )
            _record_evidence(output_dir / "annotated_tracking_preview.png", final_overlay)
        if not headless and cv2 is not None and hasattr(cv2, "imshow") and hasattr(cv2, "destroyAllWindows"):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    e2_to_e4_transitions = [
        t.to_dict()
        for t in tracker.transition_history
        if t.from_square == "e2" and t.to_square == "e4"
    ]
    sorted_piece_ids = sorted(observed_piece_ids_seen)
    detected_piece_id = sorted_piece_ids[0] if len(sorted_piece_ids) == 1 else None
    start_sq = (
        tracker.transition_history[0].from_square
        if tracker.transition_history
        else first_stable_square
    )
    end_sq = (
        tracker.transition_history[-1].to_square
        if tracker.transition_history
        else last_stable_square
    )
    e2_to_e4_recognized = bool(
        len(tracker.transition_history) == 1
        and tracker.transition_history[0].from_square == "e2"
        and tracker.transition_history[0].to_square == "e4"
        and len(sorted_piece_ids) == 1
    )
    expected_move_verified = (
        bool(
            len(tracker.transition_history) == 1
            and tracker.transition_history[0].uci == norm_expected_move
            and len(sorted_piece_ids) == 1
        )
        if norm_expected_move is not None
        else None
    )
    summary = {
        "status": (
            "APRILTAG_BOARD_AND_PIECE_TRACKING_COMPLETE"
            if completion_status == "COMPLETED" and len(records) > 0
            else "APRILTAG_BOARD_AND_PIECE_TRACKING_INTERRUPTED"
        ),
        "tracking_mode": tracker.resolved_board_mode,
        "auto_detect_single_piece": bool(auto_detect_single_piece),
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "board_width_mm": round(float(tracker.layout.board_width_mm or (8.0 * tracker.layout.square_size_mm)), 4),
        "square_size_mm": round(float(tracker.layout.square_size_mm), 4),
        "mvs_camera_device": mvs_device_dict,
        "intrinsics_loaded": intrinsics is not None,
        "undistortion_applied": undist_proc is not None,
        "piece_registry": tracker.piece_registry.to_dict(),
        "external_anchor_ids": sorted(tracker.external_anchor_tag_ids),
        "detected_external_anchor_ids_seen": sorted(anchors_seen),
        "detected_fixed_markers": sorted(anchors_seen),
        "detected_movable_piece_ids": sorted_piece_ids,
        "detected_movable_piece_id": detected_piece_id,
        "start_square": start_sq,
        "end_square": end_sq,
        "e2_to_e4_recognized": e2_to_e4_recognized,
        "expected_move_uci": norm_expected_move,
        "expected_move_verified": expected_move_verified,
        "frames_processed": len(records),
        "frames_accepted": len(records),
        "frames_rejected": len(rejected_records),
        "last_error": str(last_fault) if last_fault is not None else None,
        "observed_squares_sequence": trajectory_squares,
        "transition_count": len(tracker.transition_history),
        "transitions": [t.to_dict() for t in tracker.transition_history],
        "e2_to_e4_transitions": e2_to_e4_transitions,
        "latest_frame": records[-1] if records else None,
        "evidence_images": evidence_images,
        "tracking_jsonl": str(tracking_jsonl),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if (
        not records
        and last_fault is not None
        and completion_status == "COMPLETED"
        and termination_reason not in ("user_quit_key", "window_closed")
    ):
        raise last_fault
    return summary


def _verify_video_playable(video_path: Path | None) -> dict | None:
    """Verify via OpenCV VideoCapture that a recorded video file exists, opens, and yields real frames."""
    if video_path is None or not video_path.is_file():
        return None
    size_bytes = int(video_path.stat().st_size)
    if cv2 is None:
        return {"path": str(video_path), "size_bytes": size_bytes, "verified_playable": False}
    cap = cv2.VideoCapture(str(video_path))
    try:
        opened = bool(cap.isOpened())
        frame_count = int(round(cap.get(getattr(cv2, "CAP_PROP_FRAME_COUNT", 7)) or 0))
        width = int(round(cap.get(getattr(cv2, "CAP_PROP_FRAME_WIDTH", 3)) or 0))
        height = int(round(cap.get(getattr(cv2, "CAP_PROP_FRAME_HEIGHT", 4)) or 0))
        fps = float(cap.get(getattr(cv2, "CAP_PROP_FPS", 5)) or 0.0)
        ok_read, first_frame = cap.read() if opened else (False, None)
        return {
            "path": str(video_path),
            "size_bytes": size_bytes,
            "opened": opened,
            "first_frame_decoded": bool(ok_read and first_frame is not None),
            "verified_playable": bool(opened and ok_read and first_frame is not None and frame_count > 0),
            "frame_count": frame_count,
            "resolution_wh": [width, height],
            "fps": round(fps, 3),
        }
    finally:
        cap.release()


def run_guided_e2_e4_demo(
    config: CameraInputConfig,
    *,
    output_dir: Path,
    intrinsics_path: Path,
    board_width_mm: float = 279.0,
    a1_grid_corner: str = "grid_8_0",
    h1_grid_corner: str = "grid_0_0",
    anchor_tag_size_mm: float = 24.0,
    anchor_height_mm: float = 0.0,
    piece_height_mm: float = 0.0,
    external_anchor_registration: ExternalAnchorRegistration | None = None,
    auto_detect_anchors: bool = True,
    anchor_discovery_frames: int = 3,
    source_square: str = "e2",
    dest_square: str = "e4",
    min_stable_frames: int = 3,
    max_occlusion_frames: int = 300,
    max_frame_gap_s: float = 60.0,
    countdown_s: float = 5.0,
    confirm_before_countdown: bool = False,
    post_verify_hold_s: float = 2.5,
    timeout_s: float = 120.0,
    headless: bool = False,
    capture_factory=None,
) -> dict:
    """Run guided live E2->E4 GUI demonstration with optional confirm gate, countdown, metrics, screenshots, and MP4 recording."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    src_sq = source_square.strip().lower()
    dst_sq = dest_square.strip().lower()
    intrinsics = CameraIntrinsics.load_file(intrinsics_path)
    undist_proc = CameraUndistortionProcessor(intrinsics)
    sq_mm = float(board_width_mm) / 8.0
    bg_nom = BoardGeometry(sq_mm / 1000.0, 0.01)
    sx_nom, sy_nom, _ = square_position(src_sq, bg_nom)
    dx_nom, dy_nom, _ = square_position(dst_sq, bg_nom)
    nominal_disp_mm = float(math.hypot(dx_nom - sx_nom, dy_nom - sy_nom) * 1000.0)
    demo_fps = 5.0
    win_name = f"Chess Robot - Live {src_sq.upper()} -> {dst_sq.upper()} Demo (Q/Esc=Quit)"
    preview_windows: set[str] = set()

    tracking_jsonl = output_dir / "tracking_events.jsonl"
    demo_video_path = output_dir / "demo_annotated.mp4"
    raw_video_path = output_dir / "raw_camera_feed.mp4"
    demo_writer = None
    raw_writer = None
    demo_wh: tuple[int, int] | None = None

    def _to_bgr(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        if arr.ndim == 2 and cv2 is not None:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=2)
        return arr

    def _undist_bgr(raw_img: np.ndarray) -> np.ndarray:
        und = undist_proc.undistort_frame(raw_img)
        return _to_bgr(und)

    def _ensure_writers(sample_bgr: np.ndarray) -> None:
        nonlocal demo_writer, raw_writer, demo_wh
        if cv2 is None or not hasattr(cv2, "VideoWriter"):
            return
        h_s, w_s = sample_bgr.shape[:2]
        if raw_writer is None:
            raw_writer = cv2.VideoWriter(
                str(raw_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                demo_fps,
                (int(w_s), int(h_s)),
            )
        if demo_writer is None:
            if w_s > 1280:
                dw = 1280
                dh = max(32, (int(round(h_s * (1280.0 / w_s))) // 2) * 2)
            else:
                dw = max(32, (int(w_s) // 2) * 2)
                dh = max(32, (int(h_s) // 2) * 2)
            demo_wh = (dw, dh)
            demo_writer = cv2.VideoWriter(
                str(demo_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                demo_fps,
                demo_wh,
            )

    last_video_emit_t = time.monotonic()
    recorded_raw_frames = 0
    last_key_code = -1

    def _emit_frame(
        raw_img: np.ndarray,
        overlay_img: np.ndarray,
        *,
        repeat_override: int | None = None,
        write_raw: bool = True,
        wait_ms_override: int | None = None,
    ) -> str | None:
        nonlocal last_video_emit_t, recorded_raw_frames, last_key_code
        raw_bgr = _to_bgr(raw_img)
        ov_bgr = _to_bgr(overlay_img)
        _ensure_writers(raw_bgr)
        if write_raw and raw_writer is not None:
            raw_writer.write(raw_bgr)
            recorded_raw_frames += 1
        now_t = time.monotonic()
        dt_emit = max(0.0, now_t - last_video_emit_t)
        last_video_emit_t = now_t
        if demo_writer is not None and demo_wh is not None:
            scaled = (
                cv2.resize(ov_bgr, demo_wh, interpolation=cv2.INTER_AREA)
                if (ov_bgr.shape[1], ov_bgr.shape[0]) != demo_wh and cv2 is not None
                else ov_bgr
            )
            reps = (
                max(1, int(repeat_override))
                if repeat_override is not None
                else max(1, min(15, int(round(dt_emit * demo_fps))))
            )
            for _ in range(reps):
                demo_writer.write(scaled)
        if not headless and cv2 is not None and hasattr(cv2, "imshow"):
            w_ms = (
                int(wait_ms_override)
                if wait_ms_override is not None
                else (10 if config.source_type != "image" else 50)
            )
            term_reason, last_key_code = _show_and_poll_preview_window(
                win_name,
                ov_bgr,
                wait_ms=w_ms,
                initialized_windows=preview_windows,
            )
            return term_reason
        last_key_code = -1
        return None

    mvs_device_dict: dict | None = None
    records: list[dict] = []
    rejected_records: list[dict] = []
    anchors_seen: set[int] = set()
    shot_paths: dict[str, str | None] = {
        "e2_ready": None,
        "movement_detected": None,
        "e4_end": None,
        "final_verified": None,
        "final_failed": None,
    }
    demo_passed = False
    failure_reason: str | None = None
    termination_reason = "completed"
    bound_piece_id: int | None = None
    start_obs = None
    start_board_reproj_px: float | None = None
    end_obs = None
    end_board_reproj_px: float | None = None
    final_transition = None
    distance_report: dict | None = None
    last_raw_img = None
    last_overlay = None
    last_report = None
    last_board_obs = None
    last_anchors = ()

    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()

    is_live_stream = config.source_type not in ("image", "video")
    start_wall = time.monotonic()

    def _read_next_frame():
        """Read next frame, allowing transient MVS stream warmup before first live frame."""
        max_tries = 4 if (is_live_stream and last_raw_img is None) else 1
        for attempt in range(max_tries):
            try:
                return source.read_frame()
            except SafetyFault as exc:
                if (
                    is_live_stream
                    and last_raw_img is None
                    and "No frames arrived" in str(exc)
                    and attempt + 1 < max_tries
                ):
                    time.sleep(0.25)
                    continue
                raise
        return None

    countdown_started = False
    countdown_triggers = 0
    countdown_numbers_displayed: list[int] = []

    def _poll_confirm_console_key() -> str | None:
        """Check interactive Windows console for Space/Enter confirm or Q/Esc abort, draining buffered keys."""
        if sys.platform != "win32" or sys.stdin is None or not sys.stdin.isatty():
            return None
        action: str | None = None
        try:
            import msvcrt

            while msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"\x00", b"\xe0"):
                    if msvcrt.kbhit():
                        msvcrt.getch()
                    continue
                if ch in (b"q", b"Q", b"\x1b"):
                    action = "quit"
                elif action is None and ch in (b" ", b"\r", b"\n", b"s", b"S"):
                    action = "confirm"
        except Exception:
            pass
        return action

    def _pump_gui_wait(duration_s: float, *, confirm_keys: bool = False) -> str | None:
        """Wait up to duration_s while pumping OpenCV waitKey events so Win32 GUI stays responsive."""
        end_t = time.monotonic() + max(0.0, float(duration_s))
        if not headless and cv2 is not None and hasattr(cv2, "waitKey"):
            while True:
                rem = end_t - time.monotonic()
                if rem <= 0.0:
                    break
                t_before = time.monotonic()
                wait_ms = max(1, min(25, int(round(rem * 1000.0))))
                k = int(cv2.waitKey(wait_ms)) & 0xFF
                if k in (27, ord("q"), ord("Q")):
                    return "key_esc" if k == 27 else "key_q"
                if confirm_keys and k in (32, 13, 10, ord("s"), ord("S")):
                    return "confirm"
                if confirm_keys:
                    c_act = _poll_confirm_console_key()
                    if c_act is not None:
                        return c_act
                rem_after = end_t - time.monotonic()
                if (time.monotonic() - t_before) < 0.001 and rem_after > 0.002:
                    time.sleep(min(0.015, rem_after))
        else:
            rem = end_t - time.monotonic()
            if rem > 0.0:
                if confirm_keys:
                    c_act = _poll_confirm_console_key()
                    if c_act is not None:
                        return c_act
                time.sleep(rem)
        return None

    def _render_demo_overlay(
        raw_img: np.ndarray,
        report,
        *,
        stage_label: str,
        instruction_text: str,
        substatus_text: str = "",
        detected_fixed_ids: list[int] | None = None,
        detected_piece_id: int | None = None,
        countdown_remaining_s: float | None = None,
        verified: bool | None = None,
        measured_displacement_mm: float | None = None,
        error_mm: float | None = None,
        cached_board_obs=None,
        cached_anchors=(),
    ) -> np.ndarray:
        """Build standardized guided-demo overlay with live displacement and MP4 recording status."""
        live_disp = None
        if (
            measured_displacement_mm is None
            and start_obs is not None
            and report is not None
            and len(report.piece_observations) == 1
        ):
            cur_p = report.piece_observations[0]
            live_disp = float(
                math.hypot(
                    float(cur_p.board_xy_mm[0]) - float(start_obs.board_xy_mm[0]),
                    float(cur_p.board_xy_mm[1]) - float(start_obs.board_xy_mm[1]),
                )
            )
        return draw_guided_e2_e4_demo_overlay(
            _undist_bgr(raw_img),
            report,
            stage_label=stage_label,
            instruction_text=instruction_text,
            substatus_text=substatus_text,
            detected_fixed_ids=sorted(anchors_seen) if detected_fixed_ids is None else detected_fixed_ids,
            detected_piece_id=bound_piece_id if detected_piece_id is None else detected_piece_id,
            source_square=src_sq,
            dest_square=dst_sq,
            square_size_mm=sq_mm,
            countdown_remaining_s=countdown_remaining_s,
            verified=verified,
            measured_displacement_mm=measured_displacement_mm,
            expected_displacement_mm=nominal_disp_mm,
            live_displacement_mm=live_disp,
            error_mm=error_mm,
            recording_active=(not headless or raw_writer is not None),
            recorded_frame_count=recorded_raw_frames,
            cached_board_obs=cached_board_obs,
            cached_anchors=cached_anchors,
        )

    try:
        # Step 0: Load existing registration or auto-discover fixed anchors on the open camera
        ext_reg = external_anchor_registration
        if ext_reg is None:
            if not auto_detect_anchors:
                raise SafetyFault("Pass --external-anchors or allow --auto-detect-anchors")
            reg_frames = []
            for _ in range(max(1, int(anchor_discovery_frames))):
                pkt = _read_next_frame()
                if pkt is None:
                    break
                reg_frames.append((pkt.image, pkt.timestamp_s, pkt.frame_index))
                last_raw_img = pkt.image
                init_ov = _render_demo_overlay(
                    pkt.image,
                    None,
                    stage_label="STEP 0: ANCHOR DISCOVERY",
                    instruction_text="CALIBRATING FIXED BOARD ANCHORS...",
                    substatus_text=f"Captured frame {len(reg_frames)}/{anchor_discovery_frames}",
                )
                last_overlay = init_ov
                term = _emit_frame(pkt.image, init_ov, repeat_override=1)
                if term is not None:
                    termination_reason = term
                    failure_reason = f"Aborted by operator ({term})"
                    break
            if failure_reason is None:
                discovered = discover_plain_board_fixed_anchors(
                    reg_frames,
                    intrinsics=intrinsics,
                    undistort_processor=undist_proc,
                    apply_undistortion=True,
                )
                ext_reg = register_plain_chessboard_external_anchors(
                    reg_frames,
                    board_width_mm=board_width_mm,
                    a1_grid_corner=a1_grid_corner,
                    h1_grid_corner=h1_grid_corner,
                    anchor_layout=ExternalAnchorLayout(
                        anchor_tag_ids=discovered["fixed_anchor_ids"],
                        tag_size_mm=anchor_tag_size_mm,
                        anchor_height_mm=anchor_height_mm,
                    ),
                    intrinsics=intrinsics,
                    undistort_processor=undist_proc,
                    output_json_path=output_dir / "board_external_anchors.json",
                )

        if ext_reg is not None and failure_reason is None:
            ext_reg_ids = tuple(sorted(int(tid) for tid in ext_reg.layout.anchor_tag_ids))
            reg_layout = AprilTag32ChessboardLayout(
                square_size_mm=float(ext_reg.board_layout.square_size_mm or sq_mm),
                tag_size_mm=float(ext_reg.board_layout.tag_size_mm),
                thickness_mm=float(ext_reg.board_layout.thickness_mm),
                tag_to_square=dict(ext_reg.board_layout.tag_to_square),
                external_anchor_tag_ids=frozenset(ext_reg_ids),
            )
            tracker = AprilTagBoardAndPieceTracker(
                reg_layout,
                None,
                intrinsics=intrinsics,
                undistort_processor=undist_proc,
                min_stable_frames=min_stable_frames,
                max_occlusion_frames=max_occlusion_frames,
                max_frame_gap_s=max_frame_gap_s,
                external_anchor_tag_ids=ext_reg_ids,
                external_anchor_registration=ext_reg,
                use_anchor_fallback=True,
                board_localization_mode="plain_external_anchors",
                auto_detect_single_piece=True,
                auto_piece_symbol="P",
                auto_piece_starting_square=src_sq,
                auto_piece_height_mm=piece_height_mm,
            )

            stage = "WAIT_E2_READY"
            countdown_done = False

            with tracking_jsonl.open("a", encoding="utf-8") as log_fp:
                # Phase A: Wait until E2 is confirmed STABLE for >= min_stable_frames
                while stage == "WAIT_E2_READY":
                    if is_live_stream and (time.monotonic() - start_wall) > timeout_s:
                        failure_reason = f"Timeout waiting for stable piece on {src_sq.upper()} after {timeout_s:.0f}s"
                        termination_reason = "timeout"
                        break
                    pkt = _read_next_frame()
                    if pkt is None:
                        failure_reason = f"Stream ended before piece stabilized on {src_sq.upper()}"
                        termination_reason = "end_of_stream"
                        break
                    last_raw_img = pkt.image
                    try:
                        report = tracker.process_frame(
                            pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index
                        )
                    except SafetyFault as exc:
                        err_text = str(exc)
                        rej = {
                            "status": "FRAME_REJECTED",
                            "phase": stage,
                            "timestamp_s": round(float(pkt.timestamp_s), 6),
                            "frame_index": int(pkt.frame_index),
                            "error": err_text,
                        }
                        rejected_records.append(rej)
                        log_fp.write(json.dumps(rej, allow_nan=False) + "\n")
                        log_fp.flush()
                        err_ov = _render_demo_overlay(
                            pkt.image,
                            None,
                            stage_label="STEP A: WAIT FOR E2",
                            instruction_text=f"Place SINGLE piece cleanly on {src_sq.upper()}",
                            substatus_text=f"Waiting: {err_text}",
                            detected_fixed_ids=sorted(anchors_seen or ext_reg_ids),
                            detected_piece_id=tracker.auto_detected_piece_tag_id,
                            cached_board_obs=last_board_obs,
                            cached_anchors=last_anchors,
                        )
                        last_overlay = err_ov
                        term = _emit_frame(pkt.image, err_ov)
                        if term is not None:
                            failure_reason = f"Aborted by operator ({term})"
                            termination_reason = term
                            break
                        if "multiple non-anchor" in err_text or "already bound" in err_text:
                            failure_reason = err_text
                            break
                        continue

                    last_report = report
                    last_board_obs = report.board_observation
                    last_anchors = report.external_anchor_observations
                    anchors_seen.update(report.board_observation.detected_external_anchor_tag_ids)
                    records.append(report.to_dict())
                    log_fp.write(report.to_jsonl_line() + "\n")
                    log_fp.flush()

                    pid = tracker.auto_detected_piece_tag_id
                    tr_state = report.piece_tracks.get(pid) if pid is not None else None
                    cur_obs = (
                        report.piece_observations[0]
                        if len(report.piece_observations) == 1
                        else None
                    )
                    if (
                        pid is not None
                        and tr_state is not None
                        and tr_state.status == "STABLE"
                        and tr_state.stable_square == src_sq
                        and cur_obs is not None
                        and cur_obs.square == src_sq
                    ):
                        bound_piece_id = pid
                        start_obs = cur_obs
                        start_board_reproj_px = float(report.board_observation.reprojection_rmse_px)
                        ov = _render_demo_overlay(
                            pkt.image,
                            report,
                            stage_label="STEP A: E2 LOCKED",
                            instruction_text=f"{src_sq.upper()} DETECTED - READY (Piece ID {pid})",
                            substatus_text=(
                                f"Locked at {src_sq.upper()} ({cur_obs.board_xy_mm[0]:.1f}, "
                                f"{cur_obs.board_xy_mm[1]:.1f} mm) across {tr_state.consecutive_stable_frames} frames"
                            ),
                            detected_piece_id=pid,
                        )
                        p_ready = output_dir / "screenshot_01_e2_ready.png"
                        save_png_image(p_ready, ov)
                        shot_paths["e2_ready"] = str(p_ready)
                        last_overlay = ov
                        term = _emit_frame(pkt.image, ov, repeat_override=3)
                        if term is not None:
                            failure_reason = f"Aborted by operator ({term})"
                            termination_reason = term
                            break
                        stage = "CONFIRM_VIEW" if confirm_before_countdown else "COUNTDOWN"
                    else:
                        if tr_state is not None and tr_state.stable_square not in (None, src_sq):
                            msg = f"Piece ID {pid} settled on {tr_state.stable_square.upper()} - move it to {src_sq.upper()} first"
                        elif tr_state is not None and tr_state.candidate_square == src_sq:
                            msg = f"STEP A: Stabilizing Piece ID {pid} on {src_sq.upper()} ({tr_state.consecutive_stable_frames}/{min_stable_frames})"
                        else:
                            msg = f"STEP A: Place ONE tagged piece squarely on {src_sq.upper()}"
                        ov = _render_demo_overlay(
                            pkt.image,
                            report,
                            stage_label="STEP A: DETECTING E2",
                            instruction_text=msg,
                            substatus_text="Do not move during initial 3-frame lock",
                            detected_piece_id=pid,
                        )
                        last_overlay = ov
                        term = _emit_frame(pkt.image, ov)
                        if term is not None:
                            failure_reason = f"Aborted by operator ({term})"
                            termination_reason = term
                            break

                # Phase B0 (optional): Keep live window active until operator confirms before countdown starts
                if stage == "CONFIRM_VIEW" and failure_reason is None:
                    if not is_live_stream or headless:
                        stage = "COUNTDOWN"
                    else:
                        print(
                            f"[demo-e2-e4] Live camera window active ({win_name}). "
                            "Confirm you see the window, then press SPACE or ENTER (in the window or terminal) to start the countdown.",
                            file=sys.stderr,
                            flush=True,
                        )
                        _poll_confirm_console_key()
                        confirm_wait_start = time.monotonic()
                        while stage == "CONFIRM_VIEW":
                            pkt = source.read_frame()
                            if pkt is None:
                                failure_reason = "Stream ended while waiting for operator confirmation"
                                termination_reason = "end_of_stream"
                                break
                            last_raw_img = pkt.image
                            conf_ov = _render_demo_overlay(
                                pkt.image,
                                None,
                                stage_label="STEP B0: CONFIRM CAMERA",
                                instruction_text=f"LIVE CAMERA READY - PRESS SPACE OR ENTER TO START {countdown_s:.0f}s COUNTDOWN",
                                substatus_text=(
                                    f"Piece ID {bound_piece_id} locked on {src_sq.upper()} | Press SPACE/ENTER when ready (Q/Esc=Quit)"
                                ),
                                cached_board_obs=last_board_obs,
                                cached_anchors=last_anchors,
                            )
                            last_overlay = conf_ov
                            term = _emit_frame(
                                pkt.image,
                                conf_ov,
                                repeat_override=1,
                                wait_ms_override=30,
                            )
                            if term is not None:
                                failure_reason = f"Aborted by operator ({term})"
                                termination_reason = term
                                break
                            console_act = _poll_confirm_console_key()
                            if console_act == "quit":
                                failure_reason = "Aborted by operator (console_quit)"
                                termination_reason = "console_quit"
                                break
                            if console_act == "confirm" or last_key_code in (32, 13, 10, ord("s"), ord("S")):
                                print(
                                    "[demo-e2-e4] Confirmation received -> starting countdown!",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                start_wall = time.monotonic()
                                stage = "COUNTDOWN"
                                break
                            pump_act = _pump_gui_wait(0.10, confirm_keys=True)
                            if pump_act in ("key_esc", "key_q", "quit"):
                                term_key = "console_quit" if pump_act == "quit" else pump_act
                                failure_reason = f"Aborted by operator ({term_key})"
                                termination_reason = term_key
                                break
                            if pump_act == "confirm":
                                print(
                                    "[demo-e2-e4] Confirmation received -> starting countdown!",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                start_wall = time.monotonic()
                                stage = "COUNTDOWN"
                                break
                            if (time.monotonic() - confirm_wait_start) > max(600.0, float(timeout_s)):
                                failure_reason = "Timeout waiting for operator confirmation before countdown"
                                termination_reason = "confirm_timeout"
                                break

                # Phase B: Visible deterministic integer countdown before moving E2 -> E4
                if stage == "COUNTDOWN" and failure_reason is None and not countdown_started:
                    if countdown_s > 0.0 and is_live_stream:
                        countdown_started = True
                        countdown_triggers += 1
                        if not headless and cv2 is not None:
                            bring_preview_window_to_front(win_name, cv2_mod=cv2)
                        total_steps = max(1, int(math.ceil(float(countdown_s))))
                        step_dur_s = float(countdown_s) / float(total_steps)
                        aborted_cd = False
                        for sec in range(total_steps, 0, -1):
                            step_end = time.monotonic() + step_dur_s
                            countdown_numbers_displayed.append(int(sec))
                            rendered_this_sec = False
                            while (not rendered_this_sec) or (time.monotonic() < step_end):
                                pkt = source.read_frame()
                                if pkt is None:
                                    aborted_cd = True
                                    break
                                last_raw_img = pkt.image
                                cd_ov = _render_demo_overlay(
                                    pkt.image,
                                    None,
                                    stage_label="STEP B: COUNTDOWN",
                                    instruction_text=(
                                        f"COUNTDOWN {sec}: MOVE {src_sq.upper()} -> {dst_sq.upper()}"
                                    ),
                                    substatus_text=(
                                        f"Hold on {src_sq.upper()} until 0 (Piece ID {bound_piece_id})"
                                    ),
                                    countdown_remaining_s=float(sec),
                                    cached_board_obs=last_board_obs,
                                    cached_anchors=last_anchors,
                                )
                                last_overlay = cd_ov
                                term = _emit_frame(
                                    pkt.image,
                                    cd_ov,
                                    repeat_override=1,
                                    wait_ms_override=20,
                                )
                                rendered_this_sec = True
                                if term is not None:
                                    failure_reason = f"Aborted by operator ({term})"
                                    termination_reason = term
                                    aborted_cd = True
                                    break
                                rem_step = step_end - time.monotonic()
                                if rem_step <= 0.0:
                                    break
                                pump_term = _pump_gui_wait(min(0.10, rem_step))
                                if pump_term is not None:
                                    failure_reason = f"Aborted by operator ({pump_term})"
                                    termination_reason = pump_term
                                    aborted_cd = True
                                    break
                            if aborted_cd:
                                break
                    countdown_done = failure_reason is None
                    if countdown_done and last_raw_img is not None:
                        move_now_ov = _render_demo_overlay(
                            last_raw_img,
                            last_report,
                            stage_label="STEP C: MOVE NOW",
                            instruction_text=f"MOVE NOW! Move Piece ID {bound_piece_id}: {src_sq.upper()} -> {dst_sq.upper()}",
                            substatus_text=f"Place cleanly in {dst_sq.upper()} center and keep hands clear",
                            cached_board_obs=last_board_obs,
                            cached_anchors=last_anchors,
                        )
                        last_overlay = move_now_ov
                        _emit_frame(last_raw_img, move_now_ov, repeat_override=2, write_raw=False)
                    stage = "WAIT_MOVE" if failure_reason is None else "FAILED"

                # Phase C & D: Monitor manual E2 -> E4 move and verify E4 stability + displacement
                while stage == "WAIT_MOVE" and failure_reason is None:
                    if is_live_stream and (time.monotonic() - start_wall) > timeout_s:
                        failure_reason = f"Timeout waiting for completed {src_sq.upper()}->{dst_sq.upper()} move ({timeout_s:.0f}s)"
                        termination_reason = "timeout"
                        break
                    pkt = _read_next_frame()
                    if pkt is None:
                        failure_reason = f"Stream ended before {src_sq.upper()}->{dst_sq.upper()} move verified"
                        termination_reason = "end_of_stream"
                        break
                    last_raw_img = pkt.image
                    try:
                        report = tracker.process_frame(
                            pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index
                        )
                    except SafetyFault as exc:
                        err_text = str(exc)
                        rej = {
                            "status": "FRAME_REJECTED",
                            "phase": stage,
                            "timestamp_s": round(float(pkt.timestamp_s), 6),
                            "frame_index": int(pkt.frame_index),
                            "error": err_text,
                        }
                        rejected_records.append(rej)
                        log_fp.write(json.dumps(rej, allow_nan=False) + "\n")
                        log_fp.flush()
                        err_ov = _render_demo_overlay(
                            pkt.image,
                            None,
                            stage_label="STEP C: AWAITING E4",
                            instruction_text=f"MOVE NOW! {src_sq.upper()} -> {dst_sq.upper()} (Piece ID {bound_piece_id})",
                            substatus_text=f"Transient frame warning: {err_text}",
                            cached_board_obs=last_board_obs,
                            cached_anchors=last_anchors,
                        )
                        last_overlay = err_ov
                        term = _emit_frame(pkt.image, err_ov)
                        if term is not None:
                            failure_reason = f"Aborted by operator ({term})"
                            termination_reason = term
                            break
                        if (
                            not is_live_stream
                            or "multiple non-anchor" in err_text
                            or "already bound" in err_text
                        ):
                            failure_reason = err_text
                            break
                        continue

                    last_report = report
                    last_board_obs = report.board_observation
                    last_anchors = report.external_anchor_observations
                    anchors_seen.update(report.board_observation.detected_external_anchor_tag_ids)
                    records.append(report.to_dict())
                    log_fp.write(report.to_jsonl_line() + "\n")
                    log_fp.flush()

                    tr_state = report.piece_tracks.get(bound_piece_id)
                    cur_obs = (
                        report.piece_observations[0]
                        if len(report.piece_observations) == 1
                        else None
                    )
                    moving_or_occluded = bool(
                        report.rejected_ambiguous_tag_ids
                        or (tr_state is not None and tr_state.status in ("OCCLUDED", "MOVING"))
                        or (cur_obs is not None and cur_obs.square != src_sq)
                    )
                    if shot_paths["movement_detected"] is None and moving_or_occluded and not report.detected_transitions:
                        mv_ov = _render_demo_overlay(
                            pkt.image,
                            report,
                            stage_label="STEP C: IN TRANSIT",
                            instruction_text=f"MOVE NOW! Tracking Piece ID {bound_piece_id}: {src_sq.upper()} -> {dst_sq.upper()}",
                            substatus_text=(
                                "Piece in motion / occluded - place squarely at "
                                + dst_sq.upper()
                                + " and remove hand"
                            ),
                        )
                        p_mv = output_dir / "screenshot_02_movement_detected.png"
                        save_png_image(p_mv, mv_ov)
                        shot_paths["movement_detected"] = str(p_mv)

                    if tracker.transition_history:
                        tr = tracker.transition_history[-1]
                        final_transition = tr
                        if (
                            len(tracker.transition_history) == 1
                            and tr.from_square == src_sq
                            and tr.to_square == dst_sq
                            and tr.piece_tag_id == bound_piece_id
                            and cur_obs is not None
                            and cur_obs.square == dst_sq
                            and start_obs is not None
                        ):
                            end_obs = cur_obs
                            end_board_reproj_px = float(report.board_observation.reprojection_rmse_px)
                            distance_report = compute_guided_move_distance_report(
                                start_observation=start_obs,
                                end_observation=end_obs,
                                transition=tr,
                                board_width_mm=float(tracker.layout.board_width_mm or board_width_mm),
                                square_size_mm=sq_mm,
                                piece_height_mm=piece_height_mm,
                                expected_from_square=src_sq,
                                expected_to_square=dst_sq,
                                board_reprojection_rmse_start_px=start_board_reproj_px,
                                board_reprojection_rmse_end_px=end_board_reproj_px,
                                registration_anchor_rmse_mm=ext_reg.anchor_only_board_rmse_mm,
                                camera_T_board=report.board_observation.camera_T_board,
                            )
                            cde = distance_report["camera_derived_estimates"]
                            rec = distance_report["recorded_dimensions"]
                            ver_ov = _render_demo_overlay(
                                pkt.image,
                                report,
                                stage_label="STEP D: VERIFIED",
                                instruction_text=f"MOVE VERIFIED: {src_sq.upper()} -> {dst_sq.upper()} (Piece ID {bound_piece_id})",
                                substatus_text=(
                                    f"Measured={cde['actual_planar_displacement_mm']:.2f} mm | "
                                    f"Expected={rec['expected_displacement_mm']:.2f} mm | "
                                    f"Err={cde['absolute_distance_error_mm']:.2f} mm ({cde['relative_error_pct']:.2f}%)"
                                ),
                                verified=True,
                                measured_displacement_mm=cde["actual_planar_displacement_mm"],
                                error_mm=cde["absolute_distance_error_mm"],
                            )
                            p_end = output_dir / "screenshot_03_e4_end.png"
                            p_ver = output_dir / "screenshot_04_final_verified.png"
                            save_png_image(p_end, ver_ov)
                            save_png_image(p_ver, ver_ov)
                            shot_paths["e4_end"] = str(p_end)
                            shot_paths["final_verified"] = str(p_ver)
                            last_overlay = ver_ov
                            _emit_frame(pkt.image, ver_ov, repeat_override=3)
                            demo_passed = True
                            termination_reason = "move_verified"
                            if post_verify_hold_s > 0.0 and is_live_stream:
                                hold_end = time.monotonic() + float(post_verify_hold_s)
                                while time.monotonic() < hold_end:
                                    hold_pkt = source.read_frame()
                                    if hold_pkt is None:
                                        break
                                    hold_ov = _render_demo_overlay(
                                        hold_pkt.image,
                                        None,
                                        stage_label="STEP D: VERIFIED",
                                        instruction_text=f"MOVE VERIFIED: {src_sq.upper()} -> {dst_sq.upper()} (Piece ID {bound_piece_id})",
                                        verified=True,
                                        measured_displacement_mm=cde["actual_planar_displacement_mm"],
                                        error_mm=cde["absolute_distance_error_mm"],
                                        cached_board_obs=last_board_obs,
                                        cached_anchors=last_anchors,
                                    )
                                    term = _emit_frame(hold_pkt.image, hold_ov, repeat_override=1)
                                    if term is not None:
                                        break
                                    if _pump_gui_wait(0.12) is not None:
                                        break
                            break
                        else:
                            failure_reason = (
                                f"Observed move {tr.from_square.upper()} -> {tr.to_square.upper()} "
                                f"(ID {tr.piece_tag_id}), expected {src_sq.upper()} -> {dst_sq.upper()} (ID {bound_piece_id})"
                            )
                            termination_reason = "wrong_move"
                            break

                    # Live monitoring overlay while awaiting E4 settlement
                    if tr_state is not None and tr_state.candidate_square == dst_sq and tr_state.status != "STABLE":
                        sub_txt = f"Settling on {dst_sq.upper()} ({tr_state.consecutive_stable_frames}/{min_stable_frames} frames)..."
                    elif tr_state is not None and tr_state.status == "OCCLUDED":
                        sub_txt = f"Piece occluded/moving ({tr_state.frames_since_seen} frames) - finish placing on {dst_sq.upper()}"
                    else:
                        sub_txt = f"Move Piece ID {bound_piece_id} to {dst_sq.upper()} and keep hands clear"
                    wait_ov = _render_demo_overlay(
                        pkt.image,
                        report,
                        stage_label="STEP C: AWAITING E4",
                        instruction_text=f"MOVE NOW! {src_sq.upper()} -> {dst_sq.upper()} (Piece ID {bound_piece_id})",
                        substatus_text=sub_txt,
                    )
                    last_overlay = wait_ov
                    term = _emit_frame(pkt.image, wait_ov)
                    if term is not None:
                        failure_reason = f"Aborted by operator ({term})"
                        termination_reason = term
                        break

        if not demo_passed and failure_reason is None:
            failure_reason = "Guided E2->E4 verification did not complete"

        if not demo_passed and last_raw_img is not None:
            fail_ov = _render_demo_overlay(
                last_raw_img,
                last_report,
                stage_label="VERIFICATION FAILED",
                instruction_text=f"VERIFICATION FAILED: {failure_reason}",
                substatus_text="See tracking_events.jsonl and result.json for diagnostics",
                verified=False,
                cached_board_obs=last_board_obs,
                cached_anchors=last_anchors,
            )
            p_fail = output_dir / "screenshot_04_final_failed.png"
            save_png_image(p_fail, fail_ov)
            shot_paths["final_failed"] = str(p_fail)
            _emit_frame(last_raw_img, fail_ov, repeat_override=3, write_raw=False)
    except KeyboardInterrupt:
        failure_reason = "Interrupted by operator (Ctrl+C)"
        termination_reason = "keyboard_interrupt"
    finally:
        if demo_writer is not None:
            try:
                demo_writer.release()
            except Exception:
                pass
        if raw_writer is not None:
            try:
                raw_writer.release()
            except Exception:
                pass
        try:
            source.close()
        except Exception:
            pass
        if not headless and cv2 is not None and hasattr(cv2, "imshow") and hasattr(cv2, "destroyAllWindows"):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    demo_vid_info = _verify_video_playable(demo_video_path)
    raw_vid_info = _verify_video_playable(raw_video_path)
    summary = {
        "schema_version": 1,
        "status": "GUIDED_DEMO_VERIFIED" if demo_passed else "GUIDED_DEMO_FAILED",
        "demo_passed": bool(demo_passed),
        "failure_reason": failure_reason,
        "termination_reason": termination_reason,
        "expected_move_uci": f"{src_sq}{dst_sq}",
        "source_square": src_sq,
        "dest_square": dst_sq,
        "e2_to_e4_recognized": bool(demo_passed and final_transition is not None and final_transition.uci == "e2e4"),
        "countdown_seconds_configured": float(countdown_s),
        "countdown_completed": bool(countdown_done) if "countdown_done" in locals() else False,
        "countdown_triggers": int(countdown_triggers),
        "countdown_numbers_displayed": list(countdown_numbers_displayed),
        "gui_preview_enabled": bool(not headless and cv2 is not None and hasattr(cv2, "imshow")),
        "camera_id": intrinsics.camera_id,
        "mvs_camera_device": mvs_device_dict,
        "intrinsics_path": str(intrinsics_path),
        "intrinsics_rms_px": float(intrinsics.reprojection_error_px),
        "intrinsics_observation_count": int(intrinsics.observation_count),
        "detected_fixed_markers": sorted(anchors_seen),
        "detected_movable_piece_id": bound_piece_id,
        "start_observation": {
            "square": start_obs.square,
            "board_xy_mm": [round(float(start_obs.board_xy_mm[0]), 3), round(float(start_obs.board_xy_mm[1]), 3)],
            "center_uv": [round(float(start_obs.center_uv[0]), 2), round(float(start_obs.center_uv[1]), 2)],
            "distance_to_square_center_mm": round(float(start_obs.distance_to_square_center_mm), 3),
            "confidence": round(float(start_obs.confidence), 4),
            "reprojection_error_px": round(float(start_obs.reprojection_error_px), 3),
        } if start_obs is not None else None,
        "end_observation": {
            "square": end_obs.square,
            "board_xy_mm": [round(float(end_obs.board_xy_mm[0]), 3), round(float(end_obs.board_xy_mm[1]), 3)],
            "center_uv": [round(float(end_obs.center_uv[0]), 2), round(float(end_obs.center_uv[1]), 2)],
            "distance_to_square_center_mm": round(float(end_obs.distance_to_square_center_mm), 3),
            "confidence": round(float(end_obs.confidence), 4),
            "reprojection_error_px": round(float(end_obs.reprojection_error_px), 3),
        } if end_obs is not None else None,
        "transition": final_transition.to_dict() if final_transition is not None else None,
        "distance_and_error_metrics": distance_report,
        "frames_processed": len(records),
        "frames_rejected": len(rejected_records),
        "screenshots": shot_paths,
        "annotated_video": demo_vid_info,
        "raw_video": raw_vid_info,
        "tracking_jsonl": str(tracking_jsonl),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def run_register_external_anchors(
    config: CameraInputConfig,
    *,
    board_layout: AprilTag32ChessboardLayout,
    anchor_layout: ExternalAnchorLayout,
    output_dir: Path,
    intrinsics_path: Path | None = None,
    headless: bool = False,
    max_frames: int = 10,
    min_detected_board_tags: int = 16,
    require_all_32_board_tags: bool = False,
    max_tag_size_error_mm: float = 4.0,
    max_cross_validation_mm: float = 4.0,
    max_reprojection_px: float = 10.0,
    capture_factory=None,
) -> dict:
    """Capture frames and register measured board-relative external AprilTag anchors (`board_external_anchors.json`)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    intrinsics: CameraIntrinsics | None = None
    undist_proc: CameraUndistortionProcessor | None = None
    if intrinsics_path is not None:
        intrinsics = CameraIntrinsics.load_file(intrinsics_path)
        undist_proc = CameraUndistortionProcessor(intrinsics)

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 10)
    captured_frames: list[tuple] = []
    mvs_device_dict: dict | None = None
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()
    try:
        while len(captured_frames) < limit:
            pkt = source.read_frame()
            if pkt is None:
                break
            captured_frames.append((pkt.image, pkt.timestamp_s, pkt.frame_index))
    finally:
        source.close()

    if not captured_frames:
        raise SafetyFault("No frames captured for register-external-anchors")

    reg_path = output_dir / "board_external_anchors.json"
    reg = register_board_relative_external_anchors(
        captured_frames,
        board_layout,
        anchor_layout,
        intrinsics=intrinsics,
        undistort_processor=undist_proc,
        min_detected_board_tags=min_detected_board_tags,
        require_all_32_board_tags=require_all_32_board_tags,
        max_tag_size_error_mm=max_tag_size_error_mm,
        max_cross_validation_error_mm=max_cross_validation_mm,
        max_reprojection_error_px=max_reprojection_px,
        output_json_path=reg_path,
    )

    last_raw = captured_frames[-1][0]
    vis_base = undist_proc.undistort_frame(last_raw) if undist_proc is not None else last_raw
    board_with_anchors = localize_apriltag_32_chessboard(
        vis_base,
        reg.board_layout,
        intrinsics=intrinsics,
        undistort_processor=None,
        timestamp_s=captured_frames[-1][1],
        frame_index=captured_frames[-1][2],
        min_detected_board_tags=min_detected_board_tags,
        require_all_32=False,
    )
    overlay = draw_apriltag_32_board_overlay(vis_base, board_with_anchors)
    overlay = draw_external_anchors_overlay(overlay, list(reg.anchors_by_id.values()))
    overlay_path = output_dir / "annotated_external_anchors.png"
    save_png_image(overlay_path, overlay)

    if not headless and cv2 is not None and hasattr(cv2, "imshow"):
        show_preview_window(
            "Dobot External Corner Anchor Registration (Q/Esc=Quit)",
            overlay,
            wait_ms=50,
        )

    summary = reg.to_dict()
    summary.update(
        {
            "mvs_camera_device": mvs_device_dict,
            "intrinsics_loaded": intrinsics is not None,
            "undistortion_applied": undist_proc is not None,
            "registration_file": str(reg_path),
            "annotated_image": str(overlay_path),
            "serial_connections_opened": 0,
            "hardware_commands": 0,
        }
    )
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def run_plain_chessboard_localization(
    config: CameraInputConfig,
    *,
    output_dir: Path,
    intrinsics_path: Path | None = None,
    headless: bool = False,
    max_frames: int = 30,
    save_raw_frames: bool = True,
    board_width_mm: float | None = None,
    a1_grid_corner: str | None = None,
    h1_grid_corner: str | None = None,
    min_sharpness_laplacian_var: float = 10.0,
    allow_uncalibrated_raw: bool = False,
    capture_factory=None,
) -> dict:
    """Capture stationary frames of a plain 8x8 chessboard, detect 49 corners, and log repeatability."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_frames"
    if save_raw_frames:
        raw_dir.mkdir(parents=True, exist_ok=True)
    detections_jsonl = output_dir / "detections_plain_board.jsonl"

    intrinsics: CameraIntrinsics | None = None
    undist_proc: CameraUndistortionProcessor | None = None
    if intrinsics_path is not None:
        intrinsics = CameraIntrinsics.load_file(intrinsics_path)
        undist_proc = CameraUndistortionProcessor(intrinsics)

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 30)
    win_name = "Plain 8x8 Chessboard Localization (Q/Esc=Quit)"
    completion_status = "COMPLETED"
    termination_reason = "end_of_stream"
    mvs_device_dict: dict | None = None
    records: list[dict] = []
    rejected_records: list[dict] = []
    raw_images_saved: list[str] = []
    evidence_images: list[str] = []
    preview_windows: set[str] = set()
    last_fault: SafetyFault | None = None
    last_obs_dict: dict | None = None

    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()

    try:
        with detections_jsonl.open("a", encoding="utf-8") as log_fp:
            while True:
                if limit > 0 and source.frames_read >= limit:
                    termination_reason = "max_frames_reached"
                    break
                pkt = source.read_frame()
                if pkt is None:
                    termination_reason = "end_of_stream"
                    break

                if save_raw_frames:
                    raw_path = raw_dir / f"raw_frame_{pkt.frame_index:04d}.png"
                    save_png_image(raw_path, pkt.image)
                    raw_images_saved.append(str(raw_path))

                vis_base = (
                    undist_proc.undistort_frame(pkt.image)
                    if undist_proc is not None
                    else pkt.image
                )
                try:
                    is_evidence_frame = len(evidence_images) == 0 or (
                        limit > 0 and source.frames_read >= limit
                    )
                    obs = localize_plain_chessboard_8x8(
                        vis_base,
                        intrinsics=intrinsics,
                        undistort_processor=None,
                        apply_undistortion=False,
                        allow_uncalibrated_raw=allow_uncalibrated_raw,
                        timestamp_s=pkt.timestamp_s,
                        frame_index=pkt.frame_index,
                        board_width_mm=board_width_mm,
                        a1_grid_corner=a1_grid_corner,
                        h1_grid_corner=h1_grid_corner,
                        min_sharpness_laplacian_var=min_sharpness_laplacian_var,
                        scan_visible_tag36h11=is_evidence_frame,
                    )
                    if undist_proc is not None:
                        object.__setattr__(obs, "undistortion_applied", True)
                    obs_dict = obs.to_dict()
                    records.append(obs_dict)
                    last_obs_dict = obs_dict
                    log_fp.write(json.dumps(obs_dict, allow_nan=False) + "\n")
                    log_fp.flush()
                    vis_markers = (
                        detect_apriltag_36h11_markers(vis_base) if is_evidence_frame else ()
                    )
                    overlay = draw_plain_chessboard_overlay(
                        vis_base, obs, visible_markers=vis_markers
                    )
                    if is_evidence_frame:
                        fname = (
                            "annotated_plain_board.png"
                            if len(evidence_images) == 0
                            else "annotated_plain_board_latest.png"
                        )
                        ev_path = output_dir / fname
                        save_png_image(ev_path, overlay)
                        if str(ev_path) not in evidence_images:
                            evidence_images.append(str(ev_path))
                except SafetyFault as exc:
                    last_fault = exc
                    rej = {
                        "status": "REJECTED_FRAME",
                        "timestamp_s": round(float(pkt.timestamp_s), 6),
                        "frame_index": int(pkt.frame_index),
                        "reason": str(exc),
                    }
                    rejected_records.append(rej)
                    log_fp.write(json.dumps(rej, allow_nan=False) + "\n")
                    log_fp.flush()
                    overlay = draw_plain_chessboard_overlay(vis_base, None, error_message=str(exc))

                if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                    term_reason, _ = _show_and_poll_preview_window(
                        win_name,
                        overlay,
                        wait_ms=1 if config.source_type != "image" else 50,
                        initialized_windows=preview_windows,
                    )
                    if term_reason is not None:
                        termination_reason = term_reason
                        break
    except KeyboardInterrupt:
        completion_status = "INTERRUPTED"
        termination_reason = "keyboard_interrupt"
    finally:
        source.close()
        if not headless and cv2 is not None and hasattr(cv2, "destroyAllWindows"):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if not records and last_fault is not None:
        raise last_fault

    stability = summarize_stationary_plain_chessboard_stability(records)
    roi_check = None
    if mvs_device_dict is not None:
        w = int(mvs_device_dict["width"])
        h = int(mvs_device_dict["height"])
        w_max = int(mvs_device_dict.get("width_max", 0))
        h_max = int(mvs_device_dict.get("height_max", 0))
        ox = int(mvs_device_dict.get("offset_x", 0))
        oy = int(mvs_device_dict.get("offset_y", 0))
        roi_check = {
            "sensor_resolution_wh": [w, h],
            "sensor_max_wh": [w_max, h_max],
            "roi_offset_xy": [ox, oy],
            "full_sensor_roi": (w == w_max and h == h_max and ox == 0 and oy == 0),
            "matches_intrinsics_resolution": (
                intrinsics is None or (w, h) == tuple(intrinsics.resolution_wh)
            ),
            "exposure_time_us": mvs_device_dict.get("exposure_time_us"),
            "gain_db": mvs_device_dict.get("gain_db"),
        }

    provisional_path = output_dir / "provisional_board_mapping.json"
    if last_obs_dict is not None:
        mapping_doc = {
            "schema_version": 1,
            "scale_calibrated_mm": last_obs_dict["scale_calibrated_mm"],
            "board_width_mm": last_obs_dict["board_width_mm"],
            "square_size_mm": last_obs_dict["square_size_mm"],
            "orientation_verified": last_obs_dict["orientation_verified"],
            "orientation_status": last_obs_dict["orientation_status"],
            "resolution_wh": last_obs_dict["resolution_wh"],
            "h_grid_to_image": last_obs_dict["h_grid_to_image"],
            "h_image_to_grid": last_obs_dict["h_image_to_grid"],
            "board_dimensions_px": last_obs_dict["board_dimensions_px"],
            "outer_8x8_corners_uv": last_obs_dict["outer_8x8_corners_uv"],
            "provisional_square_centers_uv": last_obs_dict["provisional_square_centers_uv"],
            "algebraic_square_centers_uv": last_obs_dict["algebraic_square_centers_uv"],
            "used_for_intrinsics_calibration": False,
        }
        provisional_path.write_text(
            json.dumps(mapping_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    summary = {
        "status": (
            "PLAIN_CHESSBOARD_LOCALIZATION_COMPLETE"
            if completion_status == "COMPLETED" and len(records) > 0
            else "PLAIN_CHESSBOARD_LOCALIZATION_FAILED"
        ),
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "mvs_camera_device": mvs_device_dict,
        "camera_roi_and_focus_check": roi_check,
        "intrinsics_loaded": intrinsics is not None,
        "intrinsics_camera_id": intrinsics.camera_id if intrinsics is not None else None,
        "intrinsics_reprojection_error_px": (
            round(float(intrinsics.reprojection_error_px), 6) if intrinsics is not None else None
        ),
        "frames_accepted": len(records),
        "frames_rejected": len(rejected_records),
        "rejection_samples": rejected_records[:10],
        "stationary_repeatability_summary": stability,
        "latest_observation": last_obs_dict,
        "provisional_board_mapping_file": str(provisional_path),
        "raw_frames_saved_count": len(raw_images_saved),
        "raw_frames_dir": str(raw_dir) if save_raw_frames else None,
        "evidence_images": evidence_images,
        "detections_jsonl": str(detections_jsonl),
        "used_for_intrinsics_calibration": False,
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def _parse_measured_anchor_coords_mm(items: list[str] | None) -> dict[int, tuple[float, float]] | None:
    if not items:
        return None
    out: dict[int, tuple[float, float]] = {}
    for raw in items:
        if ":" not in raw or "," not in raw:
            raise SafetyFault(
                f"Invalid --anchor-coords-mm entry {raw!r}; expected format ID:x_mm,y_mm (e.g. 40:-170,-170)"
            )
        tid_s, xy_s = raw.split(":", 1)
        x_s, y_s = xy_s.split(",", 1)
        out[int(tid_s.strip())] = (float(x_s.strip()), float(y_s.strip()))
    return out


def run_register_plain_board_anchors(
    config: CameraInputConfig,
    *,
    board_width_mm: float,
    a1_grid_corner: str,
    h1_grid_corner: str,
    anchor_layout: ExternalAnchorLayout,
    output_dir: Path,
    intrinsics_path: Path | None = None,
    headless: bool = False,
    max_frames: int = 10,
    thickness_mm: float = 10.0,
    h8_grid_corner: str | None = None,
    measured_anchor_coords_mm: dict[int, tuple[float, float]] | None = None,
    require_anchors_outside_board: bool = True,
    max_tag_size_error_mm: float = 4.0,
    max_cross_validation_mm: float = 4.0,
    max_reprojection_px: float = 10.0,
    allow_uncalibrated_raw: bool = False,
    auto_detect_anchors: bool = False,
    capture_factory=None,
) -> dict:
    """Capture frames of the verified plain chessboard + 4 external tag36h11 anchors (40..43)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    intrinsics: CameraIntrinsics | None = None
    undist_proc: CameraUndistortionProcessor | None = None
    if intrinsics_path is not None:
        intrinsics = CameraIntrinsics.load_file(intrinsics_path)
        undist_proc = CameraUndistortionProcessor(intrinsics)

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 10)
    captured_frames: list[tuple] = []
    mvs_device_dict: dict | None = None
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    if source.mvs_device_info is not None:
        mvs_device_dict = source.mvs_device_info.to_dict()
    try:
        while len(captured_frames) < limit:
            pkt = source.read_frame()
            if pkt is None:
                break
            captured_frames.append((pkt.image, pkt.timestamp_s, pkt.frame_index))
    finally:
        source.close()

    if not captured_frames:
        raise SafetyFault("No frames captured for register-plain-board-anchors")

    discovered_markers: dict[str, tuple[int, ...]] | None = None
    if auto_detect_anchors:
        discovered_markers = discover_plain_board_fixed_anchors(
            captured_frames,
            intrinsics=intrinsics,
            undistort_processor=undist_proc,
            apply_undistortion=True,
            allow_uncalibrated_raw=allow_uncalibrated_raw,
        )
        anchor_layout = ExternalAnchorLayout(
            anchor_tag_ids=discovered_markers["fixed_anchor_ids"],
            tag_size_mm=anchor_layout.tag_size_mm,
            anchor_height_mm=anchor_layout.anchor_height_mm,
        )

    reg_path = output_dir / "board_external_anchors.json"
    reg = register_plain_chessboard_external_anchors(
        captured_frames,
        board_width_mm=board_width_mm,
        a1_grid_corner=a1_grid_corner,
        h1_grid_corner=h1_grid_corner,
        anchor_layout=anchor_layout,
        intrinsics=intrinsics,
        undistort_processor=undist_proc,
        allow_uncalibrated_raw=allow_uncalibrated_raw,
        thickness_mm=thickness_mm,
        h8_grid_corner=h8_grid_corner,
        measured_anchor_coords_mm=measured_anchor_coords_mm,
        require_anchors_outside_board=require_anchors_outside_board,
        max_tag_size_error_mm=max_tag_size_error_mm,
        max_cross_validation_error_mm=max_cross_validation_mm,
        max_reprojection_error_px=max_reprojection_px,
        output_json_path=reg_path,
    )

    last_raw = captured_frames[-1][0]
    vis_base = undist_proc.undistort_frame(last_raw) if undist_proc is not None else last_raw
    obs_plain = localize_plain_chessboard_8x8(
        vis_base,
        intrinsics=intrinsics,
        undistort_processor=None,
        apply_undistortion=False,
        allow_uncalibrated_raw=allow_uncalibrated_raw,
        timestamp_s=captured_frames[-1][1],
        frame_index=captured_frames[-1][2],
        board_width_mm=board_width_mm,
        a1_grid_corner=a1_grid_corner,
        h1_grid_corner=h1_grid_corner,
        h8_grid_corner=h8_grid_corner,
        scan_visible_tag36h11=False,
    )
    visible_markers_last = detect_apriltag_36h11_markers(vis_base)
    overlay = draw_plain_chessboard_overlay(
        vis_base, obs_plain, visible_markers=visible_markers_last
    )
    overlay = draw_external_anchors_overlay(overlay, list(reg.anchors_by_id.values()))
    overlay_path = output_dir / "annotated_plain_anchors.png"
    save_png_image(overlay_path, overlay)

    if not headless and cv2 is not None and hasattr(cv2, "imshow"):
        preview_wins: set[str] = set()
        try:
            _show_and_poll_preview_window(
                "Plain Board + External Anchors (Q/Esc=Quit)",
                overlay,
                wait_ms=50,
                initialized_windows=preview_wins,
            )
        finally:
            if hasattr(cv2, "destroyAllWindows"):
                cv2.destroyAllWindows()

    visible_ids_last = sorted(int(m.marker_id) for m in visible_markers_last)
    fixed_marker_ids = sorted(int(k) for k in reg.anchors_by_id.keys())
    in_board_ids = (
        sorted(int(x) for x in discovered_markers["in_board_marker_ids"])
        if discovered_markers is not None
        else [mid for mid in visible_ids_last if mid not in reg.anchors_by_id]
    )

    summary = reg.to_dict()
    summary.update(
        {
            "mvs_camera_device": mvs_device_dict,
            "intrinsics_loaded": intrinsics is not None,
            "undistortion_applied": undist_proc is not None,
            "auto_detect_anchors": bool(auto_detect_anchors),
            "detected_fixed_markers": fixed_marker_ids,
            "detected_in_board_markers": in_board_ids,
            "visible_tag36h11_ids": visible_ids_last,
            "a1_grid_corner": a1_grid_corner,
            "h1_grid_corner": h1_grid_corner,
            "board_width_mm": round(float(board_width_mm), 4),
            "square_size_mm": round(float(board_width_mm) / 8.0, 4),
            "measured_anchor_coords_mm": (
                {str(k): [v[0], v[1]] for k, v in measured_anchor_coords_mm.items()}
                if measured_anchor_coords_mm is not None
                else None
            ),
            "registration_file": str(reg_path),
            "annotated_image": str(overlay_path),
            "serial_connections_opened": 0,
            "hardware_commands": 0,
        }
    )
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary



def run_camera_verification(
    config: CameraInputConfig,
    *,
    output_dir: Path,
    headless: bool = False,
    max_frames: int = 0,
    save_screenshot: Path | bool | None = None,
    intrinsics_path: Path | None = None,
    board_layout_path: Path | None = None,
    capture_factory=None,
    finalize_only: bool = False,
    temp_grid_4x4: bool = False,
    tag_size_mm: float | None = None,
    center_spacing_mm: float | None = None,
) -> dict:
    """Run live or headless AprilTag tag36h11 camera verification without touching any robot hardware.

    Cleanly handles Q/Esc, window close, and Ctrl+C (KeyboardInterrupt): releases the camera,
    preserves existing detections.jsonl lines, and always writes a final result.json with
    completed or interrupted status.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detections_jsonl = output_dir / "detections.jsonl"

    intrinsics: CameraIntrinsics | None = None
    calibration_status = "NOT_CALIBRATED"
    if intrinsics_path is not None:
        raw_intr = json.loads(Path(intrinsics_path).read_text(encoding="utf-8"))
        try:
            intrinsics = CameraIntrinsics.from_dict(raw_intr)
            calibration_status = "CALIBRATED"
        except SafetyFault:
            calibration_status = "NOT_CALIBRATED"

    layout: AprilTagBoardLayout | None = None
    if board_layout_path is not None:
        raw_layout = json.loads(Path(board_layout_path).read_text(encoding="utf-8"))
        try:
            layout = AprilTagBoardLayout.from_dict(
                raw_layout.get("board_layout", raw_layout)
            )
        except SafetyFault:
            layout = None

    per_tag_counts: dict[str, int] = {}
    frame_reports: list[dict] = []
    screenshots_saved: list[str] = []
    last_localization = None

    # Preserve any pre-existing records in detections.jsonl (never truncate/corrupt previous runs)
    if detections_jsonl.is_file() and detections_jsonl.stat().st_size > 0:
        for line in detections_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing_rep = json.loads(line)
            frame_reports.append(existing_rep)
            for tid in existing_rep.get(
                "tag_ids", existing_rep.get("detected_tag_ids", [])
            ):
                key = str(int(tid))
                per_tag_counts[key] = per_tag_counts.get(key, 0) + 1

    completion_status = "COMPLETED"
    termination_reason = "finalize_existing_log" if finalize_only else "end_of_stream"
    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 0)
    win_name = "Dobot AprilTag tag36h11 Verification (S=Screenshot, Q=Quit)"
    mvs_device_dict: dict | None = None
    last_grid_observation = None
    preview_windows: set[str] = set()

    if not finalize_only:
        source = CameraSource(config, capture_factory=capture_factory)
        source.open()
        if source.mvs_device_info is not None:
            mvs_device_dict = source.mvs_device_info.to_dict()
        try:
            with detections_jsonl.open("a", encoding="utf-8") as log_fp:
                while True:
                    if limit > 0 and source.frames_read >= limit:
                        termination_reason = "max_frames_reached"
                        break
                    pkt = source.read_frame()
                    if pkt is None:
                        termination_reason = "end_of_stream"
                        break

                    board_loc_status = "NOT_LOCALIZED"
                    prelim_report = analyze_apriltag_frame(
                        pkt.image,
                        timestamp_s=pkt.timestamp_s,
                        frame_index=pkt.frame_index,
                        source_description=pkt.source_description,
                        calibration_status=calibration_status,
                        board_localization_status="NOT_LOCALIZED",
                    )
                    if layout is not None and prelim_report.detected_count >= 4:
                        try:
                            last_localization = localize_board_with_layout(
                                prelim_report.markers, layout
                            )
                            board_loc_status = "LOCALIZED"
                        except SafetyFault:
                            board_loc_status = "NOT_LOCALIZED"

                    report = analyze_apriltag_frame(
                        pkt.image,
                        timestamp_s=pkt.timestamp_s,
                        frame_index=pkt.frame_index,
                        source_description=pkt.source_description,
                        calibration_status=calibration_status,
                        board_localization_status=board_loc_status,
                    )
                    if temp_grid_4x4 and report.detected_count > 0:
                        last_grid_observation = observe_temporary_apriltag_grid(
                            report.markers,
                            tag_size_mm=tag_size_mm,
                            center_spacing_mm=center_spacing_mm,
                        )
                    for m in report.markers:
                        key = str(m.marker_id)
                        per_tag_counts[key] = per_tag_counts.get(key, 0) + 1

                    rep_dict = report.to_dict()
                    frame_reports.append(rep_dict)
                    log_fp.write(json.dumps(rep_dict, allow_nan=False) + "\n")
                    log_fp.flush()

                    overlay = draw_apriltag_overlay(pkt.image, report)
                    tag_str = ", ".join(
                        f"{m.marker_id}@{m.orientation_deg:.0f}deg" for m in report.markers
                    )
                    print(
                        f"[frame {report.frame_index}] res={report.resolution_wh[0]}x{report.resolution_wh[1]} "
                        f"status={report.status} count={report.detected_count} "
                        f"tags=[{tag_str}] cal={report.calibration_status} board={report.board_localization_status}",
                        flush=True,
                    )

                    if save_screenshot is not None and save_screenshot is not False and len(screenshots_saved) == 0:
                        target_shot = (
                            output_dir / f"screenshot_frame_{report.frame_index:04d}.png"
                            if (save_screenshot is True or str(save_screenshot) == "__auto__")
                            else Path(save_screenshot)
                        )
                        saved = save_png_image(target_shot, overlay)
                        screenshots_saved.append(str(saved))

                    if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                        term_reason, key_code = _show_and_poll_preview_window(
                            win_name,
                            overlay,
                            wait_ms=1 if config.source_type != "image" else 50,
                            initialized_windows=preview_windows,
                        )
                        if term_reason is not None:
                            termination_reason = term_reason
                            break
                        if key_code in (ord("s"), ord("S")):
                            snap_file = output_dir / f"screenshot_frame_{report.frame_index:04d}.png"
                            save_png_image(snap_file, overlay)
                            screenshots_saved.append(str(snap_file))
                            print(f"Saved screenshot: {snap_file}", flush=True)
        except KeyboardInterrupt:
            completion_status = "INTERRUPTED"
            termination_reason = "keyboard_interrupt"
        finally:
            source.close()
            if not headless and cv2 is not None and hasattr(cv2, "destroyAllWindows"):
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

    mapper = DualDobotPerceptionMapper()
    any_detected = sum(per_tag_counts.values()) > 0
    readiness = mapper.milestone_readiness_report(
        apriltag_detection_verified=any_detected,
        camera_intrinsics=intrinsics,
        board_localization=last_localization,
    )
    summary = {
        "status": (
            "CAMERA_APRILTAG_VERIFICATION_COMPLETE"
            if completion_status == "COMPLETED"
            else "CAMERA_APRILTAG_VERIFICATION_INTERRUPTED"
        ),
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "marker_family": "tag36h11",
        "opencv_dictionary": "cv2.aruco.DICT_APRILTAG_36h11",
        "source_type": config.source_type,
        "mvs_camera_device": mvs_device_dict,
        "temporary_apriltag_grid_4x4": (
            last_grid_observation.to_dict() if last_grid_observation is not None else None
        ),
        "frames_processed": len(frame_reports),
        "unique_tags_detected": sorted(int(k) for k in per_tag_counts.keys()),
        "per_tag_detection_counts": per_tag_counts,
        "screenshots_saved": screenshots_saved,
        "calibration_status": calibration_status,
        "board_localization_status": (
            "LOCALIZED" if last_localization is not None else "NOT_LOCALIZED"
        ),
        "robot_calibration_status": "NOT_CALIBRATED",
        "milestone_readiness": readiness,
        "detections_jsonl": str(detections_jsonl),
        "frames": frame_reports,
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
    (output_dir / "result.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def load_fixture(path):
    from .planning import Planner, PieceSpec

    data = json.loads(Path(path).read_text())
    if data["purpose"] != "synthetic_test_fixture_not_hardware_calibration":
        raise ValueError("Mock command requires an explicitly synthetic fixture")
    planner = Planner(
        BoardCalibration(**data["board"]),
        {k: PieceSpec(**v) for k, v in data["pieces"].items()},
        data["clearance_m"],
        data["capture_slots"],
    )
    if planner.calibration.provenance != "synthetic_test_fixture":
        raise ValueError("Do not relabel measured calibration as a mock certificate")
    return planner, Limits(**data["limits"])



def _load_height_table(args):
    from .piece_identity import PieceHeightTable

    if getattr(args, "heights_json", None) is not None:
        return PieceHeightTable.from_dict(json.loads(args.heights_json.read_text(encoding="utf-8")))
    if not getattr(args, "tag_height_mm", None):
        raise SafetyFault(
            "Measured piece tag heights are required (--tag-height-mm P=.. N=.. or --heights-json)"
        )
    table = {}
    for item in args.tag_height_mm:
        k, _, v = str(item).partition("=")
        table[k.strip()] = float(v)
    return PieceHeightTable(
        table,
        ruler_verified=bool(args.heights_ruler_verified),
        source="cli_operator_caliper" if args.heights_ruler_verified else "cli_provisional",
    )


def _piece_cam_config(args) -> CameraInputConfig:
    if args.image is not None:
        src_type, in_path = "image", args.image
    elif args.video is not None:
        src_type, in_path = "video", args.video
    elif args.mvs_camera:
        src_type, in_path = "mvs", None
    else:
        raise SafetyFault("Select --mvs-camera, --image or --video")
    return CameraInputConfig(
        source_type=src_type,
        input_path=in_path,
        output_dir=args.output,
        exposure_time_us=args.exposure_us,
        gain_db=args.gain_db,
        mvs_serial_number=args.mvs_serial,
    )


def _run_piece_and_game_command(args) -> None:
    from . import live_sessions as ls
    from . import piece_identity as pid

    cmd = args.command
    if cmd == "print-piece-tag-allocation":
        result = pid.print_allocation_plan()
    elif cmd == "assess-piece-tag-visibility":
        heights = _load_height_table(args)
        intr = CameraIntrinsics.load_file(args.intrinsics)
        reg = json.loads(args.external_anchors.read_text(encoding="utf-8"))
        if "camera_T_board" not in reg:
            raise SafetyFault("External anchor registration lacks a measured camera_T_board")
        sq_mm = float(reg["board_layout"]["square_size_mm"])
        per_size = {}
        args.output.mkdir(parents=True, exist_ok=True)
        for tag_mm in args.tag_size_mm:
            r = pid.assess_piece_tag_visibility(
                intrinsics=intr,
                camera_T_board=reg["camera_T_board"],
                square_size_mm=sq_mm,
                tag_black_border_side_mm=float(tag_mm),
                tag_heights_mm=heights.tag_height_mm_by_type,
                image_size_wh=tuple(intr.resolution_wh),
                min_px_per_cell=args.min_px_per_cell,
                neighbor_piece_radius_mm=args.neighbor_piece_radius_mm,
            )
            per_size[f"{tag_mm:g}"] = {
                "worst_square_by_type": r["worst_square_by_type"],
                "unreadable_count": len(r["unreadable_rows"]),
                "line_of_sight_risk_count": len(r["line_of_sight_risk_rows"]),
                "line_of_sight_risk_rows": r["line_of_sight_risk_rows"],
            }
            (args.output / f"visibility_rows_tag{tag_mm:g}mm.json").write_text(
                json.dumps(r["rows"], indent=1), encoding="utf-8"
            )
        result = {
            "status": "PIECE_TAG_VISIBILITY_MODEL",
            "model_basis": "measured camera_T_board + intrinsics; piece dimensions are operator inputs",
            "heights": heights.to_dict(),
            "square_size_mm": sq_mm,
            "by_tag_size_mm": per_size,
            "caveat": "Model prediction only; confirm with a printed test set at real heights",
            "hardware_commands": 0,
        }
    elif cmd == "discover-piece-identities":
        result = ls.run_discover_piece_identities(
            _piece_cam_config(args),
            external_anchors_path=args.external_anchors,
            intrinsics_path=args.intrinsics,
            expected_placement=pid.parse_expected_placement(args.expected_placement),
            heights=_load_height_table(args),
            output_dir=args.output,
            min_stable_frames=args.min_stable_frames,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    elif cmd == "track-piece-set":
        result = ls.run_track_piece_set(
            _piece_cam_config(args),
            external_anchors_path=args.external_anchors,
            intrinsics_path=args.intrinsics,
            piece_registry=pid.load_bound_piece_registry(args.piece_registry),
            output_dir=args.output,
            min_stable_frames=args.min_stable_frames,
            removed_after_unseen_frames=args.removed_after_unseen_frames,
            max_stationary_drift_mm=args.max_stationary_drift_mm,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    elif cmd == "verify-stockfish":
        result = ls.verify_stockfish(args.stockfish, output_dir=args.output)
    elif cmd == "register-anchors-with-pieces":
        from . import camera_game_live as cgl

        args.external_anchors = None
        result = cgl.run_register_anchors_with_pieces(
            _piece_cam_config(args),
            intrinsics_path=args.intrinsics,
            board_width_mm=args.board_width_mm,
            manifest_path=args.orientation_manifest,
            output_dir=args.output,
            anchor_ids=tuple(args.anchor_ids),
            anchor_tag_size_mm=args.anchor_tag_size_mm,
            n_frames=args.frames,
        )
    elif cmd == "play-camera-chess":
        from . import camera_game_live as cgl

        if args.intrinsics is None:
            raise SafetyFault("--intrinsics is required for the camera chess game")
        if args.heights_from_registration is not None:
            est = json.loads(args.heights_from_registration.read_text(encoding="utf-8"))
            h_mm = float(est["piece_tag_height_estimate"]["estimated_tag_height_mm"])
            heights = pid.PieceHeightTable(
                {t: h_mm for t in "PNBRQK"},
                ruler_verified=False,
                source=f"camera_estimated_common_cube_height:{args.heights_from_registration}",
            )
        else:
            heights = _load_height_table(args)
        result = cgl.run_camera_chess_game(
            _piece_cam_config(args),
            external_anchors_path=args.external_anchors,
            intrinsics_path=args.intrinsics,
            heights=heights,
            manifest_path=args.manifest,
            output_dir=args.output,
            stockfish_path=args.stockfish,
            human_color=args.human_color,
            engine_think_time_s=args.think_time_s,
            engine_skill_level=args.skill_level,
            engine_multipv=args.multipv,
            min_stable_frames=args.min_stable_frames,
            binding_stable_frames=args.binding_stable_frames,
            removed_after_unseen_frames=args.removed_after_unseen_frames,
            headless=args.headless,
            max_frames=args.max_frames,
            demo_copy_dir=args.demo_copy_dir,
            resume_run=args.resume_run,
            video_segment_seconds=(None if args.video_segment_seconds <= 0 else args.video_segment_seconds),
        )
    elif cmd == "measure-witness-tag":
        if args.intrinsics is None:
            raise SafetyFault("--intrinsics is required for witness-tag measurement")
        result = ls.run_measure_witness_tag(
            _piece_cam_config(args),
            external_anchors_path=args.external_anchors,
            intrinsics_path=args.intrinsics,
            witness_tag_id=args.witness_tag_id,
            tag_size_mm=args.tag_size_mm,
            n_frames=args.frames,
            output_dir=args.output,
        )
    elif cmd == "compare-witness-measurements":
        result = ls.compare_witness_measurements(
            json.loads(args.before.read_text(encoding="utf-8")),
            json.loads(args.after.read_text(encoding="utf-8")),
            expected_delta_mm=(
                tuple(args.expected_delta_board_mm)
                if args.expected_delta_board_mm is not None
                else None
            ),
            tolerance_mm=args.tolerance_mm,
            min_frames=args.min_frames,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "result.json").exists():
            raise SafetyFault(f"Refusing to overwrite existing evidence {args.output / 'result.json'}")
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:  # play-human-game
        result = ls.run_human_game(
            _piece_cam_config(args),
            external_anchors_path=args.external_anchors,
            intrinsics_path=args.intrinsics,
            piece_registry=pid.load_bound_piece_registry(args.piece_registry),
            output_dir=args.output,
            stockfish_path=args.stockfish,
            human_color=args.human_color,
            engine_think_time_s=args.think_time_s,
            min_stable_frames=args.min_stable_frames,
            removed_after_unseen_frames=args.removed_after_unseen_frames,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    out_json = args.output / "result.json"
    if cmd in ("print-piece-tag-allocation", "assess-piece-tag-visibility"):
        out_json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str)[:20000])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("mock", "plan", "engine"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--fen", default=STARTING_FEN)
        p.add_argument("--output", type=Path, required=True)
        if name == "engine":
            p.add_argument("--stockfish", required=True)
        else:
            p.add_argument("--moves", nargs="+", default=["e2e4"])
    cal = commands.add_parser("calibrate-board")
    cal.add_argument("--measurements", type=Path, required=True)
    cal.add_argument("--max-error-m", type=float, required=True)
    cal.add_argument("--output", type=Path, required=True)
    enum_cams = commands.add_parser("enumerate-cameras")
    enum_cams.add_argument("--mvs-serial", default=None)
    enum_cams.add_argument("--output", type=Path, required=True)
    cap_cal = commands.add_parser("capture-calibration")
    cap_cal.add_argument("--camera-index", type=int, default=0)
    cap_cal.add_argument("--windows-camera", action="store_true")
    cap_cal.add_argument("--mvs-camera", action="store_true")
    cap_cal.add_argument("--mvs-serial", default="00DA8639425")
    cap_cal.add_argument("--exposure-us", type=float, default=10000.0)
    cap_cal.add_argument("--gain-db", type=float, default=0.0)
    cap_cal.add_argument("--image", "--image-dir", dest="image", type=Path, default=None)
    cap_cal.add_argument("--video", type=Path, default=None)
    cap_cal.add_argument("--width", type=int, default=2592)
    cap_cal.add_argument("--height", type=int, default=1944)
    cap_cal.add_argument("--fps", type=float, default=30.0)
    cap_cal.add_argument("--pattern-cols", type=int, default=7)
    cap_cal.add_argument("--pattern-rows", type=int, default=7)
    cap_cal.add_argument("--square-size-mm", type=float, default=None)
    cap_cal.add_argument("--min-captures", type=int, default=20)
    cap_cal.add_argument("--target-captures", type=int, default=25)
    cap_cal.add_argument("--max-captures", type=int, default=30)
    cap_cal.add_argument("--max-frames", type=int, default=0)
    cap_cal.add_argument("--min-sharpness", type=float, default=20.0)
    cap_cal.add_argument("--min-pose-diversity", type=float, default=8.0)
    cap_cal.add_argument("--headless", action="store_true")
    cap_cal.add_argument("--output", type=Path, required=True)
    cam_cal = commands.add_parser("calibrate-camera")
    cam_cal.add_argument("--observations", type=Path, default=None)
    cam_cal.add_argument("--manifest", type=Path, default=None)
    cam_cal.add_argument("--image-dir", type=Path, default=None)
    cam_cal.add_argument("--square-size-mm", type=float, default=None)
    cam_cal.add_argument("--pattern-cols", type=int, default=7)
    cam_cal.add_argument("--pattern-rows", type=int, default=7)
    cam_cal.add_argument("--camera-id", default="hikrobot_mv_ce050_30uc_00DA8639425")
    cam_cal.add_argument("--min-views", type=int, default=3)
    cam_cal.add_argument("--max-reprojection-error-px", type=float, default=1.5)
    cam_cal.add_argument("--provenance", default="measured_calibrated")
    cam_cal.add_argument("--yaml-output", type=Path, default=None)
    cam_cal.add_argument("--undistort-preview", action="store_true")
    cam_cal.add_argument("--output", type=Path, required=True)
    undist_cmd = commands.add_parser("undistort-camera")
    undist_cmd.add_argument("--intrinsics", type=Path, required=True)
    undist_cmd.add_argument("--image", type=Path, default=None)
    undist_cmd.add_argument("--mvs-camera", action="store_true")
    undist_cmd.add_argument("--mvs-serial", default="00DA8639425")
    undist_cmd.add_argument("--exposure-us", type=float, default=10000.0)
    undist_cmd.add_argument("--gain-db", type=float, default=0.0)
    undist_cmd.add_argument("--alpha", type=float, default=0.0)
    undist_cmd.add_argument("--max-frames", type=int, default=1)
    undist_cmd.add_argument("--headless", action="store_true")
    undist_cmd.add_argument("--output", type=Path, required=True)
    vboard32 = commands.add_parser("verify-apriltag-board")
    vboard32.add_argument("--mvs-camera", action="store_true")
    vboard32.add_argument("--mvs-serial", default="00DA8639425")
    vboard32.add_argument("--exposure-us", type=float, default=10000.0)
    vboard32.add_argument("--gain-db", type=float, default=0.0)
    vboard32.add_argument("--image", type=Path, default=None)
    vboard32.add_argument("--video", type=Path, default=None)
    vboard32.add_argument("--square-size-mm", type=float, required=True)
    vboard32.add_argument("--tag-size-mm", type=float, required=True)
    vboard32.add_argument("--thickness-mm", type=float, default=10.0)
    vboard32.add_argument("--board-layout", type=Path, default=None)
    vboard32.add_argument("--intrinsics", type=Path, default=None)
    vboard32.add_argument("--require-all-32", action="store_true")
    vboard32.add_argument("--min-tags", type=int, default=4)
    vboard32.add_argument("--external-anchor-ids", nargs="+", type=int, default=None)
    vboard32.add_argument("--max-frames", type=int, default=1)
    vboard32.add_argument("--headless", action="store_true")
    vboard32.add_argument("--output", type=Path, required=True)
    reg_anc = commands.add_parser("register-external-anchors")
    reg_anc.add_argument("--mvs-camera", action="store_true")
    reg_anc.add_argument("--mvs-serial", default="00DA8639425")
    reg_anc.add_argument("--exposure-us", type=float, default=10000.0)
    reg_anc.add_argument("--gain-db", type=float, default=0.0)
    reg_anc.add_argument("--image", type=Path, default=None)
    reg_anc.add_argument("--video", type=Path, default=None)
    reg_anc.add_argument("--intrinsics", type=Path, default=None)
    reg_anc.add_argument("--board-layout", type=Path, default=None)
    reg_anc.add_argument("--square-size-mm", type=float, default=34.875)
    reg_anc.add_argument("--tag-size-mm", type=float, default=21.0)
    reg_anc.add_argument("--thickness-mm", type=float, default=0.2)
    reg_anc.add_argument(
        "--anchor-ids", nargs="+", type=int, default=list(DEFAULT_EXTERNAL_ANCHOR_TAG_IDS)
    )
    reg_anc.add_argument("--anchor-tag-size-mm", type=float, default=24.0)
    reg_anc.add_argument("--anchor-height-mm", type=float, default=0.0)
    reg_anc.add_argument("--min-board-tags", type=int, default=16)
    reg_anc.add_argument("--require-all-32", action="store_true")
    reg_anc.add_argument("--max-tag-size-error-mm", type=float, default=4.0)
    reg_anc.add_argument("--max-cross-validation-mm", type=float, default=4.0)
    reg_anc.add_argument("--max-reprojection-px", type=float, default=10.0)
    reg_anc.add_argument("--max-frames", type=int, default=10)
    reg_anc.add_argument("--headless", action="store_true")
    reg_anc.add_argument("--output", type=Path, required=True)
    lplain = commands.add_parser("localize-plain-chessboard")
    lplain.add_argument("--mvs-camera", action="store_true")
    lplain.add_argument("--mvs-serial", default="00DA8639425")
    lplain.add_argument("--exposure-us", type=float, default=10000.0)
    lplain.add_argument("--gain-db", type=float, default=0.0)
    lplain.add_argument("--image", type=Path, default=None)
    lplain.add_argument("--video", type=Path, default=None)
    lplain.add_argument("--intrinsics", type=Path, default=None)
    lplain.add_argument("--board-width-mm", type=float, default=None)
    lplain.add_argument("--a1-corner", default=None)
    lplain.add_argument("--h1-corner", default=None)
    lplain.add_argument("--min-sharpness", type=float, default=10.0)
    lplain.add_argument("--max-frames", type=int, default=30)
    lplain.add_argument(
        "--no-save-raw-frames",
        action="store_true",
        help="Disable saving individual raw PNG frames",
    )
    lplain.add_argument("--headless", action="store_true")
    lplain.add_argument("--output", type=Path, required=True)
    reg_plain = commands.add_parser("register-plain-board-anchors")
    reg_plain.add_argument("--mvs-camera", action="store_true")
    reg_plain.add_argument("--mvs-serial", default="00DA8639425")
    reg_plain.add_argument("--exposure-us", type=float, default=10000.0)
    reg_plain.add_argument("--gain-db", type=float, default=0.0)
    reg_plain.add_argument("--image", type=Path, default=None)
    reg_plain.add_argument("--video", type=Path, default=None)
    reg_plain.add_argument("--intrinsics", type=Path, default=None)
    reg_plain.add_argument("--board-width-mm", type=float, required=True)
    reg_plain.add_argument("--a1-corner", required=True)
    reg_plain.add_argument("--h1-corner", required=True)
    reg_plain.add_argument("--h8-corner", default=None)
    reg_plain.add_argument("--thickness-mm", type=float, default=10.0)
    reg_plain.add_argument(
        "--anchor-ids", nargs="+", type=int, default=list(DEFAULT_EXTERNAL_ANCHOR_TAG_IDS)
    )
    reg_plain.add_argument("--auto-detect-anchors", action="store_true")
    reg_plain.add_argument("--anchor-tag-size-mm", type=float, default=24.0)
    reg_plain.add_argument("--anchor-height-mm", type=float, default=0.0)
    reg_plain.add_argument("--anchor-coords-mm", nargs="*", default=None)
    reg_plain.add_argument("--allow-anchors-inside-board", action="store_true")
    reg_plain.add_argument("--max-tag-size-error-mm", type=float, default=4.0)
    reg_plain.add_argument("--max-cross-validation-mm", type=float, default=4.0)
    reg_plain.add_argument("--max-reprojection-px", type=float, default=10.0)
    reg_plain.add_argument("--max-frames", type=int, default=10)
    reg_plain.add_argument("--headless", action="store_true")
    reg_plain.add_argument("--output", type=Path, required=True)
    prop_target = commands.add_parser("propose-vision-target")
    prop_target.add_argument("--image", type=Path, default=None)
    prop_target.add_argument("--mvs-camera", action="store_true")
    prop_target.add_argument("--mvs-serial", default="00DA8639425")
    prop_target.add_argument("--exposure-us", type=float, default=10000.0)
    prop_target.add_argument("--gain-db", type=float, default=0.0)
    prop_target.add_argument("--intrinsics", type=Path, required=True)
    prop_target.add_argument("--board-to-robot", type=Path, required=True)
    prop_target.add_argument("--square-size-mm", type=float, required=True)
    prop_target.add_argument("--tag-size-mm", type=float, required=True)
    prop_target.add_argument("--thickness-mm", type=float, default=10.0)
    prop_target.add_argument("--board-layout", type=Path, default=None)
    prop_target.add_argument("--external-anchor-ids", nargs="+", type=int, default=None)
    prop_target.add_argument("--target-square", default="e4")
    prop_target.add_argument("--arm-side", choices=("left", "right"), default="left")
    prop_target.add_argument("--hover-z-mm", type=float, default=35.0)
    prop_target.add_argument("--allow-synthetic-fixture", action="store_true")
    prop_target.add_argument("--output", type=Path, required=True)
    track_cmd = commands.add_parser("track-board-and-pieces")
    track_cmd.add_argument("--mvs-camera", action="store_true")
    track_cmd.add_argument("--mvs-serial", default="00DA8639425")
    track_cmd.add_argument("--exposure-us", type=float, default=10000.0)
    track_cmd.add_argument("--gain-db", type=float, default=0.0)
    track_cmd.add_argument("--image", type=Path, default=None)
    track_cmd.add_argument("--video", type=Path, default=None)
    track_cmd.add_argument("--board-width-mm", type=float, default=None)
    track_cmd.add_argument("--square-size-mm", type=float, default=None)
    track_cmd.add_argument("--tag-size-mm", type=float, default=22.0)
    track_cmd.add_argument("--thickness-mm", type=float, default=10.0)
    track_cmd.add_argument("--board-layout", type=Path, default=None)
    track_cmd.add_argument("--piece-registry", type=Path, default=None)
    track_cmd.add_argument("--piece-tag-id", type=int, default=None)
    track_cmd.add_argument("--auto-detect-piece", action="store_true")
    track_cmd.add_argument("--piece-symbol", default="P")
    track_cmd.add_argument("--starting-square", default="e2")
    track_cmd.add_argument("--piece-height-mm", type=float, default=0.0)
    track_cmd.add_argument("--expected-move", default=None)
    track_cmd.add_argument("--max-frame-gap-s", type=float, default=5.0)
    track_cmd.add_argument("--external-anchors", type=Path, default=None)
    track_cmd.add_argument("--external-anchor-ids", nargs="+", type=int, default=None)
    track_cmd.add_argument("--no-anchor-fallback", action="store_true")
    track_cmd.add_argument("--intrinsics", type=Path, default=None)
    track_cmd.add_argument("--min-stable-frames", type=int, default=3)
    track_cmd.add_argument("--max-occlusion-frames", type=int, default=300)
    track_cmd.add_argument("--min-board-tags", type=int, default=4)
    track_cmd.add_argument(
        "--board-mode",
        choices=("auto", "apriltag_32", "plain_external_anchors"),
        default="auto",
    )
    track_cmd.add_argument("--stop-after-move", action="store_true")
    track_cmd.add_argument("--max-frames", type=int, default=1)
    track_cmd.add_argument("--headless", action="store_true")
    track_cmd.add_argument("--output", type=Path, required=True)
    demo_cmd = commands.add_parser("demo-e2-e4")
    demo_cmd.add_argument("--mvs-camera", action="store_true")
    demo_cmd.add_argument("--mvs-serial", default="00DA8639425")
    demo_cmd.add_argument("--exposure-us", type=float, default=10000.0)
    demo_cmd.add_argument("--gain-db", type=float, default=0.0)
    demo_cmd.add_argument("--image", type=Path, default=None)
    demo_cmd.add_argument("--video", type=Path, default=None)
    demo_cmd.add_argument("--intrinsics", type=Path, required=True)
    demo_cmd.add_argument("--external-anchors", type=Path, default=None)
    demo_cmd.add_argument("--board-width-mm", type=float, default=279.0)
    demo_cmd.add_argument("--a1-corner", default="grid_8_0")
    demo_cmd.add_argument("--h1-corner", default="grid_0_0")
    demo_cmd.add_argument("--anchor-tag-size-mm", type=float, default=24.0)
    demo_cmd.add_argument("--anchor-height-mm", type=float, default=0.0)
    demo_cmd.add_argument("--piece-height-mm", type=float, default=0.0)
    demo_cmd.add_argument("--source-square", default="e2")
    demo_cmd.add_argument("--dest-square", default="e4")
    demo_cmd.add_argument("--min-stable-frames", type=int, default=3)
    demo_cmd.add_argument("--max-occlusion-frames", type=int, default=300)
    demo_cmd.add_argument("--max-frame-gap-s", type=float, default=60.0)
    demo_cmd.add_argument("--countdown-s", type=float, default=5.0)
    demo_cmd.add_argument("--confirm-before-countdown", action="store_true")
    demo_cmd.add_argument("--post-verify-hold-s", type=float, default=2.5)
    demo_cmd.add_argument("--timeout-s", type=float, default=120.0)
    demo_cmd.add_argument("--headless", action="store_true")
    demo_cmd.add_argument("--output", type=Path, default=None)
    sim_wf = commands.add_parser("simulate-chess-workflow")
    sim_wf.add_argument("--square-size-mm", type=float, default=34.875)
    sim_wf.add_argument("--tag-size-mm", type=float, default=22.0)
    sim_wf.add_argument("--stockfish", type=Path, default=None)
    sim_wf.add_argument("--output", type=Path, required=True)
    plan_move_dr = commands.add_parser("plan-dobot-move-dry-run")
    plan_move_dr.add_argument("--image", type=Path, required=True)
    plan_move_dr.add_argument("--intrinsics", type=Path, required=True)
    plan_move_dr.add_argument("--board-to-robot", type=Path, required=True)
    plan_move_dr.add_argument("--square-size-mm", type=float, default=34.875)
    plan_move_dr.add_argument("--tag-size-mm", type=float, default=22.0)
    plan_move_dr.add_argument("--thickness-mm", type=float, default=10.0)
    plan_move_dr.add_argument("--board-layout", type=Path, default=None)
    plan_move_dr.add_argument("--external-anchor-ids", nargs="+", type=int, default=None)
    plan_move_dr.add_argument("--from-square", default="e2")
    plan_move_dr.add_argument("--to-square", default="e4")
    plan_move_dr.add_argument("--piece-symbol", default="P")
    plan_move_dr.add_argument("--arm-side", choices=("left", "right"), default="left")
    plan_move_dr.add_argument("--is-capture", action="store_true")
    plan_move_dr.add_argument("--hover-z-mm", type=float, default=45.0)
    plan_move_dr.add_argument("--grasp-z-mm", type=float, default=12.0)
    plan_move_dr.add_argument("--checklist", type=Path, default=None)
    plan_move_dr.add_argument("--allow-synthetic-fixture", action="store_true")
    plan_move_dr.add_argument("--output", type=Path, required=True)
    insp_cal = commands.add_parser("inspect-calibration")
    insp_cal.add_argument("--intrinsics", type=Path, default=None)
    insp_cal.add_argument("--board-to-robot", type=Path, default=None)
    insp_cal.add_argument("--arm-side", choices=("left", "right"), default="left")
    insp_cal.add_argument("--allow-synthetic-fixture", action="store_true")
    insp_cal.add_argument("--output", type=Path, required=True)
    vcam = commands.add_parser("verify-camera")
    vcam.add_argument("--camera-index", type=int, default=0)
    vcam.add_argument("--windows-camera", action="store_true")
    vcam.add_argument("--mvs-camera", action="store_true")
    vcam.add_argument("--mvs-serial", default=None)
    vcam.add_argument("--exposure-us", type=float, default=10000.0)
    vcam.add_argument("--gain-db", type=float, default=0.0)
    vcam.add_argument("--temp-grid-4x4", action="store_true")
    vcam.add_argument("--tag-size-mm", type=float, default=None)
    vcam.add_argument("--center-spacing-mm", type=float, default=None)
    vcam.add_argument("--image", "--image-path", dest="image", type=Path, default=None)
    vcam.add_argument("--video", type=Path, default=None)
    vcam.add_argument("--width", type=int, default=640)
    vcam.add_argument("--height", type=int, default=480)
    vcam.add_argument("--fps", type=float, default=30.0)
    vcam.add_argument("--backend", default="auto")
    vcam.add_argument("--max-frames", type=int, default=0)
    vcam.add_argument("--headless", action="store_true")
    vcam.add_argument("--record-frames", action="store_true")
    vcam.add_argument(
        "--save-screenshot",
        nargs="?",
        const=Path("__auto__"),
        default=None,
        type=Path,
    )
    vcam.add_argument("--intrinsics", type=Path, default=None)
    vcam.add_argument("--board-layout", type=Path, default=None)
    vcam.add_argument(
        "--finalize-only",
        action="store_true",
        help="Finalize result.json from an existing detections.jsonl without opening a camera",
    )
    vcam.add_argument("--output", "--output-dir", dest="output", type=Path, required=True)
    ports = commands.add_parser("discover-ports")
    ports.add_argument("--dev-root", type=Path, default=Path("/dev"))
    ports.add_argument("--sys-tty-root", type=Path, default=Path("/sys/class/tty"))
    ports.add_argument("--before-snapshot", type=Path, default=None)
    ports.add_argument("--output", type=Path, required=True)
    disc_dobots = commands.add_parser("discover-dobots")
    disc_dobots.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Optional serial device snapshot JSON for offline testing",
    )
    disc_dobots.add_argument("--strict", action="store_true")
    disc_dobots.add_argument("--output", type=Path, required=True)
    ro_dobots = commands.add_parser("check-dobots-readonly")
    ro_dobots.add_argument(
        "--mock",
        action="store_true",
        help="Run read-only connection check against dual MockDobotSerial streams",
    )
    ro_dobots.add_argument("--output", type=Path, required=True)
    com5_ro = commands.add_parser(
        "commission-com5-readonly", aliases=["commission-arm-readonly"]
    )
    com5_ro.add_argument(
        "--mock",
        action="store_true",
        help="Run single-arm commissioning check against MockDobotSerial",
    )
    com5_ro.add_argument(
        "--arm-side",
        choices=("left", "right"),
        default="left",
        help="Physical arm under test; --expected-serial must equal that arm's canonical USB serial",
    )
    com5_ro.add_argument(
        "--port",
        default=None,
        help="COM port (default COM5 for left; REQUIRED for right, from discover-dobots)",
    )
    com5_ro.add_argument(
        "--expected-serial",
        default=None,
        help="Defaults to the canonical USB serial for --arm-side",
    )
    com5_ro.add_argument("--min-safe-z", type=float, default=5.0)
    com5_ro.add_argument("--output", type=Path, required=True)
    com5_clear = commands.add_parser("clear-com5-alarms", aliases=["clear-arm-alarms"])
    com5_clear.add_argument("--arm-side", choices=("left", "right"), default="left",
                            help="left = Black/COM5 (default), right = White/COM6")
    com5_clear.add_argument("--port", default=None, help="Default: COM5 for left, COM6 for right")
    com5_clear.add_argument("--expected-serial", default=None,
                            help="Default: the canonical USB serial of --arm-side")
    com5_clear.add_argument("--min-safe-z", type=float, default=5.0)
    com5_clear.add_argument("--confirm-repositioned", action="store_true")
    com5_clear.add_argument("--mock", action="store_true")
    com5_clear.add_argument("--output", type=Path, required=True)
    com5_step = commands.add_parser("supervised-com5-step", aliases=["supervised-arm-step"])
    com5_step.add_argument("--arm-side", choices=("left", "right"), default="left",
                           help="left = Black/COM5 (default), right = White/COM6")
    com5_step.add_argument("--port", default=None, help="Default: COM5 for left, COM6 for right")
    com5_step.add_argument("--expected-serial", default=None,
                           help="Default: the canonical USB serial of --arm-side")
    com5_step.add_argument("--dx", type=float, default=0.0)
    com5_step.add_argument("--dy", type=float, default=0.0)
    com5_step.add_argument("--dz", type=float, default=5.0)
    com5_step.add_argument("--speed", type=float, default=15.0)
    com5_step.add_argument("--accel", type=float, default=15.0)
    com5_step.add_argument("--min-safe-z", type=float, default=5.0)
    com5_step.add_argument("--vertical-lift-only", action="store_true",
                           help="Pure upward +Z MOVL in the controller frame (dx=dy=0, 0<dz<=10); "
                                "waives only tool-bias / radial / start-Z blockers")
    com5_step.add_argument("--execute", action="store_true")
    com5_step.add_argument("--confirm-go", default="")
    com5_step.add_argument("--operator-present", action="store_true")
    com5_step.add_argument("--workspace-clear", action="store_true")
    com5_step.add_argument("--approved-plan", type=Path, default=None)
    com5_step.add_argument("--mock", action="store_true")
    com5_step.add_argument("--output", type=Path, required=True)
    reg_cal = commands.add_parser("register-board-calibration")
    reg_cal.add_argument("--points-json", type=Path, required=True)
    reg_cal.add_argument("--apriltag-result", type=Path, default=None)
    reg_cal.add_argument("--arm-side", choices=("left", "right"), default="left")
    reg_cal.add_argument("--max-error-m", type=float, default=0.002)
    reg_cal.add_argument("--provenance", default="measured_calibrated")
    reg_cal.add_argument("--output", type=Path, required=True)
    est_static = commands.add_parser("estimate-static-tag-calibration")
    est_static.add_argument("--input-json", type=Path, required=True)
    est_static.add_argument("--output", type=Path, default=None)
    cal_witness = commands.add_parser("calibrate-arm-witness")
    cal_witness.add_argument("--input-json", type=Path, required=True)
    cal_witness.add_argument("--output", type=Path, default=None)
    checklist_cmd = commands.add_parser("commissioning-checklist")
    checklist_cmd.add_argument(
        "--checklist",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "config"
        / "dobot_commissioning_checklist.json",
    )
    checklist_cmd.add_argument("--output", type=Path, required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--config", type=Path, required=True)
    preflight.add_argument(
        "--mode", choices=("dry_run", "hardware"), default="dry_run"
    )
    preflight.add_argument("--dev-root", type=Path, default=Path("/dev"))
    preflight.add_argument(
        "--sys-tty-root", type=Path, default=Path("/sys/class/tty")
    )
    preflight.add_argument("--wheel", type=Path, default=None)
    preflight.add_argument("--stockfish", type=Path, default=None)
    preflight.add_argument(
        "--no-dry-run-motion",
        action="store_true",
        help="Stop after passive telemetry even in dry_run mode",
    )
    preflight.add_argument("--output", type=Path, required=True)
    dobot = commands.add_parser("dobot-dry-run")
    dobot.add_argument("--config", type=Path, required=True)
    dobot.add_argument("--fen", default=STARTING_FEN)
    dobot.add_argument("--moves", nargs="*", default=None)
    dobot.add_argument("--stockfish", type=Path, default=None)
    dobot.add_argument("--turns", type=int, default=1)
    dobot.add_argument("--output", type=Path, required=True)
    dual_dobot = commands.add_parser("dobot-dual-dry-run")
    dual_dobot.add_argument("--fen", default=STARTING_FEN)
    dual_dobot.add_argument("--moves", nargs="*", default=None)
    dual_dobot.add_argument("--stockfish", type=Path, default=None)
    dual_dobot.add_argument("--turns", type=int, default=1)
    dual_dobot.add_argument("--output", type=Path, required=True)
    # --- Piece identity, staged tracking, Stockfish, camera-only game (perception only) ---
    def _add_cam_args(sp):
        sp.add_argument("--mvs-camera", action="store_true")
        sp.add_argument("--mvs-serial", default="00DA8639425")
        sp.add_argument("--exposure-us", type=float, default=10000.0)
        sp.add_argument("--gain-db", type=float, default=0.0)
        sp.add_argument("--image", type=Path, default=None)
        sp.add_argument("--video", type=Path, default=None)
        sp.add_argument("--intrinsics", type=Path, default=None)
        sp.add_argument("--external-anchors", type=Path, required=True)
        sp.add_argument("--max-frames", type=int, default=0)
        sp.add_argument("--headless", action="store_true")
        sp.add_argument("--output", type=Path, required=True)

    def _add_height_args(sp):
        sp.add_argument("--heights-json", type=Path, default=None,
                        help="JSON {tag_height_mm_by_type: {P: mm, ...}, ruler_verified, source}")
        sp.add_argument("--tag-height-mm", nargs="*", default=None,
                        help="Per-type caliper heights, e.g. P=45.0 N=52.5")
        sp.add_argument("--heights-ruler-verified", action="store_true")

    alloc = commands.add_parser("print-piece-tag-allocation")
    alloc.add_argument("--output", type=Path, required=True)
    vis = commands.add_parser("assess-piece-tag-visibility")
    vis.add_argument("--intrinsics", type=Path, required=True)
    vis.add_argument("--external-anchors", type=Path, required=True)
    vis.add_argument("--tag-size-mm", type=float, nargs="+", required=True,
                     help="Candidate black-border tag side length(s) in mm")
    vis.add_argument("--min-px-per-cell", type=float, default=4.0)
    vis.add_argument("--neighbor-piece-radius-mm", type=float, default=14.0)
    _add_height_args(vis)
    vis.add_argument("--output", type=Path, required=True)
    disc_p = commands.add_parser("discover-piece-identities")
    _add_cam_args(disc_p)
    _add_height_args(disc_p)
    disc_p.add_argument("--expected-placement", default=STARTING_FEN,
                        help="FEN or placement (subsets allowed), e.g. 8/3pp3/8/8/8/8/3PP3/8")
    disc_p.add_argument("--min-stable-frames", type=int, default=10)
    tps = commands.add_parser("track-piece-set")
    _add_cam_args(tps)
    tps.add_argument("--piece-registry", type=Path, required=True)
    tps.add_argument("--min-stable-frames", type=int, default=3)
    tps.add_argument("--removed-after-unseen-frames", type=int, default=15)
    tps.add_argument("--max-stationary-drift-mm", type=float, default=6.0)
    vsf = commands.add_parser("verify-stockfish")
    vsf.add_argument("--stockfish", type=Path, default=None)
    vsf.add_argument("--output", type=Path, required=True)
    phg = commands.add_parser("play-human-game")
    _add_cam_args(phg)
    phg.add_argument("--piece-registry", type=Path, required=True)
    phg.add_argument("--stockfish", type=Path, default=None)
    phg.add_argument("--human-color", choices=("white", "black", "both"), default="white")
    phg.add_argument("--think-time-s", type=float, default=0.5)
    phg.add_argument("--min-stable-frames", type=int, default=3)
    phg.add_argument("--removed-after-unseen-frames", type=int, default=15)
    mwt = commands.add_parser("measure-witness-tag")
    _add_cam_args(mwt)
    mwt.add_argument("--witness-tag-id", type=int, required=True)
    mwt.add_argument("--tag-size-mm", type=float, required=True,
                     help="Caliper-measured black-border side of the witness tag")
    mwt.add_argument("--frames", type=int, default=30)
    cwm = commands.add_parser("compare-witness-measurements")
    cwm.add_argument("--before", type=Path, required=True)
    cwm.add_argument("--after", type=Path, required=True)
    cwm.add_argument("--expected-delta-board-mm", type=float, nargs=3, default=None)
    cwm.add_argument("--tolerance-mm", type=float, default=1.0)
    cwm.add_argument("--min-frames", type=int, default=10)
    cwm.add_argument("--output", type=Path, required=True)
    rawp = commands.add_parser("register-anchors-with-pieces")
    rawp.add_argument("--mvs-camera", action="store_true")
    rawp.add_argument("--mvs-serial", default="00DA8639425")
    rawp.add_argument("--exposure-us", type=float, default=10000.0)
    rawp.add_argument("--gain-db", type=float, default=0.0)
    rawp.add_argument("--image", type=Path, default=None)
    rawp.add_argument("--video", type=Path, default=None)
    rawp.add_argument("--intrinsics", type=Path, required=True)
    rawp.add_argument("--board-width-mm", type=float, required=True)
    rawp.add_argument("--orientation-manifest", type=Path, required=True,
                      help="Printed piece-tag manifest; decides the 0/180 deg board orientation")
    rawp.add_argument("--anchor-ids", nargs="+", type=int, default=[40, 41, 42, 43])
    rawp.add_argument("--anchor-tag-size-mm", type=float, default=24.0)
    rawp.add_argument("--frames", type=int, default=10)
    rawp.add_argument("--output", type=Path, required=True)
    pcc = commands.add_parser("play-camera-chess")
    _add_cam_args(pcc)
    _add_height_args(pcc)
    pcc.add_argument("--heights-from-registration", type=Path, default=None,
                     help="register-anchors-with-pieces result.json: use its camera-estimated common tag height")
    pcc.add_argument("--manifest", type=Path, default=None,
                     help="Printed piece-tag manifest (independent cross-check; mismatch blocks the game)")
    pcc.add_argument("--stockfish", type=Path, default=None)
    pcc.add_argument("--human-color", choices=("white", "black", "both"), default="white")
    pcc.add_argument("--think-time-s", type=float, default=0.5)
    pcc.add_argument("--skill-level", type=int, default=None, help="Stockfish Skill Level 0..20")
    pcc.add_argument("--multipv", type=int, default=3)
    pcc.add_argument("--min-stable-frames", type=int, default=3)
    pcc.add_argument("--binding-stable-frames", type=int, default=5)
    pcc.add_argument("--removed-after-unseen-frames", type=int, default=15)
    pcc.add_argument("--demo-copy-dir", type=Path, default=None)
    pcc.add_argument("--resume-run", type=Path, default=None,
                     help="Continue a saved play-camera-chess run (its piece registry + verified moves)")
    pcc.add_argument("--video-segment-seconds", type=float, default=60.0,
                     help="Rotate crash-safe video segments every N s of video (0 = legacy single MP4)")
    # --- Dual-Dobot autonomous game (dry-run backend; hardware backend fails closed) ---
    dg = commands.add_parser("dual-dobot-game", help="Two Stockfish players, two Dobot arms (dry-run by default)")
    dg.add_argument("--mode", choices=("dry-run", "hardware"), default="dry-run")
    dg.add_argument("--output", type=Path, required=True)
    dg.add_argument("--stockfish", type=Path, default=None)
    dg.add_argument("--mock-engines", action="store_true",
                    help="Seeded random legal-move players instead of Stockfish (tests / no engine)")
    dg.add_argument("--seed", type=int, default=0)
    dg.add_argument("--max-plies", type=int, default=200)
    dg.add_argument("--fen", default=STARTING_FEN)
    dg.add_argument("--white-think-time-s", type=float, default=0.2)
    dg.add_argument("--black-think-time-s", type=float, default=0.2)
    dg.add_argument("--white-skill-level", type=int, default=None)
    dg.add_argument("--black-skill-level", type=int, default=None)
    dg.add_argument("--hardware-config", type=Path, default=None)
    dg.add_argument("--operator-token", default=None)
    dr = commands.add_parser("dual-dobot-readiness", help="List missing calibration/commissioning (no port opened)")
    dr.add_argument("--hardware-config", type=Path, default=None)
    dr.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command in ("estimate-static-tag-calibration", "calibrate-arm-witness"):
        payload = json.loads(args.input_json.read_text(encoding="utf-8"))
        if args.command == "estimate-static-tag-calibration":
            result = estimate_static_arm_calibration_from_tags(**payload)
        else:
            result = calibrate_arm_from_witness_correspondences(**payload)
        if args.output is not None:
            if args.output.suffix.lower() == ".json":
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / "result.json").write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
        print(json.dumps(result, indent=2))
        return
    if args.command in ("dual-dobot-game", "dual-dobot-readiness"):
        _run_dual_game_command(args)
        return
    if args.command in (
        "print-piece-tag-allocation",
        "assess-piece-tag-visibility",
        "discover-piece-identities",
        "track-piece-set",
        "verify-stockfish",
        "play-human-game",
        "measure-witness-tag",
        "compare-witness-measurements",
        "register-anchors-with-pieces",
        "play-camera-chess",
    ):
        _run_piece_and_game_command(args)
        return
    if args.command == "preflight":
        from .commissioning import run_commissioning_preflight

        result = run_commissioning_preflight(
            args.config,
            mode=args.mode,
            output_dir=args.output,
            authorize_dry_run_motion=not args.no_dry_run_motion,
            dev_root=args.dev_root,
            sys_tty_root=args.sys_tty_root,
            wheel_path=args.wheel,
            stockfish_path=args.stockfish,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "capture-calibration":
        if args.image is not None:
            src_type = "image"
            in_path = args.image
        elif args.video is not None:
            src_type = "video"
            in_path = args.video
        elif args.mvs_camera:
            src_type = "mvs"
            in_path = None
        elif args.windows_camera:
            src_type = "windows_webcam"
            in_path = None
        else:
            src_type = "webcam"
            in_path = None
        cam_cfg = CameraInputConfig(
            source_type=src_type,
            camera_index=args.camera_index,
            input_path=in_path,
            width=args.width,
            height=args.height,
            fps=args.fps,
            output_dir=args.output,
            exposure_time_us=args.exposure_us,
            gain_db=args.gain_db,
            mvs_serial_number=args.mvs_serial,
        )
        result = run_chessboard_calibration_capture(
            cam_cfg,
            output_dir=args.output,
            pattern_size_wh=(args.pattern_cols, args.pattern_rows),
            square_size_mm=args.square_size_mm,
            min_captures=args.min_captures,
            target_captures=args.target_captures,
            max_captures=args.max_captures,
            max_total_frames=args.max_frames,
            headless=args.headless,
            min_sharpness_laplacian_var=args.min_sharpness,
            min_pose_diversity_score=args.min_pose_diversity,
        )
        (args.output / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return
    def _camera_config_from_stream_args() -> CameraInputConfig:
        if args.image is not None:
            src_type, in_path = "image", args.image
        elif getattr(args, "video", None) is not None:
            src_type, in_path = "video", args.video
        elif args.mvs_camera:
            src_type, in_path = "mvs", None
        else:
            src_type, in_path = "webcam", None
        return CameraInputConfig(
            source_type=src_type,
            input_path=in_path,
            output_dir=args.output,
            exposure_time_us=args.exposure_us,
            gain_db=args.gain_db,
            mvs_serial_number=args.mvs_serial,
        )

    def _load_tag_to_square(board_layout_path: Path | None) -> dict[int, str] | None:
        if board_layout_path is None:
            return None
        raw_bl = json.loads(board_layout_path.read_text(encoding="utf-8"))
        if "tag_to_square" not in raw_bl:
            return None
        return {int(k): str(v) for k, v in raw_bl["tag_to_square"].items()}

    if args.command == "verify-apriltag-board":
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=_load_tag_to_square(args.board_layout),
            external_anchor_tag_ids=frozenset(args.external_anchor_ids or ()),
        )
        result = run_apriltag_32_board_verification(
            _camera_config_from_stream_args(),
            layout=layout_32,
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            require_all_32=args.require_all_32,
            min_detected_board_tags=args.min_tags,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "register-external-anchors":
        b_layout = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=_load_tag_to_square(args.board_layout),
            external_anchor_tag_ids=frozenset(int(x) for x in args.anchor_ids),
        )
        a_layout = ExternalAnchorLayout(
            anchor_tag_ids=tuple(int(x) for x in args.anchor_ids),
            tag_size_mm=args.anchor_tag_size_mm,
            anchor_height_mm=args.anchor_height_mm,
        )
        result = run_register_external_anchors(
            _camera_config_from_stream_args(),
            board_layout=b_layout,
            anchor_layout=a_layout,
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            min_detected_board_tags=args.min_board_tags,
            require_all_32_board_tags=args.require_all_32,
            max_tag_size_error_mm=args.max_tag_size_error_mm,
            max_cross_validation_mm=args.max_cross_validation_mm,
            max_reprojection_px=args.max_reprojection_px,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "localize-plain-chessboard":
        result = run_plain_chessboard_localization(
            _camera_config_from_stream_args(),
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            save_raw_frames=not args.no_save_raw_frames,
            board_width_mm=args.board_width_mm,
            a1_grid_corner=args.a1_corner,
            h1_grid_corner=args.h1_corner,
            min_sharpness_laplacian_var=args.min_sharpness,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "register-plain-board-anchors":
        a_layout = ExternalAnchorLayout(
            anchor_tag_ids=tuple(int(x) for x in args.anchor_ids),
            tag_size_mm=args.anchor_tag_size_mm,
            anchor_height_mm=args.anchor_height_mm,
        )
        meas_coords = _parse_measured_anchor_coords_mm(args.anchor_coords_mm)
        result = run_register_plain_board_anchors(
            _camera_config_from_stream_args(),
            board_width_mm=args.board_width_mm,
            a1_grid_corner=args.a1_corner,
            h1_grid_corner=args.h1_corner,
            anchor_layout=a_layout,
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            thickness_mm=args.thickness_mm,
            h8_grid_corner=args.h8_corner,
            measured_anchor_coords_mm=meas_coords,
            require_anchors_outside_board=not args.allow_anchors_inside_board,
            max_tag_size_error_mm=args.max_tag_size_error_mm,
            max_cross_validation_mm=args.max_cross_validation_mm,
            max_reprojection_px=args.max_reprojection_px,
            auto_detect_anchors=args.auto_detect_anchors,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "track-board-and-pieces":
        if args.auto_detect_piece and (
            args.piece_registry is not None or args.piece_tag_id is not None
        ):
            raise SafetyFault(
                "Pass --auto-detect-piece without --piece-registry or --piece-tag-id"
            )
        if args.piece_registry is not None and args.piece_tag_id is not None:
            raise SafetyFault("Pass either --piece-registry or --piece-tag-id, not both")
        p_reg = None
        if args.piece_registry is not None:
            p_reg = AprilTag32PieceRegistry.from_dict(
                json.loads(args.piece_registry.read_text(encoding="utf-8"))
            )
        elif args.piece_tag_id is not None:
            p_reg = AprilTag32PieceRegistry.single_piece(
                tag_id=args.piece_tag_id,
                piece_symbol=args.piece_symbol,
                starting_square=args.starting_square,
                tag_height_mm=args.piece_height_mm,
            )
        ext_reg = (
            ExternalAnchorRegistration.load_file(args.external_anchors)
            if args.external_anchors is not None
            else None
        )
        ext_ids = tuple(int(x) for x in (args.external_anchor_ids or ()))
        cli_sq_mm: float | None = None
        if args.board_width_mm is not None:
            cli_sq_mm = float(args.board_width_mm) / 8.0
        elif args.square_size_mm is not None:
            cli_sq_mm = float(args.square_size_mm)

        if ext_reg is not None and cli_sq_mm is not None:
            reg_sq_mm = ext_reg.board_layout.square_size_mm
            if reg_sq_mm is not None and abs(cli_sq_mm - float(reg_sq_mm)) > 0.5:
                raise SafetyFault(
                    f"Board square size {cli_sq_mm:.4f} mm conflicts with "
                    f"external anchor registration square size {float(reg_sq_mm):.4f} mm"
                )

        if args.board_width_mm is not None:
            resolved_sq_mm = float(args.board_width_mm) / 8.0
            resolved_th_mm = args.thickness_mm
            resolved_tg_mm = min(float(args.tag_size_mm), resolved_sq_mm)
        elif args.square_size_mm is not None:
            resolved_sq_mm = float(args.square_size_mm)
            resolved_th_mm = args.thickness_mm
            resolved_tg_mm = args.tag_size_mm
        elif ext_reg is not None:
            resolved_sq_mm = float(ext_reg.board_layout.square_size_mm or 34.875)
            resolved_th_mm = float(ext_reg.board_layout.thickness_mm)
            resolved_tg_mm = float(ext_reg.board_layout.tag_size_mm)
        else:
            resolved_sq_mm = 34.875
            resolved_th_mm = args.thickness_mm
            resolved_tg_mm = args.tag_size_mm
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=resolved_sq_mm,
            tag_size_mm=resolved_tg_mm,
            thickness_mm=resolved_th_mm,
            tag_to_square=_load_tag_to_square(args.board_layout),
            external_anchor_tag_ids=frozenset(ext_ids),
        )
        result = run_apriltag_board_and_piece_tracking(
            _camera_config_from_stream_args(),
            layout=layout_32,
            piece_registry=p_reg,
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            min_stable_frames=args.min_stable_frames,
            max_occlusion_frames=args.max_occlusion_frames,
            min_board_tags_during_play=args.min_board_tags,
            external_anchor_ids=ext_ids,
            external_anchor_registration=ext_reg,
            use_anchor_fallback=not args.no_anchor_fallback,
            board_localization_mode=args.board_mode,
            stop_after_move=args.stop_after_move,
            max_frame_gap_s=args.max_frame_gap_s,
            auto_detect_single_piece=args.auto_detect_piece,
            auto_piece_symbol=args.piece_symbol,
            auto_starting_square=args.starting_square,
            auto_piece_height_mm=args.piece_height_mm,
            expected_move=args.expected_move,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "demo-e2-e4":
        demo_out = (
            args.output
            if args.output is not None
            else Path(".runtime") / f"live_e2_e4_demo_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        args.output = demo_out
        ext_reg = (
            ExternalAnchorRegistration.load_file(args.external_anchors)
            if args.external_anchors is not None
            else None
        )
        result = run_guided_e2_e4_demo(
            _camera_config_from_stream_args(),
            output_dir=demo_out,
            intrinsics_path=args.intrinsics,
            board_width_mm=args.board_width_mm,
            a1_grid_corner=args.a1_corner,
            h1_grid_corner=args.h1_corner,
            anchor_tag_size_mm=args.anchor_tag_size_mm,
            anchor_height_mm=args.anchor_height_mm,
            piece_height_mm=args.piece_height_mm,
            external_anchor_registration=ext_reg,
            auto_detect_anchors=(ext_reg is None),
            source_square=args.source_square,
            dest_square=args.dest_square,
            min_stable_frames=args.min_stable_frames,
            max_occlusion_frames=args.max_occlusion_frames,
            max_frame_gap_s=args.max_frame_gap_s,
            countdown_s=args.countdown_s,
            confirm_before_countdown=args.confirm_before_countdown,
            post_verify_hold_s=args.post_verify_hold_s,
            timeout_s=args.timeout_s,
            headless=args.headless,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "verify-camera":
        if args.image is not None:
            src_type = "image"
            in_path = args.image
        elif args.video is not None:
            src_type = "video"
            in_path = args.video
        elif args.mvs_camera:
            src_type = "mvs"
            in_path = None
        elif args.windows_camera:
            src_type = "windows_webcam"
            in_path = None
        else:
            src_type = "webcam"
            in_path = None
        cam_cfg = CameraInputConfig(
            source_type=src_type,
            camera_index=args.camera_index,
            input_path=in_path,
            width=args.width,
            height=args.height,
            fps=args.fps,
            backend=args.backend,
            output_dir=args.output,
            record_frames=args.record_frames,
            exposure_time_us=args.exposure_us,
            gain_db=args.gain_db,
            mvs_serial_number=args.mvs_serial,
        )
        save_scr = (
            True
            if args.save_screenshot == Path("__auto__")
            else args.save_screenshot
        )
        result = run_camera_verification(
            cam_cfg,
            output_dir=args.output,
            headless=args.headless,
            max_frames=args.max_frames,
            save_screenshot=save_scr,
            intrinsics_path=args.intrinsics,
            board_layout_path=args.board_layout,
            finalize_only=args.finalize_only,
            temp_grid_4x4=args.temp_grid_4x4,
            tag_size_mm=args.tag_size_mm,
            center_spacing_mm=args.center_spacing_mm,
        )
        print(json.dumps(result, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "enumerate-cameras":
        result = enumerate_mvs_cameras(serial_number=args.mvs_serial)
    elif args.command == "calibrate-camera":
        if args.observations is not None:
            raw_obs = json.loads(args.observations.read_text(encoding="utf-8"))
            intr = calibrate_camera_intrinsics(
                raw_obs.get("object_points_list", []),
                raw_obs.get("image_points_list", []),
                tuple(raw_obs.get("resolution_wh", (0, 0))),
                camera_id=str(raw_obs.get("camera_id", args.camera_id)),
                max_reprojection_error_px=args.max_reprojection_error_px,
                provenance=str(raw_obs.get("provenance", args.provenance)),
            )
            intr.save_json(args.output / "camera_intrinsics.json")
            intr.save_yaml(
                args.yaml_output
                if args.yaml_output is not None
                else (args.output / "camera_intrinsics.yaml")
            )
            result = intr.to_dict()
            result["hardware_commands"] = 0
        else:
            if args.square_size_mm is None:
                raise SafetyFault(
                    "NOT CALIBRATED: --square-size-mm is required when calibrating from chessboard images or manifest"
                )
            if args.manifest is None and args.image_dir is None:
                raise SafetyFault(
                    "NOT CALIBRATED: provide --manifest, --image-dir, or --observations to calibrate-camera"
                )
            result = calibrate_chessboard_dataset(
                square_size_mm=args.square_size_mm,
                pattern_size_wh=(args.pattern_cols, args.pattern_rows),
                capture_manifest_path=args.manifest,
                image_dir=args.image_dir,
                camera_id=args.camera_id,
                min_views=args.min_views,
                max_reprojection_error_px=args.max_reprojection_error_px,
                provenance=args.provenance,
                output_json_path=args.output / "camera_intrinsics.json",
                output_yaml_path=(
                    args.yaml_output
                    if args.yaml_output is not None
                    else (args.output / "camera_intrinsics.yaml")
                ),
                undistort_preview_path=(
                    args.output / "undistorted_preview.png"
                    if args.undistort_preview
                    else None
                ),
            )
    elif args.command == "undistort-camera":
        proc = CameraUndistortionProcessor.from_file(args.intrinsics, alpha=args.alpha)
        if args.image is not None:
            raw_img = load_image_file(args.image)
            undist_img = proc.undistort_frame(raw_img)
            comp_img = proc.render_comparison_preview(raw_img)
            u_path = save_png_image(args.output / "undistorted_frame.png", undist_img)
            c_path = save_png_image(args.output / "undistorted_comparison.png", comp_img)
            result = {
                "status": "UNDISTORTION_COMPLETE",
                "camera_id": proc.intrinsics.camera_id,
                "resolution_wh": list(proc.intrinsics.resolution_wh),
                "optimal_new_camera_matrix_K": proc.optimal_new_camera_matrix_K.tolist(),
                "maps_computed_count": proc.maps_computed_count,
                "cache_hit_count": proc.cache_hit_count,
                "undistorted_frame_path": str(u_path),
                "comparison_preview_path": str(c_path),
                "hardware_commands": 0,
            }
        else:
            src_type = "mvs" if args.mvs_camera else "webcam"
            cam_cfg = CameraInputConfig(
                source_type=src_type,
                width=proc.intrinsics.resolution_wh[0],
                height=proc.intrinsics.resolution_wh[1],
                exposure_time_us=args.exposure_us,
                gain_db=args.gain_db,
                mvs_serial_number=args.mvs_serial,
            )
            with CameraSource(cam_cfg) as src:
                pkt = src.read_frame()
                if pkt is None:
                    raise SafetyFault("No frame received from camera for undistortion")
                undist_img = proc.undistort_frame(pkt.image)
                comp_img = proc.render_comparison_preview(pkt.image)
                u_path = save_png_image(args.output / "undistorted_frame.png", undist_img)
                c_path = save_png_image(args.output / "undistorted_comparison.png", comp_img)
            result = {
                "status": "UNDISTORTION_COMPLETE",
                "camera_id": proc.intrinsics.camera_id,
                "resolution_wh": list(proc.intrinsics.resolution_wh),
                "optimal_new_camera_matrix_K": proc.optimal_new_camera_matrix_K.tolist(),
                "maps_computed_count": proc.maps_computed_count,
                "cache_hit_count": proc.cache_hit_count,
                "undistorted_frame_path": str(u_path),
                "comparison_preview_path": str(c_path),
                "hardware_commands": 0,
            }
    elif args.command == "propose-vision-target":
        intr = CameraIntrinsics.load_file(args.intrinsics)
        t_mat = load_board_to_dobot_calibration_file(
            args.board_to_robot,
            arm_side=args.arm_side,
            require_measured_hardware=not args.allow_synthetic_fixture,
        )
        ws = DualDobotWorkspaceConfig(
            base_left_T_board=t_mat if args.arm_side == "left" else None,
            base_right_T_board=t_mat if args.arm_side == "right" else None,
            provenance=(
                "synthetic_test_fixture"
                if args.allow_synthetic_fixture
                else "measured_calibrated"
            ),
        )
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=_load_tag_to_square(args.board_layout),
            external_anchor_tag_ids=frozenset(args.external_anchor_ids or ()),
        )
        raw_frame_path = None
        if args.mvs_camera:
            cam_cfg = CameraInputConfig(
                source_type="mvs",
                output_dir=args.output,
                exposure_time_us=args.exposure_us,
                gain_db=args.gain_db,
                mvs_serial_number=args.mvs_serial,
            )
            with CameraSource(cam_cfg) as cam_src:
                pkt = cam_src.read_frame()
                if pkt is None:
                    raise SafetyFault("Failed to capture live MVS frame for propose-vision-target")
                img = pkt.image
            raw_frame_path = args.output / "raw_vision_target_frame.png"
            save_png_image(raw_frame_path, img)
        elif args.image is not None:
            img = load_image_file(args.image)
        else:
            raise SafetyFault("propose-vision-target requires --image or --mvs-camera")
        result = propose_guarded_vision_target(
            img,
            camera_intrinsics=intr,
            board_layout_32=layout_32,
            workspace_config=ws,
            target_square=args.target_square,
            arm_side=args.arm_side,
            hover_clearance_z_mm=args.hover_z_mm,
            allow_synthetic_fixture=args.allow_synthetic_fixture,
        )
        if raw_frame_path is not None:
            result["captured_frame_path"] = str(raw_frame_path)
    elif args.command == "simulate-chess-workflow":
        from .coordinator import run_simulated_apriltag_32_chess_workflow

        result = run_simulated_apriltag_32_chess_workflow(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            stockfish_path=args.stockfish,
        )
    elif args.command == "plan-dobot-move-dry-run":
        intr = CameraIntrinsics.load_file(args.intrinsics)
        t_mat = load_board_to_dobot_calibration_file(
            args.board_to_robot,
            arm_side=args.arm_side,
            require_measured_hardware=not args.allow_synthetic_fixture,
        )
        ws = DualDobotWorkspaceConfig(
            base_left_T_board=t_mat if args.arm_side == "left" else None,
            base_right_T_board=t_mat if args.arm_side == "right" else None,
            provenance=(
                "synthetic_test_fixture"
                if args.allow_synthetic_fixture
                else "measured_calibrated"
            ),
        )
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=_load_tag_to_square(args.board_layout),
            external_anchor_tag_ids=frozenset(args.external_anchor_ids or ()),
        )
        chk = (
            DobotCommissioningChecklist.from_json(args.checklist)
            if args.checklist is not None
            else None
        )
        img = load_image_file(args.image)
        result = plan_supervised_dobot_move_dry_run(
            img,
            camera_intrinsics=intr,
            board_layout_32=layout_32,
            workspace_config=ws,
            from_square=args.from_square,
            to_square=args.to_square,
            piece_symbol=args.piece_symbol,
            arm_side=args.arm_side,
            is_capture=args.is_capture,
            hover_clearance_z_mm=args.hover_z_mm,
            grasp_z_mm=args.grasp_z_mm,
            allow_synthetic_fixture=args.allow_synthetic_fixture,
            commissioning_checklist=chk,
        )
    elif args.command == "inspect-calibration":
        intr_summary = None
        if args.intrinsics is not None:
            intr = CameraIntrinsics.load_file(args.intrinsics)
            intr_summary = intr.to_dict()
        b2r_summary = None
        if args.board_to_robot is not None:
            t_mat = load_board_to_dobot_calibration_file(
                args.board_to_robot,
                arm_side=args.arm_side,
                require_measured_hardware=not args.allow_synthetic_fixture,
            )
            b2r_summary = {
                "arm_side": args.arm_side,
                f"base_{args.arm_side}_T_board": t_mat.tolist(),
            }
        result = {
            "status": "CALIBRATION_INSPECTION_COMPLETE",
            "camera_intrinsics": intr_summary,
            "board_to_robot": b2r_summary,
            "physical_motion_locked": True,
            "hardware_commands": 0,
        }
    elif args.command == "discover-dobots":
        recs = None
        if args.snapshot is not None:
            snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
            recs = list(snap.get("devices") or snap.get("ports") or [])
        result = discover_dual_dobot_arms(port_records=recs, strict=args.strict)
    elif args.command == "check-dobots-readonly":
        if not args.mock:
            raise SafetyFault(
                "check-dobots-readonly requires --mock in offline mode or explicit live port streams"
            )
        limits = DobotLimits()
        left_sim = MockDobotSerial(
            limits,
            initial_xyz_mm=(211.77, 1.54, 145.0),
            initial_r_deg=0.42,
            device_sn="598C001199",
            device_name="LeftDobot",
        )
        right_sim = MockDobotSerial(
            limits,
            initial_xyz_mm=(167.26, 2.66, 2.09),
            initial_r_deg=0.91,
            device_sn="58E9040942",
            device_name="RightDobot",
        )
        left_check = check_dobot_readonly_connection(
            "COM5",
            left_sim,
            arm_side="left",
            expected_serial="598C001199",
            limits=limits,
            clock=left_sim.clock,
        )
        right_check = check_dobot_readonly_connection(
            "COM6",
            right_sim,
            arm_side="right",
            expected_serial="58E9040942",
            limits=limits,
            clock=right_sim.clock,
        )
        result = {
            "status": "READONLY_DOBOT_CONNECTION_CHECK_PASSED",
            "left_arm": left_check,
            "right_arm": right_check,
            "write_commands_sent": 0,
            "hardware_commands": 0,
        }
    elif args.command in ("commission-com5-readonly", "commission-arm-readonly"):
        if args.expected_serial is None:
            args.expected_serial = DOBOT_ARM_USB_SERIALS[args.arm_side]
        if args.port is None:
            if args.arm_side != "left":
                raise SafetyFault(
                    "--port is required for the right arm; resolve it by USB serial with discover-dobots"
                )
            args.port = "COM5"
        other_side = "right" if args.arm_side == "left" else "left"
        ctrl = SingleDobotCommissioningController(
            connected_port=args.port,
            connected_serial=args.expected_serial,
            connected_arm_side=args.arm_side,
            disconnected_port=("COM6" if other_side == "right" else "COM5"),
            disconnected_serial=DOBOT_ARM_USB_SERIALS[other_side],
        )
        if args.mock:
            sim_stream = MockDobotSerial(
                ctrl.limits,
                initial_xyz_mm=(113.7452, 182.5718, 13.6217),
                initial_r_deg=58.0757,
                device_sn="598C001199",
                device_name="LeftDobot",
            )
            ro_status = ctrl.inspect_readonly_status(
                sim_stream, clock=sim_stream.clock
            )
            live_pose = _pose_from_mm_deg_dict(
                ro_status["connected_arm"]["telemetry"]["pose_mm_deg"]
            )
            step_plan = ctrl.plan_guarded_free_space_step_mm(
                live_pose,
                delta_xyz_mm=(0.0, 0.0, 5.0),
                min_safe_z_mm=args.min_safe_z,
            )
            ro_status["guarded_free_space_5mm_plan"] = step_plan
            result = ro_status
        else:
            stream, clk, port_rec = _open_com5_serial_for_cli(
                args, ctrl, readonly=True
            )
            kwargs = {"min_safe_z_mm": args.min_safe_z}
            if clk is not None:
                kwargs["clock"] = clk
            diag = ctrl.inspect_power_and_controller_status_readonly(
                stream, **kwargs
            )
            diag["usb_port_record"] = port_rec
            diag["read_queries_sent"] = int(
                getattr(stream, "read_queries_sent", 0)
            )
            diag["blocked_write_attempts"] = int(
                getattr(stream, "blocked_writes", 0)
            )
            other_enumerated = None
            try:
                from serial.tools import list_ports as _lp

                other_enumerated = next(
                    (
                        p.device
                        for p in _lp.comports()
                        if str(p.serial_number or "").upper()
                        == str(ctrl.disconnected_serial).upper()
                    ),
                    None,
                )
            except Exception:
                other_enumerated = None
            diag["disconnected_arm"] = {
                "arm_side": ctrl.disconnected_arm_side,
                "historical_port": ctrl.disconnected_port,
                "expected_serial_number": ctrl.disconnected_serial,
                # Passive USB enumeration only; the other arm's port is never opened in this run.
                "connection_state": (
                    f"USB_ENUMERATED_ON_{other_enumerated}_NOT_QUERIED_IN_THIS_RUN"
                    if other_enumerated
                    else "NOT_ENUMERATED"
                ),
                "available_for_planning": False,
            }
            if diag["arm_ready"]:
                live_pose = _pose_from_mm_deg_dict(diag["pose_mm_deg"])
                try:
                    diag["guarded_free_space_5mm_plan"] = (
                        ctrl.plan_guarded_free_space_step_mm(
                            live_pose,
                            delta_xyz_mm=(0.0, 0.0, 5.0),
                            min_safe_z_mm=args.min_safe_z,
                        )
                    )
                except SafetyFault as exc:
                    # Offline planning only; a rejected target must never discard the
                    # read-only evidence already captured from the controller.
                    diag["guarded_free_space_5mm_plan"] = None
                    diag["guarded_free_space_plan_blockers"] = [
                        f"Offline +5 mm Z plan rejected: {exc}"
                    ]
            else:
                diag["guarded_free_space_5mm_plan"] = None
                diag["guarded_free_space_plan_blockers"] = list(
                    diag["readiness_blockers"]
                )
            result = diag
    elif args.command in ("clear-com5-alarms", "clear-arm-alarms"):
        other_side = "right" if args.arm_side == "left" else "left"
        if args.expected_serial is None:
            args.expected_serial = DOBOT_ARM_USB_SERIALS[args.arm_side]
        if args.port is None:
            args.port = "COM5" if args.arm_side == "left" else "COM6"
        ctrl = SingleDobotCommissioningController(
            connected_port=args.port,
            connected_serial=args.expected_serial,
            connected_arm_side=args.arm_side,
            disconnected_port=("COM6" if other_side == "right" else "COM5"),
            disconnected_serial=DOBOT_ARM_USB_SERIALS[other_side],
        )
        if not args.confirm_repositioned:
            raise SafetyFault(
                "ALARM CLEAR BLOCKED: --confirm-repositioned is required after manually "
                "repositioning the arm into clear free space off limit stops"
            )
        stream, clk, port_rec = _open_com5_serial_for_cli(
            args, ctrl, readonly=False
        )
        kwargs = {
            "confirm_repositioned": True,
            "min_safe_z_mm": args.min_safe_z,
        }
        if clk is not None:
            kwargs["clock"] = clk
        result = ctrl.clear_alarms_after_reposition(stream, **kwargs)
        result["usb_port_record"] = port_rec
        result["hardware_commands"] = 0
    elif args.command in ("supervised-com5-step", "supervised-arm-step"):
        other_side = "right" if args.arm_side == "left" else "left"
        if args.expected_serial is None:
            args.expected_serial = DOBOT_ARM_USB_SERIALS[args.arm_side]
        if args.port is None:
            args.port = "COM5" if args.arm_side == "left" else "COM6"
        ctrl = SingleDobotCommissioningController(
            connected_port=args.port,
            connected_serial=args.expected_serial,
            connected_arm_side=args.arm_side,
            disconnected_port=("COM6" if other_side == "right" else "COM5"),
            disconnected_serial=DOBOT_ARM_USB_SERIALS[other_side],
        )
        if args.execute:
            if args.approved_plan is None:
                raise SafetyFault(
                    "GUARDED MOTION BLOCKED: --execute requires --approved-plan <step_plan.json> "
                    "generated in plan-only mode and reviewed by the operator"
                )
            plan = json.loads(args.approved_plan.read_text(encoding="utf-8"))
            expected_sha = _compute_guarded_step_plan_sha256(plan)
            if plan.get("plan_sha256") != expected_sha:
                raise SafetyFault(
                    "APPROVED PLAN DIGEST MISMATCH: step_plan.json failed plan_sha256 integrity verification"
                )
            if str(plan.get("serial_number")) != str(args.expected_serial):
                raise SafetyFault(
                    f"APPROVED PLAN SERIAL MISMATCH: plan targets {plan.get('serial_number')!r}, expected {args.expected_serial!r}"
                )
            if str(plan.get("port")) != str(args.port):
                raise SafetyFault(
                    f"APPROVED PLAN PORT MISMATCH: plan targets {plan.get('port')!r}, expected {args.port!r}"
                )
            if args.confirm_go != "GO" or not args.operator_present or not args.workspace_clear:
                raise SafetyFault(
                    "GUARDED MOTION BLOCKED: --confirm-go GO --operator-present --workspace-clear "
                    "are all required to transmit a live step command"
                )
            stream, clk, port_rec = _open_com5_serial_for_cli(
                args, ctrl, readonly=False
            )
            exec_kwargs = {
                "operator_confirmation": args.confirm_go,
                "operator_present": bool(args.operator_present),
                "workspace_clear": bool(args.workspace_clear),
            }
            if clk is not None:
                exec_kwargs["clock"] = clk
            result = ctrl.execute_guarded_free_space_step_mm(
                stream, plan, **exec_kwargs
            )
            result["usb_port_record"] = port_rec
            result["approved_plan_path"] = str(args.approved_plan)
            result["plan_sha256"] = expected_sha
            result["hardware_commands"] = int(result.get("motion_commands_sent", 1))
        else:
            stream, clk, port_rec = _open_com5_serial_for_cli(
                args, ctrl, readonly=True
            )
            diag_kwargs = {"min_safe_z_mm": args.min_safe_z}
            if clk is not None:
                diag_kwargs["clock"] = clk
            diag = ctrl.inspect_power_and_controller_status_readonly(
                stream, **diag_kwargs
            )
            lift = bool(getattr(args, "vertical_lift_only", False))
            blockers = list(diag["readiness_blockers"])
            if lift:
                if args.dx != 0.0 or args.dy != 0.0:
                    raise SafetyFault("--vertical-lift-only requires --dx 0 --dy 0")
                blockers = [b for b in blockers if not b.startswith(
                    SingleDobotCommissioningController.VERTICAL_LIFT_WAIVABLE_BLOCKER_PREFIXES)]
            if blockers:
                raise SafetyFault(
                    "ARM NOT READY FOR GUARDED STEP PLAN: " + "; ".join(blockers)
                )
            live_pose = _pose_from_mm_deg_dict(diag["pose_mm_deg"])
            if lift:
                plan = ctrl.plan_vertical_lift_step_mm(
                    live_pose,
                    controller_tool_bias_mm=diag["end_effector_bias_xyz_mm"],
                    dz_mm=args.dz,
                    velocity_xyz_mm_s=min(args.speed, 10.0),
                    accel_xyz_mm_s2=min(args.accel, 10.0),
                )
                plan["waived_blockers_observed"] = [b for b in diag["readiness_blockers"] if b.startswith(
                    SingleDobotCommissioningController.VERTICAL_LIFT_WAIVABLE_BLOCKER_PREFIXES)]
                plan["alarms_hex_at_plan"] = diag["alarms_hex"]
            else:
                plan = ctrl.plan_guarded_free_space_step_mm(
                    live_pose,
                    delta_xyz_mm=(args.dx, args.dy, args.dz),
                    delta_r_deg=0.0,
                    velocity_xyz_mm_s=args.speed,
                    accel_xyz_mm_s2=args.accel,
                    min_safe_z_mm=args.min_safe_z,
                )
            plan["usb_port_record"] = port_rec
            plan["eeprom_device_sn"] = diag["eeprom_device_sn"]
            plan["read_queries_sent"] = int(
                getattr(stream, "read_queries_sent", 0)
            )
            plan["blocked_write_attempts"] = int(
                getattr(stream, "blocked_writes", 0)
            )
            plan["plan_sha256"] = _compute_guarded_step_plan_sha256(plan)
            plan_path = args.output / "step_plan.json"
            plan_path.write_text(
                json.dumps(plan, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            plan["step_plan_path"] = str(plan_path)
            result = plan
    elif args.command == "register-board-calibration":
        pts_data = json.loads(args.points_json.read_text(encoding="utf-8"))
        board_pts_m = _resolve_board_touch_off_points_m(
            pts_data, prefix="board_points"
        )
        robot_pts_m = _resolve_robot_touch_off_points_m(
            pts_data, prefix="robot_base_points"
        )
        heldout_board_m = _resolve_board_touch_off_points_m(
            pts_data, prefix="heldout_board"
        )
        heldout_base_m = _resolve_robot_touch_off_points_m(
            pts_data, prefix="heldout_base"
        )
        cam_t_board = pts_data.get("camera_T_board")
        if args.apriltag_result is not None:
            tag_res = json.loads(args.apriltag_result.read_text(encoding="utf-8"))
            cam_t_board = tag_res.get("camera_T_board") or tag_res.get(
                "latest_observation", {}
            ).get("camera_T_board")
        out_json = args.output / f"board_to_dobot_{args.arm_side}.json"
        provenance = str(pts_data.get("provenance", args.provenance))
        result = register_measured_board_to_dobot_calibration(
            board_pts_m,
            robot_pts_m,
            heldout_board_3d_m=heldout_board_m,
            heldout_base_3d_m=heldout_base_m,
            arm_side=args.arm_side,
            max_error_m=args.max_error_m,
            provenance=provenance,
            require_measured_hardware=True,
            camera_T_board=cam_t_board,
            output_json_path=out_json,
        )
        result["calibration_file"] = str(out_json)
        result["hardware_commands"] = 0
    elif args.command == "commissioning-checklist":
        checklist = DobotCommissioningChecklist.from_json(args.checklist)
        result = checklist.summary()
        result["hardware_commands"] = 0
    elif args.command == "dobot-dual-dry-run":
        from .coordinator import build_synthetic_dual_dobot_demo_system
        from .execution import EpisodeLog

        log = EpisodeLog(args.output / "episode.jsonl")
        try:
            demo = build_synthetic_dual_dobot_demo_system(
                fen=args.fen,
                stockfish_path=args.stockfish,
                log=log,
            )
            coordinator = demo["coordinator"]
            turn_results = []
            if args.moves:
                for uci in args.moves:
                    turn_results.append(coordinator.run_turn(uci_override=uci))
            else:
                for _ in range(args.turns):
                    turn_results.append(coordinator.run_turn())
            result = {
                "status": "DUAL_DOBOT_DRY_RUN_ONLY",
                "milestone_status": "SOFTWARE-INTEGRATED AND DRY-RUN VERIFIED, NOT PHYSICAL-AUTONOMY CERTIFIED",
                "results": turn_results,
                "left_binary_frames_sent": len(demo["left_serial"].frames_received),
                "right_binary_frames_sent": len(demo["right_serial"].frames_received),
                "left_commands": demo["left_driver"].commands,
                "right_commands": demo["right_driver"].commands,
                "hardware_commands": 0,
            }
        finally:
            log.close()
    elif args.command == "discover-ports":
        from .commissioning import (
            SerialPortInfo,
            diff_serial_ports,
            discover_serial_ports,
        )
        discovered = discover_serial_ports(
            dev_root=args.dev_root, sys_tty_root=args.sys_tty_root
        )
        result = {
            "status": "PASSIVE_SERIAL_DISCOVERY_ONLY",
            "ports": [asdict(p) for p in discovered],
            "serial_connections_opened": 0,
            "hardware_commands": 0,
        }
        if args.before_snapshot is not None:
            before_raw = json.loads(args.before_snapshot.read_text(encoding="utf-8"))
            before_ports = [
                SerialPortInfo(
                    path=item["path"],
                    resolved_device=item["resolved_device"],
                    by_id_links=tuple(item["by_id_links"]),
                    exists=item["exists"],
                    is_char_device=item["is_char_device"],
                    readable=item["readable"],
                    writable=item["writable"],
                    group_name=item["group_name"],
                    usb_metadata=dict(item["usb_metadata"]),
                )
                for item in before_raw["ports"]
            ]
            identified = diff_serial_ports(before_ports, discovered)
            result["uniquely_identified_port"] = asdict(identified)
    elif args.command == "calibrate-board":
        inputs = json.loads(args.measurements.read_text())
        t, residual = fit_rigid(
            inputs["board_points_m"],
            inputs["base_points_m"],
            max_error_m=args.max_error_m,
        )
        # Independent held-out check is mandatory, not the fitted-point residual alone.
        import numpy as np

        a, b = (
            np.asarray(inputs["heldout_board_m"], float),
            np.asarray(inputs["heldout_base_m"], float),
        )
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1:] != (3,)
            or len(a) < 2
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("At least two finite held-out points required")
        errors = np.linalg.norm(a @ t[:3, :3].T + t[:3, 3] - b, axis=1)
        if max(errors) > args.max_error_m:
            raise ValueError("Held-out calibration check failed")
        result = {
            "base_T_board": t.tolist(),
            "fit_residual_m": residual,
            "heldout_error_m": errors.tolist(),
            "status": "MEASURED_UNQUALIFIED",
            "hardware_commands": 0,
        }
    elif args.command == "dobot-dry-run":
        import chess
        from .coordinator import AutonomousCoordinator
        from .execution import EpisodeLog
        from .planning import Planner, PieceSpec

        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if cfg.get("purpose") != "dobot_dry_run_autonomous_workflow":
            raise ValueError(
                "dobot-dry-run requires purpose 'dobot_dry_run_autonomous_workflow'"
            )
        board_cal = BoardCalibration(**cfg["board"])
        planner = Planner(
            board_cal,
            {k: PieceSpec(**v) for k, v in cfg["pieces"].items()},
            cfg["clearance_m"],
            cfg["capture_slots"],
        )
        lim_cfg = dict(cfg["dobot_limits"])
        for k in (
            "j1_bounds_deg",
            "j2_bounds_deg",
            "j3_bounds_deg",
            "j4_bounds_deg",
            "coupling_j3_minus_j2_bounds_deg",
            "radial_reach_mm",
            "z_bounds_mm",
        ):
            lim_cfg[k] = tuple(lim_cfg[k])
        dobot_limits = DobotLimits(**lim_cfg)
        board = chess.Board(args.fen)
        serial_sim = MockDobotSerial(
            dobot_limits,
            initial_xyz_mm=tuple(cfg["robot"]["initial_xyz_mm"]),
            initial_r_deg=float(cfg["robot"]["initial_r_deg"]),
        )
        transport = DobotUSBTransport(
            serial_sim, dobot_limits, allow_writes=True, clock=serial_sim.clock
        )
        driver = DobotDriver(
            transport,
            board,
            planner,
            end_effector_type=cfg["robot"]["end_effector_type"],
            mode="dry_run",
        )
        board_geom = BoardGeometry(board_cal.square_size_m, board_cal.thickness_m)
        cam_cfg = cfg["camera"]

        def _frame_provider():
            board_pieces = {
                sq: p
                for sq, p in driver.world.items()
                if not sq.startswith("capture_")
            }
            img = render_synthetic_overhead_board(
                board_pieces,
                board_geom,
                margin_m=float(cam_cfg["aruco_margin_m"]),
                corner_ids=cam_cfg["corner_marker_ids"],
            )
            return driver.now(), img

        observer = OverheadCameraObserver(
            board_geom,
            _frame_provider,
            camera_id=cam_cfg["camera_id"],
            minimum_confidence=float(cam_cfg["minimum_confidence"]),
            max_reprojection_error_m=float(cam_cfg["max_reprojection_error_m"]),
            margin_m=float(cam_cfg["aruco_margin_m"]),
            corner_ids=cam_cfg["corner_marker_ids"],
        )
        log = EpisodeLog(args.output / "episode.jsonl")
        try:
            coordinator = AutonomousCoordinator(
                board,
                observer,
                planner,
                driver,
                stockfish_path=args.stockfish,
                log=log,
            )
            turn_results = []
            if args.moves:
                for uci in args.moves:
                    turn_results.append(coordinator.run_turn(uci_override=uci))
            else:
                for _ in range(args.turns):
                    turn_results.append(coordinator.run_turn())
            result = {
                "status": "DOBOT_DRY_RUN_ONLY",
                "results": turn_results,
                "binary_frames_sent": len(serial_sim.frames_received),
                "dobot_commands": driver.commands,
                "hardware_commands": 0,
            }
        finally:
            log.close()
    else:
        import chess
        from .chess_logic import legal_intent, stockfish_move
        from .execution import EpisodeLog, Session
        from .mock import MockDriver

        planner, limits = load_fixture(args.config)
        board = chess.Board(args.fen)
        moves = (
            args.moves
            if args.command != "engine"
            else [stockfish_move(board, args.stockfish)[0]]
        )
        if args.command == "plan":
            if len(moves) != 1:
                raise ValueError("Plan one move per reviewed board state")
            result = asdict(
                planner.plan(
                    legal_intent(
                        board,
                        moves[0],
                        capture_slot=next(iter(planner.capture_slots), None),
                    )
                )
            )
            result["status"] = "TASK_SPECIFICATION_ONLY"
        else:
            log = EpisodeLog(args.output / "episode.jsonl")
            try:
                driver = MockDriver(board, planner)
                session = Session(board, planner, driver, limits, log)
                result = {
                    "status": "MOCK_ONLY",
                    "results": [session.run(move) for move in moves],
                    "mock_commands": driver.commands,
                    "hardware_commands": 0,
                }
            finally:
                log.close()
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


def _run_dual_game_command(args) -> None:
    from . import dual_game as dgm

    if args.command == "dual-dobot-readiness":
        result = dgm.evaluate_hardware_readiness(args.hardware_config)
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "readiness.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    if args.mode == "hardware":
        # Fails closed before any engine or port is opened.
        dgm.require_physical_game_authorization(args.hardware_config, operator_token=args.operator_token)
    players = dgm.DualStockfishPlayers(
        dgm.EngineSideConfig("white", args.white_think_time_s, args.white_skill_level),
        dgm.EngineSideConfig("black", args.black_think_time_s, args.black_skill_level),
        stockfish_path=args.stockfish, mock=args.mock_engines, seed=args.seed,
        avoid_promotions=args.mock_engines,
    )
    result = dgm.run_dual_dobot_game(
        output_dir=args.output, players=players, mode=args.mode, max_plies=args.max_plies,
        start_fen=args.fen, hardware_config_path=args.hardware_config, operator_token=args.operator_token,
    )
    summary = {k: result[k] for k in ("status", "termination", "mode", "plies", "final_fen", "outcome",
                                      "fault", "hardware_commands")}
    summary["output"] = str(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
