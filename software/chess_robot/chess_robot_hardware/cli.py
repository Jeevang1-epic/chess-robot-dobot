"""Only offline commands are exposed. There is no hardware execution subcommand."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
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
    OverheadCameraObserver,
    analyze_apriltag_frame,
    calibrate_camera_intrinsics,
    calibrate_chessboard_dataset,
    cv2,
    draw_apriltag_32_board_overlay,
    draw_apriltag_board_and_piece_tracking_overlay,
    draw_apriltag_overlay,
    enumerate_mvs_cameras,
    load_image_file,
    localize_apriltag_32_chessboard,
    localize_board_with_layout,
    observe_temporary_apriltag_grid,
    render_synthetic_overhead_board,
    run_chessboard_calibration_capture,
    save_png_image,
)
from .dobot_adapter import (
    DobotCommissioningChecklist,
    DobotDriver,
    DobotLimits,
    DobotUSBTransport,
    DualDobotPerceptionMapper,
    DualDobotWorkspaceConfig,
    MockDobotSerial,
    SingleDobotCommissioningController,
    check_dobot_readonly_connection,
    discover_dual_dobot_arms,
    load_board_to_dobot_calibration_file,
    plan_supervised_dobot_move_dry_run,
    propose_guarded_vision_target,
    register_measured_board_to_dobot_calibration,
)
from chess_robot_core import BoardGeometry

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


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
    evidence_images: list[str] = []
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
                    if limit == 1 or config.source_type == "image":
                        raise
                    # In multi-frame live preview, display diagnostic status so operator can adjust board framing
                    if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                        prelim = analyze_apriltag_frame(
                            vis_base,
                            timestamp_s=pkt.timestamp_s,
                            frame_index=pkt.frame_index,
                        )
                        diag_img = draw_apriltag_overlay(vis_base, prelim)
                        cv2.putText(
                            diag_img,
                            f"WAITING FOR BOTH RANK BANDS: {str(exc)[:90]}",
                            (12, 54),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (0, 0, 255),
                            2,
                        )
                        cv2.imshow(win_name, diag_img)
                        key_code = cv2.waitKey(1) & 0xFF
                        if key_code in (ord("q"), ord("Q"), 27):
                            termination_reason = "user_quit_key"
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
                    cv2.imshow(win_name, overlay)
                    key_code = cv2.waitKey(1 if config.source_type != "image" else 50) & 0xFF
                    if hasattr(cv2, "getWindowProperty"):
                        try:
                            vis = cv2.getWindowProperty(
                                win_name, getattr(cv2, "WND_PROP_VISIBLE", 1)
                            )
                            if vis < 1:
                                termination_reason = "window_closed"
                                break
                        except Exception:
                            termination_reason = "window_closed"
                            break
                    if key_code in (ord("q"), ord("Q"), 27):
                        termination_reason = "user_quit_key"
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

    if not records and last_fault is not None and completion_status == "COMPLETED":
        raise last_fault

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
    capture_factory=None,
) -> dict:
    """Run real-time 32-AprilTag chessboard and movable piece tracking (`tracking_events.jsonl` + preview)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tracking_jsonl = output_dir / "tracking_events.jsonl"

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
        min_board_tags_during_play=min_board_tags_during_play,
    )

    limit = max_frames if max_frames > 0 else (1 if config.source_type == "image" else 0)
    win_name = "Dobot AprilTag Board & Piece Tracking (Q/Esc=Quit)"
    completion_status = "COMPLETED"
    termination_reason = "end_of_stream"
    mvs_device_dict: dict | None = None
    records: list[dict] = []
    evidence_images: list[str] = []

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

                report = tracker.process_frame(
                    pkt.image,
                    timestamp_s=pkt.timestamp_s,
                    frame_index=pkt.frame_index,
                )
                rep_dict = report.to_dict()
                records.append(rep_dict)
                log_fp.write(report.to_jsonl_line() + "\n")
                log_fp.flush()

                vis_base = (
                    undist_proc.undistort_frame(pkt.image)
                    if undist_proc is not None
                    else pkt.image
                )
                overlay = draw_apriltag_board_and_piece_tracking_overlay(vis_base, report)
                if len(evidence_images) == 0 or len(report.detected_transitions) > 0:
                    ev_path = output_dir / "annotated_tracking_preview.png"
                    save_png_image(ev_path, overlay)
                    if str(ev_path) not in evidence_images:
                        evidence_images.append(str(ev_path))

                if not headless and cv2 is not None and hasattr(cv2, "imshow"):
                    cv2.imshow(win_name, overlay)
                    key_code = cv2.waitKey(1 if config.source_type != "image" else 50) & 0xFF
                    if hasattr(cv2, "getWindowProperty"):
                        try:
                            vis = cv2.getWindowProperty(
                                win_name, getattr(cv2, "WND_PROP_VISIBLE", 1)
                            )
                            if vis < 1:
                                termination_reason = "window_closed"
                                break
                        except Exception:
                            termination_reason = "window_closed"
                            break
                    if key_code in (ord("q"), ord("Q"), 27):
                        termination_reason = "user_quit_key"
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

    summary = {
        "status": (
            "APRILTAG_BOARD_AND_PIECE_TRACKING_COMPLETE"
            if completion_status == "COMPLETED" and len(records) > 0
            else "APRILTAG_BOARD_AND_PIECE_TRACKING_INTERRUPTED"
        ),
        "completion_status": completion_status,
        "termination_reason": termination_reason,
        "mvs_camera_device": mvs_device_dict,
        "frames_processed": len(records),
        "transition_count": len(tracker.transition_history),
        "transitions": [t.to_dict() for t in tracker.transition_history],
        "latest_frame": records[-1] if records else None,
        "evidence_images": evidence_images,
        "tracking_jsonl": str(tracking_jsonl),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }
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
                        cv2.imshow(win_name, overlay)
                        key_code = cv2.waitKey(1 if config.source_type != "image" else 50) & 0xFF
                        if hasattr(cv2, "getWindowProperty"):
                            try:
                                vis = cv2.getWindowProperty(
                                    win_name, getattr(cv2, "WND_PROP_VISIBLE", 1)
                                )
                                if vis < 1:
                                    termination_reason = "window_closed"
                                    break
                            except Exception:
                                termination_reason = "window_closed"
                                break
                        if key_code in (ord("s"), ord("S")):
                            snap_file = output_dir / f"screenshot_frame_{report.frame_index:04d}.png"
                            save_png_image(snap_file, overlay)
                            screenshots_saved.append(str(snap_file))
                            print(f"Saved screenshot: {snap_file}", flush=True)
                        elif key_code in (ord("q"), ord("Q"), 27):
                            termination_reason = "user_quit_key"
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
    cap_cal.add_argument("--exposure-us", type=float, default=20000.0)
    cap_cal.add_argument("--gain-db", type=float, default=8.0)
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
    undist_cmd.add_argument("--exposure-us", type=float, default=20000.0)
    undist_cmd.add_argument("--gain-db", type=float, default=8.0)
    undist_cmd.add_argument("--alpha", type=float, default=0.0)
    undist_cmd.add_argument("--max-frames", type=int, default=1)
    undist_cmd.add_argument("--headless", action="store_true")
    undist_cmd.add_argument("--output", type=Path, required=True)
    vboard32 = commands.add_parser("verify-apriltag-board")
    vboard32.add_argument("--mvs-camera", action="store_true")
    vboard32.add_argument("--mvs-serial", default="00DA8639425")
    vboard32.add_argument("--exposure-us", type=float, default=20000.0)
    vboard32.add_argument("--gain-db", type=float, default=8.0)
    vboard32.add_argument("--image", type=Path, default=None)
    vboard32.add_argument("--video", type=Path, default=None)
    vboard32.add_argument("--square-size-mm", type=float, required=True)
    vboard32.add_argument("--tag-size-mm", type=float, required=True)
    vboard32.add_argument("--thickness-mm", type=float, default=10.0)
    vboard32.add_argument("--board-layout", type=Path, default=None)
    vboard32.add_argument("--intrinsics", type=Path, default=None)
    vboard32.add_argument("--require-all-32", action="store_true")
    vboard32.add_argument("--min-tags", type=int, default=4)
    vboard32.add_argument("--max-frames", type=int, default=1)
    vboard32.add_argument("--headless", action="store_true")
    vboard32.add_argument("--output", type=Path, required=True)
    prop_target = commands.add_parser("propose-vision-target")
    prop_target.add_argument("--image", type=Path, required=True)
    prop_target.add_argument("--intrinsics", type=Path, required=True)
    prop_target.add_argument("--board-to-robot", type=Path, required=True)
    prop_target.add_argument("--square-size-mm", type=float, required=True)
    prop_target.add_argument("--tag-size-mm", type=float, required=True)
    prop_target.add_argument("--target-square", default="e4")
    prop_target.add_argument("--arm-side", choices=("left", "right"), default="left")
    prop_target.add_argument("--hover-z-mm", type=float, default=35.0)
    prop_target.add_argument("--allow-synthetic-fixture", action="store_true")
    prop_target.add_argument("--output", type=Path, required=True)
    track_cmd = commands.add_parser("track-board-and-pieces")
    track_cmd.add_argument("--mvs-camera", action="store_true")
    track_cmd.add_argument("--mvs-serial", default="00DA8639425")
    track_cmd.add_argument("--exposure-us", type=float, default=20000.0)
    track_cmd.add_argument("--gain-db", type=float, default=8.0)
    track_cmd.add_argument("--image", type=Path, default=None)
    track_cmd.add_argument("--video", type=Path, default=None)
    track_cmd.add_argument("--square-size-mm", type=float, default=34.875)
    track_cmd.add_argument("--tag-size-mm", type=float, default=22.0)
    track_cmd.add_argument("--thickness-mm", type=float, default=10.0)
    track_cmd.add_argument("--board-layout", type=Path, default=None)
    track_cmd.add_argument("--piece-registry", type=Path, default=None)
    track_cmd.add_argument("--intrinsics", type=Path, default=None)
    track_cmd.add_argument("--min-stable-frames", type=int, default=3)
    track_cmd.add_argument("--min-board-tags", type=int, default=4)
    track_cmd.add_argument("--max-frames", type=int, default=1)
    track_cmd.add_argument("--headless", action="store_true")
    track_cmd.add_argument("--output", type=Path, required=True)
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
    vcam.add_argument("--exposure-us", type=float, default=20000.0)
    vcam.add_argument("--gain-db", type=float, default=8.0)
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
    com5_ro = commands.add_parser("commission-com5-readonly")
    com5_ro.add_argument(
        "--mock",
        action="store_true",
        help="Run single-arm COM5 commissioning check against MockDobotSerial",
    )
    com5_ro.add_argument("--port", default="COM5")
    com5_ro.add_argument("--output", type=Path, required=True)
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
    args = parser.parse_args()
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
    if args.command == "verify-apriltag-board":
        if args.image is not None:
            src_type = "image"
            in_path = args.image
        elif args.video is not None:
            src_type = "video"
            in_path = args.video
        elif args.mvs_camera:
            src_type = "mvs"
            in_path = None
        else:
            src_type = "webcam"
            in_path = None
        cam_cfg = CameraInputConfig(
            source_type=src_type,
            input_path=in_path,
            output_dir=args.output,
            exposure_time_us=args.exposure_us,
            gain_db=args.gain_db,
            mvs_serial_number=args.mvs_serial,
        )
        t2s = None
        if args.board_layout is not None:
            raw_bl = json.loads(args.board_layout.read_text(encoding="utf-8"))
            if "tag_to_square" in raw_bl:
                t2s = {int(k): str(v) for k, v in raw_bl["tag_to_square"].items()}
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=t2s,
        )
        result = run_apriltag_32_board_verification(
            cam_cfg,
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
    if args.command == "track-board-and-pieces":
        if args.image is not None:
            src_type = "image"
            in_path = args.image
        elif args.video is not None:
            src_type = "video"
            in_path = args.video
        elif args.mvs_camera:
            src_type = "mvs"
            in_path = None
        else:
            src_type = "webcam"
            in_path = None
        cam_cfg = CameraInputConfig(
            source_type=src_type,
            input_path=in_path,
            output_dir=args.output,
            exposure_time_us=args.exposure_us,
            gain_db=args.gain_db,
            mvs_serial_number=args.mvs_serial,
        )
        t2s = None
        if args.board_layout is not None:
            raw_bl = json.loads(args.board_layout.read_text(encoding="utf-8"))
            if "tag_to_square" in raw_bl:
                t2s = {int(k): str(v) for k, v in raw_bl["tag_to_square"].items()}
        p_reg = None
        if args.piece_registry is not None:
            p_reg = AprilTag32PieceRegistry.from_dict(
                json.loads(args.piece_registry.read_text(encoding="utf-8"))
            )
        layout_32 = AprilTag32ChessboardLayout(
            square_size_mm=args.square_size_mm,
            tag_size_mm=args.tag_size_mm,
            thickness_mm=args.thickness_mm,
            tag_to_square=t2s,
        )
        result = run_apriltag_board_and_piece_tracking(
            cam_cfg,
            layout=layout_32,
            piece_registry=p_reg,
            output_dir=args.output,
            intrinsics_path=args.intrinsics,
            headless=args.headless,
            max_frames=args.max_frames,
            min_stable_frames=args.min_stable_frames,
            min_board_tags_during_play=args.min_board_tags,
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
        )
        img = load_image_file(args.image)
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
    elif args.command == "commission-com5-readonly":
        ctrl = SingleDobotCommissioningController(connected_port=args.port)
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
            from .dobot_adapter import DobotPose

            p = ro_status["connected_arm"]["telemetry"]["pose_mm_deg"]
            live_pose = DobotPose(
                p["x_mm"],
                p["y_mm"],
                p["z_mm"],
                p["r_deg"],
                p["j1_deg"],
                p["j2_deg"],
                p["j3_deg"],
                p["j4_deg"],
                0.0,
                0.01,
            )
            step_plan = ctrl.plan_guarded_free_space_step_mm(
                live_pose, delta_xyz_mm=(0.0, 0.0, 5.0)
            )
            ro_status["guarded_free_space_5mm_plan"] = step_plan
            result = ro_status
        else:
            raise SafetyFault(
                "commission-com5-readonly requires --mock in offline CLI mode or an injected live serial stream"
            )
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


if __name__ == "__main__":
    main()
