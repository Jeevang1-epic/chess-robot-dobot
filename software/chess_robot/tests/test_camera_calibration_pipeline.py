import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from chess_robot_hardware.camera_pipeline import (
    APRILTAG_32_BOARD_TAG_IDS,
    APRILTAG_32_MIDDLE_UNTAGGED_SQUARES,
    AprilTag32ChessboardLayout,
    CameraInputConfig,
    CameraIntrinsics,
    CameraUndistortionProcessor,
    ChessboardPatternSpec,
    DetectedMarker,
    _canonicalize_and_validate_chessboard_grid,
    calibrate_camera_intrinsics,
    calibrate_chessboard_dataset,
    default_apriltag_32_square_mapping,
    detect_chessboard_corners_7x7,
    draw_apriltag_32_board_overlay,
    enumerate_mvs_cameras,
    localize_apriltag_32_chessboard,
    render_synthetic_apriltag_32_chessboard,
    render_synthetic_chessboard_calibration_view,
    run_chessboard_calibration_capture,
    save_png_image,
)
from chess_robot_hardware.dobot_adapter import (
    DualDobotWorkspaceConfig,
    WorkspaceObstacle,
    load_board_to_dobot_calibration_file,
    propose_guarded_vision_target,
    register_measured_board_to_dobot_calibration,
)
from chess_robot_hardware.safety import SafetyFault


def test_chessboard_pattern_spec_and_invalid_geometry_rejection():
    # Missing, zero, negative, or boolean square_size_mm must fail closed (never invent dimensions)
    for bad_sq in (None, 0.0, -25.0, False, float("nan"), float("inf")):
        with pytest.raises(SafetyFault, match="square_size_mm"):
            ChessboardPatternSpec(square_size_mm=bad_sq)  # type: ignore[arg-type]

    # Invalid internal corner dimensions (< 3x3) must fail closed
    for bad_pat in ((2, 7), (7, 2), (0, 0), (7,)):
        with pytest.raises(SafetyFault, match="internal_corners_wh"):
            ChessboardPatternSpec(square_size_mm=28.5, internal_corners_wh=bad_pat)  # type: ignore[arg-type]

    spec = ChessboardPatternSpec(square_size_mm=28.5, internal_corners_wh=(7, 7))
    assert spec.cols == 7 and spec.rows == 7 and spec.total_corners == 49
    pts_mm = spec.object_points_mm()
    pts_m = spec.object_points_m()
    assert pts_mm.shape == (49, 3)
    assert np.allclose(pts_mm[0], [0.0, 0.0, 0.0])
    assert np.allclose(pts_mm[1], [28.5, 0.0, 0.0])
    assert np.allclose(pts_mm[7], [0.0, 28.5, 0.0])
    assert np.allclose(pts_mm[-1], [6 * 28.5, 6 * 28.5, 0.0])
    assert np.allclose(pts_m, pts_mm / 1000.0)


def test_7x7_corner_detection_canonical_ordering_and_quality_rejections():
    spec = ChessboardPatternSpec(square_size_mm=30.0, internal_corners_wh=(7, 7))
    k_true = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 240.0], [0.0, 0.0, 1.0]])

    img_clean, true_uv = render_synthetic_chessboard_calibration_view(
        spec,
        resolution_wh=(640, 480),
        camera_matrix_K=k_true,
        rvec=(0.05, -0.04, 0.02),
        tvec_mm=(-90.0, -90.0, 420.0),
    )
    det = detect_chessboard_corners_7x7(img_clean, pattern_size_wh=(7, 7))
    assert det.detected is True
    assert det.accepted is True
    assert len(det.corners_uv) == 49
    assert det.rejection_reasons == ()
    detected_arr = np.asarray(det.corners_uv, dtype=float)
    assert np.linalg.norm(detected_arr - true_uv, axis=1).max() < 1.5

    # Verify canonical ordering flips a 180-deg reversed grid back to canonical row-major order
    reversed_uv = detected_arr[::-1].copy()
    canon_uv, ok_rev, err_rev = _canonicalize_and_validate_chessboard_grid(reversed_uv, 7, 7)
    assert ok_rev is True and err_rev == ""
    assert np.allclose(canon_uv, detected_arr, atol=1e-5)

    # Scrambled / self-intersecting corner ordering must be rejected
    scrambled_uv = detected_arr.copy()
    scrambled_uv[[1, 5]] = scrambled_uv[[5, 1]]
    _, ok_scram, err_scram = _canonicalize_and_validate_chessboard_grid(scrambled_uv, 7, 7)
    assert ok_scram is False
    assert "non_monotonic" in err_scram

    # Blurred image must be rejected with clear explanation
    img_blur, _ = render_synthetic_chessboard_calibration_view(
        spec,
        resolution_wh=(640, 480),
        camera_matrix_K=k_true,
        rvec=(0.05, -0.04, 0.02),
        tvec_mm=(-90.0, -90.0, 420.0),
        blur_ksize=25,
    )
    det_blur = detect_chessboard_corners_7x7(
        img_blur,
        pattern_size_wh=(7, 7),
        min_sharpness_laplacian_var=150.0,
    )
    assert det_blur.accepted is False
    assert any("image_blurred" in r for r in det_blur.rejection_reasons)

    # Duplicate pose (lack of pose diversity) must be rejected with explanation
    assert det.centroid_uv is not None and det.span_wh_px is not None
    prev_pose = [
        (
            det.centroid_uv[0],
            det.centroid_uv[1],
            float(np.hypot(det.span_wh_px[0], det.span_wh_px[1])),
            det.orientation_deg or 0.0,
        )
    ]
    det_dup = detect_chessboard_corners_7x7(
        img_clean,
        pattern_size_wh=(7, 7),
        previous_accepted_poses=prev_pose,
        min_pose_diversity_score=10.0,
    )
    assert det_dup.detected is True
    assert det_dup.accepted is False
    assert any("insufficient_pose_diversity" in r for r in det_dup.rejection_reasons)


def test_intrinsic_solver_persistence_undistortion_cache_and_resolution_mismatch(tmp_path):
    spec = ChessboardPatternSpec(square_size_mm=25.0, internal_corners_wh=(7, 7))
    k_true = np.array([[580.0, 0.0, 320.0], [0.0, 580.0, 240.0], [0.0, 0.0, 1.0]])
    d_true = np.array([-0.12, 0.04, 0.001, -0.001, 0.0])

    poses = [
        ((0.12, -0.08, 0.05), (-85.0, -80.0, 380.0)),
        ((-0.15, 0.10, -0.18), (-65.0, -70.0, 410.0)),
        ((0.08, 0.16, 0.28), (-95.0, -60.0, 395.0)),
        ((-0.14, -0.15, -0.32), (-70.0, -95.0, 430.0)),
        ((0.18, 0.05, -0.10), (-80.0, -75.0, 365.0)),
        ((-0.06, 0.19, 0.14), (-60.0, -85.0, 445.0)),
    ]
    img_dir = tmp_path / "calib_imgs"
    img_dir.mkdir()
    for idx, (rv, tv) in enumerate(poses):
        img, _ = render_synthetic_chessboard_calibration_view(
            spec,
            resolution_wh=(640, 480),
            camera_matrix_K=k_true,
            distortion_coeffs=d_true,
            rvec=rv,
            tvec_mm=tv,
        )
        save_png_image(img_dir / f"view_{idx:02d}.png", img)

    json_path = tmp_path / "camera_intrinsics.json"
    yaml_path = tmp_path / "camera_intrinsics.yaml"
    preview_path = tmp_path / "undistorted_preview.png"

    cal_dict = calibrate_chessboard_dataset(
        square_size_mm=25.0,
        pattern_size_wh=(7, 7),
        image_dir=img_dir,
        camera_id="hikrobot_mv_ce050_30uc_00DA8639425",
        min_views=5,
        max_reprojection_error_px=1.0,
        provenance="synthetic_test_fixture",
        output_json_path=json_path,
        output_yaml_path=yaml_path,
        undistort_preview_path=preview_path,
    )
    assert cal_dict["status"] == "CALIBRATED"
    assert cal_dict["observation_count"] == 6
    assert len(cal_dict["per_view_reprojection_errors_px"]) == 6
    assert len(cal_dict["per_view_extrinsics"]) == 6
    assert cal_dict["square_size_mm"] == pytest.approx(25.0)
    assert cal_dict["chessboard_pattern_wh"] == [7, 7]
    assert json_path.is_file() and yaml_path.is_file() and preview_path.is_file()

    # Verify JSON and YAML round-trip persistence
    loaded_json = CameraIntrinsics.load_file(json_path)
    loaded_yaml = CameraIntrinsics.load_file(yaml_path)
    assert loaded_json.camera_id == "hikrobot_mv_ce050_30uc_00DA8639425"
    assert loaded_yaml.camera_id == "hikrobot_mv_ce050_30uc_00DA8639425"
    assert loaded_json.resolution_wh == (640, 480)
    assert np.allclose(loaded_json.camera_matrix_K, loaded_yaml.camera_matrix_K)
    assert np.allclose(loaded_json.distortion_coeffs, loaded_yaml.distortion_coeffs)
    assert loaded_json.reprojection_error_px < 0.6

    # Real-time undistortion processor must cache maps across frames and reject resolution mismatches
    proc = CameraUndistortionProcessor.from_file(yaml_path, alpha=0.0)
    sample_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    u1 = proc.undistort_frame(sample_frame)
    u2 = proc.undistort_frame(sample_frame)
    assert u1.shape == (480, 640, 3) and u2.shape == (480, 640, 3)
    assert proc.maps_computed_count == 1
    assert proc.cache_hit_count == 1

    # Resolution mismatch must fail closed
    wrong_res_frame = np.full((1944, 2592, 3), 180, dtype=np.uint8)
    with pytest.raises(SafetyFault, match="resolution mismatch"):
        proc.undistort_frame(wrong_res_frame)


def test_insufficient_and_degenerate_calibration_datasets_rejected():
    spec = ChessboardPatternSpec(square_size_mm=25.0, internal_corners_wh=(7, 7))
    obj_pts = spec.object_points_mm()
    k_true = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    r_mat = Rotation.from_euler("xyz", (0.1, -0.1, 0.05)).as_matrix()
    cam_pts = obj_pts @ r_mat.T + np.array([-70.0, -70.0, 400.0])
    img_pts = ((cam_pts / cam_pts[:, 2:3]) @ k_true.T)[:, :2]

    # Duplicate / identical views without pose diversity must fail closed
    with pytest.raises(SafetyFault, match="degenerate calibration dataset"):
        calibrate_camera_intrinsics(
            [obj_pts, obj_pts, obj_pts, obj_pts],
            [img_pts, img_pts.copy(), img_pts.copy(), img_pts.copy()],
            (640, 480),
            provenance="synthetic_test_fixture",
        )

    # Collinear image points must fail closed
    collinear_uv = np.column_stack((np.linspace(100.0, 500.0, 49), np.full(49, 240.0)))
    with pytest.raises(SafetyFault, match="collinear"):
        calibrate_camera_intrinsics(
            [obj_pts, obj_pts, obj_pts],
            [collinear_uv, img_pts, img_pts],
            (640, 480),
            provenance="synthetic_test_fixture",
        )


def test_camera_capture_cleanup_on_quit_key_and_keyboard_interrupt(tmp_path):
    spec = ChessboardPatternSpec(square_size_mm=25.0, internal_corners_wh=(7, 7))
    img0, _ = render_synthetic_chessboard_calibration_view(
        spec,
        resolution_wh=(640, 480),
        rvec=(0.10, -0.05, 0.02),
        tvec_mm=(-80.0, -80.0, 400.0),
    )
    img1, _ = render_synthetic_chessboard_calibration_view(
        spec,
        resolution_wh=(640, 480),
        rvec=(-0.12, 0.14, -0.25),
        tvec_mm=(-60.0, -90.0, 430.0),
    )

    class _FakeInterruptCapture:
        def __init__(self):
            self.released = False
            self.calls = 0

        def isOpened(self):
            return not self.released

        def set(self, *_args):
            return True

        def read(self):
            self.calls += 1
            if self.calls == 1:
                return True, img0
            if self.calls == 2:
                return True, img1
            raise KeyboardInterrupt("Simulated operator Ctrl+C")

        def release(self):
            self.released = True

    fake_cap = _FakeInterruptCapture()
    cfg = CameraInputConfig(source_type="webcam", width=640, height=480)
    out_dir = tmp_path / "cap_ctrl_c"
    manifest = run_chessboard_calibration_capture(
        cfg,
        output_dir=out_dir,
        square_size_mm=25.0,
        min_captures=2,
        target_captures=5,
        max_captures=5,
        headless=True,
        capture_factory=lambda _idx: fake_cap,
    )
    assert fake_cap.released is True
    assert manifest["completion_status"] == "INTERRUPTED"
    assert manifest["termination_reason"] == "keyboard_interrupt"
    assert manifest["accepted_count"] == 2
    assert manifest["hardware_commands"] == 0
    assert (out_dir / "capture_manifest.json").is_file()


def test_enumerate_mvs_cameras_by_serial():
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
    dev.SpecialInfo.stUsb3VInfo.idVendor = 0x2BDF
    dev.SpecialInfo.stUsb3VInfo.idProduct = 0x0001

    class _FakeMvsModule:
        MV_USB_DEVICE = 4
        MV_GIGE_DEVICE = 1
        MV_CC_DEVICE_INFO = _FakeDevInfo
        MV_CC_DEVICE_INFO_LIST = _FakeDevList

        class MvCamera:
            @staticmethod
            def MV_CC_Initialize():
                return 0

            @staticmethod
            def MV_CC_EnumDevices(_mask, dev_list):
                dev_list.nDeviceNum = 1
                dev_list.pDeviceInfo[0] = ctypes.pointer(dev)
                return 0

    res = enumerate_mvs_cameras(serial_number="00DA8639425", mvs_module=_FakeMvsModule)
    assert res["status"] == "MVS_CAMERA_ENUMERATION_COMPLETE"
    assert res["device_count"] == 1
    assert res["matched_device"]["serial_number"] == "00DA8639425"
    assert res["matched_device"]["model_name"] == "MV-CE050-30UC"

    with pytest.raises(SafetyFault, match="not found"):
        enumerate_mvs_cameras(serial_number="NONEXISTENT_SN", mvs_module=_FakeMvsModule)


def test_apriltag_32_chessboard_layout_and_localization_validation():
    # Invalid geometry or mapping tags to middle ranks 3..6 must fail closed
    with pytest.raises(SafetyFault, match="tag_size_mm"):
        AprilTag32ChessboardLayout(square_size_mm=30.0, tag_size_mm=35.0)

    bad_map = default_apriltag_32_square_mapping()
    bad_map[0] = "e4"  # Middle rank 4 is untagged!
    with pytest.raises(SafetyFault, match="middle ranks 3..6"):
        AprilTag32ChessboardLayout(
            square_size_mm=30.0, tag_size_mm=20.0, tag_to_square=bad_map
        )

    # Overlap between printed board square tags (0..31) and movable piece tags must fail closed
    with pytest.raises(SafetyFault, match="Marker role conflict"):
        AprilTag32ChessboardLayout(
            square_size_mm=30.0,
            tag_size_mm=20.0,
            movable_piece_tag_ids=frozenset({15, 180}),
        )

    layout = AprilTag32ChessboardLayout(
        square_size_mm=30.0,
        tag_size_mm=20.0,
        thickness_mm=10.0,
        movable_piece_tag_ids=frozenset(range(170, 202)),
    )
    assert set(layout.tag_to_square.keys()) == set(APRILTAG_32_BOARD_TAG_IDS)
    assert set(layout.tag_to_square.values()).isdisjoint(APRILTAG_32_MIDDLE_UNTAGGED_SQUARES)

    # Render synthetic 32-AprilTag chessboard + piece tag 180 on middle square e4
    img = render_synthetic_apriltag_32_chessboard(
        layout,
        image_size_px=720,
        square_px=64,
        tag_cell_px=5,
        extra_non_board_tags=[(180, 360.0 + 32.0, 360.0 + 32.0)],
    )
    intr = CameraIntrinsics(
        camera_id="hikrobot_mv_ce050_30uc_00DA8639425",
        resolution_wh=(720, 720),
        camera_matrix_K=((800.0, 0.0, 360.0), (0.0, 800.0, 360.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.12,
        observation_count=20,
        provenance="synthetic_test_fixture",
    )

    obs = localize_apriltag_32_chessboard(
        img,
        layout,
        intrinsics=intr,
        timestamp_s=10.0,
        now_s=10.2,
        max_age_s=1.0,
        require_all_32=True,
        reject_unregistered_non_board_tags=True,
    )
    assert obs.detected_board_tag_ids == APRILTAG_32_BOARD_TAG_IDS
    assert obs.missing_board_tag_ids == ()
    assert obs.non_board_piece_or_other_tag_ids == (180,)
    assert obs.orientation_verified is True
    assert obs.reprojection_rmse_px < 1.0
    assert obs.localization.max_reprojection_error_m < 0.001
    assert len(obs.all_64_squares_uv) == 64
    assert obs.camera_T_board is not None
    assert obs.pose_reprojection_rmse_px is not None and obs.pose_reprojection_rmse_px < 1.0

    overlay = draw_apriltag_32_board_overlay(img, obs)
    assert overlay.shape == (720, 720, 3)

    # Stale observation must fail closed
    with pytest.raises(SafetyFault, match="Stale"):
        localize_apriltag_32_chessboard(
            img, layout, timestamp_s=10.0, now_s=12.5, max_age_s=1.0
        )

    # Missing tag when require_all_32=True must fail closed
    img_missing = render_synthetic_apriltag_32_chessboard(
        layout, omit_tag_ids={5, 27}
    )
    with pytest.raises(SafetyFault, match="Missing required printed AprilTag"):
        localize_apriltag_32_chessboard(img_missing, layout, require_all_32=True)

    # Single-band-only observation (all upper ranks 7..8 omitted) must fail closed
    img_single_band = render_synthetic_apriltag_32_chessboard(
        layout, omit_tag_ids=set(range(16, 32))
    )
    with pytest.raises(SafetyFault, match="single-band"):
        localize_apriltag_32_chessboard(img_single_band, layout, require_all_32=False)

    # Rotated outlier board tag must fail orientation verification
    img_rot = render_synthetic_apriltag_32_chessboard(
        layout, rotate_tag_90_ids={3}
    )
    with pytest.raises(SafetyFault, match="orientation verification failed"):
        localize_apriltag_32_chessboard(img_rot, layout)

    # Duplicate board tag ID must fail closed
    img_dup = render_synthetic_apriltag_32_chessboard(
        layout, inject_duplicate_tag=(0, 360.0, 360.0)
    )
    with pytest.raises(SafetyFault, match="Duplicate AprilTag"):
        localize_apriltag_32_chessboard(img_dup, layout)

    # Invalid marker family or non-codebook identity must fail closed
    fake_bad_family = list(obs.detected_markers)
    fake_bad_family[0] = DetectedMarker(
        0,
        fake_bad_family[0].center_uv,
        fake_bad_family[0].corners_uv,
        family="DICT_4X4_50",
    )
    with pytest.raises(SafetyFault, match="Invalid AprilTag family"):
        localize_apriltag_32_chessboard(
            img, layout, pre_detected_markers=fake_bad_family
        )


def test_camera_to_dobot_pipeline_and_physical_motion_lockouts(tmp_path):
    board_pts = [
        [-0.09, -0.09, 0.0],
        [0.09, -0.09, 0.0],
        [0.09, 0.09, 0.0],
        [-0.09, 0.09, 0.0],
    ]
    # Robot base sits at (-210 mm, 0, 0) relative to board center -> board origin is at (+0.21, 0.0, 0.0) m in base frame
    base_pts = [
        [0.12, -0.09, 0.0],
        [0.30, -0.09, 0.0],
        [0.30, 0.09, 0.0],
        [0.12, 0.09, 0.0],
    ]
    ho_board = [[-0.03, 0.03, 0.0], [0.03, -0.03, 0.0]]
    ho_base = [[0.18, 0.03, 0.0], [0.24, -0.03, 0.0]]

    # 1. Synthetic provenance must be rejected when require_measured_hardware=True
    with pytest.raises(SafetyFault, match="SYNTHETIC CALIBRATION REJECTED"):
        register_measured_board_to_dobot_calibration(
            board_pts,
            base_pts,
            heldout_board_3d_m=ho_board,
            heldout_base_3d_m=ho_base,
            arm_side="left",
            provenance="synthetic_test_fixture",
            require_measured_hardware=True,
        )

    # 2. Measured registration succeeds and persists to JSON & YAML
    b2r_json = tmp_path / "base_left_T_board.json"
    b2r_yaml = tmp_path / "base_left_T_board.yaml"
    reg = register_measured_board_to_dobot_calibration(
        board_pts,
        base_pts,
        heldout_board_3d_m=ho_board,
        heldout_base_3d_m=ho_base,
        arm_side="left",
        provenance="measured_calibrated",
        require_measured_hardware=True,
        output_json_path=b2r_json,
        output_yaml_path=b2r_yaml,
    )
    assert reg["status"] == "MEASURED_BOARD_TO_DOBOT_CALIBRATED_MOTION_LOCKED"
    assert reg["physical_motion_locked"] is True
    assert reg["hardware_commands"] == 0
    t_loaded = load_board_to_dobot_calibration_file(b2r_yaml, arm_side="left")
    assert t_loaded.shape == (4, 4)

    # 3. Full 7-stage guarded target proposal pipeline:
    # Camera -> undistortion -> AprilTag detection -> board pose -> board-to-robot -> workspace/IK -> guarded proposal
    layout = AprilTag32ChessboardLayout(square_size_mm=24.0, tag_size_mm=16.0)
    img = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=720, square_px=64, tag_cell_px=5
    )
    intr_measured = CameraIntrinsics(
        camera_id="hikrobot_mv_ce050_30uc_00DA8639425",
        resolution_wh=(720, 720),
        camera_matrix_K=((800.0, 0.0, 360.0), (0.0, 800.0, 360.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.15,
        observation_count=25,
        provenance="measured_calibrated",
    )
    ws_measured = DualDobotWorkspaceConfig(
        base_left_T_board=t_loaded,
        provenance="measured_calibrated",
    )

    proposal = propose_guarded_vision_target(
        img,
        camera_intrinsics=intr_measured,
        board_layout_32=layout,
        workspace_config=ws_measured,
        target_square="e4",
        arm_side="left",
        hover_clearance_z_mm=35.0,
        allow_synthetic_fixture=False,
    )
    assert proposal["status"] == "GUARDED_VISION_TARGET_PROPOSAL_ONLY_MOTION_LOCKED"
    assert len(proposal["pipeline_stages_completed"]) == 7
    assert proposal["safety_lockouts"]["physical_motion_locked"] is True
    assert proposal["safety_lockouts"]["automated_homing_enabled"] is False
    assert proposal["safety_lockouts"]["j4_actuation_enabled"] is False
    assert proposal["safety_lockouts"]["gripper_commands_enabled"] is False
    assert proposal["hardware_commands"] == 0

    # 4. Synthetic camera intrinsics must be blocked when allow_synthetic_fixture=False
    intr_synth = CameraIntrinsics(
        camera_id="synth_cam",
        resolution_wh=(720, 720),
        camera_matrix_K=((800.0, 0.0, 360.0), (0.0, 800.0, 360.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.15,
        observation_count=25,
        provenance="synthetic_test_fixture",
    )
    with pytest.raises(SafetyFault, match="SYNTHETIC CALIBRATION REJECTED"):
        propose_guarded_vision_target(
            img,
            camera_intrinsics=intr_synth,
            board_layout_32=layout,
            workspace_config=ws_measured,
            target_square="e4",
            allow_synthetic_fixture=False,
        )

    # 5. Non-zero J4 wrist rotation or unsafe low hover Z or obstacle collision must fail closed
    with pytest.raises(SafetyFault, match="J4 LOCKOUT"):
        propose_guarded_vision_target(
            img,
            camera_intrinsics=intr_measured,
            board_layout_32=layout,
            workspace_config=ws_measured,
            target_square="e4",
            wrist_r_deg=10.0,
        )
    with pytest.raises(SafetyFault, match="Unsafe hover clearance"):
        propose_guarded_vision_target(
            img,
            camera_intrinsics=intr_measured,
            board_layout_32=layout,
            workspace_config=ws_measured,
            target_square="e4",
            hover_clearance_z_mm=5.0,
        )
    with pytest.raises(SafetyFault, match="obstacle"):
        propose_guarded_vision_target(
            img,
            camera_intrinsics=intr_measured,
            board_layout_32=layout,
            workspace_config=ws_measured,
            target_square="e4",
            obstacles=(
                WorkspaceObstacle(
                    name="test_post",
                    frame="board",
                    center_xy_m=(0.012, -0.012),
                    z_min_m=0.0,
                    z_max_m=0.10,
                    radius_m=0.05,
                ),
            ),
        )


def test_cli_calibration_and_apriltag_32_board_subcommands(tmp_path):
    spec = ChessboardPatternSpec(square_size_mm=25.0, internal_corners_wh=(7, 7))
    img_dir = tmp_path / "raw_chessboard_views"
    img_dir.mkdir()
    for idx, (rv, tv) in enumerate(
        [
            ((0.10, -0.08, 0.05), (-80.0, -80.0, 390.0)),
            ((-0.14, 0.12, -0.20), (-65.0, -70.0, 415.0)),
            ((0.08, 0.15, 0.25), (-90.0, -65.0, 400.0)),
            ((-0.12, -0.14, -0.30), (-70.0, -90.0, 425.0)),
        ]
    ):
        im, _ = render_synthetic_chessboard_calibration_view(
            spec, resolution_wh=(640, 480), rvec=rv, tvec_mm=tv
        )
        save_png_image(img_dir / f"cb_{idx:02d}.png", im)

    # 1. CLI capture-calibration
    cap_out = tmp_path / "cli_cap_out"
    res_cap = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "capture-calibration",
            "--image-dir",
            str(img_dir),
            "--square-size-mm",
            "25.0",
            "--min-captures",
            "3",
            "--target-captures",
            "4",
            "--max-captures",
            "4",
            "--headless",
            "--output",
            str(cap_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_cap.returncode == 0, res_cap.stderr
    cap_manifest = cap_out / "capture_manifest.json"
    assert cap_manifest.is_file()

    # 2. CLI calibrate-camera from manifest + YAML + undistort preview
    cal_out = tmp_path / "cli_cal_out"
    res_cal = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "calibrate-camera",
            "--manifest",
            str(cap_manifest),
            "--square-size-mm",
            "25.0",
            "--min-views",
            "3",
            "--provenance",
            "synthetic_test_fixture",
            "--undistort-preview",
            "--output",
            str(cal_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_cal.returncode == 0, res_cal.stderr
    assert (cal_out / "camera_intrinsics.json").is_file()
    assert (cal_out / "camera_intrinsics.yaml").is_file()
    assert (cal_out / "undistorted_preview.png").is_file()

    # 3. CLI undistort-camera
    undist_out = tmp_path / "cli_undist_out"
    res_undist = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "undistort-camera",
            "--intrinsics",
            str(cal_out / "camera_intrinsics.yaml"),
            "--image",
            str(img_dir / "cb_00.png"),
            "--output",
            str(undist_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_undist.returncode == 0, res_undist.stderr
    assert (undist_out / "undistorted_comparison.png").is_file()

    # 4. CLI verify-apriltag-board
    layout = AprilTag32ChessboardLayout(square_size_mm=24.0, tag_size_mm=16.0)
    board32_png = tmp_path / "board32.png"
    save_png_image(
        board32_png,
        render_synthetic_apriltag_32_chessboard(
            layout, image_size_px=640, square_px=56, tag_cell_px=4
        ),
    )
    v32_out = tmp_path / "cli_v32_out"
    res_v32 = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "verify-apriltag-board",
            "--image",
            str(board32_png),
            "--square-size-mm",
            "24.0",
            "--tag-size-mm",
            "16.0",
            "--require-all-32",
            "--headless",
            "--output",
            str(v32_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_v32.returncode == 0, res_v32.stderr
    v32_summary = json.loads((v32_out / "result.json").read_text(encoding="utf-8"))
    assert v32_summary["status"] == "APRILTAG_32_BOARD_VERIFICATION_COMPLETE"
    assert v32_summary["latest_observation"]["detected_board_tag_count"] == 32
    assert (v32_out / "annotated_apriltag_32_board.png").is_file()

    # 5. CLI inspect-calibration
    insp_out = tmp_path / "cli_insp_out"
    res_insp = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "inspect-calibration",
            "--intrinsics",
            str(cal_out / "camera_intrinsics.yaml"),
            "--output",
            str(insp_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_insp.returncode == 0, res_insp.stderr
    insp_summary = json.loads((insp_out / "result.json").read_text(encoding="utf-8"))
    assert insp_summary["status"] == "CALIBRATION_INSPECTION_COMPLETE"
    assert insp_summary["hardware_commands"] == 0
