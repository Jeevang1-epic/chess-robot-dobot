import json
import os
from pathlib import Path
import subprocess
import sys
import chess
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from chess_robot_core import BoardGeometry
from chess_robot_hardware.camera_pipeline import (
    APRILTAG_36H11_PATTERNS,
    ARUCO_4X4_PATTERNS,
    DEFAULT_APRILTAG_CORNER_IDS,
    SUPPLIED_APRILTAG_36H11_IDS,
    AprilTagBoardLayout,
    CameraInputConfig,
    CameraIntrinsics,
    CameraSource,
    OverheadCameraObserver,
    analyze_apriltag_frame,
    board_xy_to_pixel,
    calibrate_camera_intrinsics,
    calibrate_camera_to_robot,
    detect_apriltag_36h11_markers,
    detect_aruco_markers,
    draw_apriltag_overlay,
    image_uv_to_square,
    load_png_grayscale,
    localize_board_from_markers,
    localize_board_with_layout,
    pixel_to_board_xy,
     project_points_2d,
    render_apriltag_36h11,
    render_aruco_marker,
    render_synthetic_overhead_board,
    resolve_tag_to_piece,
    save_png_image,
    square_to_image_uv,
)
from chess_robot_hardware.chess_logic import occupancy
from chess_robot_hardware.coordinator import AutonomousCoordinator
from chess_robot_hardware.dobot_adapter import (
    CMD_GET_POSE,
    COORDINATE_FRAMES,
    DOBOT_CONFIRMED_HARDWARE_ARMS,
    DobotAlarmState,
    DobotDriver,
    DobotKinematics,
    DobotLimits,
    DobotUSBTransport,
    DualDobotPerceptionMapper,
    DualDobotWorkspaceConfig,
    MockDobotSerial,
    ReadOnlySerialGuard,
    SingleDobotCommissioningController,
    compute_checksum,
    decode_packet,
    discover_dobot_ports,
    encode_packet,
    resolve_dual_dobot_ports_from_records,
    verify_dobot_port_serial,
)
from chess_robot_hardware.geometry import BoardCalibration
from chess_robot_hardware.planning import PieceSpec, Planner
from chess_robot_hardware.safety import SafetyFault

ROOT = Path(__file__).parents[1]


@pytest.fixture
def dobot_fixture():
    cfg = json.loads((ROOT / "config/dobot_dry_run.json").read_text(encoding="utf-8"))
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
    limits = DobotLimits(**lim_cfg)
    return cfg, planner, limits


def test_dobot_v2_packet_framing_and_checksum():
    frame = encode_packet(CMD_GET_POSE, rw=False, is_queued=False, params=b"")
    assert frame[:2] == b"\xaa\xaa"
    assert frame[2] == 2
    cmd_id, ctrl, params = decode_packet(frame)
    assert cmd_id == CMD_GET_POSE and ctrl == 0 and params == b""

    # Corrupt checksum must fail closed
    bad = bytearray(frame)
    bad[-1] ^= 0x01
    with pytest.raises(SafetyFault, match="checksum mismatch"):
        decode_packet(bytes(bad))

    # Truncated frame must fail closed
    with pytest.raises(SafetyFault, match="length mismatch"):
        decode_packet(frame[:-1])

    # Bad header must fail closed
    with pytest.raises(SafetyFault, match="header"):
        decode_packet(b"\x00\x00\x02\x0a\x00\xf6")


def test_dobot_4dof_kinematics_all_64_squares(dobot_fixture):
    _, planner, limits = dobot_fixture
    kin = DobotKinematics(limits)

    # Every square a1..h8 and capture slot in the dry-run setup must round-trip FK/IK
    for f in "abcdefgh":
        for r in "12345678":
            sq = f"{f}{r}"
            xyz_m = planner.tool_at(sq, "p")
            q_deg = kin.ik(xyz_m, r_deg=15.0)
            fk_m = kin.fk(q_deg)
            assert fk_m == pytest.approx(xyz_m, abs=1e-6)

    # Out of radial reach, below safe Z, and joint coupling violations fail closed
    with pytest.raises(SafetyFault, match="radial reach"):
        kin.ik_mm(400.0, 0.0, 20.0, 0.0)
    with pytest.raises(SafetyFault, match="minimum safe plane"):
        kin.ik_mm(200.0, 0.0, -45.0, 0.0)
    with pytest.raises(SafetyFault, match="coupling"):
        limits.validate_joints(0.0, 80.0, 10.0, 0.0)


def test_dobot_alarm_bitmask_decoding():
    clean = DobotAlarmState.from_bytes(bytes(16))
    assert not clean.has_alarm and clean.active_indices == ()

    raw = bytearray(16)
    raw[0] = 0x01  # code 0x00
    raw[4] = 0x01  # code 0x20 (Plan/interpolation IK alarm)
    raw[9] = 0x02  # code 0x49 = 73 (Parallelogram negative limit alarm)
    alarmed = DobotAlarmState.from_bytes(bytes(raw))
    assert alarmed.has_alarm
    assert 0x20 in alarmed.active_indices
    assert 0x49 in alarmed.active_indices
    assert any("inverse kinematics" in d for d in alarmed.descriptions)
    assert "Parallelogram negative limit alarm" in alarmed.descriptions


def test_com5_controller_readonly_diagnostics_on_retracted_alarmed_arm():
    ctrl = SingleDobotCommissioningController(connected_port="COM5")
    assert ctrl.limits.command_timeout_s >= 10.0
    sim = MockDobotSerial(
        ctrl.limits,
        initial_xyz_mm=(165.0, 0.0, 40.0),
        initial_r_deg=0.0,
        device_sn="DT1426010297",
        device_version=(4, 0, 5),
    )
    # Match live COM5 retracted + parallelogram negative limit (0x49) state
    sim.pose_mm_deg = [100.0023, 0.0, -11.5302, 0.0, 0.0, 7.7017, 81.3099, 0.0]
    sim.alarm_bytes[9] = 0x02
    guarded = ReadOnlySerialGuard(sim)

    diag = ctrl.inspect_power_and_controller_status_readonly(guarded, clock=sim.clock)
    assert diag["status"] == "READ_ONLY_CONTROLLER_DIAGNOSTICS_CAPTURED"
    assert diag["eeprom_device_sn"] == "DT1426010297"
    assert diag["firmware_version"] == "4.0.5"
    assert diag["arm_ready"] is False
    assert diag["active_alarm_indices"] == [0x49]
    assert diag["active_alarm_descriptions"] == ["Parallelogram negative limit alarm"]
    assert diag["pose_mm_deg"]["x_mm"] == pytest.approx(100.0023, abs=1e-3)
    assert diag["pose_mm_deg"]["z_mm"] == pytest.approx(-11.5302, abs=1e-3)
    assert len(diag["readiness_blockers"]) >= 3
    assert diag["write_commands_sent"] == 0
    assert diag["motion_commands_sent"] == 0
    assert guarded.read_queries_sent == 10
    assert guarded.blocked_writes == 0


def test_com5_clear_alarms_blocks_on_limit_and_clears_when_safe():
    ctrl = SingleDobotCommissioningController(connected_port="COM5")
    sim_retracted = MockDobotSerial(
        ctrl.limits, initial_xyz_mm=(165.0, 0.0, 40.0), initial_r_deg=0.0
    )
    sim_retracted.pose_mm_deg = [100.0023, 0.0, -11.5302, 0.0, 0.0, 7.7017, 81.3099, 0.0]
    sim_retracted.alarm_bytes[9] = 0x02

    with pytest.raises(SafetyFault, match="ALARM CLEAR BLOCKED"):
        ctrl.clear_alarms_after_reposition(
            sim_retracted, confirm_repositioned=True, clock=sim_retracted.clock
        )

    sim_safe = MockDobotSerial(
        ctrl.limits, initial_xyz_mm=(165.0, 0.0, 40.0), initial_r_deg=0.0
    )
    sim_safe.alarm_bytes[9] = 0x02  # Latched alarm after manual free-space reposition
    res = ctrl.clear_alarms_after_reposition(
        sim_safe, confirm_repositioned=True, clock=sim_safe.clock
    )
    assert res["status"] == "ALARMS_CLEARED_ARM_READY"
    assert res["active_alarms_before"] == [0x49]
    assert res["active_alarms_after"] == []
    assert res["arm_ready"] is True
    assert res["motion_commands_sent"] == 0


def test_verify_dobot_port_serial_rejects_mismatch():
    records = [
        {"device": "COM5", "serial_number": "598C001199"},
        {"device": "COM6", "serial_number": "58E9040942"},
    ]
    rec = verify_dobot_port_serial("COM5", expected_serial="598C001199", port_records=records)
    assert rec["serial_number"] == "598C001199"
    with pytest.raises(SafetyFault, match="SERIAL MISMATCH"):
        verify_dobot_port_serial("COM6", expected_serial="598C001199", port_records=records)


@pytest.mark.parametrize(
    "fault,expected_match",
    [
        ("alarm_active", "Active Dobot hardware alarms"),
        ("corrupt_checksum", "checksum mismatch"),
        ("serial_timeout", "timeout or invalid frame header"),
        ("slow_serial_read", "freshness budget"),
        ("serial_disconnect", "disconnect"),
        ("nan_pose", "Nonfinite Dobot"),
        ("queue_stuck", "Timed out waiting for Dobot queued command"),
        ("pose_tracking_error", "endpoint tracking error"),
    ],
)
def test_dobot_transport_faults_fail_closed(dobot_fixture, fault, expected_match):
    _, _, limits = dobot_fixture
    serial_sim = MockDobotSerial(limits, faults=(fault,))
    transport = DobotUSBTransport(
        serial_sim, limits, allow_writes=True, clock=serial_sim.clock
    )
    with pytest.raises((SafetyFault, OSError), match=expected_match):
        if fault in ("queue_stuck", "pose_tracking_error"):
            transport.move_ptp_mm(210.0, 10.0, 50.0, 0.0)
        else:
            transport.get_pose()
    assert transport.faulted


def test_dobot_writes_disabled_by_default_and_end_effectors(dobot_fixture):
    _, _, limits = dobot_fixture
    serial_sim = MockDobotSerial(limits)
    read_only = DobotUSBTransport(serial_sim, limits, clock=serial_sim.clock)
    pose = read_only.get_pose()
    assert pose.x_mm == pytest.approx(200.0)
    with pytest.raises(SafetyFault, match="writes are disabled"):
        read_only.move_ptp_mm(205.0, 0.0, 60.0, 0.0)

    writable = DobotUSBTransport(
        serial_sim, limits, allow_writes=True, clock=serial_sim.clock
    )
    writable.set_end_effector("gripper", active=True)
    assert serial_sim.gripper_enabled and serial_sim.gripper_closed
    writable.set_end_effector("suction", active=True)
    assert serial_sim.suction_enabled and serial_sim.suction_active


def test_discover_dobot_ports_filters_usb_bridges(tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    by_id = dev / "serial" / "by-id"
    sys_tty = tmp_path / "sys" / "class" / "tty"
    by_id.mkdir(parents=True)
    sys_tty.mkdir(parents=True)
    monkeypatch.setattr("stat.S_ISCHR", lambda mode: True)

    # Port 0: Silicon Labs CP210x Dobot bridge (10c4:ea60)
    (dev / "ttyUSB0").write_text("")
    usb0_link = by_id / "usb-Silicon_Labs_CP2102_USB_to_UART_Bridge-if00"
    try:
        usb0_link.symlink_to("../../ttyUSB0")
    except OSError:
        usb0_link.write_text("../../ttyUSB0", encoding="utf-8")
    # Port 1: Unrelated serial device
    (dev / "ttyACM0").write_text("")
    acm0_link = by_id / "usb-Generic_Mouse_Adapter-if00"
    try:
        acm0_link.symlink_to("../../ttyACM0")
    except OSError:
        acm0_link.write_text("../../ttyACM0", encoding="utf-8")

    ports = discover_dobot_ports(dev_root=dev, sys_tty_root=sys_tty)
    assert len(ports) == 1
    assert "Silicon_Labs" in ports[0].path


def test_aruco_detection_localization_and_camera_observer():
    board_geom = BoardGeometry(0.02, 0.01)
    board = chess.Board()
    img = render_synthetic_overhead_board(occupancy(board), board_geom)

    markers = detect_aruco_markers(img)
    assert [m.marker_id for m in markers] == [0, 1, 2, 3]
    loc = localize_board_from_markers(markers, board_geom)
    assert loc.max_reprojection_error_m < 1e-6

    observer = OverheadCameraObserver(
        board_geom,
        lambda: (5.0, img),
        minimum_confidence=0.99,
    )
    obs = observer.observe()
    obs.verify(occupancy(board), now=5.1)
    assert len(obs.pieces) == 32 and obs.confidence >= 0.99

    # Missing marker -> fail closed
    with pytest.raises(SafetyFault, match="Missing required board ArUco"):
        localize_board_from_markers(markers[:3], board_geom)

    # Occluded square -> fail closed on confidence check
    occluded_img = render_synthetic_overhead_board(
        occupancy(board), board_geom, occlude_square="e4"
    )
    bad_observer = OverheadCameraObserver(
        board_geom,
        lambda: (5.0, occluded_img),
        minimum_confidence=0.99,
    )
    with pytest.raises(SafetyFault, match="Uncertain piece recognition"):
        bad_observer.observe()


def test_camera_to_robot_rigid_calibration():
    cam_pts = np.array(
        [[0.0, 0.0, 0.5], [0.1, 0.0, 0.5], [0.0, 0.1, 0.5], [0.1, 0.1, 0.5]]
    )
    held_cam = np.array([[0.05, 0.02, 0.5], [0.03, 0.08, 0.5]])
    r = Rotation.from_euler("xyz", [3.14159265, 0.0, 0.2]).as_matrix()
    t_vec = np.array([0.215, 0.01, 0.48])
    base_pts = cam_pts @ r.T + t_vec
    held_base = held_cam @ r.T + t_vec

    cal = calibrate_camera_to_robot(
        cam_pts,
        base_pts,
        heldout_camera_m=held_cam,
        heldout_base_m=held_base,
        max_error_m=1e-6,
    )
    assert cal["max_heldout_error_m"] < 1e-9

    # Perturbed held-out point -> fail closed
    bad_held = held_base.copy()
    bad_held[0, 2] += 0.02
    with pytest.raises(SafetyFault, match="held-out calibration error"):
        calibrate_camera_to_robot(
            cam_pts,
            base_pts,
            heldout_camera_m=held_cam,
            heldout_base_m=bad_held,
            max_error_m=0.001,
        )


def _make_coordinator(
    dobot_fixture,
    *,
    board=None,
    end_effector="gripper",
    driver_faults=(),
    occlude_pre=None,
    occlude_post=None,
    corrupt_post_square=None,
    stockfish_path=None,
):
    cfg, planner, limits = dobot_fixture
    board = board or chess.Board()
    serial_sim = MockDobotSerial(
        limits,
        initial_xyz_mm=tuple(cfg["robot"]["initial_xyz_mm"]),
        initial_r_deg=float(cfg["robot"]["initial_r_deg"]),
    )
    transport = DobotUSBTransport(
        serial_sim, limits, allow_writes=True, clock=serial_sim.clock
    )
    driver = DobotDriver(
        transport,
        board,
        planner,
        end_effector_type=end_effector,
        mode="dry_run",
        faults=driver_faults,
    )
    board_geom = BoardGeometry(
        planner.calibration.square_size_m, planner.calibration.thickness_m
    )
    call_count = {"n": 0}

    def _frame_provider():
        call_count["n"] += 1
        pieces = {
            sq: p for sq, p in driver.world.items() if not sq.startswith("capture_")
        }
        if call_count["n"] > 1 and corrupt_post_square:
            pieces.pop(corrupt_post_square, None)
        occlude = occlude_pre if call_count["n"] == 1 else occlude_post
        img = render_synthetic_overhead_board(
            pieces, board_geom, occlude_square=occlude
        )
        return driver.now(), img

    observer = OverheadCameraObserver(board_geom, _frame_provider)
    coordinator = AutonomousCoordinator(
        board, observer, planner, driver, stockfish_path=stockfish_path
    )
    return coordinator, driver, serial_sim


@pytest.mark.parametrize("end_effector", ["gripper", "suction"])
def test_autonomous_coordinator_sequence_and_capture(dobot_fixture, end_effector):
    coordinator, driver, serial_sim = _make_coordinator(
        dobot_fixture, end_effector=end_effector
    )
    for move in ("e2e4", "d7d5", "e4d5"):
        res = coordinator.run_turn(uci_override=move)
        assert res["status"] == "DRY_RUN_AUTONOMOUS_TURN_VERIFIED"
        assert res["hardware_commands"] == 0
    assert coordinator.board.piece_at(chess.D5).symbol() == "P"
    assert driver.world["capture_1"] == "p"
    assert len(serial_sim.frames_received) > 30


def test_autonomous_coordinator_castling(dobot_fixture):
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    coordinator, driver, _ = _make_coordinator(dobot_fixture, board=board)
    res = coordinator.run_turn(uci_override="e1g1")
    assert res["stages"] == 24
    assert driver.world == occupancy(coordinator.board)


@pytest.mark.parametrize(
    "scenario,expected_match",
    [
        ("uncertain_pre_camera", "Uncertain piece recognition"),
        ("grasp_fault", "Grasp verification failed"),
        ("support_fault", "Support verification failed"),
        ("collision_fault", "collision"),
        ("uncertain_post_camera", "Uncertain piece recognition"),
        ("mismatched_post_camera", "Observed board disagrees"),
    ],
)
def test_uncertainty_or_verification_failure_never_updates_state(
    dobot_fixture, scenario, expected_match
):
    coordinator, driver, _ = _make_coordinator(
        dobot_fixture,
        driver_faults=(
            ("grasp",)
            if scenario == "grasp_fault"
            else ("support",)
            if scenario == "support_fault"
            else ("collision",)
            if scenario == "collision_fault"
            else ()
        ),
        occlude_pre="e2" if scenario == "uncertain_pre_camera" else None,
        occlude_post="e4" if scenario == "uncertain_post_camera" else None,
        corrupt_post_square="e4" if scenario == "mismatched_post_camera" else None,
    )
    initial_fen = coordinator.board.fen()
    with pytest.raises(SafetyFault, match=expected_match):
        coordinator.run_turn(uci_override="e2e4")

    # Chess state must remain untouched, driver stopped, and coordinator latched
    assert coordinator.board.fen() == initial_fen
    assert coordinator.blocked and driver.stopped
    if scenario in ("uncertain_pre_camera", "collision_fault"):
        assert driver.commands == 0

    with pytest.raises(SafetyFault, match="Coordinator blocked"):
        coordinator.run_turn(uci_override="e2e4")


@pytest.mark.skipif(
    not os.environ.get("STOCKFISH_EXECUTABLE"),
    reason="Set STOCKFISH_EXECUTABLE to run full Stockfish->Dobot->Camera loop",
)
def test_real_stockfish_autonomous_dobot_turn(dobot_fixture):
    coordinator, _, _ = _make_coordinator(
        dobot_fixture, stockfish_path=os.environ["STOCKFISH_EXECUTABLE"]
    )
    res = coordinator.run_turn()
    assert res["status"] == "DRY_RUN_AUTONOMOUS_TURN_VERIFIED"
    assert res["stages"] == 12 and res["hardware_commands"] == 0
    assert coordinator.board.fen() != chess.STARTING_FEN


def test_cli_dobot_dry_run(tmp_path):
    out_dir = tmp_path / "dobot_cli_out"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "dobot-dry-run",
            "--config",
            str(ROOT / "config/dobot_dry_run.json"),
            "--moves",
            "e2e4",
            "e7e5",
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env={
            **os.environ,
            "PATH": "/usr/bin",
            "PYTHONPATH": str(ROOT),
        },
        timeout=25,
    )
    assert res.returncode == 0, res.stderr
    summary = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert summary["status"] == "DOBOT_DRY_RUN_ONLY"
    assert len(summary["results"]) == 2
    assert summary["hardware_commands"] == 0
    assert summary["binary_frames_sent"] > 20


@pytest.mark.parametrize("expected_id", SUPPLIED_APRILTAG_36H11_IDS)
def test_supplied_apriltag_36h11_pngs_and_rotations(expected_id):
    sample_dir = ROOT.parents[1] / "docs/dobot-integration-01/apriltag_36h11_samples"
    png_path = sample_dir / f"tag36h11_{expected_id}.png"
    assert png_path.is_file(), f"Missing supplied AprilTag PNG: {png_path}"

    img = load_png_grayscale(png_path)
    assert img.shape == (1056, 816)

    # Every 90-degree rotation (0, 90, 180, 270 deg) must decode the exact same tag36h11 ID
    for rot_k in range(4):
        rotated = np.rot90(img, k=rot_k)
        detected = detect_apriltag_36h11_markers(rotated)
        assert len(detected) == 1
        assert detected[0].family == "tag36h11"
        assert detected[0].marker_id == expected_id


def test_apriltag_36h11_board_localization_and_piece_mapping_guard():
    board_geom = BoardGeometry(0.02, 0.01)
    board = chess.Board()
    img = render_synthetic_overhead_board(
        occupancy(board),
        board_geom,
        marker_family="tag36h11",
        corner_ids=DEFAULT_APRILTAG_CORNER_IDS,
    )
    markers = detect_apriltag_36h11_markers(img)
    assert [m.marker_id for m in markers] == [173, 174, 175, 176]
    assert all(m.family == "tag36h11" for m in markers)

    observer = OverheadCameraObserver(
        board_geom,
        lambda: (10.0, img),
        corner_ids=DEFAULT_APRILTAG_CORNER_IDS,
        marker_family="tag36h11",
    )
    obs = observer.observe()
    obs.verify(occupancy(board), now=10.1)
    assert len(obs.pieces) == 32

    # Must not claim piece identity from AprilTag ID when mapping is UNKNOWN / None
    with pytest.raises(SafetyFault, match="UNKNOWN / unconfigured"):
        resolve_tag_to_piece(177, None)
    assert resolve_tag_to_piece(177, {177: "N"}) == "N"


def test_live_captured_dual_dobot_hardware_snapshot_and_dual_frames():
    snap_path = (
        ROOT.parents[1]
        / "docs/dobot-integration-01/live-hardware-snapshot-20261110.json"
    )
    assert snap_path.is_file()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    ports_by_dev = {p["device"]: p for p in snap["com_ports_discovered"]}

    # Verify firmware wrist-center FK matches live COM5 (left) and COM6 (right) telemetry to < 0.001 mm
    wrist_kin = DobotKinematics(
        DobotLimits(tool_offset_r_mm=0.0, radial_reach_mm=(80.0, 282.0))
    )
    for side, expected_port, expected_ser in (
        ("left", "COM5", "598C001199"),
        ("right", "COM6", "58E9040942"),
    ):
        arm = snap["arms"][side]
        assert arm["port"] == expected_port
        assert arm["motion_commands_sent"] == 0
        assert arm["write_commands_sent"] == 0
        assert ports_by_dev[expected_port]["serial_number"] == expected_ser
        assert arm["connected"] is True
        assert arm["active_alarm_bits"] == []
        assert len(arm["pose_samples"]) == 5
        for s in arm["pose_samples"]:
            fk_x, fk_y, fk_z, _ = wrist_kin.fk_mm(
                s["j1"], s["j2"], s["j3"], s["j4"]
            )
            assert fk_x == pytest.approx(s["x"], abs=1e-3)
            assert fk_y == pytest.approx(s["y"], abs=1e-3)
            assert fk_z == pytest.approx(s["z"], abs=1e-3)

    # DualDobotWorkspaceConfig must separate Left and Right frames and fail closed while unmeasured
    dual_cfg = DualDobotWorkspaceConfig()
    assert dual_cfg.left_port == DOBOT_CONFIRMED_HARDWARE_ARMS["left"]["windows_port"]
    assert dual_cfg.right_port == DOBOT_CONFIRMED_HARDWARE_ARMS["right"]["windows_port"]
    with pytest.raises(SafetyFault, match="UNKNOWN / unmeasured"):
        dual_cfg.require_arm_transform("left")
    with pytest.raises(SafetyFault, match="UNKNOWN / unmeasured"):
        dual_cfg.require_arm_transform("right")


def test_multiple_simultaneous_apriltags_and_orientation_metrics():
    canvas = np.full((260, 360), 245, dtype=np.uint8)
    ids_and_rot = [(173, 0, 20, 20), (178, 1, 20, 140), (196, 2, 130, 20), (200, 3, 130, 140)]
    for tid, rot_k, r0, c0 in ids_and_rot:
        tag = np.rot90(render_apriltag_36h11(tid, cell_px=6), k=rot_k)
        h, w = tag.shape
        canvas[r0 : r0 + h, c0 : c0 + w] = tag

    rep = analyze_apriltag_frame(canvas, timestamp_s=12.5, source_description="multi_test")
    assert rep.status == "TAGS_DETECTED"
    assert rep.detected_count == 4
    assert [m.marker_id for m in rep.markers] == [173, 178, 196, 200]
    by_id = {m.marker_id: m for m in rep.markers}
    assert by_id[173].orientation_deg == pytest.approx(0.0, abs=1.0)
    assert by_id[178].orientation_deg == pytest.approx(-90.0, abs=1.0)
    assert abs(by_id[196].orientation_deg) == pytest.approx(180.0, abs=1.0)
    assert by_id[200].orientation_deg == pytest.approx(90.0, abs=1.0)
    assert all(m.perimeter_px > 100.0 for m in rep.markers)

    # Duplicate tag ID at a second location must fail closed
    dup_canvas = canvas.copy()
    tag173 = render_apriltag_36h11(173, cell_px=6)
    dup_canvas[130 : 130 + tag173.shape[0], 260 : 260 + tag173.shape[1]] = tag173
    with pytest.raises(SafetyFault, match="Duplicate AprilTag tag36h11 marker ID 173"):
        detect_apriltag_36h11_markers(dup_canvas)


def test_camera_source_failure_modes_and_diagnostics(tmp_path):
    # Invalid camera index
    with pytest.raises(SafetyFault, match="Invalid camera index"):
        CameraInputConfig(source_type="webcam", camera_index=-1)
    with pytest.raises(SafetyFault, match="Invalid camera index"):
        CameraInputConfig(source_type="webcam", camera_index=True)

    # Missing image path
    with pytest.raises(SafetyFault, match="does not exist"):
        with CameraSource(
            CameraInputConfig(source_type="image", input_path=tmp_path / "missing.png")
        ):
            pass

    # Empty image directory -> No frames arrived
    empty_dir = tmp_path / "empty_imgs"
    empty_dir.mkdir()
    with pytest.raises(SafetyFault, match="No frames arrived"):
        with CameraSource(CameraInputConfig(source_type="image", input_path=empty_dir)):
            pass

    # Simulated webcam unavailable, empty stream, and mid-stream disconnect
    class _FakeCap:
        def __init__(self, opened=True, frames=()):
            self._opened = opened
            self._frames = list(frames)

        def isOpened(self):
            return self._opened

        def read(self):
            if not self._frames:
                return False, None
            return True, self._frames.pop(0)

        def set(self, *_):
            return True

        def release(self):
            self._opened = False

    with pytest.raises(SafetyFault, match="Camera unavailable"):
        with CameraSource(
            CameraInputConfig(source_type="webcam", camera_index=3),
            capture_factory=lambda _: _FakeCap(opened=False),
        ):
            pass

    with pytest.raises(SafetyFault, match="No frames arrived"):
        with CameraSource(
            CameraInputConfig(source_type="webcam", camera_index=0),
            capture_factory=lambda _: _FakeCap(opened=True, frames=[]),
        ) as src:
            src.read_frame()

    good_frame = np.full((64, 64), 120, dtype=np.uint8)
    with CameraSource(
        CameraInputConfig(source_type="webcam", camera_index=0),
        capture_factory=lambda _: _FakeCap(opened=True, frames=[good_frame]),
    ) as src:
        pkt = src.read_frame()
        assert pkt is not None and pkt.resolution_wh == (64, 64)
        with pytest.raises(SafetyFault, match="Camera disconnected"):
            src.read_frame()

    # Low-light / low-contrast diagnostic and unsupported family guard
    dark_img = np.full((64, 64), 5, dtype=np.uint8)
    rep_dark = analyze_apriltag_frame(dark_img)
    assert rep_dark.status == "LOW_LIGHT_OR_CONTRAST"
    with pytest.raises(SafetyFault, match="Unsupported marker family"):
        analyze_apriltag_frame(dark_img, marker_family="DICT_4X4_50")

    # Recorded .npz video sequence playback
    npz_path = tmp_path / "recorded.npz"
    f0 = np.full((80, 100), 240, dtype=np.uint8)
    t199 = render_apriltag_36h11(199, cell_px=6)
    f0[10 : 10 + t199.shape[0], 10 : 10 + t199.shape[1]] = t199
    np.savez(npz_path, frames=np.stack([f0, f0], axis=0))
    with CameraSource(CameraInputConfig(source_type="video", input_path=npz_path)) as vsrc:
        p0 = vsrc.read_frame()
        p1 = vsrc.read_frame()
        p2 = vsrc.read_frame()
        assert p0 is not None and p1 is not None and p2 is None
        assert vsrc.hardware_commands == 0


def test_camera_intrinsic_calibration_and_missing_calibration_gates():
    # Template must fail closed with NOT CALIBRATED
    tmpl = json.loads(
        (ROOT / "config/camera_calibration_template.json").read_text(encoding="utf-8")
    )
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        CameraIntrinsics.from_dict(tmpl)

    # Fewer than 3 planar views must fail closed
    with pytest.raises(SafetyFault, match="at least 3 paired planar observation views"):
        calibrate_camera_intrinsics([], [], (640, 480))

    # Generate 4 synthetic planar calibration views from a pinhole camera K
    k_true = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    gx, gy = np.meshgrid(np.linspace(-0.09, 0.09, 5), np.linspace(-0.09, 0.09, 4))
    obj_pts = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]

    obj_views = []
    img_views = []
    for euler in (
        (0.15, -0.10, 0.05),
        (-0.18, 0.12, -0.20),
        (0.10, 0.20, 0.35),
        (-0.12, -0.18, -0.40),
    ):
        r_mat = Rotation.from_euler("xyz", euler).as_matrix()
        t_vec = np.array([0.01, -0.01, 0.45])
        cam_pts = obj_pts @ r_mat.T + t_vec
        hom = (cam_pts / cam_pts[:, 2:3]) @ k_true.T
        obj_views.append(obj_pts)
        img_views.append(hom[:, :2])

    intr = calibrate_camera_intrinsics(
        obj_views,
        img_views,
        (640, 480),
        camera_id="laptop_usb_cam",
        provenance="synthetic_test_fixture",
    )
    assert intr.reprojection_error_px < 1e-3
    assert intr.observation_count == 4
    roundtrip = CameraIntrinsics.from_dict(intr.to_dict())
    assert roundtrip.resolution_wh == (640, 480)


def test_board_coordinate_mapping_and_layout_validation():
    # Invalid / incomplete layouts must fail closed
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        AprilTagBoardLayout(
            corner_tag_ids={"a1": 173, "h1": 174, "h8": 175},
            square_size_m=0.025,
            thickness_m=0.01,
        )
    with pytest.raises(SafetyFault, match="distinct tag IDs"):
        AprilTagBoardLayout(
            corner_tag_ids={"a1": 173, "h1": 173, "h8": 175, "a8": 176},
            square_size_m=0.025,
            thickness_m=0.01,
        )
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        AprilTagBoardLayout(
            corner_tag_ids={"a1": 173, "h1": 174, "h8": 175, "a8": 176},
            square_size_m=None,  # type: ignore[arg-type]
            thickness_m=0.01,
        )

    layout = AprilTagBoardLayout(
        corner_tag_ids={"a1": 173, "h1": 174, "h8": 175, "a8": 176},
        square_size_m=0.02,
        thickness_m=0.01,
        margin_m=0.025,
    )
    img = render_synthetic_overhead_board(
        occupancy(chess.Board()),
        layout.board_geometry,
        marker_family="tag36h11",
        corner_ids=layout.corner_tag_ids,
    )
    markers = detect_apriltag_36h11_markers(img)
    loc = localize_board_with_layout(markers, layout)

    for sq in ("a1", "e2", "e4", "d5", "h8"):
        u, v = square_to_image_uv(loc, layout.board_geometry, sq)
        assert image_uv_to_square(loc, layout.board_geometry, u, v) == sq
        bx, by = pixel_to_board_xy(loc, u, v)
        u2, v2 = board_xy_to_pixel(loc, bx, by)
        assert (u2, v2) == pytest.approx((u, v), abs=1e-6)

    # Pixel outside the 8x8 board (e.g., on the outer corner marker) returns None
    au, av = loc.marker_centers_uv["a1"]
    assert image_uv_to_square(loc, layout.board_geometry, au, av) is None


def test_dual_dobot_perception_mapper_and_dynamic_port_resolution():
    # Even if Windows reassigns COM5/COM6 to COM8/COM9 after USB reconnect,
    # serial numbers 598C001199 (left) and 58E9040942 (right) resolve accurately
    reassigned_records = [
        {"device": "COM8", "serial_number": "58E9040942"},
        {"device": "COM9", "serial_number": "598C001199"},
    ]
    resolved = resolve_dual_dobot_ports_from_records(reassigned_records)
    assert resolved == {"left": "COM9", "right": "COM8"}

    # Missing arm serial fails closed
    with pytest.raises(SafetyFault, match="Unable to resolve dual Dobot ports"):
        resolve_dual_dobot_ports_from_records([{"device": "COM9", "serial_number": "598C001199"}])

    # Uncalibrated mapper must report NOT_CALIBRATED and block board->robot transforms
    uncal_mapper = DualDobotPerceptionMapper()
    readiness = uncal_mapper.milestone_readiness_report(apriltag_detection_verified=True)
    assert readiness["coordinate_frames"] == list(COORDINATE_FRAMES)
    assert readiness["overall_calibration_status"] == "NOT_CALIBRATED"
    assert readiness["hardware_commands"] == 0
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        uncal_mapper.board_to_left_robot_mm([0.0, 0.0, 0.01])
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        uncal_mapper.board_to_right_robot_mm([0.0, 0.0, 0.01])

    # When rigid 4x4 transforms are provided for Left and Right arms, perception mapping succeeds with 0 hardware commands
    t_left = np.eye(4)
    t_left[:3, 3] = [0.20, -0.02, 0.01]
    t_right = np.eye(4)
    t_right[:3, 3] = [0.20, 0.02, 0.01]
    cal_ws = DualDobotWorkspaceConfig(
        left_port="COM9",
        right_port="COM8",
        base_left_T_board=t_left,
        base_right_T_board=t_right,
    )
    cal_mapper = DualDobotPerceptionMapper(cal_ws)
    left_mm = cal_mapper.board_to_left_robot_mm([0.01, 0.02, 0.01])
    right_mm = cal_mapper.board_to_right_robot_mm([0.01, 0.02, 0.01])
    assert left_mm == pytest.approx([210.0, 0.0, 20.0])
    assert right_mm == pytest.approx([210.0, 40.0, 20.0])
    assert cal_mapper.hardware_commands == 0


def test_cli_verify_camera_headless_and_screenshot(tmp_path):
    out_dir = tmp_path / "verify_cam_out"
    shot_path = out_dir / "annotated_tag173.png"
    sample_png = (
        ROOT.parents[1]
        / "docs/dobot-integration-01/apriltag_36h11_samples/tag36h11_173.png"
    )
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "chess_robot_hardware.cli",
            "verify-camera",
            "--image",
            str(sample_png),
            "--headless",
            "--save-screenshot",
            str(shot_path),
            "--intrinsics",
            str(ROOT / "config/camera_calibration_template.json"),
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env={
            **os.environ,
            "PATH": "/usr/bin",
            "PYTHONPATH": str(ROOT),
        },
        timeout=25,
    )
    assert res.returncode == 0, res.stderr
    assert shot_path.is_file()
    summary = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert summary["status"] == "CAMERA_APRILTAG_VERIFICATION_COMPLETE"
    assert summary["marker_family"] == "tag36h11"
    assert summary["unique_tags_detected"] == [173]
    assert summary["per_tag_detection_counts"] == {"173": 1}
    assert summary["calibration_status"] == "NOT_CALIBRATED"
    assert summary["robot_calibration_status"] == "NOT_CALIBRATED"
    assert summary["hardware_commands"] == 0
    assert summary["serial_connections_opened"] == 0


def test_apriltag_identity_registry_disjoint_sets_and_validation():
    from chess_robot_hardware.camera_pipeline import (
        AprilTagIdentityRegistry,
        PieceTagRecord,
        build_synthetic_starting_apriltag_registry,
    )

    registry, sq_to_tag = build_synthetic_starting_apriltag_registry()
    assert len(registry.board_corner_ids) == 4
    assert len(registry.piece_tags) == 32
    assert set(registry.board_corner_ids.values()).isdisjoint(registry.piece_tags.keys())
    assert len(sq_to_tag) == 32
    assert registry.lookup_piece(sq_to_tag["e2"]).color == "white"
    assert registry.lookup_piece(sq_to_tag["e7"]).color == "black"

    # Overlapping corner and piece tag IDs must fail closed
    with pytest.raises(SafetyFault, match="both fixed board corners and movable pieces"):
        AprilTagIdentityRegistry(
            board_corner_ids={"a1": 173, "h1": 174, "h8": 175, "a8": 176},
            piece_tags={
                173: PieceTagRecord(
                    tag_id=173,
                    symbol="P",
                    color="white",
                    piece_type="pawn",
                    starting_square="a2",
                )
            },
            provenance="synthetic_test_fixture",
        )

    # Unverified provenance must fail closed
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        AprilTagIdentityRegistry(
            board_corner_ids={"a1": 173, "h1": 174, "h8": 175, "a8": 176},
            piece_tags=registry.piece_tags,
            provenance="unverified_guess",
        )

    # Mismatched color vs case of symbol must fail closed
    with pytest.raises(SafetyFault, match="Conflicting piece color"):
        PieceTagRecord(
            tag_id=190,
            symbol="P",
            color="black",
            piece_type="pawn",
            starting_square="a2",
        )

    # Unregistered tag ID or corner tag used as piece tag must fail closed
    with pytest.raises(SafetyFault, match="fixed board-reference corner tag"):
        registry.lookup_piece(173)
    with pytest.raises(SafetyFault, match="not registered"):
        registry.lookup_piece(999)


def test_dry_run_safety_boundary_blocks_non_mock_transports_and_uncommissioned_hardware(dobot_fixture):
    from chess_robot_hardware.dobot_adapter import (
        DobotCommissioningChecklist,
    )

    _, planner, dobot_limits = dobot_fixture

    class _FakeOSHardwareSerial:
        """Simulates a real OS serial port object (not MockDobotSerial, exposes fileno)."""

        is_open = True

        def fileno(self) -> int:
            return 42

        def write(self, data: bytes) -> int:
            return len(data)

        def read(self, size: int = 1) -> bytes:
            return b""

        def close(self) -> None:
            self.is_open = False

    fake_os_serial = _FakeOSHardwareSerial()

    # 1. Dry-run mode in DobotUSBTransport must block writes on non-MockDobotSerial streams
    with pytest.raises(SafetyFault, match="DRY-RUN SAFETY BOUNDARY VIOLATION"):
        DobotUSBTransport(fake_os_serial, dobot_limits, allow_writes=True, mode="dry_run")

    # 2. Hardware mode with allow_writes=True must be locked unless a verified DobotCommissioningChecklist passes all 8 gates
    with pytest.raises(SafetyFault, match="HARDWARE WRITE LOCKED"):
        DobotUSBTransport(fake_os_serial, dobot_limits, allow_writes=True, mode="hardware")

    incomplete_checklist = DobotCommissioningChecklist.default_uncalibrated()
    with pytest.raises(SafetyFault, match="HARDWARE COMMISSIONING INCOMPLETE"):
        DobotUSBTransport(
            fake_os_serial,
            dobot_limits,
            allow_writes=True,
            mode="hardware",
            commissioning_checklist=incomplete_checklist,
        )

    # 3. Even if a MockDobotSerial is mutated after init to lose its mock marker or gain a fileno(),
    # DobotDriver(mode='dry_run') blocks waypoint execution before any packet is sent.
    board = chess.Board()
    serial_sim = MockDobotSerial(dobot_limits)
    transport = DobotUSBTransport(
        serial_sim, dobot_limits, allow_writes=True, mode="dry_run", clock=serial_sim.clock
    )
    driver = DobotDriver(
        transport, board, planner, end_effector_type="suction", mode="dry_run"
    )
    serial_sim._is_mock_dobot_serial = False
    with pytest.raises(SafetyFault, match="DRY-RUN SAFETY BOUNDARY VIOLATION"):
        driver.execute_stage_point(np.array([0.20, 0.0, 0.05]), None)


def test_windows_usb_serial_discovery_and_readonly_connection_check():
    from chess_robot_hardware.dobot_adapter import (
        CMD_SET_PTP_CMD,
        ReadOnlySerialGuard,
        check_dobot_readonly_connection,
        discover_dual_dobot_arms,
        encode_packet,
        enumerate_dobot_serial_devices,
    )

    class _FakePySerialPortInfo:
        def __init__(self, device, description, hwid, vid=0x1A86, pid=0x55D4, serial_number=None, location=None):
            self.device = device
            self.name = device
            self.description = description
            self.hwid = hwid
            self.vid = vid
            self.pid = pid
            self.serial_number = serial_number
            self.location = location
            self.manufacturer = "wch.cn"
            self.product = "USB-Enhanced-SERIAL CH9102"

    # Simulate Windows pyserial enumeration where serial number is embedded in USB hwid string
    # and Windows reassigned COM5/COM6 to COM11/COM12
    fake_ports = [
        _FakePySerialPortInfo(
            "COM11",
            "USB-Enhanced-SERIAL CH9102 (COM11)",
            "USB VID:PID=1A86:55D4 SER=598C001199 LOCATION=1-2",
            location="1-2",
        ),
        _FakePySerialPortInfo(
            "COM12",
            "USB-Enhanced-SERIAL CH9102 (COM12)",
            "USB VID:PID=1A86:55D4 SER=58E9040942 LOCATION=1-3",
            location="1-3",
        ),
    ]
    enumerated = enumerate_dobot_serial_devices(
        comports_provider=lambda: fake_ports,
        dev_root=Path("/nonexistent_dev_root"),
    )
    assert len(enumerated) == 2
    disc = discover_dual_dobot_arms(
        comports_provider=lambda: fake_ports,
        strict=True,
    )
    assert disc["status"] == "DUAL_DOBOT_USB_SERIAL_DISCOVERED"
    assert disc["both_arms_discovered"] is True
    assert disc["left_arm"]["resolved_port"] == "COM11"
    assert disc["left_arm"]["port_reassigned_from_historical"] is True
    assert disc["right_arm"]["resolved_port"] == "COM12"
    assert disc["right_arm"]["port_reassigned_from_historical"] is True
    assert disc["serial_connections_opened"] == 0
    assert disc["hardware_commands"] == 0

    # Read-only connection check must read pose/alarms/queue index and close stream with 0 writes
    limits = DobotLimits()
    sim = MockDobotSerial(limits, initial_xyz_mm=(210.0, 5.0, 80.0), initial_r_deg=1.5)
    ro_report = check_dobot_readonly_connection(
        "COM11",
        sim,
        arm_side="left",
        expected_serial="598C001199",
        limits=limits,
        clock=sim.clock,
    )
    assert ro_report["status"] == "READ_ONLY_CONNECTION_VERIFIED"
    assert ro_report["write_commands_sent"] == 0
    assert ro_report["motion_commands_sent"] == 0
    assert ro_report["read_queries_sent"] >= 3
    assert sim.is_open is False

    # ReadOnlySerialGuard must immediately block any write/queued command packet
    sim2 = MockDobotSerial(limits)
    guard = ReadOnlySerialGuard(sim2)
    ptp_pkt = encode_packet(
        CMD_SET_PTP_CMD,
        rw=True,
        is_queued=True,
        params=b"\x01" + b"\x00" * 16,
    )
    with pytest.raises(SafetyFault, match="READ-ONLY CONNECTION CHECK GUARD"):
        guard.write(ptp_pkt)
    assert guard.blocked_writes == 1


def test_dual_dobot_task_allocation_ownership_relay_obstacles_and_tcp_calibration():
    from chess_robot_hardware.coordinator import build_synthetic_dual_dobot_demo_system
    from chess_robot_hardware.dobot_adapter import (
        DualDobotPerceptionMapper,
        DualDobotWorkspaceConfig,
        DualDobotWorkspaceOwnership,
        ToolCenterPointOffset,
        WorkspaceObstacle,
        calibrate_board_to_robot_arm,
    )
    from chess_robot_hardware.chess_logic import MoveIntent, Transfer

    # 1. 2D-only board calibration points must be rejected (never assume flat 2D observation gives 3D geometry)
    pts_2d = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]
    pts_3d = [[0.2, 0.0, 0.0], [0.3, 0.0, 0.0], [0.2, 0.1, 0.0]]
    with pytest.raises(SafetyFault, match="3D"):
        calibrate_board_to_robot_arm(
            pts_2d,
            pts_3d,
            heldout_board_3d_m=[[0.05, 0.05, 0.0], [0.1, 0.1, 0.0]],
            heldout_base_3d_m=[[0.25, 0.05, 0.0], [0.3, 0.1, 0.0]],
            arm_side="left",
        )

    # Coplanar board points with held-out 3D verification succeed; uncalibrated TCP fails closed
    board_pts = [[0.0, 0.0, 0.0], [0.14, 0.0, 0.0], [0.0, 0.14, 0.0], [0.14, 0.14, 0.0]]
    base_pts = [[0.18, -0.07, -0.01], [0.32, -0.07, -0.01], [0.18, 0.07, -0.01], [0.32, 0.07, -0.01]]
    ho_board = [[0.04, 0.04, 0.0], [0.10, 0.10, 0.0]]
    ho_base = [[0.22, -0.03, -0.01], [0.28, 0.03, -0.01]]
    cal_res = calibrate_board_to_robot_arm(
        board_pts,
        base_pts,
        heldout_board_3d_m=ho_board,
        heldout_base_3d_m=ho_base,
        max_error_m=0.002,
        arm_side="left",
        provenance="measured_calibrated",
    )
    assert cal_res["provenance"] == "measured_calibrated"
    t_mat = np.array(cal_res["base_left_T_board"], dtype=float)

    uncal_tcp = ToolCenterPointOffset()
    with pytest.raises(SafetyFault, match="NOT CALIBRATED"):
        uncal_tcp.require_calibrated()

    cal_tcp = ToolCenterPointOffset(
        end_effector_type="suction",
        radial_offset_mm=59.7,
        z_offset_mm=-12.0,
        wrist_r_offset_deg=5.0,
        provenance="measured_calibrated",
    )
    ws = DualDobotWorkspaceConfig(
        base_left_T_board=t_mat,
        base_right_T_board=t_mat,
        left_tcp_offset=cal_tcp,
        right_tcp_offset=cal_tcp,
        provenance="measured_calibrated",
    )
    mapper = DualDobotPerceptionMapper(ws)
    pt_mm, r_deg = mapper.board_to_robot_tcp_mm("left", [0.0, 0.0, 0.0])
    assert pt_mm == pytest.approx([180.0, -70.0, -10.0])
    assert r_deg == pytest.approx(5.0)

    # 2. Cross-court move (c1 -> f4) automatically decomposes into a two-arm relay via a free shared square
    from chess_robot_hardware.chess_logic import legal_intent

    demo = build_synthetic_dual_dobot_demo_system(
        fen="rnbqkbnr/pppppppp/8/8/8/3P4/PPP1PPPP/RNBQKBNR w KQkq - 0 1"
    )
    dual_planner = demo["dual_planner"]
    board = demo["coordinator"].board
    intent_relay = legal_intent(board, "c1f4")
    relay_plan = dual_planner.plan_turn(intent_relay, occupancy(board))
    assert len(relay_plan.assignments) == 2
    assert relay_plan.assignments[0].assigned_arm == "left"
    assert relay_plan.assignments[0].is_relay_subtransfer is True
    assert relay_plan.assignments[1].assigned_arm == "right"
    assert relay_plan.assignments[1].is_relay_subtransfer is True
    assert relay_plan.assignments[0].transfer.destination == relay_plan.assignments[1].transfer.source

    # 3. Static obstacle collision risk must fail closed during planning
    obs_demo = build_synthetic_dual_dobot_demo_system(
        obstacles=(
            WorkspaceObstacle(
                name="camera_mast_post",
                frame="board",
                center_xy_m=(0.01, -0.01),
                z_min_m=-0.05,
                z_max_m=0.15,
                radius_m=0.06,
            ),
        )
    )
    with pytest.raises(SafetyFault, match="static obstacle"):
        obs_demo["coordinator"].run_turn(uci_override="e2e4")

    # 4. Inaccessible square / cross-court move without shared relay square must fail closed
    from chess_robot_hardware.dobot_adapter import ALL_64_SQUARES

    left_half = frozenset(s for s in ALL_64_SQUARES if s[0] in "abcd")
    right_half = frozenset(s for s in ALL_64_SQUARES if s[0] in "efgh")
    own_no_shared = DualDobotWorkspaceOwnership(
        left_exclusive_squares=left_half,
        right_exclusive_squares=right_half,
        shared_mutex_squares=frozenset(),
    )
    inacc_demo = build_synthetic_dual_dobot_demo_system(
        fen="rnbqkbnr/pppppppp/8/8/8/3P4/PPP1PPPP/RNBQKBNR w KQkq - 0 1",
        ownership_override=own_no_shared,
    )
    with pytest.raises(SafetyFault, match="Inaccessible"):
        inacc_demo["coordinator"].run_turn(uci_override="c1f4")


def test_end_to_end_synthetic_dual_dobot_apriltag_turn_and_all_rejections():
    from chess_robot_hardware.coordinator import build_synthetic_dual_dobot_demo_system
    from chess_robot_hardware.dobot_adapter import DualDobotWorkspaceConfig

    # 1. Full end-to-end autonomous 2-ply demonstration (White e2e4 via Right arm + Black a7a6 via Left arm)
    demo = build_synthetic_dual_dobot_demo_system()
    coord = demo["coordinator"]

    res_w = coord.run_turn(uci_override="e2e4")
    assert res_w["status"] == "DRY_RUN_DUAL_DOBOT_TURN_VERIFIED"
    assert res_w["move"] == "e2e4"
    assert res_w["assignments"][0]["arm"] == "right"
    assert coord.board.piece_at(chess.E4).symbol() == "P"

    res_b = coord.run_turn(uci_override="a7a6")
    assert res_b["status"] == "DRY_RUN_DUAL_DOBOT_TURN_VERIFIED"
    assert res_b["move"] == "a7a6"
    assert res_b["assignments"][0]["arm"] == "left"
    assert coord.board.piece_at(chess.A6).symbol() == "p"
    assert coord.hardware_commands == 0

    # Also verify cross-court relay execution commits end-to-end (c1 -> f4 via shared square)
    relay_demo = build_synthetic_dual_dobot_demo_system(
        fen="rnbqkbnr/pppp1ppp/4p3/8/8/3P4/PPP1PPPP/RNBQKBNR w KQkq - 0 1"
    )
    res_relay = relay_demo["coordinator"].run_turn(uci_override="c1f4")
    assert res_relay["status"] == "DRY_RUN_DUAL_DOBOT_TURN_VERIFIED"
    assert len(res_relay["assignments"]) == 2
    assert relay_demo["coordinator"].board.piece_at(chess.F4).symbol() == "B"

    # 2. All required rejection scenarios: verify SafetyFault is raised AND board FEN is NEVER updated
    rejection_cases = [
        # Missing corner tag
        (
            {"omit_pre_tags": (173,)},
            "e2e4",
            "Missing required board",
        ),
        # Missing piece tag
        (
            {"omit_pre_tags": (181,)},
            "e2e4",
            "Missing expected movable piece AprilTag",
        ),
        # Conflicting/unregistered tag assignment on board
        (
            {"extra_pre_tags_uv": [(170, 450.0, 450.0)]},
            "e2e4",
            "Unregistered AprilTag ID",
        ),
        # Conflicting/wrong square tag placement on board (d2 tag displaced onto empty square d3)
        (
            {"pre_square_xy_offsets_m": {"d2": (0.0, 0.02)}},
            "e2e4",
            "Observed board disagrees",
        ),
        # Stale camera frame
        (
            {"stale_frame_lag_s": 1.2},
            "e2e4",
            "(?i)stale",
        ),
        # Board corner drift / high homography reprojection error
        (
            {"pre_corner_uv_offsets_px": {"a1": (28.0, -22.0)}},
            "e2e4",
            "(?i)(reprojection error|drift)",
        ),
        # Piece off-center drift on square
        (
            {"pre_square_xy_offsets_m": {"e2": (0.0, 0.0085)}},
            "e2e4",
            "Board/piece drift detected",
        ),
        # Occupied destination square (non-capture move onto occupied square)
        (
            {},
            "g1e2",
            "Illegal move",
        ),
        # Illegal chess move
        (
            {},
            "e2e5",
            "Illegal move",
        ),
        # Missing robot-to-board calibration
        (
            {"workspace_override": DualDobotWorkspaceConfig()},
            "e2e4",
            "NOT CALIBRATED",
        ),
        # Robot collision risk (standby right arm not parked when turn begins)
        (
            {"unpark_right_arm": True},
            "a2a3",
            "not at its configured safe park pose",
        ),
        # Unsuccessful grasp during execution
        (
            {"right_faults": ("grasp",)},
            "e2e4",
            "Grasp verification failed",
        ),
        # Unsuccessful placement / support verification fault
        (
            {"right_faults": ("support",)},
            "e2e4",
            "Support verification failed",
        ),
        # Post-move camera verification failure (piece still observed at source square)
        (
            {"corrupt_post_move_Revert_source": True},
            "e2e4",
            "Observed board disagrees",
        ),
    ]

    for kwargs, uci_move, expected_match in rejection_cases:
        case_demo = build_synthetic_dual_dobot_demo_system(**kwargs)
        case_coord = case_demo["coordinator"]
        fen_before = case_coord.board.fen()
        with pytest.raises((SafetyFault, ValueError), match=expected_match):
            case_coord.run_turn(uci_override=uci_move)
        assert case_coord.board.fen() == fen_before
        assert case_coord.hardware_commands == 0


def test_live_camera_clean_shutdown_and_log_preservation(tmp_path):
    from chess_robot_hardware.cli import run_camera_verification

    out_dir = tmp_path / "live_cam_interrupt"
    out_dir.mkdir(parents=True)
    det_path = out_dir / "detections.jsonl"

    # Seed an existing detection line to verify it is preserved and never truncated
    existing_record = {
        "frame_index": 0,
        "timestamp_s": 1.0,
        "resolution_wh": [240, 240],
        "status": "TAGS_DETECTED",
        "detected_tag_ids": [174],
        "tag_centers_uv": {"174": [100.0, 100.0]},
        "tag_orientations_deg": {"174": 0.0},
        "board_localized": False,
        "board_reprojection_error_px": None,
    }
    det_path.write_text(json.dumps(existing_record) + "\n", encoding="utf-8")

    # Build a fake webcam that yields 1 valid AprilTag frame and then raises KeyboardInterrupt (Ctrl+C)
    frame_img = np.full((240, 240), 240, dtype=np.uint8)
    tag175 = render_apriltag_36h11(175, cell_px=12)
    frame_img[40 : 40 + tag175.shape[0], 40 : 40 + tag175.shape[1]] = tag175

    class _InterruptingCap:
        def __init__(self):
            self.opened = True
            self.released = False
            self.reads = 0

        def isOpened(self):
            return self.opened

        def read(self):
            self.reads += 1
            if self.reads == 1:
                return True, frame_img.copy()
            raise KeyboardInterrupt("Simulated Ctrl+C during live camera loop")

        def set(self, *_):
            return True

        def release(self):
            self.released = True
            self.opened = False

    cap_instance = _InterruptingCap()
    cfg = CameraInputConfig(source_type="webcam", camera_index=0, output_dir=out_dir)
    summary = run_camera_verification(
        cfg,
        output_dir=out_dir,
        headless=True,
        max_frames=10,
        capture_factory=lambda _: cap_instance,
    )

    assert cap_instance.released is True
    assert summary["completion_status"] == "INTERRUPTED"
    assert summary["termination_reason"] == "keyboard_interrupt"
    assert summary["frames_processed"] == 2
    assert summary["unique_tags_detected"] == [174, 175]
    assert (out_dir / "result.json").is_file()
    lines = [
        line
        for line in det_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2


def test_commissioning_checklist_gates_fail_closed_without_evidence():
    from chess_robot_hardware.dobot_adapter import (
        COMMISSIONING_GATE_NAMES,
        CommissioningGateRecord,
        DobotCommissioningChecklist,
    )

    checklist_path = ROOT / "config/dobot_commissioning_checklist.json"
    checklist = DobotCommissioningChecklist.from_json(checklist_path)
    assert checklist.all_gates_passed is False
    assert len(checklist.unpassed_gates) == 8
    with pytest.raises(SafetyFault, match="HARDWARE COMMISSIONING INCOMPLETE"):
        checklist.require_all_gates_passed()

    # Marking any gate passed=True without both evidence_path and verified_by must fail closed
    with pytest.raises(SafetyFault, match="cannot be marked passed=True without"):
        CommissioningGateRecord(
            gate_name=COMMISSIONING_GATE_NAMES[0],
            passed=True,
            evidence_path=None,
            verified_by="operator",
        )
    with pytest.raises(SafetyFault, match="cannot be marked passed=True without"):
        CommissioningGateRecord(
            gate_name=COMMISSIONING_GATE_NAMES[0],
            passed=True,
            evidence_path="docs/evidence.json",
            verified_by="",
        )


def test_temporary_4x4_apriltag_grid_observation_and_uncalibrated_guard():
    from chess_robot_hardware.camera_pipeline import (
        TEMPORARY_VISION_KIT_TAG_IDS,
        analyze_apriltag_frame,
        observe_temporary_apriltag_grid,
    )

    assert TEMPORARY_VISION_KIT_TAG_IDS == tuple(range(181, 197))

    # Render a synthetic image with the exact 4x4 grid arrangement observed on the MVS camera:
    # Row 0: [184, 188, 192, 196]
    # Row 1: [183, 187, 191, 195]
    # Row 2: [182, 186, 190, 194]
    # Row 3: [181, 185, 189, 193]
    expected_grid = (
        (184, 188, 192, 196),
        (183, 187, 191, 195),
        (182, 186, 190, 194),
        (181, 185, 189, 193),
    )
    canvas = np.full((1500, 1800), 240, dtype=np.uint8)
    for r_idx, row_ids in enumerate(expected_grid):
        for c_idx, tid in enumerate(row_ids):
            tile = render_apriltag_36h11(tid, cell_px=18)
            y0 = 100 + r_idx * 340
            x0 = 150 + c_idx * 340
            canvas[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile

    rep = analyze_apriltag_frame(canvas, timestamp_s=1.0, frame_index=0)
    assert rep.detected_count == 16

    # Without measured physical dimensions, status must remain NOT_CALIBRATED_MISSING_PHYSICAL_DIMENSIONS
    obs_uncal = observe_temporary_apriltag_grid(rep.markers)
    assert obs_uncal.detected_tag_ids == tuple(range(181, 197))
    assert obs_uncal.missing_tag_ids == ()
    assert obs_uncal.grid_id_matrix == expected_grid
    assert obs_uncal.physical_dimensions_status == "NOT_CALIBRATED_MISSING_PHYSICAL_DIMENSIONS"
    assert obs_uncal.tag_board_xy_mm is None

    # With measured physical dimensions, millimeter coordinates are populated
    obs_cal = observe_temporary_apriltag_grid(
        rep.markers, tag_size_mm=24.0, center_spacing_mm=34.0
    )
    assert obs_cal.physical_dimensions_status == "MEASURED_GRID_DIMENSIONS_PROVIDED"
    assert obs_cal.tag_board_xy_mm[184] == (0.0, 0.0)
    assert obs_cal.tag_board_xy_mm[196] == (102.0, 0.0)
    assert obs_cal.tag_board_xy_mm[181] == (0.0, 102.0)
    assert obs_cal.tag_board_xy_mm[193] == (102.0, 102.0)


def test_single_dobot_com5_commissioning_controller_and_guarded_5mm_step():
    from chess_robot_hardware.camera_pipeline import (
        CameraIntrinsics,
        TemporaryAprilTagGridObservation,
    )
    from chess_robot_hardware.dobot_adapter import (
        DobotPose,
        SingleDobotCommissioningController,
    )

    # Attempting to instantiate with has_functional_end_effector=True must fail closed
    with pytest.raises(SafetyFault, match="END-EFFECTOR DISABLED"):
        SingleDobotCommissioningController(has_functional_end_effector=True)

    ctrl = SingleDobotCommissioningController(connected_port="COM5")
    assert ctrl.has_functional_end_effector is False

    # All gripper, suction, servo, grasp, release, and J4 rotation commands must fail closed
    for method in (
        ctrl.set_gripper,
        ctrl.set_suction,
        ctrl.set_servo,
        ctrl.grasp,
        ctrl.release,
        ctrl.rotate_j4,
    ):
        with pytest.raises(SafetyFault, match="END-EFFECTOR DISABLED"):
            method()

    # Live read-only inspection on MockDobotSerial matching real COM5 pose
    sim = MockDobotSerial(
        ctrl.limits,
        initial_xyz_mm=(113.7452, 182.5718, 13.6217),
        initial_r_deg=58.0757,
        device_sn="598C001199",
        device_name="LeftDobot",
    )
    ro_report = ctrl.inspect_readonly_status(sim, clock=sim.clock)
    assert ro_report["status"] == "SINGLE_ARM_COM5_READONLY_COMMISSIONED"
    assert ro_report["connected_arm"]["port"] == "COM5"
    assert ro_report["connected_arm"]["expected_serial_number"] == "598C001199"
    assert ro_report["connected_arm"]["end_effector_commands_enabled"] is False
    assert ro_report["disconnected_arm"]["historical_port"] == "COM6"
    assert ro_report["disconnected_arm"]["connection_state"] == "DISCONNECTED"
    assert ro_report["disconnected_arm"]["available_for_planning"] is False
    assert ro_report["write_commands_sent"] == 0
    assert ro_report["motion_commands_sent"] == 0

    live_pose = DobotPose(
        113.7452,
        182.5718,
        13.6217,
        58.0757,
        58.0757,
        24.8224,
        47.8049,
        0.0,
        0.0,
        0.01,
    )

    # Rejects wrist rotation or step > 10 mm
    with pytest.raises(SafetyFault, match="END-EFFECTOR DISABLED"):
        ctrl.plan_guarded_free_space_step_mm(live_pose, delta_r_deg=2.0)
    with pytest.raises(SafetyFault, match="must be in"):
        ctrl.plan_guarded_free_space_step_mm(live_pose, delta_xyz_mm=(0.0, 0.0, 15.0))

    # Plans the exact +5.0 mm upward free-space move
    plan = ctrl.plan_guarded_free_space_step_mm(
        live_pose, delta_xyz_mm=(0.0, 0.0, 5.0), velocity_xyz_mm_s=15.0, accel_xyz_mm_s2=15.0
    )
    assert plan["status"] == "GUARDED_FREE_SPACE_STEP_PLANNED_AWAITING_OPERATOR_GO"
    assert plan["step_distance_mm"] == 5.0
    assert plan["target_pose_mm_deg"]["z_mm"] == pytest.approx(18.6217, abs=1e-3)
    assert plan["requires_explicit_operator_go"] is True
    assert plan["hardware_commands"] == 0

    # Vision-directed hover must fail closed until intrinsics + tag dimensions + robot transform are calibrated
    uncal_ws = DualDobotWorkspaceConfig()
    with pytest.raises(SafetyFault, match="NOT CALIBRATED: camera intrinsics"):
        ctrl.plan_vision_directed_tag_hover_mm(
            tag_id=184,
            grid_observation=None,
            camera_intrinsics=None,
            workspace_config=uncal_ws,
            current_pose=live_pose,
        )

    intr = CameraIntrinsics(
        camera_id="mvs_cam",
        resolution_wh=(2592, 1944),
        camera_matrix_K=((2800.0, 0.0, 1296.0), (0.0, 2800.0, 972.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.25,
        observation_count=5,
        provenance="measured_calibrated",
    )
    uncal_grid = TemporaryAprilTagGridObservation(
        rows=4,
        cols=4,
        expected_tag_ids=tuple(range(181, 197)),
        detected_tag_ids=tuple(range(181, 197)),
        missing_tag_ids=(),
        grid_id_matrix=(
            (184, 188, 192, 196),
            (183, 187, 191, 195),
            (182, 186, 190, 194),
            (181, 185, 189, 193),
        ),
        tag_grid_rc={184: (0, 0)},
        tag_centers_uv={184: (500.0, 200.0)},
        tag_orientations_deg={184: 0.0},
        tag_side_lengths_px={184: 243.0},
        mean_tag_side_px=243.0,
        mean_pitch_u_px=345.0,
        mean_pitch_v_px=347.0,
        physical_dimensions_status="NOT_CALIBRATED_MISSING_PHYSICAL_DIMENSIONS",
        tag_board_xy_mm=None,
    )
    with pytest.raises(SafetyFault, match="NOT CALIBRATED: physical AprilTag dimensions"):
        ctrl.plan_vision_directed_tag_hover_mm(
            tag_id=184,
            grid_observation=uncal_grid,
            camera_intrinsics=intr,
            workspace_config=uncal_ws,
            current_pose=live_pose,
        )

    # Guarded execution must block without explicit operator 'GO', operator_present=True, and workspace_clear=True
    sim_exec = MockDobotSerial(
        ctrl.limits,
        initial_xyz_mm=(113.7452, 182.5718, 13.6217),
        initial_r_deg=58.0757,
        device_sn="598C001199",
        device_name="LeftDobot",
    )
    with pytest.raises(SafetyFault, match="explicit operator confirmation 'GO' is required"):
        ctrl.execute_guarded_free_space_step_mm(
            sim_exec,
            plan,
            operator_confirmation="yes",
            operator_present=True,
            workspace_clear=True,
            clock=sim_exec.clock,
        )
    assert len(sim_exec.frames_received) == 0

    with pytest.raises(SafetyFault, match="operator_present=True"):
        ctrl.execute_guarded_free_space_step_mm(
            sim_exec,
            plan,
            operator_confirmation="GO",
            operator_present=False,
            workspace_clear=True,
            clock=sim_exec.clock,
        )
    assert len(sim_exec.frames_received) == 0

    # When explicit 'GO', operator_present=True, and workspace_clear=True are all provided, executes the single 5 mm step
    exec_res = ctrl.execute_guarded_free_space_step_mm(
        sim_exec,
        plan,
        operator_confirmation="GO",
        operator_present=True,
        workspace_clear=True,
        clock=sim_exec.clock,
    )
    assert exec_res["status"] == "CONTROLLER_STEP_ACKED_PHYSICAL_MOVEMENT_UNVERIFIED"
    assert exec_res["physical_movement_status"] == "PHYSICAL_MOVEMENT_UNVERIFIED"
    assert exec_res["motion_commands_sent"] == 1
    assert exec_res["after_pose_mm_deg"]["z_mm"] == pytest.approx(18.6217, abs=1e-2)
    assert exec_res["controller_estimated_delta_xyz_mm"][2] == pytest.approx(5.0, abs=1e-2)
    assert exec_res["controller_tracking_error_mm"] < 0.05


def test_open_dobot_serial_no_reset_and_readonly_power_controller_status():
    from chess_robot_hardware.dobot_adapter import (
        MockDobotSerial,
        SingleDobotCommissioningController,
        open_dobot_serial_no_reset,
    )

    events = []

    class FakePySerial:
        def __init__(self):
            self.port = None
            self.baudrate = None
            self.timeout = None
            self.dtr = True
            self.rts = True
            self.opened_with_dtr_rts = None

        def open(self):
            self.opened_with_dtr_rts = (self.dtr, self.rts)
            events.append(("open", self.port, self.baudrate, self.dtr, self.rts))

    ser = open_dobot_serial_no_reset("COM5", baudrate=115200, timeout=0.8, serial_factory=FakePySerial)
    assert ser.opened_with_dtr_rts == (False, False)
    assert events == [("open", "COM5", 115200, False, False)]

    ctrl = SingleDobotCommissioningController()
    sim = MockDobotSerial(
        ctrl.limits,
        initial_xyz_mm=(174.7582, 0.0, -2.9721),
        initial_r_deg=0.0,
    )
    diag = ctrl.inspect_power_and_controller_status_readonly(sim, clock=sim.clock)
    assert diag["status"] == "READ_ONLY_CONTROLLER_DIAGNOSTICS_CAPTURED"
    assert diag["physical_movement_status"] == "PHYSICAL_MOVEMENT_UNVERIFIED"
    assert diag["eeprom_device_sn"] == "DT1426010297"
    assert diag["firmware_version"] == "4.0.5"
    assert diag["mcu_uptime_ticks_ms"] > 0
    assert diag["end_effector_bias_xyz_mm"] == [59.7, 0.0, 0.0]
    assert diag["hardware_telemetry_limitations"]["dtr_rts_reset_prevention_required"] is True
    assert diag["hardware_telemetry_limitations"]["motor_12v_power_telemetry_supported_by_firmware"] is False
    assert diag["hardware_telemetry_limitations"]["get_pose_proves_physical_motor_movement"] is False
    assert diag["write_commands_sent"] == 0
    assert diag["motion_commands_sent"] == 0





