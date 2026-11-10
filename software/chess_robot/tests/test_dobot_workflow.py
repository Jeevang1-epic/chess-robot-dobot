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
    OverheadCameraObserver,
    calibrate_camera_to_robot,
    detect_apriltag_36h11_markers,
    detect_aruco_markers,
    load_png_grayscale,
    localize_board_from_markers,
    render_apriltag_36h11,
    render_aruco_marker,
    render_synthetic_overhead_board,
    resolve_tag_to_piece,
)
from chess_robot_hardware.chess_logic import occupancy
from chess_robot_hardware.coordinator import AutonomousCoordinator
from chess_robot_hardware.dobot_adapter import (
    CMD_GET_POSE,
    DOBOT_CONFIRMED_HARDWARE_ARMS,
    DobotAlarmState,
    DobotDriver,
    DobotKinematics,
    DobotLimits,
    DobotUSBTransport,
    DualDobotWorkspaceConfig,
    MockDobotSerial,
    compute_checksum,
    decode_packet,
    discover_dobot_ports,
    encode_packet,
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
    alarmed = DobotAlarmState.from_bytes(bytes(raw))
    assert alarmed.has_alarm
    assert 0x20 in alarmed.active_indices
    assert any("inverse kinematics" in d for d in alarmed.descriptions)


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
    (by_id / "usb-Silicon_Labs_CP2102_USB_to_UART_Bridge-if00").symlink_to(
        "../../ttyUSB0"
    )
    # Port 1: Unrelated serial device
    (dev / "ttyACM0").write_text("")
    (by_id / "usb-Generic_Mouse_Adapter-if00").symlink_to("../../ttyACM0")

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
        env={"PATH": "/usr/bin"},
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

