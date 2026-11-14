import json
from pathlib import Path
import subprocess
import sys
import pytest

from chess_robot_hardware import cli
from chess_robot_hardware.camera_pipeline import (
    AprilTag32ChessboardLayout,
    CameraIntrinsics,
    cv2,
    render_synthetic_apriltag_32_chessboard,
    save_png_image,
)
from chess_robot_hardware.dobot_adapter import DobotLimits, MockDobotSerial, load_board_to_dobot_calibration_file
from chess_robot_hardware.safety import SafetyFault

ROOT = Path(__file__).parents[1]


def test_mock_cli(tmp_path):
    output = tmp_path / "trial"
    args = [
        sys.executable,
        "-m",
        "chess_robot_hardware.cli",
        "mock",
        "--config",
        str(ROOT / "config/mock.json"),
        "--moves",
        "e2e4",
        "e7e5",
        "g1f3",
        "--output",
        str(output),
    ]
    completed = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    result = json.loads((output / "result.json").read_text())
    assert len(result["results"]) == 3 and result["hardware_commands"] == 0
    assert (output / "episode.jsonl").stat().st_size > 0
    again = subprocess.run(args, capture_output=True, text=True, timeout=10)
    assert again.returncode != 0


def test_calibration_cli_and_heldout(tmp_path):
    data = {
        "board_points_m": [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]],
        "base_points_m": [[0, 0, 0.2], [0.1, 0, 0.2], [0, 0.1, 0.2], [0.1, 0.1, 0.2]],
        "heldout_board_m": [[0.02, 0.03, 0], [0.06, 0.07, 0]],
        "heldout_base_m": [[0.02, 0.03, 0.2], [0.06, 0.07, 0.2]],
    }
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(data))
    args = [
        sys.executable,
        "-m",
        "chess_robot_hardware.cli",
        "calibrate-board",
        "--measurements",
        str(path),
        "--max-error-m",
        ".001",
        "--output",
        str(tmp_path / "good"),
    ]
    assert subprocess.run(args, capture_output=True, timeout=15).returncode == 0
    data["heldout_base_m"][0][2] = 0.3
    path.write_text(json.dumps(data))
    args[-1] = str(tmp_path / "bad")
    assert subprocess.run(args, capture_output=True, timeout=15).returncode != 0


def test_no_hardware_cli():
    result = subprocess.run(
        [sys.executable, "-m", "chess_robot_hardware.cli", "execute"],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0


def test_commission_com5_readonly_live_mocked_and_serial_check(tmp_path, monkeypatch):
    def _fake_verify(port, *, expected_serial="598C001199", **_):
        if expected_serial != "598C001199" or port != "COM5":
            raise SafetyFault("DOBOT USB SERIAL MISMATCH")
        return {"device": port, "serial_number": expected_serial}

    monkeypatch.setattr(cli, "verify_dobot_port_serial", _fake_verify)

    sim_alarmed = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=59.7, radial_reach_mm=(110.0, 315.0)),
        initial_xyz_mm=(165.0, 0.0, 40.0),
        initial_r_deg=0.0,
        device_sn="DT1426010297",
        device_version=(4, 0, 5),
    )
    sim_alarmed.pose_mm_deg = [100.0023, 0.0, -11.5302, 0.0, 0.0, 7.7017, 81.3099, 0.0]
    sim_alarmed.alarm_bytes[9] = 0x02

    monkeypatch.setattr(cli, "open_dobot_serial_no_reset", lambda _port: sim_alarmed)
    out1 = tmp_path / "com5_alarmed"
    monkeypatch.setattr(
        sys, "argv", ["cli", "commission-com5-readonly", "--port", "COM5", "--output", str(out1)]
    )
    cli.main()
    res1 = json.loads((out1 / "result.json").read_text(encoding="utf-8"))
    assert res1["arm_ready"] is False
    assert res1["guarded_free_space_5mm_plan"] is None
    assert res1["active_alarm_descriptions"] == ["Parallelogram negative limit alarm"]
    assert res1["write_commands_sent"] == 0
    assert res1["hardware_commands"] == 0

    out_bad = tmp_path / "com5_bad_port"
    monkeypatch.setattr(
        sys, "argv", ["cli", "commission-com5-readonly", "--port", "COM6", "--output", str(out_bad)]
    )
    with pytest.raises(SafetyFault, match="SERIAL MISMATCH"):
        cli.main()


def test_supervised_com5_step_requires_approved_plan_and_explicit_go(tmp_path, monkeypatch):
    sim = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=59.7, radial_reach_mm=(110.0, 315.0)),
        initial_xyz_mm=(170.0, 0.0, 40.0),
        initial_r_deg=0.0,
        device_sn="DT1426010297",
    )
    monkeypatch.setattr(
        cli,
        "verify_dobot_port_serial",
        lambda port, *, expected_serial="598C001199", **_: {
            "device": port,
            "serial_number": expected_serial,
        },
    )
    monkeypatch.setattr(cli, "open_dobot_serial_no_reset", lambda _port: sim)

    plan_dir = tmp_path / "plan_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "supervised-com5-step", "--dz", "5.0", "--output", str(plan_dir)],
    )
    cli.main()
    plan_path = plan_dir / "step_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["hardware_commands"] == 0
    assert plan["target_pose_mm_deg"]["z_mm"] == pytest.approx(45.0, abs=1e-3)
    assert len(plan["plan_sha256"]) == 64

    # Executing without --approved-plan or without GO must fail closed with 0 motion
    with pytest.raises(SafetyFault, match="--approved-plan"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "cli",
                "supervised-com5-step",
                "--execute",
                "--confirm-go",
                "GO",
                "--operator-present",
                "--workspace-clear",
                "--output",
                str(tmp_path / "no_plan"),
            ],
        )
        cli.main()

    with pytest.raises(SafetyFault, match="confirm-go GO"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "cli",
                "supervised-com5-step",
                "--execute",
                "--approved-plan",
                str(plan_path),
                "--operator-present",
                "--workspace-clear",
                "--output",
                str(tmp_path / "no_go"),
            ],
        )
        cli.main()

    # Valid explicit GO + matching digest executes exactly one guarded step
    sim.is_open = True
    exec_dir = tmp_path / "exec_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "supervised-com5-step",
            "--execute",
            "--approved-plan",
            str(plan_path),
            "--confirm-go",
            "GO",
            "--operator-present",
            "--workspace-clear",
            "--output",
            str(exec_dir),
        ],
    )
    cli.main()
    exec_res = json.loads((exec_dir / "result.json").read_text(encoding="utf-8"))
    assert exec_res["status"] == "CONTROLLER_STEP_ACKED_PHYSICAL_MOVEMENT_UNVERIFIED"
    assert exec_res["motion_commands_sent"] == 1
    assert exec_res["after_pose_mm_deg"]["z_mm"] == pytest.approx(45.0, abs=1e-2)


def test_register_board_calibration_cli_measured_and_rejects_synthetic(tmp_path, monkeypatch):
    pts_file = tmp_path / "touch_offs.json"
    from chess_robot_core import BoardGeometry, square_position

    bg = BoardGeometry(34.875 / 1000.0, 0.010)
    fit_sq = ["a1", "h1", "h8", "a8"]
    held_sq = ["d4", "e5"]

    def _robot_pt(sq: str) -> list[float]:
        bx, by, _ = square_position(sq, bg)
        return [round(200.0 + bx * 1000.0, 4), round(by * 1000.0, 4), 12.5]

    payload = {
        "square_size_mm": 34.875,
        "board_points_squares": fit_sq,
        "robot_base_points_mm": [_robot_pt(s) for s in fit_sq],
        "heldout_board_squares": held_sq,
        "heldout_base_mm": [_robot_pt(s) for s in held_sq],
        "provenance": "measured_calibrated",
    }
    pts_file.write_text(json.dumps(payload), encoding="utf-8")

    apriltag_res_file = tmp_path / "apriltag_result.json"
    apriltag_res_file.write_text(
        json.dumps(
            {
                "camera_T_board": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 1.25],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "cal_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "register-board-calibration",
            "--points-json",
            str(pts_file),
            "--apriltag-result",
            str(apriltag_res_file),
            "--output",
            str(out_dir),
        ],
    )
    cli.main()
    cal_file = out_dir / "board_to_dobot_left.json"
    loaded = load_board_to_dobot_calibration_file(
        cal_file, arm_side="left", require_measured_hardware=True
    )
    assert loaded.shape == (4, 4)
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert res["base_left_T_camera"] is not None
    assert res["max_fit_error_mm"] < 0.1
    assert res["hardware_commands"] == 0

    payload["provenance"] = "synthetic_test_fixture"
    pts_file.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "register-board-calibration",
            "--points-json",
            str(pts_file),
            "--output",
            str(tmp_path / "cal_syn"),
        ],
    )
    with pytest.raises(SafetyFault, match="SYNTHETIC CALIBRATION REJECTED"):
        cli.main()


def test_verify_register_anchors_and_track_piece_cli(tmp_path, monkeypatch):
    """Verify CLI support for stationary pose_stability, register-external-anchors, and single-piece tracking."""
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=21.0,
        thickness_mm=0.2,
        external_anchor_tag_ids=frozenset({40, 41, 42, 43}),
    )
    intrinsics = CameraIntrinsics(
        camera_id="CLI-SYNTH",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    intr_path = tmp_path / "intrinsics.json"
    intrinsics.save_json(intr_path)

    anchors_uv = [(40, 128.0, 128.0), (41, 832.0, 128.0), (42, 128.0, 832.0), (43, 832.0, 832.0)]
    cal_img = render_synthetic_apriltag_32_chessboard(
        layout, image_size_px=960, square_px=72, tag_cell_px=6, extra_non_board_tags=anchors_uv
    )
    cal_png = tmp_path / "cal_board_anchors.png"
    save_png_image(cal_png, cal_img)

    # 1. verify-apriltag-board reports pose_stability & accepts --external-anchor-ids
    v_out = tmp_path / "verify_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "verify-apriltag-board",
            "--image",
            str(cal_png),
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "21.0",
            "--thickness-mm",
            "0.2",
            "--intrinsics",
            str(intr_path),
            "--external-anchor-ids",
            "40",
            "41",
            "42",
            "43",
            "--headless",
            "--output",
            str(v_out),
        ],
    )
    cli.main()
    v_res = json.loads((v_out / "result.json").read_text(encoding="utf-8"))
    assert v_res["pose_stability"]["frames_analyzed"] == 1
    assert v_res["pose_stability"]["used_for_intrinsics_calibration"] is False

    # 2. register-external-anchors
    a_out = tmp_path / "anchor_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "register-external-anchors",
            "--image",
            str(cal_png),
            "--intrinsics",
            str(intr_path),
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "21.0",
            "--thickness-mm",
            "0.2",
            "--anchor-ids",
            "40",
            "41",
            "42",
            "43",
            "--anchor-tag-size-mm",
            "24.0",
            "--headless",
            "--output",
            str(a_out),
        ],
    )
    cli.main()
    assert (a_out / "board_external_anchors.json").is_file()
    assert (a_out / "annotated_external_anchors.png").is_file()
    a_res = json.loads((a_out / "result.json").read_text(encoding="utf-8"))
    assert a_res["status"] == "EXTERNAL_ANCHORS_BOARD_RELATIVE_REGISTERED"
    assert a_res["hardware_commands"] == 0

    # 3. track-board-and-pieces over synthetic e2->e4 AVI using --piece-tag-id 44 and --external-anchors
    vid_path = tmp_path / "e2e4.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        for sq in ("e2", "e2", "e4", "e4"):
            frame = render_synthetic_apriltag_32_chessboard(
                layout,
                image_size_px=960,
                square_px=72,
                tag_cell_px=6,
                extra_non_board_tags=anchors_uv,
                piece_tags_by_square={sq: 44},
            )
            bgr = cv2.cvtColor(frame.astype("uint8"), cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    t_out = tmp_path / "track_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--video",
            str(vid_path),
            "--square-size-mm",
            "34.875",
            "--tag-size-mm",
            "21.0",
            "--thickness-mm",
            "0.2",
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(a_out / "board_external_anchors.json"),
            "--piece-tag-id",
            "44",
            "--starting-square",
            "e2",
            "--min-stable-frames",
            "2",
            "--max-frames",
            "4",
            "--headless",
            "--output",
            str(t_out),
        ],
    )
    cli.main()
    t_res = json.loads((t_out / "result.json").read_text(encoding="utf-8"))
    assert t_res["transition_count"] == 1
    assert t_res["e2_to_e4_transitions"][0]["uci"] == "e2e4"
    assert abs(t_res["e2_to_e4_transitions"][0]["measured_displacement_mm"] - 69.75) < 2.5
    assert t_res["e2_to_e4_transitions"][0]["pixel_displacement_px"] > 100.0


def test_plain_board_cli_localize_anchors_and_e2_e4_tracking(tmp_path, monkeypatch):
    """Verify CLI localize-plain-chessboard, register-plain-board-anchors, and e2->e4 tracking."""
    import numpy as np
    from chess_robot_hardware.camera_pipeline import render_apriltag_36h11

    intrinsics = CameraIntrinsics(
        camera_id="CLI-PLAIN",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)

    square_px = 64
    px_per_mm = 64.0 / 40.0  # 320 mm board (40 mm/sq)
    anchor_uv = [
        (40, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (41, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (42, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
        (43, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
    ]

    def _make_plain(piece_sq: str | None = None) -> np.ndarray:
        img = np.full((960, 960), 245, dtype=np.uint8)
        x0 = 480 - 4 * square_px
        y0 = 480 - 4 * square_px
        for r in range(8):
            for c in range(8):
                img[y0 + r * square_px : y0 + (r + 1) * square_px, x0 + c * square_px : x0 + (c + 1) * square_px] = (
                    235 if (r + c) % 2 == 0 else 30
                )

        def _stamp(tid: int, u: float, v: float) -> None:
            tag = render_apriltag_36h11(tid, cell_px=5)
            pad = 5
            padded = np.full((tag.shape[0] + 2 * pad, tag.shape[1] + 2 * pad), 255, dtype=np.uint8)
            padded[pad : pad + tag.shape[0], pad : pad + tag.shape[1]] = tag
            th, tw = padded.shape
            img[int(round(v - th / 2)) : int(round(v - th / 2)) + th, int(round(u - tw / 2)) : int(round(u - tw / 2)) + tw] = padded

        for tid, u, v in anchor_uv:
            _stamp(tid, u, v)
        if piece_sq is not None:
            fi = "abcdefgh".index(piece_sq[0])
            ri = int(piece_sq[1]) - 1
            pu = x0 + (fi + 0.5) * square_px
            pv = y0 + (7 - ri + 0.5) * square_px
            _stamp(44, pu, pv)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    stat_vid = tmp_path / "stationary_plain.avi"
    w1 = cv2.VideoWriter(str(stat_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (960, 960))
    try:
        plain_only = _make_plain(None)
        for _ in range(3):
            w1.write(plain_only)
    finally:
        w1.release()

    p_out = tmp_path / "plain_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "localize-plain-chessboard",
            "--video",
            str(stat_vid),
            "--intrinsics",
            str(intr_path),
            "--max-frames",
            "3",
            "--headless",
            "--output",
            str(p_out),
        ],
    )
    cli.main()
    p_res = json.loads((p_out / "result.json").read_text(encoding="utf-8"))
    assert p_res["status"] == "PLAIN_CHESSBOARD_LOCALIZATION_COMPLETE"
    assert p_res["frames_accepted"] == 3
    assert p_res["raw_frames_saved_count"] == 3
    assert p_res["used_for_intrinsics_calibration"] is False
    assert p_res["stationary_repeatability_summary"]["all_49_corners_detected_frames"] == 3
    assert p_res["latest_observation"]["scale_calibrated_mm"] is False
    assert p_res["latest_observation"]["orientation_verified"] is False
    assert (p_out / "provisional_board_mapping.json").is_file()
    assert (p_out / "annotated_plain_board.png").is_file()

    cal_png = tmp_path / "plain_cal.png"
    save_png_image(cal_png, _make_plain(None))
    a_out = tmp_path / "plain_anchors"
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
            "--anchor-coords-mm",
            "40:-190,-190",
            "41:190,-190",
            "42:-190,190",
            "43:190,190",
            "--headless",
            "--output",
            str(a_out),
        ],
    )
    cli.main()
    a_res = json.loads((a_out / "result.json").read_text(encoding="utf-8"))
    assert a_res["status"] == "EXTERNAL_ANCHORS_BOARD_RELATIVE_REGISTERED"
    assert a_res["board_width_mm"] == 320.0

    move_vid = tmp_path / "plain_e2e4.avi"
    w2 = cv2.VideoWriter(str(move_vid), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        for sq in ("e2", "e2", "e4", "e4"):
            w2.write(_make_plain(sq))
    finally:
        w2.release()

    t_out = tmp_path / "plain_track"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--video",
            str(move_vid),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(a_out / "board_external_anchors.json"),
            "--piece-tag-id",
            "44",
            "--starting-square",
            "e2",
            "--min-stable-frames",
            "2",
            "--max-frames",
            "4",
            "--headless",
            "--output",
            str(t_out),
        ],
    )
    cli.main()
    t_res = json.loads((t_out / "result.json").read_text(encoding="utf-8"))
    assert t_res["transition_count"] == 1
    ev = t_res["e2_to_e4_transitions"][0]
    assert abs(ev["measured_displacement_mm"] - 80.0) < 2.5
    assert abs(ev["pixel_displacement_px"] - 128.0) < 3.0


def test_cli_track_board_and_pieces_plain_mode_rejects_bad_frames_and_saves_milestone_evidence(
    tmp_path, monkeypatch
):
    """Verify plain-board CLI dimension cross-check, non-crashing frame rejections, milestone PNGs, and --stop-after-move."""
    import numpy as np
    from chess_robot_hardware.camera_pipeline import render_apriltag_36h11

    intrinsics = CameraIntrinsics(
        camera_id="CLI-PLAIN-EVIDENCE",
        resolution_wh=(960, 960),
        camera_matrix_K=((1500.0, 0.0, 480.0), (0.0, 1500.0, 480.0), (0.0, 0.0, 1.0)),
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.5,
        observation_count=10,
    )
    intr_path = tmp_path / "intr.json"
    intrinsics.save_json(intr_path)

    square_px = 64
    px_per_mm = 64.0 / 40.0  # 320 mm board (40 mm/sq)
    anchor_uv = [
        (40, 480.0 - 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (41, 480.0 + 190.0 * px_per_mm, 480.0 + 190.0 * px_per_mm),
        (42, 480.0 - 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
        (43, 480.0 + 190.0 * px_per_mm, 480.0 - 190.0 * px_per_mm),
    ]

    def _make_plain(piece_sq: str | None = None, *, extra_tag_id: int | None = None) -> np.ndarray:
        img = np.full((960, 960), 245, dtype=np.uint8)
        x0 = 480 - 4 * square_px
        y0 = 480 - 4 * square_px
        for r in range(8):
            for c in range(8):
                val = 235 if (r + c) % 2 == 0 else 30
                img[
                    y0 + r * square_px : y0 + (r + 1) * square_px,
                    x0 + c * square_px : x0 + (c + 1) * square_px,
                ] = val

        def _stamp(tid: int, u: float, v: float) -> None:
            tag = render_apriltag_36h11(tid, cell_px=5)
            pad = 5
            padded = np.full((tag.shape[0] + 2 * pad, tag.shape[1] + 2 * pad), 255, dtype=np.uint8)
            padded[pad : pad + tag.shape[0], pad : pad + tag.shape[1]] = tag
            th, tw = padded.shape
            ty0 = int(round(v - th / 2))
            tx0 = int(round(u - tw / 2))
            img[ty0 : ty0 + th, tx0 : tx0 + tw] = padded

        for tid, u, v in anchor_uv:
            _stamp(tid, u, v)
        if piece_sq is not None:
            fi = "abcdefgh".index(piece_sq[0])
            ri = int(piece_sq[1]) - 1
            pu = x0 + (fi + 0.5) * square_px
            pv = y0 + (7 - ri + 0.5) * square_px
            _stamp(44, pu, pv)
        if extra_tag_id is not None:
            _stamp(extra_tag_id, 120.0, 480.0)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    cal_png = tmp_path / "plain_cal.png"
    save_png_image(cal_png, _make_plain(None))
    a_out = tmp_path / "plain_anchors"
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
            "--anchor-coords-mm",
            "40:-190,-190",
            "41:190,-190",
            "42:-190,190",
            "43:190,190",
            "--headless",
            "--output",
            str(a_out),
        ],
    )
    cli.main()
    reg_json = a_out / "board_external_anchors.json"

    # Conflicting --board-width-mm against --external-anchors must fail fast
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--image",
            str(cal_png),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(reg_json),
            "--board-width-mm",
            "279.0",
            "--piece-tag-id",
            "44",
            "--headless",
            "--output",
            str(tmp_path / "conflict_out"),
        ],
    )
    with pytest.raises(SafetyFault, match="conflicts with"):
        cli.main()

    vid = tmp_path / "mixed_stream.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 960))
    try:
        blank_frame = np.full((960, 960, 3), 200, dtype=np.uint8)
        writer.write(blank_frame)  # frame 0: no anchors -> FRAME_REJECTED
        writer.write(_make_plain("e2"))  # frame 1: initial valid e2
        writer.write(_make_plain("e2"))  # frame 2: stable start e2
        writer.write(_make_plain("e4", extra_tag_id=0))  # frame 3: stray 32-board tag 0 -> FRAME_REJECTED
        writer.write(_make_plain("e4"))  # frame 4: candidate e4
        writer.write(_make_plain("e4"))  # frame 5: confirms e2e4 & stops (--stop-after-move)
        writer.write(_make_plain("e4"))  # frame 6: should not be read
    finally:
        writer.release()

    t_out = tmp_path / "plain_track_evidence"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "track-board-and-pieces",
            "--video",
            str(vid),
            "--intrinsics",
            str(intr_path),
            "--external-anchors",
            str(reg_json),
            "--piece-tag-id",
            "44",
            "--starting-square",
            "e2",
            "--min-stable-frames",
            "2",
            "--max-occlusion-frames",
            "45",
            "--board-mode",
            "auto",
            "--stop-after-move",
            "--max-frames",
            "0",
            "--headless",
            "--output",
            str(t_out),
        ],
    )
    cli.main()
    t_res = json.loads((t_out / "result.json").read_text(encoding="utf-8"))
    assert t_res["tracking_mode"] == "plain_external_anchors"
    assert t_res["termination_reason"] == "confirmed_move_recorded"
    assert t_res["frames_accepted"] == 4
    assert t_res["frames_rejected"] == 2
    assert t_res["transition_count"] == 1
    assert len(t_res["e2_to_e4_transitions"]) == 1
    assert t_res["e2_to_e4_transitions"][0]["uci"] == "e2e4"
    assert (t_out / "annotated_rejected_frame.png").is_file()
    assert (t_out / "annotated_tracking_initial.png").is_file()
    assert (t_out / "annotated_tracking_stable_start.png").is_file()
    assert (t_out / "annotated_transition_001_e2e4.png").is_file()
    assert (t_out / "annotated_tracking_preview.png").is_file()

    jsonl_lines = [
        json.loads(line)
        for line in (t_out / "tracking_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rejected_events = [row for row in jsonl_lines if row.get("status") == "FRAME_REJECTED"]
    assert len(rejected_events) == 2



