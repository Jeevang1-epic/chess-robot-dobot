"""Dual-Dobot autonomous game: roles, players, rank-split dry-run loop, fail-closed gates. No hardware."""

from __future__ import annotations

import json

import chess
import pytest

from chess_robot_hardware import dual_game as dg
from chess_robot_hardware.coordinator import build_synthetic_dual_dobot_demo_system, rank_split_ownership
from chess_robot_hardware.safety import SafetyFault


def _mock_players(seed=0):
    return dg.DualStockfishPlayers(dg.EngineSideConfig("white"), dg.EngineSideConfig("black"),
                                   mock=True, seed=seed, avoid_promotions=True)


def test_arm_roles_bind_black_to_com5_left_and_white_to_com6_right():
    t = dg.arm_role_table()
    assert t["black"] == {"color": "black", "arm_side": "left", "port": "COM5",
                          "usb_serial_number": "598C001199", "eeprom_device_sn": "DT1426010297"}
    assert t["white"]["arm_side"] == "right" and t["white"]["port"] == "COM6"
    assert t["white"]["usb_serial_number"] == "58E9040942"
    ok = dg.verify_arm_roles_against_discovery({"COM5": "598C001199", "COM6": "58E9040942"})
    assert ok["status"] == "ROLES_VERIFIED"
    with pytest.raises(SafetyFault, match="ARM ROLE MISMATCH"):
        dg.verify_arm_roles_against_discovery({"COM5": "58E9040942", "COM6": "598C001199"})
    with pytest.raises(SafetyFault, match="not present"):
        dg.verify_arm_roles_against_discovery({"COM5": "598C001199"})


def test_engine_config_validation():
    with pytest.raises(ValueError):
        dg.EngineSideConfig("red")
    with pytest.raises(ValueError):
        dg.EngineSideConfig("white", skill_level=21)
    with pytest.raises(ValueError):
        dg.DualStockfishPlayers(dg.EngineSideConfig("black"), dg.EngineSideConfig("white"), mock=True)


def test_rank_split_ownership_covers_board_and_relays_cross_half_moves():
    own = rank_split_ownership(black_arm_side="left")
    assert own.allowed_arms_for_location("e2") == ("right",)
    assert own.allowed_arms_for_location("e7") == ("left",)
    assert own.allowed_arms_for_location("e4") == ("left", "right")
    demo = build_synthetic_dual_dobot_demo_system(layout_profile="rank_split_lab")
    c = demo["coordinator"]
    r = c.run_turn(uci_override="e2e4")
    assert [a["arm"] for a in r["assignments"]] == ["right"]
    r = c.run_turn(uci_override="d7d5")
    assert [a["arm"] for a in r["assignments"]] == ["left"]
    # exd5: black pawn on shared d5 removed to a slot, then the white pawn moves
    r = c.run_turn(uci_override="e4d5")
    assert r["assignments"][0]["destination"].startswith("capture_")
    assert c.board.piece_at(chess.D5).symbol() == "P" and c.hardware_commands == 0


def test_cross_half_move_uses_relay_through_shared_ranks():
    demo = build_synthetic_dual_dobot_demo_system(layout_profile="rank_split_lab")
    c = demo["coordinator"]
    c.run_turn(uci_override="d2d3")
    c.run_turn(uci_override="a7a6")
    r = c.run_turn(uci_override="c1h6")  # rank 1 (White arm) -> rank 6 (Black arm): needs a relay
    assert [(a["arm"], a["is_relay"]) for a in r["assignments"]] == [("right", True), ("left", True)]
    relay_sq = r["assignments"][0]["destination"]
    assert relay_sq[1] in "45" and r["assignments"][1]["source"] == relay_sq
    assert c.board.piece_at(chess.H6).symbol() == "B" and c.shared_mutex.holder is None


def test_full_dry_run_game_writes_evidence_and_never_touches_hardware(tmp_path):
    out = tmp_path / "game"
    res = dg.run_dual_dobot_game(output_dir=out, players=_mock_players(seed=3), max_plies=40)
    assert res["plies"] == 40 and res["status"] == "GAME_INCOMPLETE" and res["termination"] == "max_plies"
    assert res["hardware_commands"] == 0 and res["left_mock_frames"] > 0 and res["right_mock_frames"] > 0
    assert all(m["assignments"] for m in res["moves"])
    kin = res["kinematics"]["per_arm"]
    assert set(kin) == {"left", "right"}
    assert all(a["waypoints"] > 0 and a["max_fk_residual_mm"] < 0.5 for a in kin.values())
    assert {m["color"] for m in res["moves"]} == {"white", "black"}
    for name in ("episode.jsonl", "moves.json", "game.pgn", "result.json", "REPORT.md"):
        assert (out / name).is_file()
    board = chess.Board()
    for m in json.loads((out / "moves.json").read_text(encoding="utf-8")):
        board.push_uci(m["uci"])
    assert board.fen() == res["final_fen"]
    with pytest.raises(SafetyFault, match="Refusing to overwrite"):
        dg.run_dual_dobot_game(output_dir=out, players=_mock_players(), max_plies=1)


def test_game_reaches_checkmate_and_stop_file(tmp_path):
    # Fool's-mate position, white to be mated after ...Qh4#
    fen = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"

    class Mate(dg.DualStockfishPlayers):
        def __call__(self, board):
            return "d8h4", {"source": "scripted"}

    res = dg.run_dual_dobot_game(output_dir=tmp_path / "mate", start_fen=fen, max_plies=5,
                                 players=Mate(dg.EngineSideConfig("white"), dg.EngineSideConfig("black"), mock=True))
    assert res["status"] == "GAME_COMPLETED" and res["outcome"] == "0-1" and res["plies"] == 1
    stop_dir = tmp_path / "stop"
    stop_dir.mkdir()
    (stop_dir / "STOP").write_text("x")
    res = dg.run_dual_dobot_game(output_dir=tmp_path / "stopped", players=_mock_players(), max_plies=5,
                                 stop_file=stop_dir / "STOP")
    assert res["termination"] == "stop_file_requested" and res["plies"] == 0


def test_promotion_pauses_fail_closed(tmp_path):
    fen = "8/P6k/8/8/8/8/7K/8 w - - 0 1"

    class Promote(dg.DualStockfishPlayers):
        def __call__(self, board):
            return "a7a8q", {"source": "scripted"}

    res = dg.run_dual_dobot_game(output_dir=tmp_path / "promo", start_fen=fen, max_plies=3,
                                 players=Promote(dg.EngineSideConfig("white"), dg.EngineSideConfig("black"), mock=True))
    assert res["status"] == "PAUSED_PROMOTION_NEEDS_OPERATOR" and res["final_fen"].startswith("8/P6k")


def test_hardware_mode_fails_closed_and_readiness_lists_missing(tmp_path):
    rep = dg.evaluate_hardware_readiness(None)
    items = {m["item"] for m in rep["missing"]}
    assert rep["ready_for_physical_game"] is False and rep["hardware_commands"] == 0
    assert {"base_left_T_board", "base_right_T_board", "physical_side_identification",
            "physical_executor"} <= items
    with pytest.raises(SafetyFault, match="PHYSICAL GAME REFUSED"):
        dg.run_dual_dobot_game(output_dir=tmp_path / "hw", players=_mock_players(), mode="hardware")
    assert not (tmp_path / "hw").exists()
    with pytest.raises(SafetyFault, match="PHYSICAL GAME REFUSED"):
        dg.require_physical_game_authorization(None, operator_token="I-AM-SUPERVISING-BOTH-ARMS")


def test_capture_slots_exhausted_fails_closed():
    from chess_robot_hardware.chess_logic import legal_intent

    demo = build_synthetic_dual_dobot_demo_system(layout_profile="rank_split_lab")
    planner = demo["dual_planner"]
    world = dict(demo["left_driver"].world)
    for k in planner.ownership.left_capture_slots | planner.ownership.right_capture_slots:
        world[k] = "p"
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    world.pop("e2"); world.pop("d7"); world["e4"] = "P"; world["d5"] = "p"
    intent = legal_intent(board, "e4d5", capture_slot="capture_right_1")
    with pytest.raises(SafetyFault, match="No free capture slot"):
        planner.plan_turn(intent, world)


def test_cli_right_arm_guarded_step_is_plan_only_on_mock(tmp_path, monkeypatch, capsys):
    import sys

    from chess_robot_hardware import cli

    monkeypatch.setattr(sys, "argv", ["cli", "supervised-arm-step", "--arm-side", "right", "--mock",
                                      "--output", str(tmp_path / "plan")])
    cli.main()
    out = json.loads((tmp_path / "plan" / "result.json").read_text(encoding="utf-8"))
    assert out["status"] == "GUARDED_FREE_SPACE_STEP_PLANNED_AWAITING_OPERATOR_GO"
    assert out["hardware_commands"] == 0
    assert '"arm_side": "right"' in json.dumps(out) and "COM6" in json.dumps(out)


def test_cli_dual_dobot_game_mock_and_hardware_refusal(tmp_path, monkeypatch, capsys):
    import sys

    from chess_robot_hardware import cli

    monkeypatch.setattr(sys, "argv", ["cli", "dual-dobot-game", "--mock-engines", "--max-plies", "4",
                                      "--output", str(tmp_path / "g")])
    cli.main()
    assert json.loads((tmp_path / "g" / "result.json").read_text(encoding="utf-8"))["plies"] == 4
    monkeypatch.setattr(sys, "argv", ["cli", "dual-dobot-game", "--mode", "hardware", "--mock-engines",
                                      "--output", str(tmp_path / "hw")])
    with pytest.raises(SafetyFault, match="PHYSICAL GAME REFUSED"):
        cli.main()


def test_repositioned_arms_fk_and_zeroed_bias_diagnostics(tmp_path):
    """Verify exact 2026-11-15 15:34:55 live telemetry math for COM5 & COM6 and clear_alarms bias guard."""
    from chess_robot_hardware.dobot_adapter import (
        DobotAlarmState,
        DobotPose,
        LEFT_DOBOT_USB_SERIAL,
        MockDobotSerial,
        SingleDobotCommissioningController,
        RIGHT_DOBOT_USB_SERIAL,
    )

    no_alarm = DobotAlarmState.from_bytes(bytes(16))

    # Left / Black (COM5) live 15:34:55 pose at EEPROM bias [0, 0, 0]
    left_ctrl = SingleDobotCommissioningController(connected_port="COM5")
    left_pose = DobotPose(
        x_mm=92.6518, y_mm=-14.4991, z_mm=10.6345, r_deg=-8.8941,
        j1_deg=-8.8941, j2_deg=6.0493, j3_deg=57.2363, j4_deg=0.0,
        read_started=0.0, read_completed=0.0,
    )
    left_ready, left_blockers, left_fk = left_ctrl.evaluate_pose_readiness(
        left_pose, no_alarm, min_safe_z_mm=5.0, controller_tool_bias_mm=(0.0, 0.0, 0.0)
    )
    assert left_ready is False
    assert left_fk["radial_discrepancy_mm"] < 0.01
    assert any("tool configuration unverified" in b for b in left_blockers)
    assert left_fk["configured_tool_pose_mm"]["radial_mm"] == pytest.approx(153.4821, abs=0.01)
    assert left_fk["configured_tool_pose_mm"]["within_radial_workspace"] is True

    lx, ly, lz, lr = left_ctrl.kinematics.fk_mm(-8.8941, 6.0493, 57.2363, 0.0)
    left_tcp_pose = DobotPose(
        x_mm=lx, y_mm=ly, z_mm=lz, r_deg=lr,
        j1_deg=-8.8941, j2_deg=6.0493, j3_deg=57.2363, j4_deg=0.0,
        read_started=0.0, read_completed=0.0,
    )
    left_step = left_ctrl.plan_guarded_free_space_step_mm(
        left_tcp_pose, delta_xyz_mm=(5.0, 0.0, 0.0), min_safe_z_mm=5.0
    )
    assert left_step["status"] == "GUARDED_FREE_SPACE_STEP_PLANNED_AWAITING_OPERATOR_GO"
    assert left_step["target_pose_mm_deg"]["j2_deg"] > 0.0

    # Right / White (COM6) live 15:34:55 pose at EEPROM bias [0, 0, 0]
    right_ctrl = SingleDobotCommissioningController(
        connected_port="COM6",
        connected_serial=RIGHT_DOBOT_USB_SERIAL,
        connected_arm_side="right",
        disconnected_port="COM5",
        disconnected_serial=LEFT_DOBOT_USB_SERIAL,
    )
    right_pose = DobotPose(
        x_mm=82.8796, y_mm=-5.5604, z_mm=12.9361, r_deg=-3.8382,
        j1_deg=-3.8382, j2_deg=0.4871, j3_deg=56.1330, j4_deg=0.0,
        read_started=0.0, read_completed=0.0,
    )
    right_ready, right_blockers, right_fk = right_ctrl.evaluate_pose_readiness(
        right_pose, no_alarm, min_safe_z_mm=5.0, controller_tool_bias_mm=(0.0, 0.0, 0.0)
    )
    assert right_ready is False
    assert right_fk["radial_discrepancy_mm"] < 0.01
    assert any("tool configuration unverified" in b for b in right_blockers)
    assert right_fk["configured_tool_pose_mm"]["radial_mm"] == pytest.approx(142.7758, abs=0.01)
    assert right_fk["configured_tool_pose_mm"]["within_radial_workspace"] is True

    rx, ry, rz, rr = right_ctrl.kinematics.fk_mm(-3.8382, 0.4871, 56.1330, 0.0)
    right_tcp_pose = DobotPose(
        x_mm=rx, y_mm=ry, z_mm=rz, r_deg=rr,
        j1_deg=-3.8382, j2_deg=0.4871, j3_deg=56.1330, j4_deg=0.0,
        read_started=0.0, read_completed=0.0,
    )
    right_step = right_ctrl.plan_guarded_free_space_step_mm(
        right_tcp_pose, delta_xyz_mm=(5.0, 0.0, 0.0), min_safe_z_mm=5.0
    )
    assert right_step["status"] == "GUARDED_FREE_SPACE_STEP_PLANNED_AWAITING_OPERATOR_GO"
    assert right_step["target_pose_mm_deg"]["j2_deg"] > 2.0

    # clear_alarms_after_reposition reads controller bias and blocks when bias mismatches tool_offset
    from chess_robot_hardware.dobot_adapter import DobotLimits

    sim_zero_bias = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=0.0, radial_reach_mm=(80.0, 282.0)),
        initial_xyz_mm=(165.0, 0.0, 40.0),
        initial_r_deg=0.0,
    )
    sim_zero_bias.pose_mm_deg = [92.6518, -14.4991, 10.6345, -8.8941, -8.8941, 6.0493, 57.2363, 0.0]
    sim_zero_bias.alarm_bytes[9] = 0x02
    with pytest.raises(SafetyFault, match="tool configuration unverified"):
        left_ctrl.clear_alarms_after_reposition(
            sim_zero_bias, confirm_repositioned=True, clock=sim_zero_bias.clock
        )


def test_cli_right_arm_readonly_and_clear_alarms_support(tmp_path, monkeypatch):
    """Verify commission-arm-readonly --arm-side right computes step plan when ready, and clear-arm-alarms supports right."""
    import sys
    from chess_robot_hardware import cli
    from chess_robot_hardware.dobot_adapter import (
        DobotLimits,
        MockDobotSerial,
        RIGHT_DOBOT_USB_SERIAL,
    )

    monkeypatch.setattr(
        cli,
        "verify_dobot_port_serial",
        lambda port, *, expected_serial, **_: {"device": port, "serial_number": expected_serial},
    )
    sim_right = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=59.7, radial_reach_mm=(110.0, 315.0)),
        initial_xyz_mm=(180.0, 0.0, 40.0),
        initial_r_deg=0.0,
        device_sn="DT1426010182",
        device_version=(4, 0, 5),
    )
    monkeypatch.setattr(cli, "open_dobot_serial_no_reset", lambda _port: sim_right)

    out_ro = tmp_path / "right_ro"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "commission-arm-readonly", "--arm-side", "right", "--port", "COM6", "--output", str(out_ro)],
    )
    cli.main()
    res = json.loads((out_ro / "result.json").read_text(encoding="utf-8"))
    assert res["arm_side"] == "right"
    assert res["arm_ready"] is True
    assert res["guarded_free_space_5mm_plan"] is not None
    assert res["guarded_free_space_5mm_plan"]["arm_side"] == "right"
    assert res["write_commands_sent"] == 0

    out_clr = tmp_path / "right_clr"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "clear-arm-alarms", "--arm-side", "right", "--confirm-repositioned", "--mock", "--output", str(out_clr)],
    )
    cli.main()
    clr_res = json.loads((out_clr / "result.json").read_text(encoding="utf-8"))
    assert clr_res["arm_side"] == "right"
    assert clr_res["port"] == "COM6"
    assert clr_res["serial_number"] == RIGHT_DOBOT_USB_SERIAL
    assert clr_res["motion_commands_sent"] == 0


def test_plan_supervised_dobot_move_dry_run_with_checklist_attributes():
    """Verify passing a DobotCommissioningChecklist does not raise AttributeError."""
    import numpy as np
    from chess_robot_hardware.camera_pipeline import (
        AprilTag32ChessboardLayout,
        CameraIntrinsics,
        render_synthetic_apriltag_32_chessboard,
    )
    from chess_robot_hardware.dobot_adapter import (
        DobotCommissioningChecklist,
        DualDobotWorkspaceConfig,
        plan_supervised_dobot_move_dry_run,
    )

    layout = AprilTag32ChessboardLayout(square_size_mm=34.875, tag_size_mm=22.0)
    img = render_synthetic_apriltag_32_chessboard(layout)
    intr = CameraIntrinsics(
        camera_id="synthetic_overhead_720",
        resolution_wh=(720, 720),
        camera_matrix_K=np.array([[900.0, 0.0, 360.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float),
        distortion_coeffs=np.zeros(5, dtype=float),
        reprojection_error_px=0.15,
        observation_count=20,
        provenance="synthetic_test_fixture",
    )
    t_left = np.array(
        [[1.0, 0.0, 0.0, 0.215], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.010], [0.0, 0.0, 0.0, 1.0]],
        dtype=float,
    )
    ws = DualDobotWorkspaceConfig(
        left_port="COM5",
        left_serial_number="598C001199",
        base_left_T_board=t_left,
        provenance="synthetic_test_fixture",
    )
    chk = DobotCommissioningChecklist.default_uncalibrated()
    plan = plan_supervised_dobot_move_dry_run(
        img,
        intr,
        layout,
        ws,
        from_square="e2",
        to_square="e4",
        allow_synthetic_fixture=True,
        commissioning_checklist=chk,
    )
    auth = plan["operator_authorization_readiness"]
    assert auth["commissioning_all_gates_passed"] is False
    assert auth["missing_gates"] == chk.unpassed_gates
    assert "measured_camera_intrinsics" in auth["missing_gates"]


def test_estimate_tag_pose_board_mm_and_static_arm_calibration(tmp_path, monkeypatch):
    import math
    import sys

    import numpy as np

    from chess_robot_hardware import cli
    from chess_robot_hardware.camera_pipeline import CameraIntrinsics, detect_apriltag_36h11_markers
    from chess_robot_hardware.dobot_adapter import (
        DobotKinematics,
        DobotLimits,
        DobotPose,
        _fk_with_tool_mm,
        _wrist_offset_to_base_point_mm,
        estimate_static_arm_calibration_from_tags,
    )
    from chess_robot_hardware.live_sessions import estimate_tag_pose_board_mm

    cv2 = pytest.importorskip("cv2")

    # 1. Verify 6-DOF tag pose estimation in board coordinates on a warped synthetic marker.
    fx = fy = 4800.0
    cx = cy = 480.0
    K = ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0))
    intr = CameraIntrinsics(
        camera_id="synthetic_static_tag_cam",
        resolution_wh=(960, 960),
        camera_matrix_K=K,
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        reprojection_error_px=0.2,
        observation_count=10,
        provenance="synthetic_test_fixture",
    )
    cam_T_board = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.300],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    tag_size_mm = 24.0
    half_m = (tag_size_mm / 1000.0) / 2.0
    tx_b, ty_b, tz_b = 0.008, 0.006, 0.015

    def _proj(xb: float, yb: float, zb: float) -> list[float]:
        zc = 0.300 - zb
        return [cx + fx * xb / zc, cy - fy * yb / zc]

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    gen = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    tag_px = 400
    marker_patch = gen(aruco_dict, 95, tag_px)
    src_pts = np.array(
        [[-0.5, -0.5], [tag_px - 0.5, -0.5], [tag_px - 0.5, tag_px - 0.5], [-0.5, tag_px - 0.5]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            _proj(tx_b - half_m, ty_b + half_m, tz_b),
            _proj(tx_b + half_m, ty_b + half_m, tz_b),
            _proj(tx_b + half_m, ty_b - half_m, tz_b),
            _proj(tx_b - half_m, ty_b - half_m, tz_b),
        ],
        dtype=np.float32,
    )
    warp_H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    canvas = cv2.warpPerspective(
        marker_patch,
        warp_H,
        (960, 960),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    detected = [m for m in detect_apriltag_36h11_markers(canvas) if int(m.marker_id) == 95]
    assert len(detected) == 1
    pose6 = estimate_tag_pose_board_mm(
        detected[0],
        tag_size_mm=tag_size_mm,
        intrinsics=intr,
        camera_T_board=cam_T_board,
        undistortion_applied=True,
    )
    assert pose6["xyz_board_mm"] == pytest.approx([8.0, 6.0, 15.0], abs=1.5)
    assert abs(pose6["board_normal_z"]) == pytest.approx(1.0, abs=0.05)
    assert math.isfinite(pose6["board_yaw_deg"])
    assert pose6["reprojection_rmse_px"] < 1.0

    # 2. Verify zero-motion static arm calibration recovery, J1 warning, and tool bias check.
    kin = DobotKinematics(DobotLimits())
    j1, j2, j3, j4 = -10.0, 25.0, 40.0, 0.0
    fx_mm, fy_mm, fz_mm, fr_deg = _fk_with_tool_mm(kin, j1, j2, j3, j4, tool_r_mm=0.0, tool_z_mm=0.0)
    pose = DobotPose(
        x_mm=fx_mm,
        y_mm=fy_mm,
        z_mm=fz_mm,
        r_deg=fr_deg,
        j1_deg=j1,
        j2_deg=j2,
        j3_deg=j3,
        j4_deg=j4,
        read_started=0.0,
        read_completed=0.0,
    )
    true_origin = np.array([25.0, 290.0, 0.0], dtype=float)
    true_yaw_deg = -90.0
    psi = math.radians(true_yaw_deg)
    r_board_base = np.array(
        [[math.cos(psi), -math.sin(psi), 0.0], [math.sin(psi), math.cos(psi), 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    wrist_tag_offset = (59.7, 0.0, 15.0)
    base_tag_offset = (65.0, 0.0, 130.0)
    p_tool_tag_base = _wrist_offset_to_base_point_mm((fx_mm, fy_mm, fz_mm), j1, wrist_tag_offset)
    p_tool_tag_board = true_origin + r_board_base @ p_tool_tag_base
    yaw_tool_tag_board_deg = true_yaw_deg + j1

    p_base_tag_board = true_origin + r_board_base @ np.array(base_tag_offset, dtype=float)
    tool_obs = {"mean_board_xyz_mm": p_tool_tag_board.tolist(), "mean_board_yaw_deg": yaw_tool_tag_board_deg}
    base_obs = {"mean_board_xyz_mm": p_base_tag_board.tolist(), "mean_board_yaw_deg": true_yaw_deg}

    est = estimate_static_arm_calibration_from_tags(
        arm_side="left",
        pose_mm_deg=pose,
        tool_tag_observation=tool_obs,
        base_tag_observation=base_obs,
        tool_offset_r_mm=59.7,
        tool_offset_z_mm=0.0,
        controller_tool_bias_r_mm=0.0,
        controller_tool_bias_z_mm=0.0,
        tag_offset_wrist_xyz_mm=wrist_tag_offset,
        tag_offset_base_xyz_mm=base_tag_offset,
    )
    assert est["status"] == "ESTIMATED"
    assert est["calibration_complete"] is False
    assert est["physical_motion_locked"] is True
    assert est["hardware_commands"] == 0
    assert est["base_origin_board_mm"] == pytest.approx(true_origin.tolist(), abs=0.01)
    assert est["base_yaw_board_deg"] == pytest.approx(true_yaw_deg, abs=0.01)
    assert est["j1_verification"]["j1_homing_warning"] is False
    assert est["tool_offset_verification"]["consistent_tool_model"] == "physical_tool_offset"

    # +5.0 deg unhomed J1 discrepancy (visual J1 reads j1 + 5.0 while encoder says j1)
    est_warn = estimate_static_arm_calibration_from_tags(
        arm_side="left",
        pose_mm_deg=pose,
        tool_tag_observation={
            "mean_board_xyz_mm": p_tool_tag_board.tolist(),
            "mean_board_yaw_deg": yaw_tool_tag_board_deg + 5.0,
        },
        base_tag_observation=base_obs,
        tool_offset_r_mm=59.7,
        controller_tool_bias_r_mm=0.0,
        tag_offset_wrist_xyz_mm=wrist_tag_offset,
        tag_offset_base_xyz_mm=base_tag_offset,
    )
    assert est_warn["j1_verification"]["j1_homing_warning"] is True
    assert est_warn["j1_verification"]["j1_encoder_discrepancy_deg"] == pytest.approx(5.0, abs=0.05)
    assert est_warn["j1_verification"]["status"] == "UNHOMED_J1_OFFSET_SUSPECTED"

    # Controller zero-bias baseline check when observed tool tag matches flange (0 mm offset)
    p_tool_zero_base = _wrist_offset_to_base_point_mm((fx_mm, fy_mm, fz_mm), j1, (0.0, 0.0, 15.0))
    p_tool_zero_board = true_origin + r_board_base @ p_tool_zero_base
    est_zero = estimate_static_arm_calibration_from_tags(
        arm_side="left",
        pose_mm_deg=pose,
        tool_tag_observation={
            "mean_board_xyz_mm": p_tool_zero_board.tolist(),
            "mean_board_yaw_deg": yaw_tool_tag_board_deg,
        },
        base_tag_observation=base_obs,
        tool_offset_r_mm=59.7,
        controller_tool_bias_r_mm=0.0,
        tag_offset_wrist_xyz_mm=wrist_tag_offset,
        tag_offset_base_xyz_mm=base_tag_offset,
    )
    assert est_zero["tool_offset_verification"]["consistent_tool_model"] == "controller_zero_bias"

    # FK mismatch > 2.0 mm rejected
    bad_pose = DobotPose(
        x_mm=fx_mm + 5.0,
        y_mm=fy_mm,
        z_mm=fz_mm,
        r_deg=fr_deg,
        j1_deg=j1,
        j2_deg=j2,
        j3_deg=j3,
        j4_deg=j4,
        read_started=0.0,
        read_completed=0.0,
    )
    with pytest.raises(ValueError, match="exceeds 2.0 mm"):
        estimate_static_arm_calibration_from_tags(
            arm_side="left",
            pose_mm_deg=bad_pose,
            tool_tag_observation=tool_obs,
            controller_tool_bias_r_mm=0.0,
        )

    # CLI dispatch for estimate-static-tag-calibration
    in_json = tmp_path / "static_cal_in.json"
    out_json = tmp_path / "static_cal_out.json"
    in_json.write_text(
        json.dumps(
            {
                "arm_side": "left",
                "pose_mm_deg": {
                    "x_mm": fx_mm,
                    "y_mm": fy_mm,
                    "z_mm": fz_mm,
                    "r_deg": fr_deg,
                    "j1_deg": j1,
                    "j2_deg": j2,
                    "j3_deg": j3,
                    "j4_deg": j4,
                },
                "tool_tag_observation": tool_obs,
                "base_tag_observation": base_obs,
                "tool_offset_r_mm": 59.7,
                "tool_offset_z_mm": 0.0,
                "controller_tool_bias_r_mm": 0.0,
                "controller_tool_bias_z_mm": 0.0,
                "tag_offset_wrist_xyz_mm": list(wrist_tag_offset),
                "tag_offset_base_xyz_mm": list(base_tag_offset),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "estimate-static-tag-calibration", "--input-json", str(in_json), "--output", str(out_json)],
    )
    cli.main()
    cli_est = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_est["status"] == "ESTIMATED"
    assert cli_est["base_origin_board_mm"] == pytest.approx(true_origin.tolist(), abs=0.01)


def test_calibrate_arm_from_witness_correspondences_validation_and_fit(tmp_path, monkeypatch):
    import copy
    import math
    import sys

    import numpy as np

    from chess_robot_hardware import cli
    from chess_robot_hardware.dobot_adapter import (
        DobotKinematics,
        DobotLimits,
        _fk_with_tool_mm,
        _wrist_offset_to_base_point_mm,
        calibrate_arm_from_witness_correspondences,
    )

    kin = DobotKinematics(DobotLimits())
    true_origin = np.array([15.0, 285.0, -2.0], dtype=float)
    psi = math.radians(-88.0)
    r_board_base = np.array(
        [[math.cos(psi), -math.sin(psi), 0.0], [math.sin(psi), math.cos(psi), 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    r_base_board = r_board_base.T
    expected_t_base_board = np.eye(4, dtype=float)
    expected_t_base_board[:3, :3] = r_base_board
    expected_t_base_board[:3, 3] = -(r_base_board @ (true_origin / 1000.0))

    witness_offset = (59.7, 0.0, 15.0)
    joint_samples = [
        (-30.0, 15.0, 35.0, 0.0),
        (0.0, 35.0, 25.0, 0.0),
        (30.0, 20.0, 45.0, 0.0),
        (-15.0, 45.0, 10.0, 0.0),
        (25.0, 10.0, 60.0, 0.0),
        (-5.0, 30.0, 50.0, 0.0),
    ]
    correspondences = []
    for j1, j2, j3, j4 in joint_samples:
        fx_mm, fy_mm, fz_mm, fr_deg = _fk_with_tool_mm(
            kin, j1, j2, j3, j4, tool_r_mm=0.0, tool_z_mm=0.0
        )
        w_base = _wrist_offset_to_base_point_mm((fx_mm, fy_mm, fz_mm), j1, witness_offset)
        w_board = true_origin + r_board_base @ w_base
        correspondences.append(
            {
                "pose_mm_deg": {
                    "x_mm": fx_mm,
                    "y_mm": fy_mm,
                    "z_mm": fz_mm,
                    "r_deg": fr_deg,
                    "j1_deg": j1,
                    "j2_deg": j2,
                    "j3_deg": j3,
                    "j4_deg": j4,
                },
                "witness_tag": {
                    "mean_board_xyz_mm": w_board.tolist(),
                    "valid_frames": 12,
                    "max_std_xyz_mm": 0.08,
                },
                "active_alarm_indices": [],
            }
        )

    res = calibrate_arm_from_witness_correspondences(
        arm_side="left",
        correspondences=correspondences,
        tool_offset_r_mm=59.7,
        tool_offset_z_mm=0.0,
        witness_offset_wrist_xyz_mm=witness_offset,
        caliper_verified=True,
    )
    assert res["provenance"] == "measured_calibrated"
    assert res["heldout_rmse_mm"] < 0.5
    assert res["tool_geometry"]["caliper_verified"] is True
    assert res["spatial_conditioning"]["max_pairwise_spread_mm"] >= 40.0
    assert np.allclose(res["base_left_T_board"], expected_t_base_board, atol=1e-4)

    # CLI dispatch for calibrate-arm-witness
    in_json = tmp_path / "witness_cal_in.json"
    out_json = tmp_path / "witness_cal_out.json"
    in_json.write_text(
        json.dumps(
            {
                "arm_side": "left",
                "correspondences": correspondences,
                "tool_offset_r_mm": 59.7,
                "tool_offset_z_mm": 0.0,
                "witness_offset_wrist_xyz_mm": list(witness_offset),
                "caliper_verified": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "calibrate-arm-witness", "--input-json", str(in_json), "--output", str(out_json)],
    )
    cli.main()
    cli_res = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_res["heldout_rmse_mm"] < 0.5
    assert np.allclose(cli_res["base_left_T_board"], expected_t_base_board, atol=1e-4)

    # Rejection 1: caliper_verified=False
    with pytest.raises(ValueError, match="caliper_verified=True"):
        calibrate_arm_from_witness_correspondences(
            arm_side="left",
            correspondences=correspondences,
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            witness_offset_wrist_xyz_mm=witness_offset,
            caliper_verified=False,
        )

    # Rejection 2: fewer than 6 poses
    with pytest.raises(ValueError, match="At least 6 correspondence poses required"):
        calibrate_arm_from_witness_correspondences(
            arm_side="left",
            correspondences=correspondences[:5],
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            witness_offset_wrist_xyz_mm=witness_offset,
            caliper_verified=True,
        )

    # Rejection 3: collinear fit poses (wide spread along a single line)
    collinear = copy.deepcopy(correspondences)
    for idx in range(4):
        collinear[idx]["witness_tag"]["mean_board_xyz_mm"] = [100.0 + 30.0 * idx, 0.0, 15.0]
    with pytest.raises(ValueError, match="nearly collinear"):
        calibrate_arm_from_witness_correspondences(
            arm_side="left",
            correspondences=collinear,
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            witness_offset_wrist_xyz_mm=witness_offset,
            caliper_verified=True,
        )

    # Rejection 4: FK residual > 2.0 mm
    bad_fk = copy.deepcopy(correspondences)
    bad_fk[0]["pose_mm_deg"]["x_mm"] += 5.0
    with pytest.raises(ValueError, match="FK discrepancy"):
        calibrate_arm_from_witness_correspondences(
            arm_side="left",
            correspondences=bad_fk,
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            witness_offset_wrist_xyz_mm=witness_offset,
            caliper_verified=True,
        )

    # Rejection 5: held-out error > 2.0 mm
    bad_holdout = copy.deepcopy(correspondences)
    bad_holdout[-1]["witness_tag"]["mean_board_xyz_mm"][2] += 5.0
    with pytest.raises((ValueError, SafetyFault)):
        calibrate_arm_from_witness_correspondences(
            arm_side="left",
            correspondences=bad_holdout,
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            witness_offset_wrist_xyz_mm=witness_offset,
            caliper_verified=True,
        )

