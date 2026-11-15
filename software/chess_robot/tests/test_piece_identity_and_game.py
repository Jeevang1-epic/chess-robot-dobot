"""Tests: AprilTag ID namespace, Dobot arm identity, piece identity discovery, staged tracking,
and the camera-only human-operated game session. Perception/simulation only (no hardware)."""

from __future__ import annotations

import json
import sys

import chess
import numpy as np
import pytest

from chess_robot_hardware import cli
from chess_robot_hardware.camera_pipeline import (
    APRILTAG_32_BOARD_TAG_IDS,
    APRILTAG_36H11_PATTERNS,
    AprilTag32ChessboardLayout,
    AprilTag32PieceRegistry,
    AprilTag32PieceSpec,
    AprilTagBoardAndPieceTracker,
    ExternalAnchorLayout,
    PieceTrackState,
    detect_apriltag_36h11_markers,
    register_board_relative_external_anchors,
    render_synthetic_apriltag_32_chessboard,
)
from chess_robot_hardware.coordinator import CameraChessGameSession
from chess_robot_hardware.dobot_adapter import (
    LEFT_DOBOT_USB_SERIAL,
    RIGHT_DOBOT_USB_SERIAL,
    DobotLimits,
    MockDobotSerial,
    SingleDobotCommissioningController,
    cross_check_eeprom_device_sn,
    resolve_dobot_arm_identity,
)
from chess_robot_hardware.piece_identity import (
    MOVABLE_PIECE_TAG_IDS,
    NAMESPACE_CONFIG_PATH,
    SPARE_PIECE_TAG_IDS,
    TAG_ID_RANGES,
    PieceHeightTable,
    PieceIdentityDiscovery,
    StagedPieceTrackingSession,
    evaluate_settle_state,
    load_bound_piece_registry,
    load_namespace_config,
    parse_expected_placement,
    print_allocation_plan,
    tag_role,
    validate_piece_registry_namespace,
)
from chess_robot_hardware.safety import SafetyFault
from test_apriltag_tracking_and_dobot_integration import (
    _synthetic_pinhole_intrinsics_for_anchor_test,
)

ANCHORS_UV = [(40, 128.0, 128.0), (41, 832.0, 128.0), (42, 128.0, 832.0), (43, 832.0, 832.0)]


# ---------------------------------------------------------------------------
# Namespace
# ---------------------------------------------------------------------------


def test_namespace_ranges_disjoint_and_config_matches_code():
    seen = {}
    for role, lo, hi in TAG_ID_RANGES:
        for t in range(lo, hi + 1):
            assert t not in seen, f"{t} in {seen.get(t)} and {role}"
            seen[t] = role
    load_namespace_config(NAMESPACE_CONFIG_PATH)
    assert tag_role(8) == "printed_board_square"
    assert tag_role(42) == "external_board_anchor"
    assert tag_role(44) == "reserved_future_anchor"
    assert tag_role(95) == "robot_witness_calibration"
    assert tag_role(100) == tag_role(131) == "movable_piece"
    assert tag_role(139) == "spare_promotion_piece"
    assert tag_role(173) == tag_role(200) == "legacy_sample_print"
    assert tag_role(150) == "unallocated"
    assert len(MOVABLE_PIECE_TAG_IDS) == 32 and len(SPARE_PIECE_TAG_IDS) == 8
    assert all(t in APRILTAG_36H11_PATTERNS for t in MOVABLE_PIECE_TAG_IDS + SPARE_PIECE_TAG_IDS)
    plan = print_allocation_plan()
    assert plan["movable_piece_tag_ids"] == list(range(100, 132))


def test_namespace_config_drift_is_rejected(tmp_path):
    data = json.loads(NAMESPACE_CONFIG_PATH.read_text(encoding="utf-8"))
    data["ranges"][4]["first_id"] = 40  # piece block overlapping anchors
    bad = tmp_path / "ns.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SafetyFault, match="disagrees"):
        load_namespace_config(bad)


def test_default_32_piece_registry_no_longer_collides_with_anchors():
    reg = AprilTag32PieceRegistry.default_32_pieces()
    assert set(reg.tag_ids) == set(range(100, 132))
    assert set(reg.tag_ids).isdisjoint({40, 41, 42, 43})
    assert set(reg.tag_ids).isdisjoint(APRILTAG_32_BOARD_TAG_IDS)
    validate_piece_registry_namespace(reg)
    # all 4 a2..d2 pawns are present (the old 32..63 default silently lost them)
    squares = {s.starting_square for s in reg.pieces_by_tag_id.values()}
    assert {"a2", "b2", "c2", "d2"} <= squares and len(squares) == 32
    with pytest.raises(SafetyFault, match="Marker role conflict"):
        AprilTag32PieceRegistry.default_32_pieces(exclude_tag_ids=(105,))
    # tracker default with anchors keeps all 32 pieces
    layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875, tag_size_mm=21.0, external_anchor_tag_ids=frozenset({40, 41, 42, 43})
    )
    tr = AprilTagBoardAndPieceTracker(layout, external_anchor_tag_ids=(40, 41, 42, 43))
    assert len(tr.piece_registry.tag_ids) == 32


@pytest.mark.parametrize("bad_id", [40, 44, 8 + 0, 95, 173, 150])
def test_registry_namespace_rejects_non_piece_ids(bad_id):
    allow_board = bad_id in APRILTAG_32_BOARD_TAG_IDS
    spec = AprilTag32PieceSpec(
        tag_id=bad_id, piece_symbol="P", starting_square="e2", allow_board_tag_ids=allow_board
    )
    reg = AprilTag32PieceRegistry(pieces_by_tag_id={bad_id: spec})
    with pytest.raises(SafetyFault, match="outside the movable-piece namespace"):
        validate_piece_registry_namespace(reg)


def test_opencv_generated_piece_tags_decode_to_same_ids():
    cv2 = pytest.importorskip("cv2")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    gen = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for tid in (100, 117, 131, 139):
        m = gen(d, tid, 160)
        canvas = np.full((320, 320), 255, dtype=np.uint8)
        canvas[80:240, 80:240] = m
        found = [int(x.marker_id) for x in detect_apriltag_36h11_markers(canvas)]
        assert found == [tid]


# ---------------------------------------------------------------------------
# Dobot arm identity
# ---------------------------------------------------------------------------


def test_arm_identity_rejects_left_right_confusion():
    assert resolve_dobot_arm_identity("left", LEFT_DOBOT_USB_SERIAL)["other_arm_side"] == "right"
    with pytest.raises(SafetyFault, match="belongs to the LEFT arm"):
        resolve_dobot_arm_identity("right", LEFT_DOBOT_USB_SERIAL)
    with pytest.raises(SafetyFault, match="belongs to the RIGHT arm"):
        resolve_dobot_arm_identity("left", RIGHT_DOBOT_USB_SERIAL)
    with pytest.raises(SafetyFault, match="not a registered"):
        resolve_dobot_arm_identity("left", "000000")
    with pytest.raises(SafetyFault, match="Invalid Dobot arm_side"):
        resolve_dobot_arm_identity("middle")
    with pytest.raises(SafetyFault, match="IDENTITY MISMATCH"):
        SingleDobotCommissioningController(
            connected_port="COM6", connected_serial=RIGHT_DOBOT_USB_SERIAL
        )  # default arm_side='left'
    ctrl = SingleDobotCommissioningController(
        connected_port="COM7",
        connected_serial=RIGHT_DOBOT_USB_SERIAL,
        connected_arm_side="right",
        disconnected_port="COM5",
        disconnected_serial=LEFT_DOBOT_USB_SERIAL,
    )
    assert ctrl.disconnected_arm_side == "left"
    ro = ctrl.inspect_readonly_status(
        MockDobotSerial(ctrl.limits, initial_xyz_mm=(170.0, 0.0, 40.0), initial_r_deg=0.0),
    )
    assert ro["connected_arm"]["arm_side"] == "right"
    assert ro["disconnected_arm"]["arm_side"] == "left"


def test_eeprom_cross_check_flags_other_arms_serial():
    assert cross_check_eeprom_device_sn("left", "DT1426010297")["status"] == "MATCH"
    assert cross_check_eeprom_device_sn("left", "DT0000000000")["status"] == "MISMATCH"
    rr = cross_check_eeprom_device_sn("right", "DT1426010297")
    assert rr["status"] == "MISMATCH" and rr["observed_sn_belongs_to_other_arm"]
    assert cross_check_eeprom_device_sn("right", "DT1426010182")["status"] == "MATCH"
    assert cross_check_eeprom_device_sn("right", "DT9999")["status"] == "MISMATCH"


def test_eeprom_cross_check_unrecorded_sn_is_never_ready(monkeypatch):
    from chess_robot_hardware import dobot_adapter

    monkeypatch.setitem(dobot_adapter.DOBOT_ARM_EEPROM_DEVICE_SN, "right", None)
    assert cross_check_eeprom_device_sn("right", "DT9999")["status"] == "UNRECORDED_EXPECTED_SN"


def test_fk_consistency_uses_controller_reported_tool_bias():
    """Right arm reports EEPROM bias (0,0,0): firmware pose excludes the 59.7 mm suction offset.

    FK consistency must compare like with like (no false 59.7 mm discrepancy), and the bias
    mismatch must surface as its own readiness blocker.
    """
    from chess_robot_hardware.dobot_adapter import DobotAlarmState, DobotPose

    ctrl = SingleDobotCommissioningController(
        connected_port="COM6", connected_serial=RIGHT_DOBOT_USB_SERIAL, connected_arm_side="right",
        disconnected_port="COM5", disconnected_serial=LEFT_DOBOT_USB_SERIAL,
    )
    j1, j2, j3 = -0.9794, 9.4281, 71.1969
    fx, fy, fz, _ = ctrl.kinematics.fk_mm(j1, j2, j3, 0.0)
    off = ctrl.limits.tool_offset_r_mm
    pose = DobotPose(
        x_mm=fx - off * np.cos(np.radians(j1)), y_mm=fy - off * np.sin(np.radians(j1)), z_mm=fz,
        r_deg=j1, j1_deg=j1, j2_deg=j2, j3_deg=j3, j4_deg=0.0, read_started=0.0, read_completed=0.0,
    )
    no_alarm = DobotAlarmState.from_bytes(bytes(16))
    _, blockers_old, fk_old = ctrl.evaluate_pose_readiness(pose, no_alarm)
    assert fk_old["radial_discrepancy_mm"] == pytest.approx(off, abs=0.01)
    _, blockers, fk = ctrl.evaluate_pose_readiness(
        pose, no_alarm, controller_tool_bias_mm=[0.0, 0.0, 0.0]
    )
    assert fk["radial_discrepancy_mm"] < 0.01
    assert not any("FK/Cartesian discrepancy" in b for b in blockers)
    assert any("tool configuration unverified" in b for b in blockers)


def test_readonly_cli_keeps_evidence_when_offline_plan_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "verify_dobot_port_serial", _fake_verify_factory({"COM5": LEFT_DOBOT_USB_SERIAL})
    )
    sim = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=59.7, radial_reach_mm=(110.0, 315.0)),
        initial_xyz_mm=(180.0, 0.0, 40.0), initial_r_deg=0.0, device_sn="DT1426010297",
    )
    monkeypatch.setattr(cli, "open_dobot_serial_no_reset", lambda _port: sim)

    def _reject(*_a, **_k):
        raise SafetyFault("Dobot J2=-7.40 deg outside configured bounds (-5.0, 85.0)")

    monkeypatch.setattr(SingleDobotCommissioningController, "plan_guarded_free_space_step_mm", _reject)
    out = tmp_path / "left"
    monkeypatch.setattr(sys, "argv", ["cli", "commission-arm-readonly", "--arm-side", "left",
                                      "--port", "COM5", "--output", str(out)])
    cli.main()
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "READ_ONLY_CONTROLLER_DIAGNOSTICS_CAPTURED"
    assert res["guarded_free_space_5mm_plan"] is None
    assert "J2=-7.40" in res["guarded_free_space_plan_blockers"][0]
    assert res["write_commands_sent"] == 0 and res["blocked_write_attempts"] == 0


def _fake_verify_factory(serial_by_port):
    def _fake_verify(port, *, expected_serial, **_):
        found = serial_by_port.get(port)
        if found is None:
            raise SafetyFault("DOBOT PORT NOT FOUND")
        if found != expected_serial:
            raise SafetyFault("DOBOT USB SERIAL MISMATCH")
        return {"device": port, "serial_number": found}

    return _fake_verify


def test_cli_commission_arm_readonly_right_arm_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "verify_dobot_port_serial", _fake_verify_factory({"COM7": RIGHT_DOBOT_USB_SERIAL})
    )
    sim = MockDobotSerial(
        DobotLimits(tool_offset_r_mm=59.7, radial_reach_mm=(110.0, 315.0)),
        initial_xyz_mm=(180.0, 0.0, 40.0),
        initial_r_deg=0.0,
    )
    monkeypatch.setattr(cli, "open_dobot_serial_no_reset", lambda _port: sim)

    # right arm requires an explicit, serial-resolved port
    monkeypatch.setattr(sys, "argv", ["cli", "commission-arm-readonly", "--arm-side", "right",
                                      "--output", str(tmp_path / "a")])
    with pytest.raises(SafetyFault, match="--port is required"):
        cli.main()

    # left arm with right serial: identity mismatch before any serial open
    monkeypatch.setattr(sys, "argv", ["cli", "commission-arm-readonly", "--port", "COM7",
                                      "--expected-serial", RIGHT_DOBOT_USB_SERIAL,
                                      "--output", str(tmp_path / "b")])
    with pytest.raises(SafetyFault, match="IDENTITY MISMATCH"):
        cli.main()
    assert sim.frames_received == []

    out = tmp_path / "right"
    monkeypatch.setattr(sys, "argv", ["cli", "commission-arm-readonly", "--arm-side", "right",
                                      "--port", "COM7", "--output", str(out)])
    cli.main()
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert res["arm_side"] == "right"
    assert res["usb_serial_number"] == RIGHT_DOBOT_USB_SERIAL
    assert res["disconnected_arm"]["arm_side"] == "left"
    # mock returns the LEFT arm's EEPROM SN -> must be flagged, never ready
    assert res["identity_cross_check"]["status"] == "MISMATCH"
    assert res["arm_ready"] is False
    assert res["guarded_free_space_5mm_plan"] is None
    assert res["write_commands_sent"] == 0 and res["blocked_write_attempts"] == 0


def test_motion_commands_stay_left_arm_only(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "verify_dobot_port_serial", _fake_verify_factory({"COM7": RIGHT_DOBOT_USB_SERIAL})
    )
    for cmd in ("supervised-com5-step", "clear-com5-alarms"):
        monkeypatch.setattr(sys, "argv", ["cli", cmd, "--port", "COM7",
                                          "--expected-serial", RIGHT_DOBOT_USB_SERIAL,
                                          "--mock", "--output", str(tmp_path / cmd)])
        with pytest.raises(SafetyFault, match="IDENTITY MISMATCH"):
            cli.main()


# ---------------------------------------------------------------------------
# Synthetic anchor-board helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def anchor_board():
    b_layout = AprilTag32ChessboardLayout(
        square_size_mm=34.875,
        tag_size_mm=21.0,
        thickness_mm=0.2,
        external_anchor_tag_ids=frozenset({40, 41, 42, 43}),
    )
    a_layout = ExternalAnchorLayout(anchor_tag_ids=(40, 41, 42, 43), tag_size_mm=24.0)
    intr = _synthetic_pinhole_intrinsics_for_anchor_test(960)
    cal = render_synthetic_apriltag_32_chessboard(
        b_layout, image_size_px=960, square_px=72, tag_cell_px=6, extra_non_board_tags=ANCHORS_UV
    )
    reg = register_board_relative_external_anchors([(cal, 1.0, 0)], b_layout, a_layout, intrinsics=intr)
    return b_layout, reg, intr


def _render(b_layout, piece_tags_by_square, *, extra=None, duplicate=None):
    return render_synthetic_apriltag_32_chessboard(
        b_layout,
        image_size_px=960,
        square_px=72,
        tag_cell_px=6,
        omit_tag_ids=set(range(32)),
        extra_non_board_tags=list(ANCHORS_UV) + list(extra or []),
        piece_tags_by_square=piece_tags_by_square,
        inject_duplicate_tag=duplicate,
    )


def _tracker(anchor_board, registry=None, **kw):
    b_layout, reg, intr = anchor_board
    return AprilTagBoardAndPieceTracker(
        b_layout,
        registry if registry is not None else AprilTag32PieceRegistry(pieces_by_tag_id={}),
        intrinsics=intr,
        external_anchor_registration=reg,
        board_localization_mode="plain_external_anchors",
        max_frame_gap_s=10.0,
        **kw,
    )


FLAT = PieceHeightTable({t: 0.0 for t in "PNBRQK"}, ruler_verified=False, source="synthetic_planar")
FOUR_PLACEMENT = "8/3pp3/8/8/8/8/3PP3/8"  # d2 e2 d7 e7 pawns


def test_parse_expected_placement_subset_and_full():
    four = parse_expected_placement(FOUR_PLACEMENT)
    assert four == {"d2": "P", "e2": "P", "d7": "p", "e7": "p"}
    assert len(parse_expected_placement(chess.STARTING_FEN)) == 32
    with pytest.raises(SafetyFault):
        parse_expected_placement("not/a/fen")


def test_discovery_binds_four_pieces_in_any_id_order(anchor_board, tmp_path):
    b_layout = anchor_board[0]
    disc = PieceIdentityDiscovery(
        _tracker(anchor_board), parse_expected_placement(FOUR_PLACEMENT), FLAT, min_stable_frames=3
    )
    tags = {"d2": 117, "e2": 103, "d7": 129, "e7": 100}  # deliberately unordered IDs
    for i in range(3):
        rec = disc.observe_frame(_render(b_layout, tags), timestamp_s=1.0 + 0.1 * i)
        assert rec["accepted"], rec
    assert disc.is_bound
    res = disc.result()
    assert res["status"] == "PIECE_IDENTITIES_BOUND"
    assert res["robot_targeting_allowed"] is False  # heights not ruler-verified
    reg = disc.build_registry()
    assert reg.pieces_by_tag_id[117].piece_symbol == "P" and reg.pieces_by_tag_id[117].starting_square == "d2"
    assert reg.pieces_by_tag_id[100].piece_symbol == "p" and reg.pieces_by_tag_id[100].color == "black"
    p = tmp_path / "registry.json"
    p.write_text(json.dumps(disc.registry_document()), encoding="utf-8")
    assert load_bound_piece_registry(p).tag_ids == reg.tag_ids


def test_discovery_rejects_duplicates_reserved_ids_and_missing(anchor_board):
    b_layout = anchor_board[0]
    placement = parse_expected_placement(FOUR_PLACEMENT)
    disc = PieceIdentityDiscovery(_tracker(anchor_board), placement, FLAT, min_stable_frames=2)
    tags = {"d2": 101, "e2": 102, "d7": 103, "e7": 104}
    # duplicate ID in view
    rec = disc.observe_frame(_render(b_layout, tags, duplicate=(101, 480.0, 480.0)), timestamp_s=1.0)
    assert rec["rejection_reason"] == "duplicate_marker_ids" and rec["duplicate_ids"] == [101]
    # reserved / legacy / board ID on the board
    for bad in (8, 44, 173):
        rec = disc.observe_frame(_render(b_layout, {**tags, "e4": bad}), timestamp_s=1.1)
        assert rec["rejection_reason"] == "non_piece_marker_ids_in_view", (bad, rec)
    # piece tag on a square that should be empty
    rec = disc.observe_frame(_render(b_layout, {**tags, "e4": 105}), timestamp_s=1.2)
    assert rec["rejection_reason"] == "unbindable_piece_tags"
    # one piece missing -> accepted frames but never BOUND
    partial = {k: v for k, v in tags.items() if k != "e7"}
    for i in range(3):
        disc.observe_frame(_render(b_layout, partial), timestamp_s=1.3 + 0.1 * i)
    assert not disc.is_bound
    assert disc.result()["missing_expected_squares"] == ["e7"]
    with pytest.raises(SafetyFault, match="not bound"):
        disc.build_registry()


def test_discovery_full_32_piece_start_position(anchor_board):
    b_layout = anchor_board[0]
    placement = parse_expected_placement(chess.STARTING_FEN)
    rng = np.random.default_rng(7)
    ids = list(rng.permutation(np.arange(100, 132)))
    tags = {sq: int(t) for sq, t in zip(sorted(placement), ids)}
    disc = PieceIdentityDiscovery(_tracker(anchor_board), placement, FLAT, min_stable_frames=2)
    for i in range(2):
        rec = disc.observe_frame(_render(b_layout, tags), timestamp_s=1.0 + 0.1 * i)
        assert rec["accepted"], rec.get("rejection_reason")
    assert disc.is_bound
    reg = disc.build_registry()
    assert len(reg.tag_ids) == 32
    for sq, tid in tags.items():
        assert reg.pieces_by_tag_id[tid].piece_symbol == placement[sq]


def test_staged_four_piece_tracking_moves_occlusion_and_rejections(anchor_board):
    b_layout = anchor_board[0]
    reg = AprilTag32PieceRegistry(pieces_by_tag_id={
        101: AprilTag32PieceSpec(tag_id=101, piece_symbol="P", starting_square="d2"),
        102: AprilTag32PieceSpec(tag_id=102, piece_symbol="P", starting_square="e2"),
        103: AprilTag32PieceSpec(tag_id=103, piece_symbol="p", starting_square="d7"),
        104: AprilTag32PieceSpec(tag_id=104, piece_symbol="p", starting_square="e7"),
    })
    tracker = _tracker(anchor_board, reg, min_stable_frames=2)
    sess = StagedPieceTrackingSession(tracker, removed_after_unseen_frames=4)
    t = [1.0]

    def step(tags):
        t[0] += 0.1
        return sess.process_report(tracker.process_frame(_render(b_layout, tags), timestamp_s=t[0]))

    start = {"d2": 101, "e2": 102, "d7": 103, "e7": 104}
    assert step(start)["status"] == "WAITING_FOR_SETTLED_START"
    assert step(start)["status"] == "START_POSITION_REGISTERED"
    # hand occludes e2 pawn for 2 frames -> HOLD, nothing accepted
    occl = {k: v for k, v in start.items() if k != "e2"}
    for _ in range(2):
        assert step(occl)["status"] == "HOLD"
    # pawn lands on e4 (needs 2 stable frames)
    moved = {**occl, "e4": 102}
    assert step(moved)["status"] == "HOLD"  # MOVING
    st = step(moved)
    assert st["status"] == "MOVE_ACCEPTED" and (st["from_square"], st["to_square"]) == ("e2", "e4")
    assert st["tag_id"] == 102 and st["piece_symbol"] == "P"
    assert step(moved)["status"] == "NO_CHANGE"
    # two pieces moved at once -> rejected, baseline unchanged
    two = {"d3": 101, "e4": 102, "d6": 103, "e7": 104}
    step(two)
    st = step(two)
    assert st["status"] == "UNEXPECTED_CHANGE_REJECTED"
    assert sess.baseline_tag_by_square == moved
    # restore, then black pawn d7 captured by... remove e7 pawn and move d2 pawn? use e4xd5 style:
    step(moved)
    step(moved)
    # black d7 -> d5 (single move)
    s1 = {"d2": 101, "e4": 102, "d5": 103, "e7": 104}
    step(s1)
    assert step(s1)["status"] == "MOVE_ACCEPTED"
    # capture: d5 pawn removed (unseen > 4 frames) and e4 pawn lands on d5
    gone = {"d2": 101, "e7": 104}
    for _ in range(5):
        step(gone)
    cap = {"d2": 101, "d5": 102, "e7": 104}
    step(cap)
    st = step(cap)
    assert st["status"] == "MOVE_ACCEPTED" and st["classification"] == "CAPTURE_MOVE"
    assert st["captured_tag_id"] == 103
    accepted = [h for h in sess.history if h.get("event") == "move_accepted"]
    assert [(h["from_square"], h["to_square"]) for h in accepted] == [("e2", "e4"), ("d7", "d5"), ("e4", "d5")]


# ---------------------------------------------------------------------------
# Camera-only game session (duck-typed settled frame reports)
# ---------------------------------------------------------------------------


class _FakeReport:
    def __init__(self, tracks, occ, pieces, frame_index):
        self.piece_tracks = tracks
        self.stable_square_occupancy = occ
        self.stable_square_pieces = pieces
        self.rejected_ambiguous_tag_ids = ()
        self.using_cached_board_reference = False
        self.frame_index = frame_index
        self.timestamp_s = float(frame_index)


class _FakeTracker:
    def __init__(self, registry):
        self.piece_registry = registry


def _track(tid, sym, status, sq, unseen=0):
    return PieceTrackState(
        tag_id=tid, piece_symbol=sym, piece_color="white" if sym.isupper() else "black",
        status=status, stable_square=sq if status == "STABLE" else None, candidate_square=sq,
        last_board_xy_mm=(0.0, 0.0), last_center_uv=(0.0, 0.0), velocity_mm_s=0.0,
        consecutive_stable_frames=3 if status == "STABLE" else 0, frames_since_seen=unseen,
        last_seen_timestamp_s=0.0, confidence=1.0,
    )


class _World:
    """Simulated physical board: tag IDs follow real moves; produces settled fake reports."""

    def __init__(self):
        self.reg = AprilTag32PieceRegistry.default_32_pieces()
        self.tag_at = {s.starting_square: t for t, s in self.reg.pieces_by_tag_id.items()}
        self.removed: set[int] = set()
        self.frame = 0

    def report(self, *, occluded=(), moving=()):
        self.frame += 1
        tracks, occ, pieces = {}, {}, {}
        for sq, tid in self.tag_at.items():
            sym = self.reg.pieces_by_tag_id[tid].piece_symbol
            if tid in occluded:
                tracks[tid] = _track(tid, sym, "OCCLUDED", sq, unseen=2)
            elif tid in moving:
                tracks[tid] = _track(tid, sym, "MOVING", sq)
            else:
                tracks[tid] = _track(tid, sym, "STABLE", sq)
                occ[sq], pieces[sq] = tid, sym
        for tid in self.removed:
            sym = self.reg.pieces_by_tag_id[tid].piece_symbol
            tracks[tid] = _track(tid, sym, "OCCLUDED", None, unseen=40)
        return _FakeReport(tracks, occ, pieces, self.frame)

    def physically_play(self, board, uci):
        mv = chess.Move.from_uci(uci)
        frm, to = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
        if board.is_en_passant(mv):
            victim = chess.square_name(mv.to_square + (-8 if board.turn == chess.WHITE else 8))
            self.removed.add(self.tag_at.pop(victim))
        elif to in self.tag_at:
            self.removed.add(self.tag_at.pop(to))
        self.tag_at[to] = self.tag_at.pop(frm)
        if board.is_castling(mv):
            rank = "1" if board.turn == chess.WHITE else "8"
            rf, rt = (f"h{rank}", f"f{rank}") if board.is_kingside_castling(mv) else (f"a{rank}", f"d{rank}")
            self.tag_at[rt] = self.tag_at.pop(rf)


def _session(world, **kw):
    return CameraChessGameSession(_FakeTracker(world.reg), allow_mock_engine=True, **kw)


def test_game_session_full_sequence_capture_en_passant_castling_both_sides():
    w = _World()
    s = _session(w, human_color="both")
    assert s.process_report(w.report())["status"] == "START_POSITION_REGISTERED"
    line = ["e2e4", "g8f6", "e4e5", "d7d5", "e5d6", "c7d6", "g1f3", "e7e6", "f1c4", "f8e7",
            "e1g1", "e8g8"]
    for uci in line:
        board_before = s.workflow.board.copy()
        w.physically_play(board_before, uci)
        st = s.process_report(w.report())
        assert st["status"] == "MOVE_RECONCILED", (uci, st)
        assert st["move"]["uci"] == uci
    flags = {m["uci"]: m for m in s.moves}
    assert flags["e5d6"]["is_en_passant"] and flags["e5d6"]["is_capture"]
    assert flags["c7d6"]["is_capture"] and flags["c7d6"]["captured_piece_symbol"] == "P"
    assert flags["e8g8"]["is_castling"] and flags["e1g1"]["is_castling"]
    ref = chess.Board()
    for uci in line:
        ref.push_uci(uci)
    assert s.workflow.board.fen() == ref.fen()
    assert "1. e4 Nf6 2. e5 d5 3. exd6 cxd6" in s.pgn()
    assert len(s.removed_tag_ids) == 2


def test_game_session_holds_on_occlusion_and_rejects_illegal_and_mismatch():
    w = _World()
    s = _session(w, human_color="white")
    s.process_report(w.report())
    fen0 = s.workflow.board.fen()
    # hand occlusion / moving piece -> HOLD
    assert s.process_report(w.report(occluded={w.tag_at["e2"]}))["status"] == "HOLD"
    assert s.process_report(w.report(moving={w.tag_at["e2"]}))["status"] == "HOLD"
    # illegal physical move e2 -> e5 : board unchanged
    w.tag_at["e5"] = w.tag_at.pop("e2")
    st = s.process_report(w.report())
    assert st["status"] == "UNRECONCILED_BOARD_RESTORE_POSITION"
    assert s.workflow.board.fen() == fen0
    w.tag_at["e2"] = w.tag_at.pop("e5")
    # legal human move; engine (mock) proposes e7e5
    w.physically_play(s.workflow.board, "e2e4")
    st = s.process_report(w.report())
    assert st["status"] == "MOVE_RECONCILED" and st["proposal"]["uci"] == "e7e5"
    fen1 = s.workflow.board.fen()
    # human plays a different black move than proposed -> rolled back
    w.physically_play(s.workflow.board, "d7d5")
    st = s.process_report(w.report())
    assert st["status"] == "ENGINE_MOVE_MISMATCH_RESTORE_POSITION"
    assert st["observed_uci"] == "d7d5" and st["expected_uci"] == "e7e5"
    assert s.workflow.board.fen() == fen1
    # operator restores and plays the engine move
    w.tag_at["d7"] = w.tag_at.pop("d5")
    w.physically_play(s.workflow.board, "e7e5")
    st = s.process_report(w.report())
    assert st["status"] == "MOVE_RECONCILED" and st["move"]["mover"] == "engine"


def test_game_session_scholars_mate_game_over_and_settle_gate():
    w = _World()
    s = _session(w, human_color="both")
    s.process_report(w.report())
    for uci in ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]:
        w.physically_play(s.workflow.board.copy(), uci)
        assert s.process_report(w.report())["status"] == "MOVE_RECONCILED"
    assert s.game_over == {"result": "1-0", "termination": "CHECKMATE"}
    assert s.process_report(w.report())["status"] == "GAME_OVER"
    assert s.pgn().strip().endswith("1-0")
    # settle gate: briefly unseen piece is occlusion (HOLD), long-unseen is 'removed'
    rep = w.report(occluded={w.tag_at["a2"]})
    st = evaluate_settle_state(rep, w.reg, removed_after_unseen_frames=15)
    assert not st["settled"] and st["occluded_tag_ids"] == [w.tag_at["a2"]]


def test_game_session_requires_namespace_registry():
    reg = AprilTag32PieceRegistry(pieces_by_tag_id={
        44: AprilTag32PieceSpec(tag_id=44, piece_symbol="P", starting_square="e2")})
    with pytest.raises(SafetyFault, match="namespace"):
        CameraChessGameSession(_FakeTracker(reg), allow_mock_engine=True)


# ---------------------------------------------------------------------------
# End-to-end CLI / live-session runners on synthetic frame folders (no camera, no robot)
# ---------------------------------------------------------------------------


def _write_frames(dirpath, b_layout, frames):
    from chess_robot_hardware.camera_pipeline import save_png_image

    dirpath.mkdir(parents=True, exist_ok=True)
    for i, tags in enumerate(frames):
        save_png_image(dirpath / f"frame_{i:04d}.png", _render(b_layout, tags))
    return dirpath


def test_cli_discover_then_track_four_pieces_end_to_end(anchor_board, tmp_path, monkeypatch):
    b_layout, reg, intr = anchor_board
    reg_path = reg.save_json(tmp_path / "anchors.json")
    intr_path = intr.save_json(tmp_path / "intrinsics.json")
    start = {"d2": 121, "e2": 106, "d7": 113, "e7": 130}
    disc_dir = _write_frames(tmp_path / "disc_frames", b_layout, [start] * 4)
    out_d = tmp_path / "discover_out"
    monkeypatch.setattr(sys, "argv", [
        "cli", "discover-piece-identities", "--image", str(disc_dir), "--headless",
        "--external-anchors", str(reg_path), "--intrinsics", str(intr_path),
        "--expected-placement", FOUR_PLACEMENT, "--tag-height-mm", "P=0",
        "--min-stable-frames", "3", "--output", str(out_d)])
    cli.main()
    dres = json.loads((out_d / "result.json").read_text(encoding="utf-8"))
    assert dres["status"] == "PIECE_IDENTITIES_BOUND", dres
    assert dres["robot_targeting_allowed"] is False
    assert (out_d / "piece_registry.json").exists() and (out_d / "SHA256SUMS").exists()

    occl = {k: v for k, v in start.items() if k != "e2"}
    moved = {**occl, "e4": 106}
    track_dir = _write_frames(tmp_path / "track_frames", b_layout,
                              [start] * 3 + [occl] * 2 + [moved] * 4)
    out_t = tmp_path / "track_out"
    monkeypatch.setattr(sys, "argv", [
        "cli", "track-piece-set", "--image", str(track_dir), "--headless",
        "--external-anchors", str(reg_path), "--intrinsics", str(intr_path),
        "--piece-registry", str(out_d / "piece_registry.json"), "--min-stable-frames", "2",
        "--output", str(out_t)])
    cli.main()
    tres = json.loads((out_t / "result.json").read_text(encoding="utf-8"))
    accepted = [h for h in tres["history"] if h.get("event") == "move_accepted"]
    assert [(h["from_square"], h["to_square"], h["tag_id"]) for h in accepted] == [("e2", "e4", 106)]
    assert tres["final_tag_by_square"] == {"d2": 121, "d7": 113, "e4": 106, "e7": 130}
    assert tres["hardware_commands"] == 0
    assert any("move_001_after" in s for s in tres["screenshots"])
    # evidence is never overwritten
    with pytest.raises(SafetyFault, match="Refusing to overwrite"):
        cli.main()


def test_run_human_game_on_synthetic_32_piece_frames(anchor_board, tmp_path):
    from chess_robot_hardware.camera_pipeline import CameraInputConfig
    from chess_robot_hardware.live_sessions import run_human_game

    b_layout, reg, intr = anchor_board
    reg_path = reg.save_json(tmp_path / "anchors.json")
    intr_path = intr.save_json(tmp_path / "intrinsics.json")
    registry = AprilTag32PieceRegistry.default_32_pieces()
    start = {s.starting_square: t for t, s in registry.pieces_by_tag_id.items()}
    after_e4 = {**{k: v for k, v in start.items() if k != "e2"}, "e4": start["e2"]}
    after_e5 = {**{k: v for k, v in after_e4.items() if k != "e7"}, "e5": start["e7"]}
    frames = [start] * 3 + [after_e4] * 3 + [after_e5] * 3
    fdir = _write_frames(tmp_path / "game_frames", b_layout, frames)
    out = tmp_path / "game_out"
    res = run_human_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, piece_registry=registry,
        output_dir=out, stockfish_path=None, human_color="white", min_stable_frames=2,
        headless=True, allow_mock_engine=True)
    assert [m["uci"] for m in res["moves"]] == ["e2e4", "e7e5"]
    assert res["moves"][1]["mover"] == "engine"
    assert res["physical_robot_commands"] == 0
    assert (out / "game.pgn").read_text(encoding="utf-8").count("1. e4 e5") == 1


def test_witness_tag_measures_independent_displacement(anchor_board):
    from chess_robot_hardware.live_sessions import (
        compare_witness_measurements,
        measure_witness_tag_frames,
    )

    b_layout = anchor_board[0]
    tracker = _tracker(anchor_board)
    tag_mm = 48.0 / 72.0 * 34.875  # rendered piece-tag side: 8 cells * 6 px at 72 px/square
    before = measure_witness_tag_frames(
        tracker, [(_render(b_layout, {"e4": 90}), 1.0 + 0.1 * i) for i in range(10)],
        witness_tag_id=90, tag_size_mm=tag_mm)
    after = measure_witness_tag_frames(
        tracker, [(_render(b_layout, {"e5": 90}), 3.0 + 0.1 * i) for i in range(10)],
        witness_tag_id=90, tag_size_mm=tag_mm)
    assert before["status"] == after["status"] == "WITNESS_TAG_MEASURED"
    cmp_ = compare_witness_measurements(before, after, expected_delta_mm=None)
    assert abs(cmp_["measured_norm_mm"] - 34.875) < 1.5, cmp_
    dx, dy, _ = cmp_["measured_delta_board_mm"]
    assert abs(dx) < 1.5 and abs(abs(dy) - 34.875) < 1.5
    good = compare_witness_measurements(before, after, expected_delta_mm=(dx, dy, cmp_["measured_delta_board_mm"][2]))
    assert good["physical_movement_status"] == "PHYSICAL_MOVEMENT_INDEPENDENTLY_VERIFIED"
    bad = compare_witness_measurements(before, after, expected_delta_mm=(0.0, 0.0, 5.0))
    assert bad["status"] == "WITNESS_DISPLACEMENT_FAIL"
    few = compare_witness_measurements(before, after, min_frames=50)
    assert few["status"] == "WITNESS_COMPARISON_INVALID"
    with pytest.raises(SafetyFault, match="witness block"):
        measure_witness_tag_frames(tracker, [], witness_tag_id=101, tag_size_mm=20.0)
    # witness tag missing from view -> not measured, never 'verified'
    none = measure_witness_tag_frames(tracker, [(_render(b_layout, {}), 5.0)], witness_tag_id=90, tag_size_mm=tag_mm)
    assert none["status"] == "WITNESS_NOT_MEASURED"
