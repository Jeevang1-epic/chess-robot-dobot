"""Live camera-only chess: anchor registration with pieces in place, and the full 32-piece game.

Perception and chess logic only. No Dobot module is imported and no serial port is opened
(`hardware_commands = 0` and `physical_robot_commands = 0` in every result). Stockfish output is
shown to the operator as a suggestion; nothing here can turn it into a robot command.

One camera process drives the whole session (identity binding -> printed-manifest cross-check
-> operator confirmation -> game), so two acquisition processes never compete for the camera.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .camera_pipeline import (
    AprilTag32PieceRegistry,
    CameraInputConfig,
    CameraIntrinsics,
    CameraSource,
    CameraUndistortionProcessor,
    ExternalAnchorLayout,
    _project_image_uv_to_board_xyz_m,
    cv2,
    detect_apriltag_36h11_markers,
    project_points_2d,
    register_external_anchors_from_middle_ranks,
    save_png_image,
    show_preview_window,
)
from .live_sessions import (
    _Recorder,
    _sha256_file,
    _to_bgr,
    _write_sha256sums,
    build_plain_board_tracker,
    concatenate_video_segments,
)
from .safety import SafetyFault

FILES = "abcdefgh"


# ---------------------------------------------------------------------------
# Printed manifest (independent cross-check only)
# ---------------------------------------------------------------------------


def load_print_manifest(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "tag_to_start_square" not in data:
        raise SafetyFault(f"{path} is not a printed piece-tag manifest (tag_to_start_square missing)")
    return data


def manifest_start_ranks(manifest: dict) -> dict[int, int]:
    return {int(t): int(sq[1]) for t, sq in manifest["tag_to_start_square"].items()}


def cross_check_binding_against_manifest(binding_square_by_tag: dict, manifest: dict) -> dict:
    """Compare camera-bound start squares with the printed plan. Any difference blocks the game."""
    plan = {int(t): sq for t, sq in manifest["tag_to_start_square"].items()}
    bound = {int(t): sq for t, sq in binding_square_by_tag.items()}
    mismatches = {
        str(t): {"camera_bound_square": sq, "printed_manifest_square": plan.get(t)}
        for t, sq in sorted(bound.items())
        if plan.get(t) != sq
    }
    return {
        "status": "MANIFEST_MATCH" if not mismatches and bound else "MANIFEST_MISMATCH",
        "compared_tags": len(bound),
        "mismatches": mismatches,
        "manifest_tags_not_bound": sorted(t for t in plan if t not in bound),
    }


# ---------------------------------------------------------------------------
# Common tag-height estimate (identical cubes) from the verified start position
# ---------------------------------------------------------------------------


def estimate_common_piece_tag_height_mm(tracker, frames, *, heights_mm=range(0, 81)) -> dict:
    """Fit ONE tag-plane height for all piece tags, assuming identical, roughly centred cubes.

    For each candidate height the piece-tag centres are projected onto that plane; the height
    minimising the RMS distance to the nearest square centre is returned. This is a camera
    estimate (not a caliper measurement) and is labelled as such.
    """
    sq_mm = float(tracker.layout.square_size_mm)
    acc: dict[int, list[np.ndarray]] = {}
    used = 0
    for idx, (img, ts) in enumerate(frames):
        work = np.asarray(img)
        if tracker.undistort_processor is not None:
            work = tracker.undistort_processor.undistort_frame(work)
        markers = detect_apriltag_36h11_markers(work)
        try:
            bo, cached, _ = tracker._localize_board_for_frame(
                work, markers, timestamp_s=float(ts), f_idx=idx, reject_unregistered_tags=False
            )
        except SafetyFault:
            continue
        if cached:
            continue
        used += 1
        h_i2b = bo.localization.h_image_to_board
        for m in markers:
            mid = int(m.marker_id)
            if not 100 <= mid <= 139:
                continue
            row = []
            for h in heights_mm:
                x, y, _ = _project_image_uv_to_board_xyz_m(
                    m.center_uv[0], m.center_uv[1], h_image_to_board=h_i2b,
                    height_above_board_m=h / 1000.0, camera_T_board=bo.camera_T_board,
                    intrinsics=tracker.intrinsics,
                )
                row.append((x * 1000.0, y * 1000.0))
            acc.setdefault(mid, []).append(np.asarray(row))
    if not acc:
        raise SafetyFault("No piece tags with a live board pose; cannot estimate tag height")
    hs = list(heights_mm)
    mean_xy = {mid: np.mean(np.stack(v), axis=0) for mid, v in acc.items()}

    def _nearest(x, y):
        c = min(7, max(0, int(round(x / sq_mm + 3.5))))
        r = min(7, max(0, int(round(y / sq_mm + 3.5))))
        cx, cy = (c - 3.5) * sq_mm, (r - 3.5) * sq_mm
        return f"{FILES[c]}{r + 1}", x - cx, y - cy

    curve = []
    for k, h in enumerate(hs):
        d = [math.hypot(*_nearest(*mean_xy[mid][k])[1:]) for mid in mean_xy]
        curve.append(float(np.sqrt(np.mean(np.square(d)))))
    k_best = int(np.argmin(curve))
    per_tag = {}
    for mid in sorted(mean_xy):
        sq, dx, dy = _nearest(*mean_xy[mid][k_best])
        per_tag[str(mid)] = {"square": sq, "offset_mm": [round(dx, 1), round(dy, 1)],
                             "offset_norm_mm": round(math.hypot(dx, dy), 1)}
    return {
        "status": "CAMERA_ESTIMATED_COMMON_TAG_HEIGHT",
        "estimated_tag_height_mm": float(hs[k_best]),
        "rms_offset_to_square_centre_mm": round(curve[k_best], 2),
        "rms_offset_at_zero_height_mm": round(curve[0], 2),
        "curve_rms_mm_every_5mm": {str(h): round(curve[i], 2) for i, h in enumerate(hs) if h % 5 == 0},
        "frames_used": used,
        "piece_tags": len(mean_xy),
        "per_tag_at_estimate": per_tag,
        "caliper_verified": False,
        "assumption": "all piece tags share one height (identical cubes) and stand near square centres",
    }


# ---------------------------------------------------------------------------
# Registration with pieces in place (CLI: register-anchors-with-pieces)
# ---------------------------------------------------------------------------


def _draw_square_grid(img_bgr, h_board_to_image, sq_mm, *, labels=True, color=(0, 200, 255)):
    if cv2 is None:
        return img_bgr
    out = img_bgr
    s = sq_mm / 1000.0
    for k in range(9):
        a = project_points_2d(h_board_to_image, np.array([[(k - 4) * s, -4 * s], [(k - 4) * s, 4 * s]]))
        b = project_points_2d(h_board_to_image, np.array([[-4 * s, (k - 4) * s], [4 * s, (k - 4) * s]]))
        cv2.line(out, tuple(int(v) for v in a[0]), tuple(int(v) for v in a[1]), color, 2, cv2.LINE_AA)
        cv2.line(out, tuple(int(v) for v in b[0]), tuple(int(v) for v in b[1]), color, 2, cv2.LINE_AA)
    if labels:
        for f in range(8):
            for r in range(8):
                u, v = project_points_2d(h_board_to_image, np.array([[(f - 3.5) * s, (r - 3.5) * s]]))[0]
                if 2 <= r <= 5 or (f in (0, 7) and r in (0, 7)):
                    cv2.putText(out, f"{FILES[f]}{r + 1}", (int(u) - 18, int(v) + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


def run_register_anchors_with_pieces(
    config: CameraInputConfig,
    *,
    intrinsics_path: Path,
    board_width_mm: float,
    manifest_path: Path,
    output_dir: Path,
    anchor_ids=(40, 41, 42, 43),
    anchor_tag_size_mm: float = 24.0,
    n_frames: int = 10,
    capture_factory=None,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("result.json", "board_external_anchors.json"):
        if (out / name).exists():
            raise SafetyFault(f"Refusing to overwrite existing evidence {out / name}")
    intr = CameraIntrinsics.load_file(intrinsics_path)
    manifest = load_print_manifest(manifest_path)
    frames = []
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    try:
        while len(frames) < int(n_frames):
            pkt = source.read_frame()
            if pkt is None:
                break
            frames.append((pkt.image, pkt.timestamp_s, pkt.frame_index))
    finally:
        source.close()
    if not frames:
        raise SafetyFault("No camera frames captured for registration")
    save_png_image(out / "raw_first_frame.png", _to_bgr(frames[0][0]))
    reg, diag = register_external_anchors_from_middle_ranks(
        frames,
        board_width_mm=float(board_width_mm),
        anchor_layout=ExternalAnchorLayout(anchor_tag_ids=tuple(anchor_ids), tag_size_mm=float(anchor_tag_size_mm)),
        intrinsics=intr,
        orientation_tag_ranks=manifest_start_ranks(manifest),
        output_json_path=out / "board_external_anchors.json",
    )
    tracker = build_plain_board_tracker(
        external_anchors_path=out / "board_external_anchors.json",
        intrinsics_path=intrinsics_path,
        piece_registry=AprilTag32PieceRegistry(pieces_by_tag_id={}),
    )
    height = estimate_common_piece_tag_height_mm(tracker, [(f[0], f[1]) for f in frames])

    # Operator-visible verification image: square labels from the new registration.
    work = tracker.undistort_processor.undistort_frame(np.asarray(frames[-1][0]))
    markers = detect_apriltag_36h11_markers(work)
    bo, _, _ = tracker._localize_board_for_frame(work, markers, timestamp_s=0.0, f_idx=0,
                                                 reject_unregistered_tags=False)
    ann = _to_bgr(work).copy()
    _draw_square_grid(ann, bo.localization.h_board_to_image, float(tracker.layout.square_size_mm))
    for m in markers:
        mid = int(m.marker_id)
        pts = np.asarray(m.corners_uv, dtype=np.int32).reshape(-1, 1, 2)
        col = (255, 80, 0) if 40 <= mid <= 43 else (0, 220, 0)
        cv2.polylines(ann, [pts], True, col, 3)
        label = str(mid)
        if str(mid) in height["per_tag_at_estimate"]:
            label = f"{height['per_tag_at_estimate'][str(mid)]['square']}:{mid}"
        cv2.putText(ann, label, (int(m.center_uv[0]) - 40, int(m.center_uv[1]) - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 3, cv2.LINE_AA)
    save_png_image(out / "annotated_registration_square_labels.png", ann)

    anchors = {
        str(aid): {
            "board_xy_mm": [round(v, 2) for v in a.board_xy_mm],
            "nearest_board_corner": a.nearest_board_corner,
            "measured_tag_size_mm": round(a.mean_measured_tag_size_mm, 2),
            "center_std_mm": [round(v, 3) for v in a.center_std_mm],
            "samples": a.sample_count,
        }
        for aid, a in sorted(reg.anchors_by_id.items())
    }
    result = {
        "status": "EXTERNAL_ANCHORS_REGISTERED_WITH_PIECES_IN_PLACE",
        "method": "solvePnP on 21 inner corners of ranks 3..6 + anchor measurement; orientation from printed manifest start ranks",
        "board_width_mm": float(board_width_mm),
        "board_width_source": "same value as the 2026-11-14 morning registration (not re-measured with a ruler today)",
        "intrinsics": str(intrinsics_path),
        "intrinsics_sha256": _sha256_file(Path(intrinsics_path)),
        "frames_captured": len(frames),
        "registration_quality": {
            "board_pose_reprojection_rmse_px": reg.board_pose_reprojection_rmse_px,
            "anchor_only_vs_grid_rmse_mm": reg.anchor_only_board_rmse_mm,
            "anchor_only_vs_grid_rmse_px": reg.anchor_only_board_reproj_rmse_px,
            "leave_one_anchor_out_rmse_mm": reg.leave_one_anchor_out_rmse_mm,
            "leave_one_anchor_out_max_mm": reg.leave_one_anchor_out_max_error_mm,
        },
        "anchors": anchors,
        "diagnostics": diag,
        "piece_tag_height_estimate": height,
        "hardware_commands": 0,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _write_sha256sums(out)
    return result


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------

_GREEN, _YELLOW, _RED, _CYAN, _MAGENTA, _WHITE, _GREY = (
    (60, 220, 60), (0, 220, 255), (60, 60, 255), (255, 220, 0), (255, 0, 255), (255, 255, 255), (170, 170, 170)
)


def _square_uv(h_b2i, sq, sq_mm):
    s = sq_mm / 1000.0
    f, r = FILES.index(sq[0]), int(sq[1]) - 1
    return project_points_2d(h_b2i, np.array([[(f - 3.5) * s, (r - 3.5) * s]]))[0]


def _draw_move_arrow(img, h_b2i, uci, sq_mm, color, thickness=6):
    try:
        a = _square_uv(h_b2i, uci[:2], sq_mm)
        b = _square_uv(h_b2i, uci[2:4], sq_mm)
        cv2.arrowedLine(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thickness,
                        cv2.LINE_AA, tipLength=0.12)
    except Exception:
        pass


def _box_square(img, h_b2i, sq, sq_mm, color, thickness=5):
    try:
        s = sq_mm / 1000.0
        f, r = FILES.index(sq[0]), int(sq[1]) - 1
        cx, cy = (f - 3.5) * s, (r - 3.5) * s
        pts = project_points_2d(h_b2i, np.array([[cx - s / 2, cy - s / 2], [cx + s / 2, cy - s / 2],
                                                  [cx + s / 2, cy + s / 2], [cx - s / 2, cy + s / 2]]))
        cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
    except Exception:
        pass


def required_action(status: dict, session) -> tuple[list[str], tuple]:
    """The ONE thing the operator must do now (distinct from Stockfish's advisory hint)."""
    st = status.get("status", "")
    plan = status.get("restore_plan") or {}
    if st == "MOVE_IN_PROGRESS_COMPLETE_IT":
        lines = [f"MOVE IN PROGRESS: {plan.get('partial_move_san')} - FINISH IT:"]
        lines += [s["text"] for s in plan.get("steps", [])[:3]]
        lines.append("(do NOT undo the first part)")
        return lines, _YELLOW
    if st == "ENGINE_MOVE_MISMATCH_RESTORE_POSITION":
        u = status.get("expected_uci") or ""
        lines = [f"WRONG MOVE: you played {status.get('observed_uci')}, required {u[:2]}->{u[2:4]}"]
        lines += [f"UNDO: {s['text']}" for s in plan.get("steps", [])[:3]]
        return lines, _RED
    if st == "UNRECONCILED_BOARD_RESTORE_POSITION":
        lines = ["BOARD DOES NOT MATCH THE VERIFIED GAME. Fix:"]
        lines += [s["text"] for s in plan.get("steps", [])[:4]] or ["restore the last verified position"]
        lines.append("(verified moves cannot be taken back)")
        return lines, _RED
    if st == "START_POSITION_MISMATCH":
        sc = status.get("start_check") or {}
        return ([f"Start position wrong on: {', '.join(list(sc.get('missing_or_mismatched', {}))[:6])}",
                 f"unexpected: {', '.join(list(sc.get('unexpected', {}))[:6])}"], _RED)
    if st == "START_POSITION_OK_AWAITING_OPERATOR_CONFIRMATION":
        label = "RESUME position" if session is not None and session.moves else "Start position"
        return ([f"{label} verified 32/32 by camera.", "Check the labels, then press SPACE to begin."], _GREEN)
    if session is None or not session.workflow.registered:
        return (["Set up the standard start position.", "Keep hands off the board."], _YELLOW)
    if session.game_over:
        return ([f"GAME OVER {session.game_over.get('result')} ({session.game_over.get('termination')})",
                 "Press Q to save and close, or N then Y for a new game."], _MAGENTA)
    b = session.workflow.board
    side = "WHITE" if b.turn else "BLACK"
    if st == "HOLD":
        return ([f"{side} to move - waiting for a still board", "take your hand off the board"], _YELLOW)
    if session.pending_engine_uci:
        u = session.pending_engine_uci
        steps = physical_steps(b, u)
        if len(steps) == 2:
            san = b.san(__import__("chess").Move.from_uci(u))
            return ([f"{side}: CASTLE {san} = TWO pieces (Stockfish's move):",
                     f"1) {steps[0][0]} {steps[0][1]} -> {steps[0][2]}",
                     f"2) {steps[1][0]} {steps[1][1]} -> {steps[1][2]}",
                     "then hands off (not accepted until BOTH are placed)"], _CYAN)
        return ([f"{side}: MOVE {steps[0][0]} {u[:2]} -> {u[2:4]}",
                 "(Stockfish's move - you execute it), then hands off"], _CYAN)
    return ([f"{side} TO MOVE - your choice (any legal {side.lower()} move)",
             "move ONE piece, then take your hand away"], _WHITE)


def physical_steps(board, uci: str) -> list[tuple[str, str, str]]:
    """Physical piece moves for one chess move: [(piece name, from, to)]. Castling is TWO pieces."""
    import chess

    mv = chess.Move.from_uci(uci)
    piece = board.piece_at(mv.from_square)
    steps = [(piece_name(piece), uci[:2], uci[2:4])]
    if board.is_castling(mv):
        rank = uci[1]
        kingside = chess.square_file(mv.to_square) > chess.square_file(mv.from_square)
        r_from, r_to = (f"h{rank}", f"f{rank}") if kingside else (f"a{rank}", f"d{rank}")
        steps.append((piece_name(board.piece_at(chess.parse_square(r_from))), r_from, r_to))
    return steps


def chess_square(name: str) -> int:
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)


def piece_name(piece) -> str:
    if piece is None:
        return "piece"
    kind = {"p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}[
        piece.symbol().lower()]
    return ("white " if piece.symbol().isupper() else "black ") + kind


def _fmt_score(line):
    if line.get("mate_in_white") is not None:
        return f"M{line['mate_in_white']:+d}"
    if line.get("score_cp_white") is not None:
        return f"{line['score_cp_white'] / 100.0:+.2f}"
    return "?"


def render_hud(
    work_bgr: np.ndarray,
    *,
    phase: str,
    status: dict,
    report=None,
    session=None,
    registry_ids=(),
    sq_mm: float = 34.875,
    rec: dict | None = None,
    extra_action: list[str] | None = None,
    panel_width: int = 700,
    view_height: int = 972,
) -> np.ndarray:
    """Camera view (pieces labelled with square + piece) + right-hand status panel."""
    img = work_bgr.copy()
    h_b2i = None
    if report is not None:
        bo = report.board_observation
        h_b2i = bo.localization.h_board_to_image
        _draw_square_grid(img, h_b2i, sq_mm, labels=False, color=(0, 150, 255))
        for a in report.external_anchor_observations:
            pts = np.asarray(a.corners_uv, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (255, 80, 0), 3)
            cv2.putText(img, str(a.tag_id), (int(a.center_uv[0]) - 20, int(a.center_uv[1]) - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 80, 0), 3, cv2.LINE_AA)
        seen = set()
        for p in report.piece_observations:
            seen.add(int(p.tag_id))
            tr = report.piece_tracks.get(p.tag_id)
            st = tr.status if tr is not None else "MOVING"
            col = _GREEN if st == "STABLE" and not p.ambiguous_square else _YELLOW
            if p.rejection_reason:
                col = _RED
            half = 36
            u, v = int(p.center_uv[0]), int(p.center_uv[1])
            cv2.rectangle(img, (u - half, v - half), (u + half, v + half), col, 4)
            sym = p.piece_symbol
            label = f"{p.square or '??'} {sym}"
            cv2.putText(img, label, (u - half, v - half - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(img, label, (u - half, v - half - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        _WHITE if sym.isupper() else (0, 255, 255), 2, cv2.LINE_AA)
        plan = status.get("restore_plan") or {}
        if plan.get("steps"):
            # Rejected observation: show exactly which squares are wrong and where pieces belong.
            for sq in plan.get("wrong_squares", []):
                _box_square(img, h_b2i, sq, sq_mm, _RED, 7)
            for sq in plan.get("target_squares", []):
                _box_square(img, h_b2i, sq, sq_mm, _GREEN, 7)
            arrow_col = _CYAN if plan.get("partial_move_uci") else _RED
            for stp in plan["steps"]:
                if stp.get("from_square") and stp.get("to_square"):
                    _draw_move_arrow(img, h_b2i, stp["from_square"] + stp["to_square"], sq_mm, arrow_col, 8)
        sc = status.get("start_check") or {}
        for sq in list(sc.get("missing_or_mismatched", {})) + list(sc.get("unexpected", {})):
            _box_square(img, h_b2i, sq, sq_mm, _RED, 6)
        if session is not None and not plan.get("steps"):
            if session.moves:
                _draw_move_arrow(img, h_b2i, session.moves[-1]["uci"], sq_mm, _MAGENTA, 3)
            if session.pending_engine_uci:
                u = session.pending_engine_uci
                for _, f_sq, t_sq in physical_steps(session.workflow.board, u):
                    _box_square(img, h_b2i, f_sq, sq_mm, _CYAN, 6)
                    _box_square(img, h_b2i, t_sq, sq_mm, _CYAN, 6)
                    _draw_move_arrow(img, h_b2i, f_sq + t_sq, sq_mm, _CYAN, 10)
            elif session.analysis and session.analysis.get("lines") and session.workflow.registered:
                for _, f_sq, t_sq in physical_steps(session.workflow.board, session.analysis["lines"][0]["uci"]):
                    _draw_move_arrow(img, h_b2i, f_sq + t_sq, sq_mm, (120, 120, 60), 2)
    scale = view_height / img.shape[0]
    view = cv2.resize(img, (int(img.shape[1] * scale), view_height), interpolation=cv2.INTER_AREA)
    panel = np.full((view_height, panel_width, 3), 28, np.uint8)
    y = [34]

    def put(text, color=_WHITE, size=0.62, bold=1, gap=27):
        cv2.putText(panel, str(text)[:58], (14, y[0]), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold + 1,
                    cv2.LINE_AA)
        y[0] += gap

    put("CAMERA-ONLY CHESS  (no robot motion)", _CYAN, 0.7, 1, 32)
    if rec:
        put(f"REC  {rec.get('elapsed', '00:00:00')}  frame {rec.get('frame', 0)}  "
            f"{rec.get('fps', 0):.1f} fps", _RED if rec.get("recording") else _GREY)

    # ---- the ONE required operator action (boxed) ----
    action, a_col = required_action(status, session)
    if extra_action:
        action, a_col = list(extra_action), _YELLOW
    box_top = y[0] - 4
    y[0] += 8
    put("ACTION REQUIRED", a_col, 0.62, 1, 30)
    for line in action[:6]:
        put(line, a_col, 0.66, 1, 30)
    cv2.rectangle(panel, (6, box_top), (panel_width - 6, y[0] - 14), a_col, 3)
    y[0] += 8

    if session is not None and session.workflow.registered:
        b = session.workflow.board
        turn = "WHITE" if b.turn else "BLACK"
        who = "Stockfish move, you execute it" if session.pending_engine_uci else "human chooses"
        put(f"Turn: {turn} ({who})   ply {len(session.moves)}", _WHITE, 0.62)
        if b.is_check():
            put("CHECK!", _RED, 0.8, 2, 30)
        if session.game_over is None and b.can_claim_draw():
            put("Draw can be claimed (press D to record claim)", _YELLOW)
        if session.moves:
            m = session.moves[-1]
            cm = m.get("camera_measurement") or {}
            put(f"Last verified: {(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'} {m['san']} ({m['uci']})",
                _MAGENTA)
            if cm.get("camera_displacement_mm") is not None and cm.get("nominal_displacement_mm") is not None:
                put(f"  camera {cm['camera_displacement_mm']:.1f} mm / nominal {cm['nominal_displacement_mm']:.1f} mm",
                    _GREY)
        an = session.analysis or {}
        if an.get("lines"):
            l0 = an["lines"][0]
            tag = "Stockfish ADVICE (optional)" if not session.pending_engine_uci else "Stockfish eval"
            put(f"{tag}: {l0['san']} ({l0['uci']}) {_fmt_score(l0)}", (200, 200, 120), 0.56)
            adv_steps = physical_steps(b, l0["uci"])
            if len(adv_steps) == 2:
                put(f"  = castling: {adv_steps[0][1]}->{adv_steps[0][2]} AND {adv_steps[1][1]}->{adv_steps[1][2]}",
                    (200, 200, 120), 0.54)
            alts = "  ".join(f"{ln['san']} {_fmt_score(ln)}" for ln in an["lines"][1:4])
            if alts:
                put(f"  alternatives: {alts}", _GREY, 0.54)
        cfg = session.engine_config
        put(f"  engine {(session.engine_id or {}).get('name', '?')} skill "
            f"{cfg['skill_level'] if cfg['skill_level'] is not None else 'full'} t={cfg['think_time_s']}s",
            _GREY, 0.52)
        legal = sorted(b.san(mv) for mv in b.legal_moves)
        put(f"Legal ({len(legal)}): {' '.join(legal[:10])}", _GREY, 0.52)
        hist = []
        for mm in session.moves[-12:]:
            hist.append(f"{(mm['ply'] + 1) // 2}.{'' if mm['ply'] % 2 else '..'}{mm['san']}")
        if hist:
            put("History: " + " ".join(hist), _WHITE, 0.54)
        if session.archived_games:
            put(f"Archived games: {len(session.archived_games)} (saved)", _GREY, 0.52)

    # ---- camera / registration health ----
    y[0] += 4
    if report is not None:
        bo = report.board_observation
        anc = sorted(int(a.tag_id) for a in report.external_anchor_observations)
        rm = bo.pose_reprojection_rmse_px
        live = "CACHED(!)" if report.using_cached_board_reference else "live"
        put(f"Registration: anchors {len(anc)}/4 {anc} {live}  RMSE {rm:.2f}px" if rm is not None
            else f"Registration: anchors {len(anc)}/4 {live}",
            _GREEN if len(anc) >= 3 and not report.using_cached_board_reference else _RED, 0.52)
        ids_seen = {int(p.tag_id) for p in report.piece_observations}
        n_reg = len(registry_ids) or 32
        moving = sorted(t for t, tr in report.piece_tracks.items() if tr.status == "MOVING")
        occl = sorted(t for t, tr in report.piece_tracks.items() if tr.status == "OCCLUDED")
        put(f"Pieces seen {len(ids_seen)}/{n_reg}  ambiguous {list(report.rejected_ambiguous_tag_ids)[:5]}",
            _GREEN if len(ids_seen) >= n_reg else _YELLOW, 0.52)
        if occl or moving:
            put(f"  occluded {occl[:7]} moving {moving[:5]}", _YELLOW, 0.5)
    elif status.get("bound_tag_count") is not None:
        put(f"Identity binding: {status.get('bound_tag_count')}/32  "
            f"stable {status.get('consecutive_stable_frames', 0)}", _YELLOW, 0.52)
    st = status.get("status", phase)
    put(f"[{phase}] {st}", _GREY, 0.5)
    if status.get("detail") and not (status.get("restore_plan") or {}).get("steps"):
        put(str(status["detail"])[:62], _RED, 0.48)
    # legend + keys at the bottom
    y[0] = max(y[0], view_height - 30 * 3)
    put("Arrows: CYAN=do this  RED=put back  MAGENTA=last  dim=hint", _GREY, 0.5)
    put("Boxes: RED=wrong square  GREEN=belongs here", _GREY, 0.5)
    put("Keys: SPACE confirm  N new game  D claim draw  Q save+quit", _GREY, 0.5)
    return np.hstack([view, panel])


# ---------------------------------------------------------------------------
# Full live game (CLI: play-camera-chess)
# ---------------------------------------------------------------------------


class _Stats:
    def __init__(self):
        self.frames = 0
        self.pose_rmse = []
        self.anchor_counts = []
        self.cached = 0
        self.per_tag = {}

    def add(self, report):
        self.frames += 1
        bo = report.board_observation
        if bo.pose_reprojection_rmse_px is not None:
            self.pose_rmse.append(float(bo.pose_reprojection_rmse_px))
        self.anchor_counts.append(len(report.external_anchor_observations))
        self.cached += int(bool(report.using_cached_board_reference))
        seen = {}
        for p in report.piece_observations:
            seen[int(p.tag_id)] = p
        for tid, tr in report.piece_tracks.items():
            d = self.per_tag.setdefault(int(tid), {"seen": 0, "occluded": 0, "moving": 0, "ambiguous": 0,
                                                    "conf": [], "reproj_px": []})
            if tr.status == "OCCLUDED":
                d["occluded"] += 1
            if tr.status == "MOVING":
                d["moving"] += 1
            if int(tid) in seen:
                d["seen"] += 1
                d["conf"].append(float(seen[int(tid)].confidence))
                d["reproj_px"].append(float(seen[int(tid)].reprojection_error_px))
        for tid in report.rejected_ambiguous_tag_ids:
            self.per_tag.setdefault(int(tid), {"seen": 0, "occluded": 0, "moving": 0, "ambiguous": 0,
                                               "conf": [], "reproj_px": []})["ambiguous"] += 1

    def summary(self):
        def q(a):
            return None if not a else {"min": round(min(a), 3), "median": round(float(np.median(a)), 3),
                                       "max": round(max(a), 3)}
        tags = {}
        for tid, d in sorted(self.per_tag.items()):
            tags[str(tid)] = {
                "frames_seen": d["seen"], "frames_occluded": d["occluded"], "frames_moving": d["moving"],
                "frames_ambiguous": d["ambiguous"],
                "seen_fraction": round(d["seen"] / self.frames, 4) if self.frames else None,
                "median_confidence": round(float(np.median(d["conf"])), 4) if d["conf"] else None,
                "median_homography_residual_px": round(float(np.median(d["reproj_px"])), 4) if d["reproj_px"] else None,
            }
        return {
            "game_frames": self.frames,
            "board_pose_reprojection_rmse_px": q(self.pose_rmse),
            "anchors_detected_per_frame": q(self.anchor_counts),
            "frames_using_cached_board": self.cached,
            "per_tag": tags,
            "tags_never_missed": sum(1 for d in tags.values() if d["frames_seen"] == self.frames),
        }


def _make_process_dpi_aware() -> None:
    """With Windows display scaling (e.g. 150 %) a DPI-unaware process measures the screen in
    scaled units while the OpenCV window is drawn in physical pixels, so the window overflows
    the screen and the status panel is cut off. Declaring DPI awareness makes both agree."""
    import sys

    if sys.platform != "win32":
        return
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _hms(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _check_video(path: Path) -> dict:
    if cv2 is None or not Path(path).is_file():
        return {"path": str(path), "playable": False, "reason": "missing"}
    cap = cv2.VideoCapture(str(path))
    ok, frm = cap.read()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return {
        "path": str(path),
        "playable": bool(ok and frm is not None),
        "frame_count": n,
        "fps": fps,
        "duration_s": round(n / fps, 1) if fps > 0 else None,
        "resolution_wh": None if not ok else [int(frm.shape[1]), int(frm.shape[0])],
        "size_bytes": Path(path).stat().st_size,
    }


class _TimelineRecorder(_Recorder):
    """Writes each processed frame as many times as needed so playback runs at wall-clock speed."""

    def __init__(self, output_dir: Path, *, fps: float = 5.0, record_video: bool = True,
                 segment_seconds: float | None = 60.0):
        super().__init__(output_dir, fps=fps, record_video=record_video, segment_seconds=segment_seconds)
        self._t0 = None
        self._written = 0

    def frame_at(self, raw_bgr, ann_bgr, timestamp_s: float) -> None:
        if not self.record_video:
            return
        if self._t0 is None:
            self._t0 = float(timestamp_s)
        target = int((float(timestamp_s) - self._t0) * self.fps) + 1
        reps = max(1, min(int(self.fps * 10), target - self._written))
        for _ in range(reps):
            self.frame(raw_bgr, ann_bgr)
        self._written += reps


def _write_demo_report(out: Path, result: dict) -> Path:
    mv = result.get("moves", [])
    lines = [
        "# Camera-only chess demonstration report",
        "",
        f"- Run folder: `{out}`",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Robot motion: none.** No Dobot port was opened by this session (`hardware_commands = 0`).",
        (
            "- Data source: LIVE Hikrobot MV-CE050-30UC frames (real camera, not simulated)."
            if result.get("data_source") == "live_camera"
            else f"- Data source: {result.get('data_source')} (OFFLINE frames, not a live camera observation)."
        ),
        f"- Termination: {result.get('termination_reason')} after {result.get('frames_read')} frames",
        f"- Engine: {json.dumps(result.get('engine_config'), default=str)}",
        f"- Identity binding: {(result.get('binding') or {}).get('status')}; printed-manifest check: "
        f"{(result.get('manifest_check') or {}).get('status')}",
        f"- Initial FEN: `{result.get('initial_fen')}`",
        f"- Final FEN: `{result.get('final_fen')}`",
        f"- Game over: {result.get('game_over')}",
        "",
        "## Verified moves (camera-observed, python-chess-validated)",
        "",
        "| ply | SAN | UCI | mover | capture | check | camera mm | nominal mm |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in mv:
        cm = m.get("camera_measurement") or {}
        lines.append(
            f"| {m['ply']} | {m['san']} | {m['uci']} | {m['mover']} | {m.get('captured_piece_symbol') or ''} | "
            f"{'+' if m.get('gives_check') else ''} | {cm.get('camera_displacement_mm')} | {cm.get('nominal_displacement_mm')} |"
        )
    rej = result.get("rejection_events", [])
    lines += ["", f"## Rejected / restored observations ({len(rej)})", ""]
    for r in rej[:60]:
        lines.append(f"- frame {r.get('frame_index')}: {r.get('status')} {str(r.get('detail') or r.get('observed_uci') or '')[:160]}")
    q = result.get("detection_quality", {})
    lines += ["", "## Detection and registration quality", "",
              f"- Board pose RMSE (px): {q.get('board_pose_reprojection_rmse_px')}",
              f"- Anchors per frame: {q.get('anchors_detected_per_frame')}",
              f"- Frames using cached board: {q.get('frames_using_cached_board')}",
              f"- Tags seen in every game frame: {q.get('tags_never_missed')}",
              "", "## Video check", ""]
    for v in result.get("video_checks", []):
        lines.append(f"- {Path(v['path']).name}: playable={v['playable']} frames={v.get('frame_count')} "
                     f"duration={v.get('duration_s')} s size={v.get('size_bytes')} B")
    p = out / "DEMO_REPORT.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_camera_chess_game(
    config: CameraInputConfig,
    *,
    external_anchors_path: Path,
    intrinsics_path: Path,
    heights,
    manifest_path: Path | None,
    output_dir: Path,
    stockfish_path: str | Path | None,
    human_color: str = "white",
    engine_think_time_s: float = 0.5,
    engine_skill_level: int | None = None,
    engine_multipv: int = 3,
    min_stable_frames: int = 3,
    binding_stable_frames: int = 5,
    removed_after_unseen_frames: int = 15,
    headless: bool = False,
    max_frames: int = 0,
    auto_confirm_start: bool = False,
    demo_copy_dir: Path | None = None,
    allow_mock_engine: bool = False,
    capture_factory=None,
    key_source=None,
    resume_run: Path | None = None,
    video_segment_seconds: float | None = 60.0,
) -> dict:
    """Bind identities from the live start position, cross-check the printed manifest, wait for the
    operator's confirmation, then run the camera-verified game until game over or Q.

    `resume_run`: continue a saved run (its camera-bound piece registry + verified moves). The
    camera must observe exactly that position and the operator must confirm it with SPACE.
    Keys: SPACE confirm, N then Y = archive this game and start a new one, D claim draw, Q quit.
    """
    import chess

    from .coordinator import CameraChessGameSession
    from .live_sessions import verify_stockfish
    from .piece_identity import PieceIdentityDiscovery, parse_expected_placement

    out = Path(output_dir)
    if not headless:
        _make_process_dpi_aware()
    sf = None
    if not allow_mock_engine:
        sf = verify_stockfish(stockfish_path)
        if sf["status"] != "STOCKFISH_UCI_VERIFIED":
            raise SafetyFault(f"Stockfish not verified: {sf['status']}")
    manifest = load_print_manifest(manifest_path) if manifest_path is not None else None
    expected = parse_expected_placement(chess.STARTING_FEN)
    disc_tracker = build_plain_board_tracker(
        external_anchors_path=external_anchors_path, intrinsics_path=intrinsics_path,
        piece_registry=AprilTag32PieceRegistry(pieces_by_tag_id={}),
    )
    sq_mm = float(disc_tracker.layout.square_size_mm)
    disc = PieceIdentityDiscovery(disc_tracker, expected, heights, min_stable_frames=binding_stable_frames)
    rec = _TimelineRecorder(out, segment_seconds=video_segment_seconds)
    state = {"phase": "BINDING", "tracker": None, "session": None, "binding": None,
             "manifest_check": None, "registry_doc": None, "confirm": False, "claim_draw": False,
             "game_over_at": None, "last_settled_img": None, "start_shot": False}
    state.update({"new_game_prompt_until": None, "archived_written": 0})

    def _make_session(registry):
        tracker = build_plain_board_tracker(
            external_anchors_path=external_anchors_path, intrinsics_path=intrinsics_path,
            piece_registry=registry, min_stable_frames=min_stable_frames,
        )
        state["tracker"] = tracker
        state["session"] = CameraChessGameSession(
            tracker,
            stockfish_path=(sf or {}).get("executable"),
            human_color=human_color,
            engine_think_time_s=engine_think_time_s,
            removed_after_unseen_frames=removed_after_unseen_frames,
            allow_mock_engine=allow_mock_engine,
            engine_skill_level=engine_skill_level,
            engine_multipv=engine_multipv,
            require_start_confirmation=not auto_confirm_start,
        )
        state["phase"] = "GAME"

    def _save_live_history():
        sess_ = state["session"]
        if sess_ is None:
            return
        tmp = out / "moves_live.json.tmp"
        tmp.write_text(json.dumps(sess_.moves, indent=2, default=str), encoding="utf-8")
        tmp.replace(out / "moves_live.json")
        (out / "game_live.pgn").write_text(sess_.pgn() + "\n", encoding="utf-8")

    def _write_archives():
        sess_ = state["session"]
        if sess_ is None:
            return
        for g in sess_.archived_games[state["archived_written"]:]:
            k = g["game_index"]
            (out / f"archived_game_{k:02d}.json").write_text(json.dumps(g, indent=2, default=str), encoding="utf-8")
            (out / f"archived_game_{k:02d}.pgn").write_text(g["pgn"] + "\n", encoding="utf-8")
        state["archived_written"] = len(sess_.archived_games)

    if resume_run is not None:
        from .piece_identity import load_bound_piece_registry

        rr = Path(resume_run)
        registry = load_bound_piece_registry(rr / "piece_registry.json")
        src = rr / "moves.json" if (rr / "moves.json").is_file() else rr / "moves_live.json"
        prior_moves = json.loads(src.read_text(encoding="utf-8"))
        (out / "piece_registry.json").write_text((rr / "piece_registry.json").read_text(encoding="utf-8"),
                                                 encoding="utf-8")
        _make_session(registry)
        state["session"].preload_history(prior_moves, source=str(src))
        state["binding"] = {"status": "RESUMED_FROM_SAVED_REGISTRY", "source": str(rr)}
        state["manifest_check"] = {"status": "NOT_RECHECKED_ON_RESUME"}
        rec.log({"event": "resume_requested", "source": str(src), "ply_count": len(prior_moves)})
    stats = _Stats()
    rejections: list[dict] = []
    t_start = time.monotonic()
    windows: set[str] = set()
    win = "Camera-only chess (SPACE=confirm, N=new game, D=claim draw, Q=save+quit)"
    termination = "end_of_stream"
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    last_t = None
    fps = 0.0
    try:
        while True:
            if max_frames > 0 and source.frames_read >= max_frames:
                termination = "max_frames_reached"
                break
            pkt = source.read_frame()
            if pkt is None:
                break
            now = time.monotonic()
            if last_t is not None and now > last_t:
                fps = 0.8 * fps + 0.2 * (1.0 / (now - last_t)) if fps else 1.0 / (now - last_t)
            last_t = now
            und = disc_tracker.undistort_processor.undistort_frame(np.asarray(pkt.image))
            work_bgr = _to_bgr(und)
            report = None
            status: dict = {}
            if state["phase"] == "BINDING":
                r = disc.observe_frame(pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index)
                status = {"status": "PIECE_IDENTITIES_BOUND" if disc.is_bound else
                          (r.get("rejection_reason") or "collecting"),
                          "bound_tag_count": r.get("bound_tag_count", 0),
                          "consecutive_stable_frames": r.get("consecutive_stable_frames", 0),
                          "detail": json.dumps(r.get("tag_problems") or r.get("square_conflicts")
                                               or r.get("non_piece_marker_roles") or r.get("duplicate_ids") or "")[:120]
                          if not r.get("accepted") else None}
                rec.log({"phase": "BINDING", **{k: v for k, v in r.items() if k != "per_tag"}})
                if disc.is_bound:
                    binding = disc.result()["binding_square_by_tag_id"]
                    mc = (cross_check_binding_against_manifest(binding, manifest)
                          if manifest is not None else {"status": "MANIFEST_NOT_PROVIDED"})
                    state["manifest_check"] = mc
                    rec.log({"event": "binding_complete", "binding": binding, "manifest_check": mc})
                    if mc["status"] == "MANIFEST_MISMATCH":
                        status = {"status": "MANIFEST_MISMATCH_FIX_CUBES",
                                  "detail": f"swapped/misplaced tags: {list(mc['mismatches'])[:8]}"}
                        disc._reset()
                    else:
                        doc = disc.registry_document()
                        doc["printed_manifest_check"] = mc
                        (out / "piece_registry.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
                        state["registry_doc"] = doc
                        state["binding"] = disc.result()
                        _make_session(AprilTag32PieceRegistry.from_dict(doc))
                        status = {"status": "PIECE_IDENTITIES_BOUND"}
            else:
                tracker = state["tracker"]
                sess = state["session"]
                try:
                    report = tracker.process_frame(pkt.image, timestamp_s=pkt.timestamp_s,
                                                   frame_index=pkt.frame_index)
                except SafetyFault as exc:
                    status = {"status": "FRAME_REJECTED", "detail": str(exc)[:200], "frame_index": pkt.frame_index}
                    rejections.append(status)
                    rec.log({"phase": "GAME", **status})
                if report is not None:
                    stats.add(report)
                    if state["confirm"] and not sess.operator_start_confirmed:
                        if sess.last_status.get("status") == "START_POSITION_OK_AWAITING_OPERATOR_CONFIRMATION":
                            sess.operator_start_confirmed = True
                            rec.log({"event": "operator_confirmed_start", "frame_index": pkt.frame_index})
                        state["confirm"] = False
                    status = sess.process_report(report)
                    if state["claim_draw"] and sess.game_over is None and sess.workflow.registered \
                            and sess.workflow.board.can_claim_draw():
                        sess.game_over = {"result": "1/2-1/2", "termination": "DRAW_CLAIMED_BY_OPERATOR"}
                        rec.log({"event": "draw_claimed"})
                    state["claim_draw"] = False
                    rec.log({"phase": "GAME", "game": status,
                             "frame": {"frame_index": report.frame_index,
                                       "pieces_seen": len(report.piece_observations),
                                       "anchors": [int(a.tag_id) for a in report.external_anchor_observations],
                                       "pose_rmse_px": report.board_observation.pose_reprojection_rmse_px,
                                       "cached_board": report.using_cached_board_reference,
                                       "stable_square_occupancy": report.stable_square_occupancy,
                                       "rejected_ambiguous": list(report.rejected_ambiguous_tag_ids),
                                       "tracks": {str(t): [tr.status, tr.stable_square,
                                                           [round(v, 1) for v in tr.last_board_xy_mm]]
                                                  for t, tr in report.piece_tracks.items()}}})
                    s = status["status"]
                    if s in ("UNRECONCILED_BOARD_RESTORE_POSITION", "ENGINE_MOVE_MISMATCH_RESTORE_POSITION",
                             "START_POSITION_MISMATCH", "MOVE_IN_PROGRESS_COMPLETE_IT"):
                        # one record per distinct mismatch (a new wrong square is a new event)
                        sig = json.dumps([s, (status.get("restore_plan") or {}).get("steps"),
                                          status.get("observed_uci"), status.get("start_check")],
                                         sort_keys=True, default=str)
                        if not rejections or rejections[-1].get("signature") != sig:
                            rejections.append({"frame_index": pkt.frame_index, "signature": sig,
                                               **{k: status.get(k) for k in ("status", "detail", "observed_uci",
                                                                             "expected_uci", "restore_plan")}})
            elapsed = time.monotonic() - t_start
            hud = render_hud(
                work_bgr, phase=state["phase"], status=status, report=report, session=state["session"],
                registry_ids=(state["tracker"].piece_registry.tag_ids if state["tracker"] else ()),
                sq_mm=sq_mm,
                rec={"recording": rec.record_video, "elapsed": _hms(elapsed), "frame": pkt.frame_index, "fps": fps},
                extra_action=(
                    ["NEW GAME? Press Y to archive this game", "(all verified moves are kept) and restart.",
                     "Any other key cancels."]
                    if state["new_game_prompt_until"] is not None else None
                ),
            )
            rec.frame_at(work_bgr, hud, pkt.timestamp_s)
            sess = state["session"]
            if report is not None and sess is not None:
                s = status.get("status")
                if s == "START_POSITION_REGISTERED" and not state["start_shot"]:
                    rec.screenshot("start_position_full_board.png", hud)
                    save_png_image(out / "start_position_raw_undistorted.png", work_bgr)
                    state["start_shot"] = True
                    state["last_settled_img"] = hud
                elif s == "MOVE_RECONCILED":
                    m = status["move"]
                    if state["last_settled_img"] is not None:
                        rec.screenshot(f"ply_{m['ply']:03d}_before.png", state["last_settled_img"])
                    rec.screenshot(f"ply_{m['ply']:03d}_after_{m['uci']}.png", hud)
                    state["last_settled_img"] = hud
                    _save_live_history()
                elif s == "WAITING_FOR_MOVE":
                    state["last_settled_img"] = hud
                if sess.game_over and state["game_over_at"] is None:
                    state["game_over_at"] = time.monotonic()
                    rec.screenshot("final_position.png", hud)
            key = -1
            if not headless and cv2 is not None:
                show_preview_window(win, hud, max_width=1900, max_height=1000, cv2_mod=cv2,
                                    initialized_windows=windows)
                key = int(cv2.waitKey(1)) & 0xFF
            if key_source is not None:
                k2 = key_source(pkt.frame_index)
                key = k2 if k2 is not None else key
            if state["new_game_prompt_until"] is not None:
                if time.monotonic() > state["new_game_prompt_until"]:
                    state["new_game_prompt_until"] = None
                elif key in (ord("y"), ord("Y")):
                    sess_ = state["session"]
                    rec.screenshot("new_game_requested.png", hud)
                    record = sess_.start_new_game(reason="operator_confirmed_new_game")
                    _write_archives()
                    _save_live_history()
                    rec.log({"event": "game_archived_new_game", "game_index": record["game_index"],
                             "archived_moves": [m["uci"] for m in record["moves"]],
                             "final_fen": record["final_fen"]})
                    state.update({"new_game_prompt_until": None, "game_over_at": None, "start_shot": False,
                                  "last_settled_img": None})
                    key = -1
                elif key != 255 and key != -1:
                    state["new_game_prompt_until"] = None
                    key = -1
            if key in (ord("n"), ord("N")) and state["session"] is not None:
                state["new_game_prompt_until"] = time.monotonic() + 10.0
            elif key in (ord(" "), ord("c"), ord("C")):
                state["confirm"] = True
            elif key in (ord("d"), ord("D")):
                state["claim_draw"] = True
            elif key in (ord("q"), ord("Q"), 27):
                termination = "operator_quit_key"
                break
            if auto_confirm_start and state["session"] is not None:
                state["confirm"] = True
            if (out / "STOP_REQUESTED").exists():
                # Graceful stop without window focus (e.g. from a supervisor terminal); saves everything.
                termination = "stop_file_requested"
                break
            if state["game_over_at"] is not None and state["new_game_prompt_until"] is None and (
                    headless or time.monotonic() - state["game_over_at"] > 60):
                termination = "game_over"
                break
    finally:
        source.close()
        rec.close()
        if state["session"] is not None:
            state["session"].close()
        if not headless and cv2 is not None and windows:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    sess = state["session"]
    _write_archives()
    game_pgn = sess.pgn() if sess is not None else ""
    (out / "game.pgn").write_text(game_pgn + "\n", encoding="utf-8")
    moves = sess.moves if sess is not None else []
    (out / "moves.json").write_text(json.dumps(moves, indent=2, default=str), encoding="utf-8")
    quality = stats.summary()
    (out / "detection_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    result = {
        "status": "CAMERA_ONLY_GAME_SESSION_RECORDED",
        "data_source": "live_camera" if config.source_type == "mvs" else f"offline_{config.source_type}",
        "physical_robot_commands": 0,
        "hardware_commands": 0,
        "termination_reason": termination,
        "frames_read": source.frames_read,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "stockfish": sf,
        "engine_config": sess.engine_config if sess is not None else None,
        "human_color": human_color,
        "binding": state["binding"],
        "resumed_from": None if sess is None else sess.resumed_from,
        "archived_games": [] if sess is None else [
            {k: g[k] for k in ("game_index", "reason", "final_fen", "game_over")}
            | {"moves": [m["uci"] for m in g["moves"]]} for g in sess.archived_games],
        "manifest_check": state["manifest_check"],
        "heights": heights.to_dict(),
        "external_anchors": str(external_anchors_path),
        "intrinsics": str(intrinsics_path),
        "start_registered": bool(sess is not None and sess.workflow.registered),
        "operator_confirmed_start": bool(sess is not None and sess.operator_start_confirmed),
        "initial_fen": chess.STARTING_FEN,
        "final_fen": sess.workflow.board.fen() if sess is not None else None,
        "game_over": sess.game_over if sess is not None else None,
        "moves": moves,
        "rejection_events": rejections,
        "detection_quality": {k: v for k, v in quality.items() if k != "per_tag"},
        "screenshots": rec.screenshots,
    }
    if rec.segment_frames is not None:
        # Segments are the crash-safe evidence; a stitched annotated.mp4 is a convenience copy.
        result["video_segments"] = rec.segments
        result["video_checks"] = [_check_video(p) for p in rec.segment_paths("annotated") + rec.segment_paths("raw")]
        if rec.segments:
            try:
                result["annotated_concatenation"] = concatenate_video_segments(
                    rec.segment_paths("annotated"), out / "annotated.mp4", rec.fps)
                result["video_checks"].append(_check_video(out / "annotated.mp4"))
            except Exception as exc:  # stitched copy is optional; segments remain the evidence
                result["annotated_concatenation"] = {"status": "FAILED", "error": repr(exc)}
    else:
        result["video_checks"] = [_check_video(out / "raw_camera_feed.mp4"), _check_video(out / "annotated.mp4")]
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _write_demo_report(out, result)
    _write_sha256sums(out)
    if demo_copy_dir is not None:
        result["demo_copy"] = copy_demo_package(out, Path(demo_copy_dir), extra_files=[Path(external_anchors_path)])
        (out / "demo_copy.json").write_text(json.dumps(result["demo_copy"], indent=2), encoding="utf-8")
    return result


def copy_demo_package(run_dir: Path, demo_root: Path, *, extra_files=(), max_raw_video_bytes=1_500_000_000) -> dict:
    """Copy a reasonably sized package to an accessible folder. Never overwrites: unique subfolder."""
    run_dir = Path(run_dir)
    dest = Path(demo_root) / run_dir.name
    if dest.exists():
        dest = Path(demo_root) / f"{run_dir.name}_{int(time.time())}"
    dest.mkdir(parents=True, exist_ok=False)
    copied, skipped = [], []
    seg_dir = run_dir / "video_segments"
    if seg_dir.is_dir():
        # Annotated segments + manifest are small; raw segments follow the raw-video size budget.
        (dest / "video_segments").mkdir()
        raw_total = sum(p.stat().st_size for p in seg_dir.glob("raw_camera_feed_seg*.mp4"))
        for p in sorted(seg_dir.iterdir()):
            if not p.is_file() or p.suffix == ".tmp":
                continue
            if p.name.startswith("raw_camera_feed_seg") and raw_total > max_raw_video_bytes:
                skipped.append({"file": f"video_segments/{p.name}", "reason": "raw segments kept in .runtime only"})
                continue
            shutil.copy2(p, dest / "video_segments" / p.name)
            copied.append(f"video_segments/{p.name}")
    for p in sorted(run_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name == "raw_camera_feed.mp4" and p.stat().st_size > max_raw_video_bytes:
            skipped.append({"file": p.name, "reason": f"raw video {p.stat().st_size} B kept in .runtime only"})
            continue
        if p.name == "events.jsonl" and p.stat().st_size > 200_000_000:
            skipped.append({"file": p.name, "reason": "large log kept in .runtime only"})
            continue
        shutil.copy2(p, dest / p.name)
        copied.append(p.name)
    for e in extra_files:
        e = Path(e)
        if e.is_file():
            shutil.copy2(e, dest / f"used_{e.name}")
            copied.append(f"used_{e.name}")
    (dest / "SOURCE.txt").write_text(f"Original evidence: {run_dir}\n", encoding="utf-8")
    return {"destination": str(dest), "copied": copied, "skipped": skipped}
