"""Tests: anchor registration with all 32 pieces in place, printed-manifest cross-check, and the
single-process live camera chess runner (synthetic frames only; no camera, no robot)."""

from __future__ import annotations

import json

import chess
import numpy as np
import pytest

from chess_robot_hardware.camera_game_live import (
    cross_check_binding_against_manifest,
    run_camera_chess_game,
)
from chess_robot_hardware.camera_pipeline import (
    CameraInputConfig,
    ExternalAnchorLayout,
    register_external_anchors_from_middle_ranks,
    render_apriltag_36h11,
    save_png_image,
)
from chess_robot_hardware.piece_identity import PieceHeightTable
from chess_robot_hardware.safety import SafetyFault
from test_apriltag_tracking_and_dobot_integration import _synthetic_pinhole_intrinsics_for_anchor_test
from test_piece_identity_and_game import FLAT, _render, anchor_board  # noqa: F401  (fixture)

FILES = "abcdefgh"
BACK = "RNBQKBNR"


@pytest.fixture(autouse=True)
def _scripted_engine_only(monkeypatch):
    """These tests script the engine's replies (mock engine); never pick up a real Stockfish from the env."""
    monkeypatch.delenv("STOCKFISH_EXECUTABLE", raising=False)
    monkeypatch.setattr("shutil.which", lambda *_a, **_k: None)


def _printed_manifest() -> dict:
    t2s, t2p = {}, {}
    for i, f in enumerate(FILES):
        t2s[100 + i], t2p[100 + i] = f"{f}2", "P"
        t2s[108 + i], t2p[108 + i] = f"{f}1", BACK[i]
        t2s[116 + i], t2p[116 + i] = f"{f}7", "p"
        t2s[124 + i], t2p[124 + i] = f"{f}8", BACK[i].lower()
    return {"tag_to_start_square": {str(k): v for k, v in t2s.items()},
            "tag_to_start_piece": {str(k): v for k, v in t2p.items()}}


def _rot180(sq: str) -> str:
    return f"{FILES[7 - FILES.index(sq[0])]}{9 - int(sq[1])}"


# ---------------------------------------------------------------------------
# Plain board with 32 cubes covering ranks 1, 2, 7, 8 (only ranks 3..6 visible as checker)
# ---------------------------------------------------------------------------

SQ_PX = 64
IMG = 960
SQ_MM = 34.875
PX_PER_MM = SQ_PX / SQ_MM


def _plain_board_with_cubes(tag_by_square: dict[str, int], anchors_uv) -> np.ndarray:
    img = np.full((IMG, IMG), 245, dtype=np.uint8)
    x0 = y0 = IMG // 2 - 4 * SQ_PX
    for r in range(8):
        for c in range(8):
            img[y0 + r * SQ_PX: y0 + (r + 1) * SQ_PX, x0 + c * SQ_PX: x0 + (c + 1) * SQ_PX] = \
                235 if (r + c) % 2 == 0 else 30

    def stamp(tid, u, v, cell=5):
        tag = render_apriltag_36h11(tid, cell_px=cell)
        pad = cell
        p = np.full((tag.shape[0] + 2 * pad, tag.shape[1] + 2 * pad), 255, dtype=np.uint8)
        p[pad:pad + tag.shape[0], pad:pad + tag.shape[1]] = tag
        th, tw = p.shape
        img[int(v - th / 2): int(v - th / 2) + th, int(u - tw / 2): int(u - tw / 2) + tw] = p

    for sq, tid in tag_by_square.items():
        c, r = FILES.index(sq[0]), int(sq[1]) - 1
        cx, cy = x0 + (c + 0.5) * SQ_PX, y0 + (7 - r + 0.5) * SQ_PX
        img[int(cy - 30): int(cy + 30), int(cx - 30): int(cx + 30)] = 110  # cube body hides the square
        stamp(tid, cx, cy)
    for tid, u, v in anchors_uv:
        stamp(tid, u, v)
    return img


ANCHOR_MM = {42: (-160.0, -160.0), 43: (160.0, -160.0), 40: (160.0, 160.0), 41: (-160.0, 160.0)}
ANCHORS_UV_PLAIN = [(t, IMG / 2 + x * PX_PER_MM, IMG / 2 - y * PX_PER_MM) for t, (x, y) in ANCHOR_MM.items()]


def _start_by_manifest(manifest, rotate=False):
    return {(_rot180(sq) if rotate else sq): int(t) for t, sq in manifest["tag_to_start_square"].items()}


def _ranks(manifest):
    return {int(t): int(sq[1]) for t, sq in manifest["tag_to_start_square"].items()}


def test_middle_rank_registration_with_pieces_in_place_and_orientation():
    intr = _synthetic_pinhole_intrinsics_for_anchor_test(IMG)
    man = _printed_manifest()
    layout = ExternalAnchorLayout(anchor_tag_ids=(40, 41, 42, 43), tag_size_mm=24.0)
    img = _plain_board_with_cubes(_start_by_manifest(man), ANCHORS_UV_PLAIN)
    frames = [(img, 0.1 * i, i) for i in range(3)]
    reg, diag = register_external_anchors_from_middle_ranks(
        frames, board_width_mm=8 * SQ_MM, anchor_layout=layout, intrinsics=intr,
        orientation_tag_ranks=_ranks(man))
    assert diag["frames_used"] == 3
    assert all(f["orientation_votes"] == "32/32" for f in diag["frames"])
    for aid, (x, y) in ANCHOR_MM.items():
        bx, by = reg.anchors_by_id[aid].board_xy_mm
        assert abs(bx - x) < 1.5 and abs(by - y) < 1.5, (aid, bx, by)
    assert reg.anchors_by_id[42].nearest_board_corner == "a1"
    assert reg.provenance == "measured_plain_board_middle_ranks_pieces_in_place"

    # White set up on the other side: the board frame must rotate 180 degrees with it.
    img_r = _plain_board_with_cubes(_start_by_manifest(man, rotate=True), ANCHORS_UV_PLAIN)
    reg_r, _ = register_external_anchors_from_middle_ranks(
        [(img_r, 0.0, 0)] * 3, board_width_mm=8 * SQ_MM, anchor_layout=layout, intrinsics=intr,
        orientation_tag_ranks=_ranks(man))
    assert reg_r.anchors_by_id[40].nearest_board_corner == "a1"
    bx, by = reg_r.anchors_by_id[42].board_xy_mm
    assert abs(bx - 160.0) < 1.5 and abs(by - 160.0) < 1.5

    # Contradicting evidence (white back rank where the manifest says black pawns) -> refuse.
    mixed = _start_by_manifest(man)
    for f in FILES:
        mixed[f"{f}1"], mixed[f"{f}7"] = mixed[f"{f}7"], mixed[f"{f}1"]
    with pytest.raises(SafetyFault, match="contradicts"):
        register_external_anchors_from_middle_ranks(
            [(_plain_board_with_cubes(mixed, ANCHORS_UV_PLAIN), 0.0, 0)], board_width_mm=8 * SQ_MM,
            anchor_layout=layout, intrinsics=intr, orientation_tag_ranks=_ranks(man))

    # No reference tags visible -> frames skipped, never guessed.
    with pytest.raises(SafetyFault, match="orientation evidence|usable"):
        register_external_anchors_from_middle_ranks(
            [(_plain_board_with_cubes({}, ANCHORS_UV_PLAIN), 0.0, 0)], board_width_mm=8 * SQ_MM,
            anchor_layout=layout, intrinsics=intr, orientation_tag_ranks=_ranks(man))


def test_manifest_cross_check_flags_swapped_cubes():
    man = _printed_manifest()
    good = {t: sq for t, sq in man["tag_to_start_square"].items()}
    assert cross_check_binding_against_manifest(good, man)["status"] == "MANIFEST_MATCH"
    swapped = dict(good)
    swapped["109"], swapped["110"] = good["110"], good["109"]  # knight/bishop cubes swapped
    res = cross_check_binding_against_manifest(swapped, man)
    assert res["status"] == "MANIFEST_MISMATCH"
    assert set(res["mismatches"]) == {"109", "110"}


# ---------------------------------------------------------------------------
# Live runner on synthetic frames (anchor_board fixture from test_piece_identity_and_game)
# ---------------------------------------------------------------------------


def _game_frames(start: dict[str, int], plies: list[str]) -> list[dict[str, int]]:
    board = chess.Board()
    pos = dict(start)
    frames = [pos] * 8  # binding (5 stable) + confirmation + registration
    for u in plies:
        mv = chess.Move.from_uci(u)
        frm, to = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
        tid = pos[frm]
        hand = {k: v for k, v in pos.items() if k != frm}  # mover lifted (occluded)
        new = dict(hand)
        if board.is_capture(mv):
            new.pop(to, None)
        new[to] = tid
        board.push(mv)
        frames += [hand] * 2 + [new] * 3
        pos = new
    return frames


def _write(dirpath, b_layout, frames):
    dirpath.mkdir(parents=True, exist_ok=True)
    for i, tags in enumerate(frames):
        save_png_image(dirpath / f"frame_{i:04d}.png", _render(b_layout, tags))
    return dirpath


def test_run_camera_chess_game_binds_confirms_and_records(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg, intr = anchor_board
    reg_path = reg.save_json(tmp_path / "anchors.json")
    intr_path = intr.save_json(tmp_path / "intrinsics.json")
    man = _printed_manifest()
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    start = _start_by_manifest(man)
    # e2e4 (human), then the mock engine reply e7e5 is played; then a WRONG black move attempt
    # is not possible on white's turn, so test turn order: white plays g1f3.
    frames = _game_frames(start, ["e2e4", "e7e5", "g1f3"])
    fdir = _write(tmp_path / "frames", b_layout, frames)
    out = tmp_path / "run"
    demo = tmp_path / "Downloads_demo"
    pressed = {"done": False}

    def keys(frame_index):
        if frame_index >= 6 and not pressed["done"]:
            pressed["done"] = True
            return ord(" ")
        return None

    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT,
        manifest_path=man_path, output_dir=out, stockfish_path=None, human_color="white",
        min_stable_frames=2, binding_stable_frames=3, headless=True, allow_mock_engine=True,
        demo_copy_dir=demo, key_source=keys,
    )
    assert res["manifest_check"]["status"] == "MANIFEST_MATCH"
    assert res["operator_confirmed_start"] is True
    assert [m["uci"] for m in res["moves"]] == ["e2e4", "e7e5", "g1f3"]
    assert res["moves"][1]["mover"] == "engine"
    e4 = res["moves"][0]["camera_measurement"]
    assert e4["tag_id"] == 104 and abs(e4["camera_displacement_mm"] - 2 * 34.875) < 2.0
    assert res["physical_robot_commands"] == 0 and res["hardware_commands"] == 0
    assert res["data_source"] == "offline_image"
    assert all(v["playable"] for v in res["video_checks"])
    assert (out / "DEMO_REPORT.md").is_file() and (out / "game.pgn").is_file()
    assert "1. e4 e5 2. Nf3" in (out / "game.pgn").read_text(encoding="utf-8")
    assert any("start_position_full_board" in s for s in res["screenshots"])
    assert any("ply_001_after_e2e4" in s for s in res["screenshots"])
    dest = res["demo_copy"]["destination"]
    assert (tmp_path / "Downloads_demo").exists() and "DEMO_REPORT.md" in res["demo_copy"]["copied"]
    # never overwrite evidence
    with pytest.raises(SafetyFault, match="Refusing to overwrite"):
        run_camera_chess_game(
            CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
            external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT,
            manifest_path=man_path, output_dir=out, stockfish_path=None, headless=True,
            allow_mock_engine=True)
    assert dest


def test_run_camera_chess_game_blocks_on_manifest_mismatch_and_wrong_engine_move(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg, intr = anchor_board
    reg_path = reg.save_json(tmp_path / "anchors.json")
    intr_path = intr.save_json(tmp_path / "intrinsics.json")
    man = _printed_manifest()
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    start = _start_by_manifest(man)
    swapped = dict(start)
    swapped["b1"], swapped["c1"] = start["c1"], start["b1"]
    fdir = _write(tmp_path / "f_bad", b_layout, [swapped] * 8)
    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=tmp_path / "o1"),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT,
        manifest_path=man_path, output_dir=tmp_path / "o1", stockfish_path=None,
        binding_stable_frames=3, headless=True, allow_mock_engine=True, auto_confirm_start=True)
    assert res["manifest_check"]["status"] == "MANIFEST_MISMATCH"
    assert res["start_registered"] is False and res["moves"] == []

    # Engine (black) proposes e7e5 after 1.e4; operator plays d7d5 instead -> restore, no state change.
    after_e4 = _game_frames(start, ["e2e4"])
    pos = dict(after_e4[-1])
    wrong = {k: v for k, v in pos.items() if k != "d7"}
    wrong["d5"] = start["d7"]
    frames = after_e4 + [wrong] * 4 + [pos] * 3
    fdir2 = _write(tmp_path / "f_wrong", b_layout, frames)
    res2 = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir2, output_dir=tmp_path / "o2"),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT,
        manifest_path=man_path, output_dir=tmp_path / "o2", stockfish_path=None,
        min_stable_frames=2, binding_stable_frames=3, headless=True, allow_mock_engine=True,
        auto_confirm_start=True)
    assert [m["uci"] for m in res2["moves"]] == ["e2e4"]
    assert any(r["status"] == "ENGINE_MOVE_MISMATCH_RESTORE_POSITION" and r["observed_uci"] == "d7d5"
               for r in res2["rejection_events"])
    assert res2["final_fen"].split()[0] == chess.Board(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").board_fen()


def test_height_table_is_marked_camera_estimated_not_ruler():
    h = PieceHeightTable({t: 25.0 for t in "PNBRQK"}, ruler_verified=False, source="camera_estimated")
    assert h.to_dict()["ruler_verified"] is False


# ---------------------------------------------------------------------------
# 2026-11-14 live scenario: 1.a4 verified, the a-pawn is put back on a2, Black then plays e5
# ---------------------------------------------------------------------------


def _setup_run(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg, intr = anchor_board
    reg_path = reg.save_json(tmp_path / "anchors.json")
    intr_path = intr.save_json(tmp_path / "intrinsics.json")
    man = _printed_manifest()
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    return b_layout, reg_path, intr_path, man_path, _start_by_manifest(man)


def _moved(pos, frm, to):
    out = {k: v for k, v in pos.items() if k != frm}
    out.pop(to, None)
    out[to] = pos[frm]
    return out


def test_live_scenario_undone_verified_move_is_rejected_with_exact_restore_plan(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg_path, intr_path, man_path, start = _setup_run(anchor_board, tmp_path)
    after_a4 = _moved(start, "a2", "a4")
    a_back = start  # operator puts the verified a4 pawn back on a2
    e5_with_a2 = _moved(a_back, "e7", "e5")
    after_e5 = _moved(after_a4, "e7", "e5")
    frames = [start] * 8 + [after_a4] * 4 + [a_back] * 4 + [e5_with_a2] * 4 + [after_a4] * 4 + [after_e5] * 4
    fdir = _write(tmp_path / "frames", b_layout, frames)
    out = tmp_path / "run"
    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out, stockfish_path=None, min_stable_frames=2, binding_stable_frames=3, headless=True,
        allow_mock_engine=True, auto_confirm_start=True)
    # verified history is exactly the two real moves; rejections never changed it
    assert [m["uci"] for m in res["moves"]] == ["a2a4", "e7e5"]
    rej = [r for r in res["rejection_events"] if r["status"] == "UNRECONCILED_BOARD_RESTORE_POSITION"]
    assert rej, res["rejection_events"]
    steps = [s for r in rej for s in (r.get("restore_plan") or {}).get("steps", [])]
    assert any(s["action"] == "move" and s["tag_id"] == 100 and s["from_square"] == "a2"
               and s["to_square"] == "a4" for s in steps), steps
    assert any("e5" in (r.get("restore_plan") or {}).get("wrong_squares", []) for r in rej)
    assert json.loads((out / "moves_live.json").read_text(encoding="utf-8"))[-1]["uci"] == "e7e5"


def test_new_game_requires_explicit_confirmation_and_archives_history(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg_path, intr_path, man_path, start = _setup_run(anchor_board, tmp_path)
    after_a4 = _moved(start, "a2", "a4")
    after_e4 = _moved(start, "e2", "e4")
    frames = [start] * 8 + [after_a4] * 4 + [after_a4] * 3 + [start] * 6 + [after_e4] * 4
    fdir = _write(tmp_path / "frames", b_layout, frames)
    out = tmp_path / "run"
    n_frame = 13  # after 1.a4 is verified
    keys = {n_frame: ord("n"), n_frame + 1: ord("y")}
    cancel_keys = {}

    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out, stockfish_path=None, min_stable_frames=2, binding_stable_frames=3, headless=True,
        allow_mock_engine=True, auto_confirm_start=True, key_source=lambda i: keys.get(i))
    assert [g["moves"] for g in res["archived_games"]] == [["a2a4"]]
    assert (out / "archived_game_01.pgn").read_text(encoding="utf-8").count("1. a4") == 1
    assert [m["uci"] for m in res["moves"]] == ["e2e4"]

    # N followed by any other key cancels: nothing archived
    out2 = tmp_path / "run2"
    cancel_keys = {n_frame: ord("n"), n_frame + 1: ord("x")}
    fdir2 = _write(tmp_path / "frames2", b_layout, [start] * 8 + [after_a4] * 6)
    res2 = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir2, output_dir=out2),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out2, stockfish_path=None, min_stable_frames=2, binding_stable_frames=3, headless=True,
        allow_mock_engine=True, auto_confirm_start=True, key_source=lambda i: cancel_keys.get(i))
    assert res2["archived_games"] == [] and [m["uci"] for m in res2["moves"]] == ["a2a4"]


def test_resume_saved_game_requires_matching_position(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg_path, intr_path, man_path, start = _setup_run(anchor_board, tmp_path)
    after_a4 = _moved(start, "a2", "a4")
    out1 = tmp_path / "run1"
    run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=_write(tmp_path / "f1", b_layout, [start] * 8 + [after_a4] * 4),
                          output_dir=out1),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out1, stockfish_path=None, min_stable_frames=2, binding_stable_frames=3, headless=True,
        allow_mock_engine=True, auto_confirm_start=True)
    # Resume with the board wrongly showing the START position: never registers, no moves added
    out2 = tmp_path / "run2"
    res2 = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=_write(tmp_path / "f2", b_layout, [start] * 6),
                          output_dir=out2),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=None,
        output_dir=out2, stockfish_path=None, min_stable_frames=2, headless=True,
        allow_mock_engine=True, auto_confirm_start=True, resume_run=out1)
    assert res2["start_registered"] is False
    assert [m["uci"] for m in res2["moves"]] == ["a2a4"]  # preserved, not discarded
    # Resume with the correct position, then Black's reply is verified and appended
    out3 = tmp_path / "run3"
    frames = [after_a4] * 5 + [_moved(after_a4, "e7", "e5")] * 4
    res3 = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=_write(tmp_path / "f3", b_layout, frames), output_dir=out3),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=None,
        output_dir=out3, stockfish_path=None, min_stable_frames=2, headless=True,
        allow_mock_engine=True, auto_confirm_start=True, resume_run=out1)
    assert res3["start_registered"] is True and str(out1) in res3["resumed_from"]
    assert [m["uci"] for m in res3["moves"]] == ["a2a4", "e7e5"]
    assert "1. a4 e5" in (out3 / "game.pgn").read_text(encoding="utf-8")


def test_half_done_castling_is_guided_to_completion_not_undone(anchor_board, tmp_path):  # noqa: F811
    """2026-11-14 live: king e1->g1 placed first; the guidance must say 'finish with rook h1->f1'."""
    b_layout, reg_path, intr_path, man_path, start = _setup_run(anchor_board, tmp_path)
    # reach a position where White can castle kingside: 1.Nf3 e5 2.e3 d5(engine-mock may differ) -> use both=human
    plies = ["g1f3", "b8c6", "e2e3", "g8f6", "f1e2", "a7a6"]
    pos = dict(start)
    frames = [pos] * 8
    for u in plies:
        pos = _moved(pos, u[:2], u[2:])
        frames += [pos] * 3
    king_only = _moved(pos, "e1", "g1")
    castled = _moved(king_only, "h1", "f1")
    frames += [king_only] * 4 + [castled] * 4
    fdir = _write(tmp_path / "frames", b_layout, frames)
    out = tmp_path / "run"
    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=fdir, output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out, stockfish_path=None, human_color="both", min_stable_frames=2, binding_stable_frames=3,
        headless=True, allow_mock_engine=True, auto_confirm_start=True)
    assert [m["uci"] for m in res["moves"]][-1] == "e1g1", res["moves"]
    assert res["moves"][-1]["is_castling"] is True
    partial = [r for r in res["rejection_events"] if r["status"] == "MOVE_IN_PROGRESS_COMPLETE_IT"]
    assert partial, res["rejection_events"]
    plan = partial[0]["restore_plan"]
    assert plan["partial_move_uci"] == "e1g1"
    assert [(s["from_square"], s["to_square"]) for s in plan["steps"]] == [("h1", "f1")]
    assert not any(r["status"] == "UNRECONCILED_BOARD_RESTORE_POSITION" for r in res["rejection_events"])


def test_stop_request_file_ends_session_gracefully_with_evidence(anchor_board, tmp_path):  # noqa: F811
    b_layout, reg_path, intr_path, man_path, start = _setup_run(anchor_board, tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP_REQUESTED").write_text("operator", encoding="utf-8")
    res = run_camera_chess_game(
        CameraInputConfig(source_type="image", input_path=_write(tmp_path / "f", b_layout, [start] * 4), output_dir=out),
        external_anchors_path=reg_path, intrinsics_path=intr_path, heights=FLAT, manifest_path=man_path,
        output_dir=out, stockfish_path=None, headless=True, allow_mock_engine=True)
    assert res["termination_reason"] == "stop_file_requested"
    assert (out / "result.json").is_file() and (out / "SHA256SUMS").is_file()


def test_castling_guidance_names_king_and_rook():
    from chess_robot_hardware.camera_game_live import physical_steps, required_action

    b = chess.Board("r2qk1nr/1p2b1pp/p2p4/P1p1pb2/8/2NP1N1P/1PP2PP1/R1BQK2R w KQkq - 0 11")  # live FEN, ply 20
    assert physical_steps(b, "e1g1") == [("white king", "e1", "g1"), ("white rook", "h1", "f1")]
    assert physical_steps(b, "c3d5") == [("white knight", "c3", "d5")]

    class _S:  # minimal session stand-in for the guidance function
        class workflow:
            registered = True
            board = chess.Board("r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1")
        pending_engine_uci = "e8g8"
        game_over = None
        moves = []

    lines, _ = required_action({"status": "WAITING_FOR_MOVE"}, _S)
    text = " ".join(lines)
    assert "TWO pieces" in text and "black king e8 -> g8" in text and "black rook h8 -> f8" in text
    lines, _ = required_action({"status": "MOVE_IN_PROGRESS_COMPLETE_IT",
                                "restore_plan": {"partial_move_san": "O-O", "steps": [
                                    {"text": "move White rook #115 from h1 to f1"}]}}, _S)
    assert lines[0].startswith("MOVE IN PROGRESS: O-O") and "rook #115 from h1 to f1" in lines[1]
