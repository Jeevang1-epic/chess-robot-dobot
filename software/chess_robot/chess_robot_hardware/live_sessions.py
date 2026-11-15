"""Live / offline camera sessions for piece identity discovery, staged tracking, and the
camera-only human-operated chess game. Perception only: no Dobot module is imported here and
no serial port is ever opened (`hardware_commands = 0` in every result)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .camera_pipeline import (
    AprilTag32ChessboardLayout,
    AprilTag32PieceRegistry,
    AprilTagBoardAndPieceTracker,
    CameraInputConfig,
    CameraIntrinsics,
    CameraSource,
    CameraUndistortionProcessor,
    ExternalAnchorRegistration,
    cv2,
    draw_apriltag_board_and_piece_tracking_overlay,
    save_png_image,
    show_preview_window,
)
from .safety import SafetyFault


# ---------------------------------------------------------------------------
# Shared construction
# ---------------------------------------------------------------------------


def build_plain_board_tracker(
    *,
    external_anchors_path: Path,
    intrinsics_path: Path | None,
    piece_registry: AprilTag32PieceRegistry,
    min_stable_frames: int = 3,
    max_occlusion_frames: int = 300,
    max_frame_gap_s: float = 5.0,
) -> AprilTagBoardAndPieceTracker:
    ext_reg = ExternalAnchorRegistration.load_file(external_anchors_path)
    bl = ext_reg.board_layout
    layout = AprilTag32ChessboardLayout(
        square_size_mm=float(bl.square_size_mm),
        tag_size_mm=float(bl.tag_size_mm),
        thickness_mm=float(bl.thickness_mm),
        external_anchor_tag_ids=frozenset(ext_reg.anchors_by_id.keys()),
    )
    intr = CameraIntrinsics.load_file(intrinsics_path) if intrinsics_path is not None else None
    undist = CameraUndistortionProcessor(intr) if intr is not None else None
    return AprilTagBoardAndPieceTracker(
        layout,
        piece_registry,
        intrinsics=intr,
        undistort_processor=undist,
        min_stable_frames=min_stable_frames,
        max_occlusion_frames=max_occlusion_frames,
        max_frame_gap_s=max_frame_gap_s,
        external_anchor_registration=ext_reg,
        board_localization_mode="plain_external_anchors",
    )


def _to_bgr(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2 and cv2 is not None:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return a


def _banner(img_bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    if cv2 is None:
        return img_bgr
    out = img_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.6, w / 1600.0)
    lh = int(34 * scale)
    cv2.rectangle(out, (0, 0), (w, lh * len(lines) + 12), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line[:110], (12, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    return out


SEGMENT_DIR_NAME = "video_segments"
SEGMENT_MANIFEST_NAME = "segments.json"


def _atomic_write_json(path: Path, doc) -> None:
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


class _Recorder:
    """JSONL + raw/annotated video + screenshots. Never overwrites an existing run directory's files.

    With ``segment_seconds`` set, video is written as a sequence of short, independently playable
    segments under ``video_segments/`` (rotated every ``segment_seconds`` of video). A killed process
    then loses at most the segment that was open; every closed segment is already finalized on disk
    and listed in ``video_segments/segments.json`` (rewritten atomically after each rotation)."""

    def __init__(self, output_dir: Path, *, fps: float = 5.0, record_video: bool = True,
                 segment_seconds: float | None = None):
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in ("events.jsonl", "annotated.mp4", "raw_camera_feed.mp4", SEGMENT_DIR_NAME):
            if (self.dir / name).exists():
                raise SafetyFault(f"Refusing to overwrite existing evidence {self.dir / name}")
        self.jsonl = (self.dir / "events.jsonl").open("a", encoding="utf-8")
        self.fps = float(fps)
        self.record_video = bool(record_video) and cv2 is not None and hasattr(cv2, "VideoWriter")
        self.raw_w = None
        self.ann_w = None
        self.ann_wh = None
        self.screenshots: list[str] = []
        self.segment_seconds = None if segment_seconds is None else float(segment_seconds)
        if self.segment_seconds is not None and self.segment_seconds <= 0:
            raise ValueError("segment_seconds must be > 0")
        self.segment_frames = (None if self.segment_seconds is None
                               else max(1, int(round(self.segment_seconds * self.fps))))
        self.segments: list[dict] = []
        self._seg_index = -1
        self._seg_count = 0
        self._seg_wh = None

    # -- segmented video -------------------------------------------------------------------------
    @property
    def segment_dir(self) -> Path:
        return self.dir / SEGMENT_DIR_NAME

    def _write_segment_manifest(self, open_segment: dict | None) -> None:
        _atomic_write_json(self.segment_dir / SEGMENT_MANIFEST_NAME, {
            "fps": self.fps,
            "segment_seconds": self.segment_seconds,
            "finalized_segments": self.segments,
            "open_segment": open_segment,
            "updated_unix": time.time(),
        })

    def _open_segment(self, w: int, h: int) -> None:
        four = cv2.VideoWriter_fourcc(*"mp4v")
        self._seg_index += 1
        self._seg_count = 0
        self.segment_dir.mkdir(parents=True, exist_ok=True)
        raw_p = self.segment_dir / f"raw_camera_feed_seg{self._seg_index:04d}.mp4"
        ann_p = self.segment_dir / f"annotated_seg{self._seg_index:04d}.mp4"
        self.raw_w = cv2.VideoWriter(str(raw_p), four, self.fps, (w, h))
        self.ann_w = cv2.VideoWriter(str(ann_p), four, self.fps, self.ann_wh)
        self._seg_open = {"index": self._seg_index, "raw": raw_p.name, "annotated": ann_p.name,
                          "started_unix": time.time()}
        self._write_segment_manifest(self._seg_open)

    def _close_segment(self) -> None:
        for w in (self.raw_w, self.ann_w):
            if w is not None:
                w.release()
        self.raw_w = self.ann_w = None
        if self._seg_index >= 0 and self._seg_count > 0:
            self.segments.append(dict(self._seg_open, frames=self._seg_count, closed_unix=time.time()))
        self._write_segment_manifest(None)

    def segment_paths(self, kind: str = "annotated") -> list[Path]:
        return [self.segment_dir / s[kind] for s in self.segments]

    def log(self, rec: dict) -> None:
        self.jsonl.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self.jsonl.flush()

    def frame(self, raw_bgr: np.ndarray, ann_bgr: np.ndarray) -> None:
        if not self.record_video:
            return
        if self.segment_frames is None:
            return self._frame_single(raw_bgr, ann_bgr)
        h, w = raw_bgr.shape[:2]
        if self.ann_wh is None:
            dw = min(1280, w - w % 2)
            dh = max(32, (int(round(h * dw / w)) // 2) * 2)
            self.ann_wh = (dw, dh)
            self._seg_wh = (w, h)
        if self.raw_w is None:
            self._open_segment(*self._seg_wh)
        self.raw_w.write(raw_bgr)
        self.ann_w.write(cv2.resize(ann_bgr, self.ann_wh))
        self._seg_count += 1
        if self._seg_count >= self.segment_frames:
            self._close_segment()

    def _frame_single(self, raw_bgr: np.ndarray, ann_bgr: np.ndarray) -> None:
        h, w = raw_bgr.shape[:2]
        if self.raw_w is None:
            four = cv2.VideoWriter_fourcc(*"mp4v")
            self.raw_w = cv2.VideoWriter(str(self.dir / "raw_camera_feed.mp4"), four, self.fps, (w, h))
            dw = min(1280, w - w % 2)
            dh = max(32, (int(round(h * dw / w)) // 2) * 2)
            self.ann_wh = (dw, dh)
            self.ann_w = cv2.VideoWriter(str(self.dir / "annotated.mp4"), four, self.fps, self.ann_wh)
        self.raw_w.write(raw_bgr)
        self.ann_w.write(cv2.resize(ann_bgr, self.ann_wh))

    def screenshot(self, name: str, img: np.ndarray) -> str:
        p = self.dir / name
        if p.exists():
            p = self.dir / f"{p.stem}_{int(time.time() * 1000)}{p.suffix}"
        save_png_image(p, img)
        self.screenshots.append(str(p))
        return str(p)

    def close(self) -> None:
        self.jsonl.close()
        if self.segment_frames is not None:
            if self.raw_w is not None:
                self._close_segment()
            return
        for w in (self.raw_w, self.ann_w):
            if w is not None:
                w.release()


def recover_video_segments(run_dir: Path) -> dict:
    """Rebuild the segment list of a run that was killed: scans ``video_segments/`` and reports
    which segment files are playable (finalized) and which were left open / truncated."""
    seg_dir = Path(run_dir) / SEGMENT_DIR_NAME
    if not seg_dir.is_dir():
        return {"status": "NO_SEGMENT_DIR", "playable": [], "unplayable": []}
    playable, unplayable = [], []
    for p in sorted(seg_dir.glob("*_seg*.mp4")):
        ok, n = False, 0
        if cv2 is not None:
            cap = cv2.VideoCapture(str(p))
            ok_read, frm = cap.read()
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            ok = bool(ok_read and frm is not None)
        (playable if ok else unplayable).append({"file": p.name, "frames": n, "size_bytes": p.stat().st_size})
    return {"status": "RECOVERED", "playable": playable, "unplayable": unplayable}


def concatenate_video_segments(paths, out_path: Path, fps: float) -> dict:
    """Join finalized segments into one MP4 (re-encoded with mp4v). Refuses to overwrite."""
    out_path = Path(out_path)
    if out_path.exists():
        raise SafetyFault(f"Refusing to overwrite existing evidence {out_path}")
    if cv2 is None:
        return {"path": str(out_path), "status": "SKIPPED_NO_OPENCV", "frames": 0}
    writer, wh, frames = None, None, 0
    tmp = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    try:
        for p in paths:
            cap = cv2.VideoCapture(str(p))
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                if writer is None:
                    wh = (int(frm.shape[1]), int(frm.shape[0]))
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), wh)
                if (frm.shape[1], frm.shape[0]) != wh:
                    frm = cv2.resize(frm, wh)
                writer.write(frm)
                frames += 1
            cap.release()
    finally:
        if writer is not None:
            writer.release()
    if frames == 0:
        return {"path": str(out_path), "status": "NO_FRAMES", "frames": 0}
    tmp.replace(out_path)
    return {"path": str(out_path), "status": "CONCATENATED", "frames": frames, "segments": len(list(paths))}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(out_dir: Path) -> None:
    lines = []
    for p in sorted(Path(out_dir).iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{_sha256_file(p)}  {p.name}")
    (Path(out_dir) / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_loop(
    config: CameraInputConfig,
    *,
    recorder: _Recorder,
    on_frame,
    headless: bool,
    max_frames: int,
    window_name: str,
    capture_factory=None,
) -> dict:
    """Drive `on_frame(pkt) -> (status_dict, overlay_bgr | None, stop: bool)` until done."""
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    termination = "end_of_stream"
    windows: set[str] = set()
    try:
        while True:
            if max_frames > 0 and source.frames_read >= max_frames:
                termination = "max_frames_reached"
                break
            pkt = source.read_frame()
            if pkt is None:
                break
            status, overlay, stop = on_frame(pkt)
            raw_bgr = _to_bgr(pkt.image)
            ann = overlay if overlay is not None else raw_bgr
            recorder.frame(raw_bgr, ann)
            if not headless and cv2 is not None:
                show_preview_window(window_name, ann, cv2_mod=cv2, initialized_windows=windows)
                key = int(cv2.waitKey(1)) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    termination = "user_quit_key"
                    break
            if stop:
                termination = str(status.get("status", "stopped"))
                break
    finally:
        source.close()
        if not headless and cv2 is not None and windows:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return {"termination_reason": termination, "frames_read": source.frames_read}


def _overlay_for(tracker_report, raw_img, lines):
    try:
        base = _to_bgr(draw_apriltag_board_and_piece_tracking_overlay(np.asarray(raw_img), tracker_report))
    except Exception:
        base = _to_bgr(raw_img)
    return _banner(base, lines)


# ---------------------------------------------------------------------------
# Stockfish verification
# ---------------------------------------------------------------------------


def verify_stockfish(executable: str | Path | None, *, output_dir: Path | None = None) -> dict:
    """UCI handshake + one legal move from the start position; records engine id and binary hash."""
    import os
    import shutil

    import chess
    import chess.engine

    path = executable or os.environ.get("STOCKFISH_EXECUTABLE") or shutil.which("stockfish")
    res: dict = {"status": "STOCKFISH_NOT_FOUND", "searched": {
        "argument": str(executable) if executable else None,
        "STOCKFISH_EXECUTABLE": os.environ.get("STOCKFISH_EXECUTABLE"),
        "PATH": shutil.which("stockfish"),
    }, "hardware_commands": 0}
    if path is not None:
        p = Path(path).expanduser().resolve(strict=True)
        t0 = time.monotonic()
        with chess.engine.SimpleEngine.popen_uci(str(p), timeout=10.0) as eng:
            eng.ping()  # isready / readyok
            board = chess.Board()
            played = eng.play(board, chess.engine.Limit(time=0.1))
            legal = played.move in board.legal_moves
            res = {
                "status": "STOCKFISH_UCI_VERIFIED" if legal else "STOCKFISH_ILLEGAL_MOVE",
                "executable": str(p),
                "sha256": _sha256_file(p),
                "engine_id": dict(eng.id),
                "uci_handshake": "uciok+readyok",
                "start_position_bestmove": played.move.uci() if played.move else None,
                "bestmove_legal": bool(legal),
                "elapsed_s": round(time.monotonic() - t0, 3),
                "hardware_commands": 0,
            }
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def run_discover_piece_identities(
    config: CameraInputConfig,
    *,
    external_anchors_path: Path,
    intrinsics_path: Path | None,
    expected_placement: dict[str, str],
    heights,
    output_dir: Path,
    min_stable_frames: int = 10,
    headless: bool = False,
    max_frames: int = 0,
    capture_factory=None,
) -> dict:
    from .piece_identity import PieceIdentityDiscovery

    tracker = build_plain_board_tracker(
        external_anchors_path=external_anchors_path,
        intrinsics_path=intrinsics_path,
        piece_registry=AprilTag32PieceRegistry(pieces_by_tag_id={}),
    )
    disc = PieceIdentityDiscovery(tracker, expected_placement, heights,
                                  min_stable_frames=min_stable_frames)
    rec = _Recorder(output_dir)
    saved = {"first": False}

    def on_frame(pkt):
        r = disc.observe_frame(pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index)
        rec.log(r)
        bound = disc.is_bound
        lines = [
            "PIECE IDENTITY DISCOVERY (camera only, no robot)",
            f"bound {r.get('bound_tag_count', 0)}/{len(expected_placement)}  "
            f"stable {r.get('consecutive_stable_frames', 0)}/{min_stable_frames}",
            ("BOUND - press Q" if bound else f"status: {r.get('rejection_reason') or 'collecting'}"),
        ]
        ann = _banner(_to_bgr(pkt.image), lines)
        if not saved["first"]:
            rec.screenshot("discovery_first_frame.png", ann)
            saved["first"] = True
        if bound:
            rec.screenshot("discovery_bound.png", ann)
        return r, ann, bound

    try:
        loop = _run_loop(config, recorder=rec, on_frame=on_frame, headless=headless,
                         max_frames=max_frames, window_name="Piece identity discovery (Q=quit)",
                         capture_factory=capture_factory)
    finally:
        rec.close()
    result = {**disc.result(), **loop, "screenshots": rec.screenshots,
              "expected_placement": dict(sorted(expected_placement.items()))}
    if disc.is_bound:
        doc = disc.registry_document()
        (Path(output_dir) / "piece_registry.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        result["piece_registry_path"] = str(Path(output_dir) / "piece_registry.json")
    (Path(output_dir) / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_sha256sums(output_dir)
    return result


def run_track_piece_set(
    config: CameraInputConfig,
    *,
    external_anchors_path: Path,
    intrinsics_path: Path | None,
    piece_registry: AprilTag32PieceRegistry,
    output_dir: Path,
    min_stable_frames: int = 3,
    removed_after_unseen_frames: int = 15,
    max_stationary_drift_mm: float = 6.0,
    headless: bool = False,
    max_frames: int = 0,
    capture_factory=None,
) -> dict:
    from .piece_identity import StagedPieceTrackingSession

    tracker = build_plain_board_tracker(
        external_anchors_path=external_anchors_path,
        intrinsics_path=intrinsics_path,
        piece_registry=piece_registry,
        min_stable_frames=min_stable_frames,
    )
    sess = StagedPieceTrackingSession(tracker, removed_after_unseen_frames=removed_after_unseen_frames,
                                      max_stationary_drift_mm=max_stationary_drift_mm)
    rec = _Recorder(output_dir)
    last_settled = {"img": None}
    faults: list[dict] = []

    def on_frame(pkt):
        try:
            rep = tracker.process_frame(pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index)
        except SafetyFault as exc:
            st = {"status": "FRAME_REJECTED", "frame_index": pkt.frame_index, "detail": str(exc)}
            faults.append(st)
            rec.log(st)
            return st, _banner(_to_bgr(pkt.image), ["FRAME REJECTED", str(exc)[:100]]), False
        st = sess.process_report(rep)
        rec.log({"session": st, "frame": rep.to_dict()})
        lines = [f"STAGED TRACKING {len(piece_registry.tag_ids)} pieces (camera only)",
                 f"status: {st['status']}",
                 f"accepted moves: {sum(1 for h in sess.history if h.get('event') == 'move_accepted')}"]
        ann = _overlay_for(rep, pkt.image, lines)
        if st["status"] == "MOVE_ACCEPTED":
            n = st["ply"]
            if last_settled["img"] is not None:
                rec.screenshot(f"move_{n:03d}_before.png", last_settled["img"])
            rec.screenshot(f"move_{n:03d}_after.png", ann)
        if st["status"] in ("START_POSITION_REGISTERED", "NO_CHANGE", "MOVE_ACCEPTED"):
            last_settled["img"] = ann
            if st["status"] == "START_POSITION_REGISTERED":
                rec.screenshot("start_position.png", ann)
        return st, ann, False

    try:
        loop = _run_loop(config, recorder=rec, on_frame=on_frame, headless=headless,
                         max_frames=max_frames, window_name="Staged piece tracking (Q=quit)",
                         capture_factory=capture_factory)
    finally:
        rec.close()
    result = {
        "status": "STAGED_TRACKING_COMPLETED",
        "piece_count": len(piece_registry.tag_ids),
        "start_registered": sess.baseline_tag_by_square is not None,
        "final_tag_by_square": dict(sorted((sess.baseline_tag_by_square or {}).items())),
        "history": sess.history,
        "frame_faults": faults[-50:],
        "frame_fault_count": len(faults),
        "screenshots": rec.screenshots,
        **loop,
        "hardware_commands": 0,
    }
    (Path(output_dir) / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _write_sha256sums(output_dir)
    return result


def run_human_game(
    config: CameraInputConfig,
    *,
    external_anchors_path: Path,
    intrinsics_path: Path | None,
    piece_registry: AprilTag32PieceRegistry,
    output_dir: Path,
    stockfish_path: str | Path | None,
    human_color: str = "white",
    engine_think_time_s: float = 0.5,
    min_stable_frames: int = 3,
    removed_after_unseen_frames: int = 15,
    headless: bool = False,
    max_frames: int = 0,
    allow_mock_engine: bool = False,
    capture_factory=None,
) -> dict:
    from .coordinator import CameraChessGameSession

    sf = None
    if not allow_mock_engine:
        sf = verify_stockfish(stockfish_path)
        if sf["status"] != "STOCKFISH_UCI_VERIFIED":
            raise SafetyFault(f"Stockfish not verified: {sf['status']}")
    tracker = build_plain_board_tracker(
        external_anchors_path=external_anchors_path,
        intrinsics_path=intrinsics_path,
        piece_registry=piece_registry,
        min_stable_frames=min_stable_frames,
    )
    game = CameraChessGameSession(
        tracker,
        stockfish_path=(sf or {}).get("executable"),
        human_color=human_color,
        engine_think_time_s=engine_think_time_s,
        removed_after_unseen_frames=removed_after_unseen_frames,
        allow_mock_engine=allow_mock_engine,
    )
    rec = _Recorder(output_dir)
    last_settled = {"img": None}
    faults: list[dict] = []

    def on_frame(pkt):
        try:
            rep = tracker.process_frame(pkt.image, timestamp_s=pkt.timestamp_s, frame_index=pkt.frame_index)
        except SafetyFault as exc:
            st = {"status": "FRAME_REJECTED", "frame_index": pkt.frame_index, "detail": str(exc)}
            faults.append(st)
            rec.log(st)
            return st, _banner(_to_bgr(pkt.image), ["FRAME REJECTED", str(exc)[:100]]), False
        st = game.process_report(rep)
        rec.log({"game": st, "frame": rep.to_dict()})
        todo = (f"ENGINE MOVE -> play {game.pending_engine_uci}" if game.pending_engine_uci
                else f"{st['turn'].upper()} (human) to move")
        lines = ["CAMERA-ONLY GAME - human moves all pieces, no robot",
                 f"{st['status']}   ply {st['ply_count']}", todo]
        if st.get("hold_reasons"):
            lines.append("HOLD: " + "; ".join(st["hold_reasons"])[:100])
        if st["status"].endswith("RESTORE_POSITION"):
            lines.append("RESTORE THE LAST ACCEPTED POSITION")
        ann = _overlay_for(rep, pkt.image, lines)
        if st["status"] == "START_POSITION_REGISTERED":
            rec.screenshot("start_position.png", ann)
            last_settled["img"] = ann
        if st["status"] == "MOVE_RECONCILED":
            n = st["move"]["ply"]
            if last_settled["img"] is not None:
                rec.screenshot(f"ply_{n:03d}_before.png", last_settled["img"])
            rec.screenshot(f"ply_{n:03d}_after_{st['move']['uci']}.png", ann)
            last_settled["img"] = ann
        elif st["status"] == "WAITING_FOR_MOVE":
            last_settled["img"] = ann
        stop = st["status"] in ("GAME_OVER", "PROMOTION_NOT_SUPPORTED_STOPPED") or game.game_over is not None
        return st, ann, stop

    try:
        loop = _run_loop(config, recorder=rec, on_frame=on_frame, headless=headless,
                         max_frames=max_frames, window_name="Camera-only chess game (Q=quit)",
                         capture_factory=capture_factory)
    finally:
        rec.close()
    (Path(output_dir) / "game.pgn").write_text(game.pgn() + "\n", encoding="utf-8")
    result = {
        "status": "CAMERA_ONLY_GAME_RECORDED",
        "physical_robot_commands": 0,
        "hardware_commands": 0,
        "stockfish": sf,
        "engine_id": game.engine_id,
        "human_color": human_color,
        "moves": game.moves,
        "final_fen": game.workflow.board.fen(),
        "game_over": game.game_over,
        "last_status": game.last_status,
        "frame_faults": faults[-50:],
        "frame_fault_count": len(faults),
        "screenshots": rec.screenshots,
        **loop,
    }
    (Path(output_dir) / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _write_sha256sums(output_dir)
    return result


# ---------------------------------------------------------------------------
# Independent motion witness (camera measurement of a tag fixed to the robot)
# ---------------------------------------------------------------------------


def estimate_tag_pose_board_mm(
    marker,
    *,
    tag_size_mm: float,
    intrinsics: CameraIntrinsics,
    camera_T_board,
    undistortion_applied: bool,
) -> dict:
    """6-DOF solvePnP of a single square tag -> centre (mm) and orientation in board frame.

    Tries both corner windings and keeps the lower reprojection error.
    Returns dict with xyz_board_mm, board_R_tag, board_yaw_deg, board_normal_z,
    and reprojection_rmse_px.
    """
    if cv2 is None or not hasattr(cv2, "solvePnP"):
        raise SafetyFault("OpenCV solvePnP unavailable for witness-tag measurement")
    s = float(tag_size_mm) / 2000.0
    obj = np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)
    img = np.asarray(marker.corners_uv, dtype=np.float64).reshape(4, 2)
    k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=np.float64)
    d_vec = (
        np.zeros(5, dtype=np.float64)
        if undistortion_applied
        else np.asarray(intrinsics.distortion_coeffs, dtype=np.float64)
    )
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", getattr(cv2, "SOLVEPNP_ITERATIVE", 0))
    best = None
    for cand in (img, img[::-1].copy()):
        ok, rvec, tvec = cv2.solvePnP(obj, cand, k_mat, d_vec, flags=flag)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, k_mat, d_vec)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - cand) ** 2, axis=1))))
        if best is None or err < best[2]:
            best = (rvec.flatten(), tvec.flatten(), err)
    if best is None or float(best[1][2]) <= 0.0:
        raise SafetyFault("Witness tag pose could not be estimated")
    rvec_best, tvec_best, err_best = best
    t_cb = np.asarray(camera_T_board, dtype=float)
    r_cb = t_cb[:3, :3]
    p_board_mm = (r_cb.T @ (tvec_best - t_cb[:3, 3])) * 1000.0
    r_cam_tag, _ = cv2.Rodrigues(rvec_best)
    r_board_tag = r_cb.T @ r_cam_tag
    board_yaw_deg = float(
        math.degrees(math.atan2(float(r_board_tag[1, 0]), float(r_board_tag[0, 0])))
    )
    board_normal_z = float(r_board_tag[2, 2])
    return {
        "xyz_board_mm": [float(p_board_mm[0]), float(p_board_mm[1]), float(p_board_mm[2])],
        "board_R_tag": r_board_tag.tolist(),
        "board_yaw_deg": round(board_yaw_deg, 4),
        "board_normal_z": round(board_normal_z, 4),
        "reprojection_rmse_px": round(err_best, 4),
    }


def estimate_tag_center_board_mm(
    marker,
    *,
    tag_size_mm: float,
    intrinsics: CameraIntrinsics,
    camera_T_board,
    undistortion_applied: bool,
) -> tuple[np.ndarray, float]:
    """6-DOF solvePnP of a single square tag -> its centre in the board frame (mm).

    Tries both corner windings and keeps the lower reprojection error.
    Returns (xyz_board_mm, reprojection_rmse_px).
    """
    pose = estimate_tag_pose_board_mm(
        marker,
        tag_size_mm=tag_size_mm,
        intrinsics=intrinsics,
        camera_T_board=camera_T_board,
        undistortion_applied=undistortion_applied,
    )
    return (
        np.asarray(pose["xyz_board_mm"], dtype=np.float64),
        float(pose["reprojection_rmse_px"]),
    )


def measure_witness_tag_frames(
    tracker: AprilTagBoardAndPieceTracker,
    frames,
    *,
    witness_tag_id: int,
    tag_size_mm: float,
    max_reprojection_px: float = 2.0,
) -> dict:
    """Average the witness tag centre and yaw (board frame, mm / deg) over `frames`.

    The board is re-localized from the external anchors in every frame, so a bumped camera
    does not masquerade as robot motion. Frames without a live (non-cached) board pose or with
    a poor tag fit are excluded and counted.
    """
    from .camera_pipeline import detect_apriltag_36h11_markers
    from .piece_identity import ROLE_ROBOT_WITNESS, tag_role

    if tag_role(witness_tag_id) != ROLE_ROBOT_WITNESS:
        raise SafetyFault(
            f"Witness tag ID {witness_tag_id} is not in the robot witness block (90..99)"
        )
    if tracker.intrinsics is None:
        raise SafetyFault("Witness measurement requires calibrated intrinsics")
    samples, yaws_deg, normals_z, rejected = [], [], [], {}
    for idx, (image, ts) in enumerate(frames):
        work = np.asarray(image)
        if tracker.undistort_processor is not None:
            work = tracker.undistort_processor.undistort_frame(work)
        try:
            markers = detect_apriltag_36h11_markers(work)
            board_obs, cached, _ = tracker._localize_board_for_frame(
                work, markers, timestamp_s=float(ts), f_idx=idx, reject_unregistered_tags=False
            )
        except SafetyFault as exc:
            rejected[str(idx)] = f"board_or_detection_fault: {exc}"[:160]
            continue
        if cached or board_obs.camera_T_board is None:
            rejected[str(idx)] = "no_live_board_pose"
            continue
        wm = [m for m in markers if int(m.marker_id) == int(witness_tag_id)]
        if len(wm) != 1:
            rejected[str(idx)] = f"witness_tag_seen_{len(wm)}_times"
            continue
        pose = estimate_tag_pose_board_mm(
            wm[0],
            tag_size_mm=tag_size_mm,
            intrinsics=tracker.intrinsics,
            camera_T_board=board_obs.camera_T_board,
            undistortion_applied=tracker.undistort_processor is not None,
        )
        err = float(pose["reprojection_rmse_px"])
        if err > max_reprojection_px:
            rejected[str(idx)] = f"tag_reprojection_{err:.2f}px"
            continue
        samples.append(np.asarray(pose["xyz_board_mm"], dtype=np.float64))
        yaws_deg.append(float(pose["board_yaw_deg"]))
        normals_z.append(float(pose["board_normal_z"]))
    if not samples:
        return {"status": "WITNESS_NOT_MEASURED", "valid_frames": 0, "rejected_frames": rejected,
                "hardware_commands": 0}
    arr = np.asarray(samples)
    std_xyz = arr.std(axis=0)
    yaw_arr = np.asarray(yaws_deg, dtype=np.float64)
    mean_yaw_deg = float(
        math.degrees(
            math.atan2(
                float(np.mean(np.sin(np.radians(yaw_arr)))),
                float(np.mean(np.cos(np.radians(yaw_arr)))),
            )
        )
    )
    wrapped_diff = ((yaw_arr - mean_yaw_deg + 180.0) % 360.0) - 180.0
    std_yaw_deg = float(np.std(wrapped_diff))
    return {
        "status": "WITNESS_TAG_MEASURED",
        "witness_tag_id": int(witness_tag_id),
        "tag_size_mm": float(tag_size_mm),
        "valid_frames": int(len(arr)),
        "rejected_frame_count": len(rejected),
        "rejected_frames": rejected,
        "mean_board_xyz_mm": [round(float(v), 3) for v in arr.mean(axis=0)],
        "std_board_xyz_mm": [round(float(v), 3) for v in std_xyz],
        "max_std_xyz_mm": round(float(np.max(std_xyz)), 3),
        "mean_board_yaw_deg": round(mean_yaw_deg, 4),
        "std_board_yaw_deg": round(std_yaw_deg, 4),
        "mean_board_normal_z": round(float(np.mean(normals_z)), 4),
        "hardware_commands": 0,
    }


def compare_witness_measurements(
    before: dict, after: dict, *, expected_delta_mm: tuple[float, float, float] | None = None,
    tolerance_mm: float = 1.0, min_frames: int = 10,
) -> dict:
    """Independent displacement check: after - before in the board frame.

    PASS needs both measurements valid with >= `min_frames`, and, when an expected delta is
    given, |measured - expected| <= tolerance on the vector norm. Expected delta must be in
    the BOARD frame (convert robot-frame steps once robot_T_board is calibrated; until then,
    compare magnitudes only: pass `expected_delta_mm=None` and read `measured_norm_mm`).
    """
    for name, m in (("before", before), ("after", after)):
        if m.get("status") != "WITNESS_TAG_MEASURED" or int(m.get("valid_frames", 0)) < min_frames:
            return {"status": "WITNESS_COMPARISON_INVALID",
                    "reason": f"{name} measurement invalid or < {min_frames} frames",
                    "physical_movement_status": "PHYSICAL_MOVEMENT_UNVERIFIED"}
    b = np.asarray(before["mean_board_xyz_mm"], dtype=float)
    a = np.asarray(after["mean_board_xyz_mm"], dtype=float)
    sb = np.asarray(before["std_board_xyz_mm"], dtype=float) / math.sqrt(before["valid_frames"])
    sa = np.asarray(after["std_board_xyz_mm"], dtype=float) / math.sqrt(after["valid_frames"])
    d = a - b
    out = {
        "measured_delta_board_mm": [round(float(v), 3) for v in d],
        "measured_norm_mm": round(float(np.linalg.norm(d)), 3),
        "standard_error_xyz_mm": [round(float(v), 3) for v in np.sqrt(sa ** 2 + sb ** 2)],
        "tolerance_mm": float(tolerance_mm),
        "hardware_commands": 0,
    }
    if expected_delta_mm is None:
        out.update({"status": "WITNESS_DISPLACEMENT_MEASURED_NO_EXPECTATION",
                    "physical_movement_status": "PHYSICAL_DISPLACEMENT_OBSERVED_UNCOMPARED"})
        return out
    e = np.asarray(expected_delta_mm, dtype=float)
    err = float(np.linalg.norm(d - e))
    passed = err <= float(tolerance_mm)
    out.update({
        "expected_delta_board_mm": [float(v) for v in e],
        "vector_error_mm": round(err, 3),
        "status": "WITNESS_DISPLACEMENT_PASS" if passed else "WITNESS_DISPLACEMENT_FAIL",
        "physical_movement_status": (
            "PHYSICAL_MOVEMENT_INDEPENDENTLY_VERIFIED" if passed else "PHYSICAL_MOVEMENT_MISMATCH"
        ),
    })
    return out


def run_measure_witness_tag(
    config: CameraInputConfig,
    *,
    external_anchors_path: Path,
    intrinsics_path: Path,
    witness_tag_id: int,
    tag_size_mm: float,
    n_frames: int,
    output_dir: Path,
    capture_factory=None,
) -> dict:
    tracker = build_plain_board_tracker(
        external_anchors_path=external_anchors_path,
        intrinsics_path=intrinsics_path,
        piece_registry=AprilTag32PieceRegistry(pieces_by_tag_id={}),
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise SafetyFault(f"Refusing to overwrite existing evidence {out / 'result.json'}")
    frames = []
    source = CameraSource(config, capture_factory=capture_factory)
    source.open()
    try:
        while len(frames) < int(n_frames):
            pkt = source.read_frame()
            if pkt is None:
                break
            frames.append((pkt.image, pkt.timestamp_s))
    finally:
        source.close()
    if frames:
        save_png_image(out / "first_frame.png", _to_bgr(frames[0][0]))
        save_png_image(out / "last_frame.png", _to_bgr(frames[-1][0]))
    res = measure_witness_tag_frames(
        tracker, frames, witness_tag_id=witness_tag_id, tag_size_mm=tag_size_mm
    )
    res["frames_captured"] = len(frames)
    (out / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _write_sha256sums(out)
    return res
