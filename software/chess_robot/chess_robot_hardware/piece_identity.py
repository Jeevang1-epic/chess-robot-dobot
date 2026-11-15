"""AprilTag ID namespace, camera-observed piece identity binding, and settled board-change logic.

Perception-only module: it never opens a serial port or commands a robot.

Design rules (fail closed):
  * A marker ID never encodes piece type. Identity is bound from a verified starting placement
    observed by the camera (`PieceIdentityDiscovery`), then persisted as a piece registry.
  * Every marker ID has exactly one role (`TAG_ID_RANGES`). Pieces may only use the movable
    piece block (100..131) or the spare promotion block (132..139).
  * Chess state is only advanced from *settled* observations (`evaluate_settle_state`):
    no MOVING tracks, no rejected/ambiguous tags, live (non-cached) board localization, and
    any unseen piece unseen long enough to count as removed rather than hand-occluded.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .camera_pipeline import (
    AprilTag32BoardAndPieceFrameReport,
    AprilTag32PieceRegistry,
    AprilTag32PieceSpec,
    AprilTagBoardAndPieceTracker,
    CameraIntrinsics,
    _project_image_uv_to_board_xyz_m,
    detect_apriltag_36h11_markers,
)
from .safety import SafetyFault
from chess_robot_core import square_position

# ---------------------------------------------------------------------------
# 1. Marker ID namespace
# ---------------------------------------------------------------------------

NAMESPACE_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "apriltag_id_namespace.json"
)

ROLE_PRINTED_BOARD_SQUARE = "printed_board_square"
ROLE_EXTERNAL_ANCHOR = "external_board_anchor"
ROLE_RESERVED_ANCHOR = "reserved_future_anchor"
ROLE_ROBOT_WITNESS = "robot_witness_calibration"
ROLE_MOVABLE_PIECE = "movable_piece"
ROLE_SPARE_PIECE = "spare_promotion_piece"
ROLE_LEGACY_SAMPLE = "legacy_sample_print"
ROLE_UNALLOCATED = "unallocated"

# (role, first_id, last_id) inclusive; ranges must be disjoint (checked at import).
TAG_ID_RANGES: tuple[tuple[str, int, int], ...] = (
    (ROLE_PRINTED_BOARD_SQUARE, 0, 31),
    (ROLE_EXTERNAL_ANCHOR, 40, 43),
    (ROLE_RESERVED_ANCHOR, 44, 63),
    (ROLE_ROBOT_WITNESS, 90, 99),
    (ROLE_MOVABLE_PIECE, 100, 131),
    (ROLE_SPARE_PIECE, 132, 139),
    (ROLE_LEGACY_SAMPLE, 173, 180),
    (ROLE_LEGACY_SAMPLE, 196, 200),
)
PIECE_TAG_ROLES = frozenset({ROLE_MOVABLE_PIECE, ROLE_SPARE_PIECE})
MOVABLE_PIECE_TAG_IDS: tuple[int, ...] = tuple(range(100, 132))
SPARE_PIECE_TAG_IDS: tuple[int, ...] = tuple(range(132, 140))


def _check_ranges_disjoint() -> None:
    seen: dict[int, str] = {}
    for role, lo, hi in TAG_ID_RANGES:
        if lo > hi:
            raise SafetyFault(f"Invalid tag ID range {role}: {lo}..{hi}")
        for tid in range(lo, hi + 1):
            if tid in seen:
                raise SafetyFault(
                    f"Tag ID namespace collision: ID {tid} is both {seen[tid]!r} and {role!r}"
                )
            seen[tid] = role


_check_ranges_disjoint()


def tag_role(tag_id: int) -> str:
    """Return the single role allocated to `tag_id` (ROLE_UNALLOCATED if none)."""
    tid = int(tag_id)
    for role, lo, hi in TAG_ID_RANGES:
        if lo <= tid <= hi:
            return role
    return ROLE_UNALLOCATED


def namespace_to_dict() -> dict:
    return {
        "schema_version": 1,
        "marker_family": "tag36h11",
        "description": (
            "Single-role allocation of tag36h11 IDs. Marker IDs never encode piece type; "
            "piece identity is bound from the camera-observed starting placement."
        ),
        "ranges": [
            {"role": role, "first_id": lo, "last_id": hi} for role, lo, hi in TAG_ID_RANGES
        ],
    }


def load_namespace_config(path: str | Path = NAMESPACE_CONFIG_PATH) -> dict:
    """Load the namespace JSON and fail closed if it disagrees with the enforced code table."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    file_ranges = [
        (str(r["role"]), int(r["first_id"]), int(r["last_id"])) for r in data.get("ranges", [])
    ]
    if file_ranges != list(TAG_ID_RANGES):
        raise SafetyFault(
            f"AprilTag namespace config {path} disagrees with enforced TAG_ID_RANGES"
        )
    return data


def validate_piece_registry_namespace(
    registry: AprilTag32PieceRegistry, *, allow_spare_pieces: bool = True
) -> None:
    """Fail closed unless every registered piece tag lies in the piece (or spare) block."""
    allowed = {ROLE_MOVABLE_PIECE} | ({ROLE_SPARE_PIECE} if allow_spare_pieces else set())
    bad = {
        tid: tag_role(tid) for tid in sorted(registry.tag_ids) if tag_role(tid) not in allowed
    }
    if bad:
        raise SafetyFault(
            "Piece registry uses tag IDs outside the movable-piece namespace: "
            + ", ".join(f"{tid} ({role})" for tid, role in bad.items())
        )


def print_allocation_plan() -> dict:
    """Printable allocation: 32 piece IDs + 8 spares. Square/type is bound at setup, not by ID."""
    return {
        "status": "PIECE_TAG_PRINT_ALLOCATION",
        "marker_family": "tag36h11",
        "movable_piece_tag_ids": list(MOVABLE_PIECE_TAG_IDS),
        "spare_promotion_tag_ids": list(SPARE_PIECE_TAG_IDS),
        "binding_rule": (
            "Any piece may carry any ID from the movable block; color/type/square are bound "
            "from the verified starting position by discover-piece-identities."
        ),
        "suggested_physical_labelling": (
            "Write the ID in small pencil on the underside of each piece after binding, for "
            "operator traceability only. Software never trusts the label."
        ),
        "reserved_do_not_use_on_pieces": [
            {"role": role, "first_id": lo, "last_id": hi}
            for role, lo, hi in TAG_ID_RANGES
            if role not in PIECE_TAG_ROLES
        ],
    }


# ---------------------------------------------------------------------------
# 2. Measured piece heights
# ---------------------------------------------------------------------------

PIECE_TYPES = ("P", "N", "B", "R", "Q", "K")


@dataclass(frozen=True)
class PieceHeightTable:
    """Tag-plane height above the board surface for each piece type (mm, caliper-measured).

    `ruler_verified=False` marks provisional values; such registries are flagged as not
    suitable for robot targeting (`robot_targeting_allowed=False`).
    """

    tag_height_mm_by_type: dict[str, float]
    ruler_verified: bool = False
    source: str = "unspecified"

    def __post_init__(self):
        clean: dict[str, float] = {}
        for k, v in (self.tag_height_mm_by_type or {}).items():
            key = str(k).upper()
            if key not in PIECE_TYPES:
                raise SafetyFault(f"Unknown piece type {k!r} in height table")
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 200.0:
                raise SafetyFault(f"Invalid tag height {v!r} mm for piece type {key}")
            clean[key] = fv
        object.__setattr__(self, "tag_height_mm_by_type", clean)

    def height_for(self, symbol: str) -> float:
        key = str(symbol).upper()
        if key not in self.tag_height_mm_by_type:
            raise SafetyFault(f"No measured tag height for piece type {key!r}")
        return self.tag_height_mm_by_type[key]

    @classmethod
    def from_dict(cls, data: dict) -> "PieceHeightTable":
        return cls(
            tag_height_mm_by_type=dict(data.get("tag_height_mm_by_type") or {}),
            ruler_verified=bool(data.get("ruler_verified", False)),
            source=str(data.get("source", "unspecified")),
        )

    def to_dict(self) -> dict:
        return {
            "tag_height_mm_by_type": dict(sorted(self.tag_height_mm_by_type.items())),
            "ruler_verified": bool(self.ruler_verified),
            "source": self.source,
        }


def parse_expected_placement(board_fen_or_placement: str) -> dict[str, str]:
    """Parse a FEN or FEN piece-placement field (subsets allowed, kings not required)."""
    import chess

    placement = str(board_fen_or_placement).strip().split(" ")[0]
    try:
        bb = chess.BaseBoard(placement)
    except ValueError as exc:
        raise SafetyFault(f"Invalid expected placement {board_fen_or_placement!r}: {exc}")
    out = {chess.square_name(sq): pc.symbol() for sq, pc in bb.piece_map().items()}
    if not out:
        raise SafetyFault("Expected placement contains no pieces")
    if len(out) > len(MOVABLE_PIECE_TAG_IDS):
        raise SafetyFault("Expected placement has more pieces than movable tag IDs")
    return out


# ---------------------------------------------------------------------------
# 3. Identity discovery from the verified starting placement
# ---------------------------------------------------------------------------


class PieceIdentityDiscovery:
    """Bind each observed movable tag to (square, color, type) from an expected placement.

    For each detected piece tag and each candidate piece type, the tag centre is projected to
    the board at that type's measured tag height. A hypothesis is accepted only if the tag
    then lands cleanly inside a square whose expected piece has that type. A tag must have
    exactly one accepted hypothesis; the full binding must be identical for
    `min_stable_frames` consecutive live frames and cover every expected square exactly once.

    Observational problems never raise: the frame is rejected, the stability counter resets,
    and the reason is reported. Only configuration errors raise SafetyFault.
    """

    def __init__(
        self,
        tracker: AprilTagBoardAndPieceTracker,
        expected_placement: dict[str, str],
        heights: PieceHeightTable,
        *,
        min_stable_frames: int = 5,
        allow_spare_pieces_on_board: bool = False,
    ) -> None:
        if tracker.resolved_board_mode != "plain_external_anchors":
            raise SafetyFault(
                "Piece identity discovery requires plain_external_anchors board mode"
            )
        if not expected_placement:
            raise SafetyFault("Expected placement is empty")
        for sq, sym in expected_placement.items():
            heights.height_for(sym)  # every expected type needs a height
        self.tracker = tracker
        self.expected_placement = dict(expected_placement)
        self.heights = heights
        self.min_stable_frames = max(1, int(min_stable_frames))
        self.allow_spare_pieces_on_board = bool(allow_spare_pieces_on_board)
        self._types_present = sorted({s.upper() for s in self.expected_placement.values()})
        self._last_binding: dict[int, str] | None = None
        self._consecutive = 0
        self._frame_counter = 0
        self._stable_frame_sha256: list[str] = []
        self.frame_records: list[dict] = []

    def _reset(self) -> None:
        self._last_binding = None
        self._consecutive = 0
        self._stable_frame_sha256 = []

    def observe_frame(
        self, image: np.ndarray, *, timestamp_s: float, frame_index: int | None = None
    ) -> dict:
        f_idx = self._frame_counter if frame_index is None else int(frame_index)
        self._frame_counter = f_idx + 1
        tr = self.tracker
        work_img = np.asarray(image)
        if tr.undistort_processor is not None:
            work_img = tr.undistort_processor.undistort_frame(work_img)
        elif tr.intrinsics is not None:
            tr.intrinsics.validate_frame_resolution(work_img)
        frame_sha = hashlib.sha256(np.ascontiguousarray(work_img).tobytes()).hexdigest()

        rec: dict = {
            "event": "PIECE_IDENTITY_DISCOVERY_FRAME",
            "frame_index": f_idx,
            "timestamp_s": round(float(timestamp_s), 6),
            "frame_sha256": frame_sha,
        }

        def _reject(reason: str, **extra) -> dict:
            self._reset()
            rec.update({"accepted": False, "rejection_reason": reason, **extra})
            rec["consecutive_stable_frames"] = 0
            self.frame_records.append(rec)
            return rec

        try:
            markers = detect_apriltag_36h11_markers(work_img)
        except SafetyFault as exc:
            if "Duplicate" in str(exc):
                dup = [int(t) for t in str(exc).split() if t.isdigit()][:1]
                return _reject("duplicate_marker_ids", duplicate_ids=dup, detail=str(exc))
            return _reject("marker_detection_fault", detail=str(exc))
        ids = [int(m.marker_id) for m in markers]
        dups = sorted({i for i in ids if ids.count(i) > 1})
        if dups:
            return _reject("duplicate_marker_ids", duplicate_ids=dups)

        piece_markers = []
        role_violations: dict[int, str] = {}
        for m in markers:
            mid = int(m.marker_id)
            if mid in tr.external_anchor_tag_ids:
                continue
            role = tag_role(mid)
            if role == ROLE_MOVABLE_PIECE or (
                role == ROLE_SPARE_PIECE and self.allow_spare_pieces_on_board
            ):
                piece_markers.append(m)
            else:
                role_violations[mid] = role
        if role_violations:
            return _reject(
                "non_piece_marker_ids_in_view",
                non_piece_marker_roles={str(k): v for k, v in sorted(role_violations.items())},
            )

        try:
            board_obs, using_cached, source = tr._localize_board_for_frame(
                work_img,
                markers,
                timestamp_s=float(timestamp_s),
                f_idx=f_idx,
                reject_unregistered_tags=False,
            )
        except SafetyFault as exc:
            return _reject("board_not_localized", detail=str(exc))
        if using_cached:
            return _reject("board_reference_cached_not_live")

        h_i2b = board_obs.localization.h_image_to_board
        binding: dict[int, str] = {}
        per_tag: dict[str, dict] = {}
        tag_problems: dict[str, str] = {}
        for m in sorted(piece_markers, key=lambda x: int(x.marker_id)):
            mid = int(m.marker_id)
            conf = float(getattr(m, "confidence", 1.0))
            if not math.isfinite(conf) or conf < tr.min_piece_confidence:
                tag_problems[str(mid)] = "low_confidence"
                continue
            hyps = []
            for ptype in self._types_present:
                h_m = self.heights.height_for(ptype) / 1000.0
                x_m, y_m, _ = _project_image_uv_to_board_xyz_m(
                    m.center_uv[0],
                    m.center_uv[1],
                    h_image_to_board=h_i2b,
                    height_above_board_m=h_m,
                    camera_T_board=board_obs.camera_T_board,
                    intrinsics=tr.intrinsics,
                )
                sq, dist_mm, ambig, out = tr._classify_board_xy_m(x_m, y_m)
                if sq is None or ambig or out:
                    continue
                exp_sym = self.expected_placement.get(sq)
                if exp_sym is None or exp_sym.upper() != ptype:
                    continue
                hyps.append(
                    {
                        "square": sq,
                        "piece_symbol": exp_sym,
                        "tag_height_mm": self.heights.height_for(ptype),
                        "board_xy_mm": [round(x_m * 1000.0, 3), round(y_m * 1000.0, 3)],
                        "distance_to_square_center_mm": round(dist_mm, 3),
                    }
                )
            uniq_sq = {h["square"] for h in hyps}
            if not hyps:
                tag_problems[str(mid)] = "not_on_an_expected_square_of_matching_type"
                continue
            if len(uniq_sq) > 1:
                tag_problems[str(mid)] = "ambiguous_identity_multiple_squares"
                per_tag[str(mid)] = {"hypotheses": hyps}
                continue
            binding[mid] = hyps[0]["square"]
            per_tag[str(mid)] = hyps[0]

        sq_counts: dict[str, list[int]] = {}
        for tid, sq in binding.items():
            sq_counts.setdefault(sq, []).append(tid)
        conflicts = {sq: tids for sq, tids in sq_counts.items() if len(tids) > 1}
        rec["per_tag"] = per_tag
        if conflicts:
            return _reject("two_tags_bound_to_one_square", square_conflicts=conflicts)
        if tag_problems:
            return _reject("unbindable_piece_tags", tag_problems=tag_problems)

        if binding == self._last_binding:
            self._consecutive += 1
        else:
            self._consecutive = 1
            self._stable_frame_sha256 = []
        self._last_binding = dict(binding)
        self._stable_frame_sha256.append(frame_sha)
        self._stable_frame_sha256 = self._stable_frame_sha256[-self.min_stable_frames :]
        rec.update(
            {
                "accepted": True,
                "board_localization_source": source,
                "bound_tag_count": len(binding),
                "missing_expected_squares": sorted(
                    set(self.expected_placement) - set(binding.values())
                ),
                "consecutive_stable_frames": self._consecutive,
            }
        )
        self.frame_records.append(rec)
        return rec

    @property
    def is_bound(self) -> bool:
        return (
            self._last_binding is not None
            and self._consecutive >= self.min_stable_frames
            and len(self._last_binding) == len(self.expected_placement)
            and set(self._last_binding.values()) == set(self.expected_placement)
        )

    def result(self) -> dict:
        binding = self._last_binding or {}
        missing = sorted(set(self.expected_placement) - set(binding.values()))
        return {
            "status": "PIECE_IDENTITIES_BOUND" if self.is_bound else "PIECE_IDENTITIES_INCOMPLETE",
            "expected_piece_count": len(self.expected_placement),
            "bound_piece_count": len(binding),
            "consecutive_stable_frames": self._consecutive,
            "min_stable_frames": self.min_stable_frames,
            "missing_expected_squares": missing,
            "binding_square_by_tag_id": {str(t): s for t, s in sorted(binding.items())},
            "heights": self.heights.to_dict(),
            "robot_targeting_allowed": bool(self.is_bound and self.heights.ruler_verified),
            "frames_observed": self._frame_counter,
            "hardware_commands": 0,
        }

    def build_registry(self) -> AprilTag32PieceRegistry:
        if not self.is_bound:
            raise SafetyFault(
                f"Piece identities are not bound: {json.dumps(self.result()['missing_expected_squares'])} missing"
            )
        specs = {}
        for tid, sq in sorted(self._last_binding.items()):
            sym = self.expected_placement[sq]
            specs[tid] = AprilTag32PieceSpec(
                tag_id=tid,
                piece_symbol=sym,
                starting_square=sq,
                tag_height_mm=self.heights.height_for(sym),
            )
        reg = AprilTag32PieceRegistry(pieces_by_tag_id=specs)
        validate_piece_registry_namespace(reg, allow_spare_pieces=self.allow_spare_pieces_on_board)
        return reg

    def registry_document(self) -> dict:
        """Persistable registry with provenance (load back with `load_bound_piece_registry`)."""
        reg = self.build_registry()
        doc = reg.to_dict()
        doc.update(
            {
                "provenance": "camera_bound_from_verified_start_position",
                "expected_placement": dict(sorted(self.expected_placement.items())),
                "heights": self.heights.to_dict(),
                "robot_targeting_allowed": bool(self.heights.ruler_verified),
                "stable_frame_sha256": list(self._stable_frame_sha256),
                "namespace": namespace_to_dict(),
            }
        )
        return doc


def load_bound_piece_registry(path: str | Path) -> AprilTag32PieceRegistry:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("provenance") != "camera_bound_from_verified_start_position":
        raise SafetyFault(
            f"Piece registry {path} was not bound from a camera-verified start position"
        )
    reg = AprilTag32PieceRegistry.from_dict(data)
    validate_piece_registry_namespace(reg)
    return reg


# ---------------------------------------------------------------------------
# 4. Settle gate and settled board-change classification
# ---------------------------------------------------------------------------


def evaluate_settle_state(
    report: AprilTag32BoardAndPieceFrameReport,
    registry: AprilTag32PieceRegistry,
    *,
    removed_after_unseen_frames: int = 15,
    known_removed_tag_ids: frozenset[int] | set[int] = frozenset(),
) -> dict:
    """Decide whether a frame is settled enough to reconcile, or must HOLD.

    A piece unseen for fewer than `removed_after_unseen_frames` frames is treated as hand
    occlusion (HOLD). Unseen for longer, it is reported as `removed` (captured / taken off the
    board); the chess layer must then explain that removal with a unique legal move.
    """
    hold: list[str] = []
    moving, occluded, removed, never_seen = [], [], [], []
    captured = []
    if report.using_cached_board_reference:
        hold.append("board_reference_cached_not_live")
    if report.rejected_ambiguous_tag_ids:
        hold.append(f"rejected_or_ambiguous_tags {list(report.rejected_ambiguous_tag_ids)}")
    known_removed = {int(x) for x in known_removed_tag_ids}
    for tid in sorted(registry.tag_ids):
        if tid in known_removed:
            continue
        tr = report.piece_tracks.get(tid)
        if tr is None:
            never_seen.append(tid)
        elif tr.status == "MOVING":
            moving.append(tid)
        elif tr.status == "CAPTURED":
            captured.append(tid)
        elif tr.status == "OCCLUDED":
            if tr.frames_since_seen >= int(removed_after_unseen_frames):
                removed.append(tid)
            else:
                occluded.append(tid)
    if moving:
        hold.append(f"pieces_moving {moving}")
    if occluded:
        hold.append(f"pieces_occluded {occluded}")
    if never_seen:
        hold.append(f"pieces_never_seen {never_seen}")
    return {
        "settled": not hold,
        "hold_reasons": hold,
        "moving_tag_ids": moving,
        "occluded_tag_ids": occluded,
        "removed_tag_ids": sorted(set(removed) | set(captured)),
        "never_seen_tag_ids": never_seen,
        "frame_index": report.frame_index,
    }


def classify_settled_board_change(
    baseline_tag_by_square: dict[str, int],
    report: AprilTag32BoardAndPieceFrameReport,
    settle: dict,
) -> dict:
    """Classify a settled frame against the last accepted occupancy (no chess rules).

    Returns NO_CHANGE, SINGLE_PIECE_MOVE, CAPTURE_MOVE (mover lands where a removed piece
    stood), or UNEXPECTED_CHANGE. Never mutates the baseline.
    """
    if not settle.get("settled"):
        return {"classification": "HOLD", "hold_reasons": list(settle.get("hold_reasons", []))}
    base_sq_by_tag = {int(t): s for s, t in baseline_tag_by_square.items()}
    now_sq_by_tag = {int(t): s for s, t in report.stable_square_occupancy.items()}
    removed = sorted(t for t in base_sq_by_tag if t not in now_sq_by_tag)
    added = sorted(t for t in now_sq_by_tag if t not in base_sq_by_tag)
    moved = sorted(
        t for t in base_sq_by_tag if t in now_sq_by_tag and now_sq_by_tag[t] != base_sq_by_tag[t]
    )
    detail = {
        "moved_tag_ids": moved,
        "removed_tag_ids": removed,
        "added_tag_ids": added,
    }
    if not moved and not removed and not added:
        return {"classification": "NO_CHANGE", **detail}
    if added:
        return {
            "classification": "UNEXPECTED_CHANGE",
            "reason": "new_piece_tag_appeared",
            **detail,
        }
    if len(moved) == 1 and not removed:
        t = moved[0]
        return {
            "classification": "SINGLE_PIECE_MOVE",
            "tag_id": t,
            "from_square": base_sq_by_tag[t],
            "to_square": now_sq_by_tag[t],
            **detail,
        }
    if len(moved) == 1 and len(removed) == 1:
        t, v = moved[0], removed[0]
        if now_sq_by_tag[t] == base_sq_by_tag[v]:
            return {
                "classification": "CAPTURE_MOVE",
                "tag_id": t,
                "from_square": base_sq_by_tag[t],
                "to_square": now_sq_by_tag[t],
                "captured_tag_id": v,
                **detail,
            }
    return {
        "classification": "UNEXPECTED_CHANGE",
        "reason": "more_than_one_piece_changed_or_unexplained_removal",
        **detail,
    }


class StagedPieceTrackingSession:
    """Tracks a bound set of 4 / 8 / 32 pieces and accepts only single-piece moves or captures.

    Stationary pieces must keep their square and stay within `max_stationary_drift_mm` of their
    settled baseline position; otherwise the change is UNEXPECTED and the baseline is kept.
    """

    def __init__(
        self,
        tracker: AprilTagBoardAndPieceTracker,
        *,
        removed_after_unseen_frames: int = 15,
        max_stationary_drift_mm: float = 6.0,
    ) -> None:
        validate_piece_registry_namespace(tracker.piece_registry)
        self.tracker = tracker
        self.registry = tracker.piece_registry
        self.removed_after_unseen_frames = int(removed_after_unseen_frames)
        self.max_stationary_drift_mm = float(max_stationary_drift_mm)
        self.baseline_tag_by_square: dict[str, int] | None = None
        self.baseline_xy_mm: dict[int, tuple[float, float]] = {}
        self.removed_tag_ids: set[int] = set()
        self.history: list[dict] = []
        self.last_status: dict = {}

    def _expected_start(self) -> dict[str, int]:
        return {
            spec.starting_square: tid for tid, spec in self.registry.pieces_by_tag_id.items()
        }

    def process_report(self, report: AprilTag32BoardAndPieceFrameReport) -> dict:
        settle = evaluate_settle_state(
            report,
            self.registry,
            removed_after_unseen_frames=self.removed_after_unseen_frames,
            known_removed_tag_ids=self.removed_tag_ids,
        )
        now_xy = {
            tid: tr.last_board_xy_mm
            for tid, tr in report.piece_tracks.items()
            if tr.status == "STABLE"
        }
        if self.baseline_tag_by_square is None:
            if not settle["settled"]:
                status = {"status": "WAITING_FOR_SETTLED_START", **settle}
            elif dict(report.stable_square_occupancy) != self._expected_start():
                status = {
                    "status": "START_POSITION_MISMATCH",
                    "observed": dict(sorted(report.stable_square_occupancy.items())),
                    "expected": dict(sorted(self._expected_start().items())),
                }
            else:
                self.baseline_tag_by_square = dict(report.stable_square_occupancy)
                self.baseline_xy_mm = dict(now_xy)
                status = {"status": "START_POSITION_REGISTERED", "frame_index": report.frame_index}
                self.history.append({"event": "start_registered", **status})
            self.last_status = status
            return status

        change = classify_settled_board_change(self.baseline_tag_by_square, report, settle)
        cls = change["classification"]
        if cls in ("SINGLE_PIECE_MOVE", "CAPTURE_MOVE"):
            drifted = {}
            for tid, xy0 in self.baseline_xy_mm.items():
                if tid == change["tag_id"] or tid == change.get("captured_tag_id"):
                    continue
                if tid in now_xy:
                    d = math.hypot(now_xy[tid][0] - xy0[0], now_xy[tid][1] - xy0[1])
                    if d > self.max_stationary_drift_mm:
                        drifted[str(tid)] = round(d, 3)
            if drifted:
                change = {
                    **change,
                    "classification": "UNEXPECTED_CHANGE",
                    "reason": "stationary_piece_drifted",
                    "stationary_drift_mm": drifted,
                }
                cls = "UNEXPECTED_CHANGE"
        if cls in ("SINGLE_PIECE_MOVE", "CAPTURE_MOVE"):
            new_base = {s: t for s, t in self.baseline_tag_by_square.items()}
            new_base.pop(change["from_square"], None)
            if cls == "CAPTURE_MOVE":
                self.removed_tag_ids.add(int(change["captured_tag_id"]))
            new_base[change["to_square"]] = change["tag_id"]
            self.baseline_tag_by_square = new_base
            for tid in list(self.baseline_xy_mm):
                if tid in now_xy:
                    self.baseline_xy_mm[tid] = now_xy[tid]
            self.baseline_xy_mm.pop(change.get("captured_tag_id"), None)
            spec = self.registry.pieces_by_tag_id[change["tag_id"]]
            entry = {
                "event": "move_accepted",
                "ply": sum(1 for h in self.history if h.get("event") == "move_accepted") + 1,
                "frame_index": report.frame_index,
                "piece_symbol": spec.piece_symbol,
                "piece_color": spec.color,
                **change,
            }
            self.history.append(entry)
            status = {"status": "MOVE_ACCEPTED", **entry}
        elif cls == "UNEXPECTED_CHANGE":
            status = {"status": "UNEXPECTED_CHANGE_REJECTED", "frame_index": report.frame_index, **change}
            if not self.history or self.history[-1].get("status") != status["status"]:
                self.history.append({"event": "change_rejected", **status})
        else:
            status = {"status": cls, "frame_index": report.frame_index, **change}
        self.last_status = status
        return status


# ---------------------------------------------------------------------------
# 5. Optical visibility model for piece-top tags
# ---------------------------------------------------------------------------


def _project_board_point_to_image(
    p_board_m: np.ndarray, camera_T_board: np.ndarray, k_mat: np.ndarray
) -> tuple[float, float, float]:
    p_cam = camera_T_board[:3, :3] @ p_board_m + camera_T_board[:3, 3]
    uvw = k_mat @ p_cam
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2]), float(p_cam[2])


def assess_piece_tag_visibility(
    *,
    intrinsics: CameraIntrinsics,
    camera_T_board,
    square_size_mm: float,
    tag_black_border_side_mm: float,
    tag_heights_mm: dict[str, float],
    image_size_wh: tuple[int, int],
    min_px_per_cell: float = 4.0,
    neighbor_heights_mm: dict[str, float] | None = None,
    neighbor_piece_radius_mm: float = 14.0,
    squares: tuple[str, ...] | None = None,
) -> dict:
    """Predict per-square tag pixel size, foreshortening, view angle and parallax.

    Uses the *measured* camera pose (`camera_T_board`, from the anchor registration) and
    intrinsics. All piece dimensions are inputs; nothing is assumed. The neighbour line-of-
    sight check estimates whether a taller piece on the adjacent square towards the camera
    can hide this tag (approximation: neighbour as a vertical cylinder).
    """
    from chess_robot_core import BoardGeometry

    t_cb = np.asarray(camera_T_board, dtype=float)
    k_mat = np.asarray(intrinsics.camera_matrix_K, dtype=float)
    r_cb, p_cb = t_cb[:3, :3], t_cb[:3, 3]
    cam_b = -r_cb.T @ p_cb
    normal_sign = 1.0 if float(cam_b[2]) >= 0.0 else -1.0
    sq_m = float(square_size_mm) / 1000.0
    geom = BoardGeometry(sq_m, 0.01)  # only square-centre x/y are used; z comes from tag height
    half_tag_m = float(tag_black_border_side_mm) / 2000.0
    w_img, h_img = int(image_size_wh[0]), int(image_size_wh[1])
    neighbor_heights_mm = neighbor_heights_mm or tag_heights_mm
    all_sq = squares or tuple(f"{f}{r}" for r in "12345678" for f in "abcdefgh")

    rows = []
    worst: dict[str, dict] = {}
    for ptype, h_mm in sorted(tag_heights_mm.items()):
        z = normal_sign * float(h_mm) / 1000.0
        for sq in all_sq:
            cx, cy, _ = square_position(sq, geom)
            centre = np.array([cx, cy, z])
            corners = [
                centre + np.array([dx, dy, 0.0])
                for dx, dy in ((-half_tag_m, -half_tag_m), (half_tag_m, -half_tag_m),
                               (half_tag_m, half_tag_m), (-half_tag_m, half_tag_m))
            ]
            uvs = [_project_board_point_to_image(c, t_cb, k_mat) for c in corners]
            if any(d <= 0 for _, _, d in uvs):
                continue
            sides = [
                math.hypot(uvs[(i + 1) % 4][0] - uvs[i][0], uvs[(i + 1) % 4][1] - uvs[i][1])
                for i in range(4)
            ]
            u0, v0, depth = _project_board_point_to_image(centre, t_cb, k_mat)
            in_frame = all(0 <= u < w_img and 0 <= v < h_img for u, v, _ in uvs)
            ray = centre - cam_b
            horiz = math.hypot(ray[0], ray[1])
            view_angle_deg = math.degrees(math.atan2(horiz, abs(ray[2])))
            parallax_mm_per_mm = horiz / abs(ray[2]) if abs(ray[2]) > 1e-9 else float("inf")
            # Neighbour towards the camera (in board-plane direction of the camera)
            occl_by = None
            if horiz > 1e-9:
                dirx, diry = -ray[0] / horiz, -ray[1] / horiz
                f_i = "abcdefgh".index(sq[0]) + int(round(dirx))
                r_i = int(sq[1]) - 1 + int(round(diry))
                if 0 <= f_i < 8 and 0 <= r_i < 8:
                    nb = f"{'abcdefgh'[f_i]}{r_i + 1}"
                    nx, ny, _ = square_position(nb, geom)
                    dist_to_nb_edge_mm = (
                        math.hypot(nx - cx, ny - cy) * 1000.0
                        - neighbor_piece_radius_mm
                        - float(tag_black_border_side_mm) / 2.0
                    )
                    tan_el = abs(ray[2]) / horiz  # ray rises this much per unit horizontal
                    clear_height_mm = float(h_mm) + max(0.0, dist_to_nb_edge_mm) * tan_el
                    blockers = {
                        t: hh for t, hh in neighbor_heights_mm.items() if hh > clear_height_mm
                    }
                    if blockers:
                        occl_by = {"neighbor_square": nb, "blocking_types": sorted(blockers),
                                   "clear_height_mm": round(clear_height_mm, 1)}
            row = {
                "piece_type": ptype,
                "square": sq,
                "tag_height_mm": float(h_mm),
                "min_side_px": round(min(sides), 2),
                "max_side_px": round(max(sides), 2),
                "px_per_cell_min": round(min(sides) / 8.0, 2),
                "foreshortening_ratio": round(min(sides) / max(sides), 3),
                "view_angle_from_vertical_deg": round(view_angle_deg, 2),
                "parallax_mm_per_mm_height": round(parallax_mm_per_mm, 4),
                "uncompensated_lateral_shift_mm": round(parallax_mm_per_mm * float(h_mm), 2),
                "camera_distance_mm": round(depth * 1000.0, 1),
                "tag_fully_in_frame": bool(in_frame),
                "neighbor_line_of_sight_risk": occl_by,
                "readable_estimate": bool(in_frame and min(sides) / 8.0 >= min_px_per_cell),
            }
            rows.append(row)
            w = worst.get(ptype)
            if w is None or row["min_side_px"] < w["min_side_px"]:
                worst[ptype] = row
    return {
        "status": "PIECE_TAG_VISIBILITY_MODEL",
        "model_basis": "measured camera_T_board + intrinsics; piece dimensions are operator inputs",
        "tag_black_border_side_mm": float(tag_black_border_side_mm),
        "min_px_per_cell_threshold": float(min_px_per_cell),
        "worst_square_by_type": worst,
        "unreadable_rows": [r for r in rows if not r["readable_estimate"]],
        "line_of_sight_risk_rows": [r for r in rows if r["neighbor_line_of_sight_risk"]],
        "rows": rows,
        "hardware_commands": 0,
    }
