"""Dobot chess without piece tags: the camera classifies every square (empty / white / black) and the game knows
which piece is where from the start position and every move.

Same game as robot_game.Game (dual / human, guide, pause / resume, capture slots, relays, saved games). Each piece
keeps an internal id (the tag number it would carry), so per-piece heights, capture slots and saved games work
unchanged; only what the camera checks differs:

  * board checks:  every square's class must match the expected position (a hand or an arm in view makes squares
                   disagree: the check waits for a clear view first);
  * human moves:   the legal move whose resulting position best explains the camera (piece_vision.infer_move),
                   stable for 1.5 s; anything else shows "board does not match" until it is fixed;
  * robot picks:   picked at the square centre (the cup is centred by the camera hover correction); a missed pick
                   is seen as the source square still occupied;
  * resume:        a saved game continues when the board matches it; an arbitrary position cannot be read
                   (pieces are not identified), so start with -NewGame or continue the saved game.

The four table anchor tags (40-43) are still used for the camera pose.

Collect mode (--collect) makes the training data for real pieces: the robots play (or the robot COM6 against a
human who plays the guide's move, or types another move in the terminal) and every position is photographed and
labelled from the moves (.runtime/piece_recordings/robot_<time>/, read by
build_piece_dataset.py like a hand recording). The classifier is only logged there, not trusted: a pick is confirmed
by the change of the source square in the camera image (before / after), and any fault stops the game.
"""
from __future__ import annotations

from contextlib import contextmanager
import time

import chess
import chess.engine
import cv2
import numpy as np

from .piece_vision import MARGIN_SQ, PX_PER_SQ, SQ_MM, CLASSES, CLS, BoardCamera, infer_move, label_vector, occupancy, square_centre_px, square_crops
from .robot_demo import REPO, SIDE_OF, square_xy, tag_identity
from .robot_game import SLOTS, Game, parse_typed_move
from .safety import SafetyFault

WARP_WH = (1296, 972)        # the classifier was trained on half-resolution frames: classify at that size
BOARD_STILL_MAX = 1.2        # collect mode: mean grey change of the board between frames ~0.3 s apart below this = nothing moving
HUMAN_MEAN_DIFF_MIN = 2.0    # collect mode, human move: a square counts as changed at this mean grey change (a black
                             # queen d8 -> a5, dark square to dark square, stayed below 3.0; still squares 0.3-0.9)
INTRUDER_MIN = 12.0          # a square outside the move changed this much since the last confirmed position: a hand / object
CLEAR_WAIT_S = 60.0          # waiting longer than this for a clear board pauses the game (a piece was moved by hand)
SHADOW_CHECK_S = 1.0         # changed squares still this long: ask the classifier whether the pieces are still as expected
CAMERA_RECHECK_S = 8.0       # human turn: a board matching no legal move this long on >= CAMERA_RECHECK_SQUARES squares
CAMERA_RECHECK_SQUARES = 3   # -> the camera may have been knocked: register it on the board again (once per turn)
SHADOW_ACCEPT_P = 0.9        # ... and accept the change as shadow / light when every one reads as expected this surely
                             # (2026-11-27: a shadow over c1-e1 / a2-c2 paused a game for 60 s with nothing moved)
KEEP_CONFIRMED = True        # keep every confirmed position as a labelled training frame (keep_confirmed)
KNOCK_CHANGE_MIN = 25.0      # a square the robot did not touch changed this much: a piece was knocked
ARRIVAL_CHANGE_MIN = 8.0     # grey change of a move's destination that shows a piece arrived there
HIDDEN_DEST_MIN = 0.5        # a move's destination must be this hidden before a camera 'empty' there is overruled
RESUME_MAX_FILLS = 2         # a resume may take at most this many hidden squares on trust
OCCLUDED_MIN = 0.25          # share of a square's centre hidden behind neighbouring pieces before the camera's "empty" is
                             # doubted (2026-11-27: side camera, bishop placed on c5 hid the white pawn on d5)
LEAN_PIECE_H_MM = 55.0       # piece height used for the picture a piece throws onto the squares behind it
LEAN_PIECE_R_MM = 20.0       # half-width of a piece picture (25 mm cube on a round base, with its edge blur)
HIDDEN_UNCHANGED_MIN = 0.8   # share of the visible rest of a hidden square that must look as before (grey change < 12)
STATIC_DOUBT_MAX = 6.0       # human move: an old doubt away from the move that changed less than this is excused
STATIC_MAX = 2.0             # a square whose image changed less than this since the last confirmed position is "unchanged"
HUMAN_STILL_S = 0.5          # human move taken after the board was still this long (2026-11-29 demo speed: was 1.5 s)
PICK_SURE_THERE = 0.05       # pick check: classifier P(empty) below this = the piece is surely still on its square
PICK_MEAN_DIFF_MIN = 3.0     # collect mode: piece gone when the square centre's mean grey level change is at least this
                             # (measured 2026-11-21: black pawn lifted off dark c7 5.7; untouched squares 0.4-1.7;
                             # white pawn off light e2 far larger)
COLOR_CLS = {chess.WHITE: CLS["white"], chess.BLACK: CLS["black"]}


def near(squares):
    """The squares and every square touching them (a tall piece lifted off a square changes its neighbours' image)."""
    return {q for s in squares for q in chess.SQUARES if chess.square_distance(q, s) <= 1}


def move_squares(board, mv):
    """Squares a move changes on the board: from, to, the rook of a castling, the pawn taken en passant."""
    out = {mv.from_square, mv.to_square}
    if board.is_castling(mv):
        r = chess.square_rank(mv.from_square)
        out |= {chess.square(7, r), chess.square(5, r)} if board.is_kingside_castling(mv) else {chess.square(0, r), chess.square(3, r)}
    if board.is_en_passant(mv):
        out.add(chess.square(chess.square_file(mv.to_square), chess.square_rank(mv.from_square)))
    return out


def tag_colors(tags):
    """{square: class index} of a tag placement (the colour each piece id stands for)."""
    return {sq: COLOR_CLS[tag_identity(t)[0]] for sq, t in tags.items()}


def disagree(expected_occ, probs, min_p=0.5):
    """Squares whose expected class has camera probability < min_p."""
    y = label_vector(expected_occ); p = np.asarray(probs)[np.arange(64), y]
    return [chess.square_name(sq) for sq in chess.SQUARES if p[sq] < min_p]


class UntaggedGame(Game):
    RUN_PREFIX = "robot_game_notags"
    STATE_SUFFIX = "_notags"
    SPARE_QUEENS = True               # promotion: the robot puts the spare queen from beside the board
    collect = False                   # collect mode (set from --collect)
    _ref = None                       # top view at the last confirmed position (classifier doubts are judged against it)
    _move_sq = frozenset()            # squares the robot move being checked changes (never excused)
    _before = None                    # top view before a pick (pick confirmation by the image change)
    _last_frame = None                # latest WARP_WH BGR frame from probs() (reused by snapshots / keep_confirmed)
    _last_top = None                  # latest warped top-down grey frame from probs() (avoids redundant grab() calls)
    _reuse_last = False               # inside _reuse_last_capture(): reuse _last_top/_last_frame instead of re-grabbing

    @contextmanager
    def _reuse_last_capture(self):
        prev = getattr(self, "_reuse_last", False)
        self._reuse_last = True
        try:
            yield
        finally:
            self._reuse_last = prev

    def __init__(self, args):
        super().__init__(args)
        import os
        path = getattr(args, "classifier", None) or os.environ.get("MODEL_WEIGHTS_PATH") or str(REPO / ".runtime" / "piece_model" / "latest.pt")
        from pathlib import Path
        if not Path(path).exists():
            raise SafetyFault(f"no square classifier at {path}: train it first (run-chess.ps1 venue-train or set MODEL_WEIGHTS_PATH)")
        from .piece_classifier import PieceClassifier
        self.clf = PieceClassifier(path); self.clf_path = path
        self._bc = None; self._bc_key = None
        self.collect = bool(getattr(args, "collect", False)); self.rec = None; self._before = None
        if self.collect and getattr(args, "mode", "dual") == "human" and not getattr(args, "guide", False):
            raise SafetyFault("--collect with a human needs --guide (you play the suggested move or type another one)")

    # ---------- camera: per-square class probabilities ----------
    def board_cam(self):
        """BoardCamera at the classifier resolution for the current (drift-corrected) camera pose."""
        key = np.asarray(self.vision.T).tobytes()
        if self._bc is None or key != self._bc_key:
            import json
            intr = json.loads((REPO / self.cfg["intrinsics_path"]).read_text())
            self._bc = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], self.vision.T, WARP_WH,
                                   tuple(intr.get("resolution_wh", (2592, 1944))))
            self._bc_key = key
        return self._bc

    def probs(self, frames=2):
        """(64, 3) probabilities averaged over a few fresh frames."""
        cam = self.board_cam(); out = []
        for _ in range(frames):
            f = self.vision.grab()
            small_f = self.small(f)
            w = cam.warp(small_f)
            self._last_frame = small_f
            self._last_top = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
            if hasattr(self.clf, "probs_from_crops"):
                out.append(self.clf.probs_from_crops(square_crops(w)))
            else:
                out.append(self.clf.board_probs(small_f, cam))
        return np.mean(out, axis=0)

    def scan(self):
        raise RuntimeError("tag scan used in the untagged game")      # every caller is overridden below

    # ---------- placements are colours, not tags ----------
    def scan_union(self, frames=4):
        """{square: class index} of the occupied squares (argmax over a few averaged frames)."""
        y = self.probs(frames).argmax(1)
        return {sq: int(y[sq]) for sq in chess.SQUARES if y[sq] != CLS["empty"]}

    def compare(self, placement, expected, max_hidden=4):
        """(ok, wrong_squares, 0): placement is {square: class}; expected is a tag placement (piece ids)."""
        exp = tag_colors(expected)
        wrong = sorted(chess.square_name(sq) for sq in set(placement) | set(exp) if placement.get(sq) != exp.get(sq))
        return not wrong, wrong, 0

    def resume_match(self, st, placement):
        """The saved game, or it plus one legal move, that the camera sees. Squares the camera reads empty but which hide
        behind neighbouring pieces may be filled with the expected piece; the candidate needing the fewest such fills
        wins, at most RESUME_MAX_FILLS, and a tie is not guessed (2026-11-27: filling let Be7 match a board where Bxe3
        had been played). A completed capture goes to the slot of the arm the planner gives that capture."""
        board = chess.Board(); [board.push_uci(u) for u in st["moves"]]
        tags = {int(k): v for k, v in st["tags"].items()}; self.captured = st["captured"]
        cands = []
        p0, f0 = self.fill_hidden(placement, tags)
        if self.compare(p0, tags)[0]:
            cands.append((len(f0), 0, None, tags, f0))
        for i, mv in enumerate(self.resume_moves(board, st), 1):
            t2 = self.apply_tags(board, mv, tags); p2, f2 = self.fill_hidden(placement, t2)
            if self.compare(p2, t2)[0]:
                cands.append((len(f2), i, mv, t2, f2))
        if not cands and getattr(self, "_resume_confirmed", False):
            # the operator pressed C (board right, camera doubts it): the saved game, or it plus the one legal move that
            # explains the camera best - never a candidate more than 2 squares off
            best = []
            for i, mv in enumerate([None] + list(board.legal_moves)):
                t2 = tags if mv is None else self.apply_tags(board, mv, tags); p2, f2 = self.fill_hidden(placement, t2)
                best.append((len(self.compare(p2, t2)[1]), i, mv, t2, f2))
            best.sort(key=lambda c: (c[0], c[1]))
            if best and best[0][0] <= 2 and (len(best) < 2 or best[1][0] > best[0][0]):
                cands = [(0, best[0][1], best[0][2], best[0][3], best[0][4])]
                self.log("resume_operator_choice", move=best[0][2].uci() if best[0][2] else "saved", wrong=best[0][0])
        if not cands:
            return None
        cands.sort(key=lambda c: (c[0], c[1])); n, _, mv, t2, filled = cands[0]
        if n > RESUME_MAX_FILLS or (len(cands) > 1 and cands[1][0] == n and n > 0):
            self.log("resume_ambiguous", candidates=[(c[2].uci() if c[2] else "saved", c[0]) for c in cands[:6]])
            return None
        if filled:
            self.log("resume_doubt_occluded", squares=[chess.square_name(q) for q in filled])
        if mv is None:
            return board, tags, "resumed saved game"
        cap = [t for t in tags.values() if t not in t2.values()]
        if cap:
            legs = (self.plan_move(board, mv)[0] if hasattr(self, "arms") else None) or []
            side = next((leg[0] for leg in legs if leg[2] == "slot"), SIDE_OF[board.turn])
            self.captured[side].extend(cap)
        b2 = board.copy(); b2.push(mv)
        return b2, t2, f"resumed saved game + completed move {mv.uci()}"

    def resume_moves(self, board, st):
        """Moves that may have been made after the last save. On the robot's turn only the move it was making (saved as
        "pending") - 2026-11-29 17:28: a pawn knocked onto g3 by missed picks made the resume take 2.g3 as played while
        the robot's Nf3 was pending. On the human's turn any legal move (made while the program was down)."""
        a = getattr(self, "args", None)
        if a is None:                                   # no game settings known: any legal move (as before)
            return list(board.legal_moves)
        human = None
        if a is not None and getattr(a, "mode", "dual") == "human":
            human = chess.WHITE if getattr(a, "human_color", "black") == "white" else chess.BLACK
        if human is not None and board.turn == human:
            return list(board.legal_moves)
        pend = st.get("pending")
        try:
            mv = chess.Move.from_uci(pend) if pend else None
        except ValueError:
            mv = None
        return [mv] if mv is not None and mv in board.legal_moves else []

    def load_position(self):
        """Collect mode, new game: the operator has set up the start position (the classifier does not know real pieces
        yet, so it cannot confirm it); everything else as in the tagged game."""
        if self.collect and self.args.new_game and not self.args.start_moves:
            from .robot_game import start_tags
            board, tags = chess.Board(), start_tags(); self.captured = {"right": [], "left": []}; self.save_state(board, tags)
            self.log("position", source="collect: start position set up by the operator (not camera-checked)", fen=board.fen())
            return board, tags
        if not self.collect:
            self.wait_saved_position()
        if self.collect and not self.args.start_moves:
            import json
            from . import robot_game
            if robot_game.STATE_PATH.exists():          # the saved game, as the operator left it (not camera-checked)
                st = json.loads(robot_game.STATE_PATH.read_text())
                board = chess.Board(); [board.push_uci(u) for u in st["moves"]]
                tags = {int(k): v for k, v in st["tags"].items()}; self.captured = st["captured"]
                self.log("position", source="collect: saved game resumed (not camera-checked)", fen=board.fen())
                return board, tags
        return super().load_position()

    RESUME_WAIT_S = 600.0       # 2026-11-29: 45 s stopped a resume while the operator fetched a captured rook back

    def wait_saved_position(self):
        """Resuming a saved game: wait (up to RESUME_WAIT_S, naming the squares) until the camera sees the saved
        position or it plus one legal move, instead of stopping at the first look (2026-11-27: a hand or shadow at
        that moment stopped a resume although the board was right)."""
        import copy
        import json
        from . import robot_game
        a = self.args
        if a.new_game or a.start_moves or not robot_game.STATE_PATH.exists():
            return
        st = json.loads(robot_game.STATE_PATH.read_text()); t_end = time.time() + self.RESUME_WAIT_S; last = None
        keep = copy.deepcopy(getattr(self, "captured", None))
        try:
            while True:
                placement = self.scan_union()
                if self.resume_match(copy.deepcopy(st), placement) is not None:
                    return
                wrong = self.compare(placement, {int(k): v for k, v in st["tags"].items()})[1]
                if wrong != last:
                    last = wrong; self.log("resume_waiting", squares=wrong[:12])
                    print(f"Board differs from the saved game at {' '.join(wrong[:10])} - set those squares as in the "
                          f"saved game, hands off. Board right but the camera doubts it? press C in the camera window "
                          f"(E = stop; waiting up to {self.RESUME_WAIT_S:.0f} s; -NewGame starts a new game)", flush=True)
                    self.show(banner="Set the board as the saved game", banner_color=(0, 140, 255))
                if time.time() > t_end:
                    return
                key = self.window_key(1.5)
                if key == "e" or getattr(getattr(self, "cam", None), "quit_requested", False):
                    raise SafetyFault("resume stopped by the operator (E / window closed)")
                if key == "c":       # operator: the board IS the saved game (camera doubts it) - 2026-11-29 f1 behind e1
                    self.log("resume_confirmed_by_operator", squares=wrong[:12]); self._resume_confirmed = True
                    return
        finally:
            if keep is not None:
                self.captured = keep

    def window_key(self, wait_s):
        """A key pressed in the camera window within wait_s (e, c, p, n) or None - before the terminal console runs."""
        import queue
        t_end = time.time() + wait_s
        while time.time() < t_end:
            try:
                return self.cam.key_cmds.get(timeout=0.1)
            except (queue.Empty, AttributeError):
                if not hasattr(getattr(self, "cam", None), "key_cmds"):
                    time.sleep(0.1)
        return None

    def fill_hidden(self, placement, expected_tags):
        """(placement, filled squares): the camera's placement with the squares it reads empty but which hide behind
        neighbouring pieces (from this camera side) given the expected piece - a resume cannot compare with an earlier
        picture; the pick check at such a square still catches a piece that is really missing."""
        exp = tag_colors(expected_tags); out = dict(placement); filled = []
        for sq, cls in exp.items():
            seen = CLASSES[out[sq]] if sq in out else "empty"
            if out.get(sq) != cls and self.hiding(sq, exp, seen)[0] >= OCCLUDED_MIN:
                out[sq] = cls; filled.append(sq)                 # hidden: read empty, or the colour of the pieces hiding it
        for sq in [q for q in list(out) if q not in exp]:        # an EMPTY square read as the colour of the pieces
            if self.hiding(sq, exp, CLASSES[out[sq]])[0] >= OCCLUDED_MIN:   # leaning over it (2026-11-29: f1 behind
                del out[sq]; filled.append(sq)                   # the e1 king read 'white' - the resume never matched)
        return out, filled

    def board_from_placement(self, placement, turn):
        raise SafetyFault("without tags the camera cannot tell which piece is which: start with -NewGame (start "
                          "position) or set the board exactly as the saved game and run again")

    # ---------- collect mode: labelled frames of real pieces ----------
    def small(self, frame):
        return frame if (frame.shape[1], frame.shape[0]) == WARP_WH else cv2.resize(frame, WARP_WH, interpolation=cv2.INTER_AREA)

    def record(self, board, label, frames=3):
        """Photograph the position (arms at home) labelled from the moves, in the hand-recording format."""
        import json
        if self.rec is None:
            self.rec = REPO / ".runtime" / "piece_recordings" / f"robot_{self.run_dir.name[-15:]}"; self.rec.mkdir(parents=True)
            self.rec_meta = {"camera": "hik", "intrinsics_path": self.cfg["intrinsics_path"],
                             "camera_T_board": np.asarray(self.vision.T).tolist(),
                             "pose_source": "robot game, camera re-anchored on 40-43", "game_run": self.run_dir.name, "frames": []}
            self.log("collect_recording", folder=str(self.rec))
        self.wait_still()
        pos = len({f["fen"] for f in self.rec_meta["frames"]})
        for k in range(frames):
            name = f"{label}_{k}.jpg"
            cv2.imwrite(str(self.rec / name), self.small(self.vision.grab()), [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.rec_meta["frames"].append({"file": name, "fen": board.fen(), "position": pos})
            time.sleep(0.3)
        (self.rec / "recording.json").write_text(json.dumps(self.rec_meta, indent=1))

    def keep_confirmed(self, board, label):
        """Every position the game confirmed (arms at home) is kept as a labelled frame with the camera pose of that
        moment - training data from each game at each venue, light and camera angle, hard pictures included (a square
        the classifier doubted but the game knows). .runtime/piece_recordings/auto_<run>/ in the hand-recording format."""
        if not KEEP_CONFIRMED or not hasattr(getattr(self, "vision", None), "grab") or not hasattr(self.vision, "T"):
            return
        import json
        try:
            from .board_profile import IS_DEFAULT, NAME
            d = REPO / ".runtime" / "piece_recordings" / f"auto_{'' if IS_DEFAULT else NAME + '_'}{self.run_dir.name[-15:]}"
            d.mkdir(parents=True, exist_ok=True)
            meta_p = d / "recording.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {
                "camera": "hik", "intrinsics_path": self.cfg["intrinsics_path"], "camera_T_board": np.asarray(self.vision.T).tolist(),
                "pose_source": "robot game, every confirmed position", "game_run": self.run_dir.name, "frames": []}
            name = f"{len(meta['frames']):03d}_{label}.jpg"
            im = self._last_frame if (self._reuse_last and self._last_frame is not None) else self.small(self.vision.grab())
            cv2.imwrite(str(d / name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            fens = {f["fen"]: f["position"] for f in meta["frames"]}
            meta["frames"].append({"file": name, "fen": board.fen(), "position": fens.get(board.fen(), len(fens)),
                                   "camera_T_board": np.asarray(self.vision.T).tolist()})
            meta_p.write_text(json.dumps(meta, indent=1))
        except Exception as e:                      # noqa: BLE001 - training data must never stop a game
            self.log("keep_confirmed_failed", reason=str(e))

    def wait_still(self, still_s=1.0, max_s=8.0):
        """Wait until nothing moves over the board (no hand / arm in motion) for still_s; returns the last top view."""
        prev = self.top_grey(); since = time.time(); t_end = time.time() + max_s
        while time.time() < t_end:
            time.sleep(0.3); cur = self.top_grey()
            if float(np.mean(np.abs(cur.astype(np.int16) - prev.astype(np.int16)))) > BOARD_STILL_MAX:
                since = time.time()
            elif time.time() - since >= still_s:
                return cur
            prev = cur
        return prev

    def top_grey(self):
        return cv2.cvtColor(self.board_cam().warp(self.small(self.vision.grab())), cv2.COLOR_BGR2GRAY)

    def top_or_none(self):
        """Top view, or None without a usable camera geometry (unit tests with stand-in cameras)."""
        if self._reuse_last and self._last_top is not None:
            return self._last_top
        v = getattr(self, "vision", None)
        if v is None or not hasattr(v, "T") or not hasattr(v, "grab"):
            return None
        return self.top_grey()

    def set_reference(self):
        """The current view becomes the reference: the board is as the game believes."""
        self._ref = self.top_or_none()

    def changes_since_reference(self):
        """(64,) mean grey change of every square centre since the reference, minus the board-wide median (light
        drift), or None without a reference."""
        if self._ref is None:
            return None
        now = self._last_top if (self._reuse_last and self._last_top is not None) else self.top_grey()
        c = np.array([self.square_changed(q, self._ref, now) for q in chess.SQUARES])
        return c - float(np.median(c))

    def pieces_as_expected(self, squares, expected):
        """True when the classifier reads every one of these squares as the game expects (expected: (64,) class
        labels) with confidence: the image changed there, but the pieces did not (a shadow, a light switched)."""
        p = self.probs(2)
        return all(float(p[q][int(expected[q])]) >= SHADOW_ACCEPT_P for q in squares)

    def wait_board_clear(self, allowed=frozenset(), expected=None):
        """Before an arm moves: nothing may move over the board (a hand) and no square outside `allowed` may have
        changed since the last confirmed position (a hand resting on the board, an object, a nudged piece).
        With `expected` ((64,) labels of the position): squares that changed but still clearly show the expected
        pieces after SHADOW_CHECK_S of stillness are a shadow / light change: accepted, the game goes on."""
        self._last_top = None
        prev = self.top_or_none()
        if prev is None:
            return
        t0 = time.time(); told = False; still_since = None; quiet_since = None; motion_since = None
        m = int(MARGIN_SQ * PX_PER_SQ)                     # motion counts over the squares only, not the table margin
        while True:
            time.sleep(0.1); cur = self.top_grey()      # (was 0.25: robot answers sooner)
            moving = float(np.mean(np.abs(cur[m:-m, m:-m].astype(np.int16) - prev[m:-m, m:-m].astype(np.int16)))) > BOARD_STILL_MAX
            prev = cur; self._last_top = cur
            with self._reuse_last_capture():
                c = self.changes_since_reference()
            intruders = [] if c is None else [q for q in chess.SQUARES if q not in allowed and c[q] >= INTRUDER_MIN]
            # Optional exhibition-hall fast-turn override: ignore far background motion after 1 s
            near = [q for q in intruders if min(chess.square_distance(q, m) for m in (self._move_sq or allowed or {q})) <= 1]
            if (getattr(self, "cfg", None) or {}).get("venue_fast_turn") and not near and time.time() - t0 >= 1.0:
                self.log("motion_ignored", moving=moving, far_squares=[chess.square_name(q) for q in intruders][:8])
                if told:
                    self.show(banner=None)
                return
            if not moving and not intruders:
                still_since = still_since or time.time()
                if time.time() - still_since >= 0.3:       # 2026-11-29 demo speed: was 0.6
                    if told:
                        self.show(banner=None); self.log("board_clear")
                    return
                continue
            still_since = None
            if not told:
                where = " ".join(chess.square_name(q) for q in intruders[:6]) or "over the board"
                print(f"HANDS OFF THE BOARD - the robot waits ({where})", flush=True)
                self.show(banner="HANDS OFF THE BOARD - robot waiting", banner_color=(0, 0, 255))
                self.log("waiting_for_clear_board", squares=[chess.square_name(q) for q in intruders][:8], moving=moving); told = True
            if intruders and not moving:                # (ROSCon 4 Dec: was only with `expected`, so the far-change
                quiet_since = quiet_since or time.time()    # rule below never ran and the game paused after 60 s)
                if expected is not None and time.time() - quiet_since >= SHADOW_CHECK_S \
                        and self.pieces_as_expected(intruders, expected):
                    self.log("light_change_accepted", squares=[chess.square_name(q) for q in intruders][:8])
                    self.set_reference(); self.show(banner=None)
                    return
            else:
                quiet_since = None
            far = bool(self._move_sq) and intruders and all(
                min(chess.square_distance(q, m) for m in self._move_sq) >= 2 for q in intruders
            )
            if far and not moving and quiet_since and time.time() - quiet_since >= SHADOW_CHECK_S:
                # 2026-11-29 18:15: a change on a6 (nowhere near Qxd4) held the robot 60 s and paused the game. Far from
                # every square of the move the arm does not touch it; a really knocked piece is still caught by the
                # board check after the move
                self.log("far_change_ignored", squares=[chess.square_name(q) for q in intruders][:8])
                self.show(banner=None)
                return
            if getattr(getattr(self, "cam", None), "quit_requested", False) or time.time() - t0 > 2 * CLEAR_WAIT_S:
                # ROSCon 4 Dec: "motion" without end held the game 22 min and E was not read here -> pause instead
                raise SafetyFault("the board did not clear for 2 minutes (or E): clear the board / check the camera, then type C")
            if time.time() - t0 > CLEAR_WAIT_S and intruders and not moving and quiet_since \
                    and time.time() - quiet_since >= SHADOW_CHECK_S + 1.0:     # far / shadow rules above get their turn first
                raise SafetyFault("something changed on the board at " + " ".join(chess.square_name(q) for q in intruders[:6])
                                  + ": put the pieces back as they were (or remove the object), then type C")

    def split_static(self, errors, protected=frozenset()):
        """(real, static) disagreements: a square the classifier disagrees on but whose image has not changed since the
        last confirmed position is a classifier error, not a board change - unless it is one of the protected squares
        (the move being checked), which must always agree."""
        c = self.changes_since_reference()
        if c is None or not errors:
            return list(errors), []
        real, static = [], []
        for e in errors:
            sq = chess.parse_square(e.split(":")[0])
            (static if sq not in protected and c[sq] < STATIC_MAX else real).append(e)
        return real, static

    def lean_mask(self, squares):
        """Top-view (warp) mask of what pieces standing on these squares cover in the picture: seen from the side a
        piece lies on the board picture as a band from its base away from the camera."""
        T = np.asarray(self.vision.T, float); C = -T[:3, :3].T @ T[:3, 3] * 1000.0
        n = int(round((8 + 2 * MARGIN_SQ) * PX_PER_SQ)); mask = np.zeros((n, n), np.uint8)            # the top view
        if C[2] <= LEAN_PIECE_H_MM:
            return mask
        half = (4 + MARGIN_SQ) * SQ_MM; s = PX_PER_SQ / SQ_MM; r = max(1, int(round(LEAN_PIECE_R_MM * s)))
        for q in squares:
            b = np.asarray(square_xy(q), float); top = b + (b - C[:2]) * LEAN_PIECE_H_MM / (C[2] - LEAN_PIECE_H_MM)
            pa = (int(round((b[0] + half) * s)), int(round((half - b[1]) * s)))
            pb = (int(round((top[0] + half) * s)), int(round((half - top[1]) * s)))
            cv2.line(mask, pa, pb, 255, 2 * r); cv2.circle(mask, pa, r, 255, -1); cv2.circle(mask, pb, r, 255, -1)
        return mask

    def occluded_share(self, sq, occupied, half=20):
        """(share of the square's centre hidden by pieces on the neighbouring occupied squares, that mask)."""
        f, r = chess.square_file(sq), chess.square_rank(sq)
        nb = [q for q in occupied if q != sq and max(abs(chess.square_file(q) - f), abs(chess.square_rank(q) - r)) == 1]
        if not nb or not hasattr(getattr(self, "vision", None), "T"):
            return 0.0, None
        m = self.lean_mask(nb); u, v = (int(round(c)) for c in square_centre_px(sq))
        return float(np.mean(m[v - half:v + half, u - half:u + half] > 0)), m

    @staticmethod
    def parse_error(e):
        """'d4: expected black, camera sees white' -> (square, 'black', 'white')."""
        name, rest = e.split(":", 1)
        return chess.parse_square(name.strip()), rest.split("expected ", 1)[1].split(",", 1)[0].strip(), rest.rsplit("camera sees ", 1)[1].strip()

    def hiding(self, sq, expected, seen):
        """(share, mask): how much of the square hides behind the neighbouring pieces (expected: {square: class}) that
        can make the camera read `seen` there - any piece when it reads 'empty' (the square is covered), only pieces of
        that colour when it reads a colour (their picture lies over it). (0, None) when nothing can explain it."""
        nb = [q for q, c in expected.items() if q != sq and (seen == "empty" or CLASSES[int(c)] == seen)]
        return self.occluded_share(sq, nb)

    def _hidden_now(self, e, expected):
        """A start-check error explained by neighbours leaning over the square (read as their colour, or empty)."""
        try:
            sq, exp, seen = self.parse_error(e)
        except (IndexError, ValueError):
            return False
        return exp != seen and self.hiding(sq, expected, seen)[0] >= OCCLUDED_MIN

    def _left_hidden(self, e, expected, left):
        try:
            sq, exp, seen = self.parse_error(e)
        except (IndexError, ValueError):
            return False
        return sq in left and exp == "empty" and seen != "empty" and self.hiding(sq, expected, seen)[0] >= OCCLUDED_MIN

    def split_occluded(self, errors, expected, protected=frozenset()):
        """(real, doubted): the camera reads a square differently from the game, on a square mostly hidden behind
        neighbouring pieces that explain the reading and whose visible rest did not change since the last confirmed
        position - the piece is there (or the square is empty), the camera just cannot see it from this side
        (2026-11-27 side camera: bishop placed on c5 hid the white pawn on d5 - 'empty'; white bishop placed on c4 made
        the black knight on d4 read 'white')."""
        real, doubted = [], []
        ref = getattr(self, "_ref", None); now = self.top_or_none() if ref is not None else None
        for e in errors:
            try:
                sq, exp, seen = self.parse_error(e)
            except (IndexError, ValueError):
                real.append(e); continue
            if sq in protected or exp == seen:
                real.append(e); continue
            share, m = self.hiding(sq, expected, seen)
            if share < OCCLUDED_MIN:
                real.append(e); continue
            if ref is not None and now is not None:
                u, v = (int(round(c)) for c in square_centre_px(sq)); h = PX_PER_SQ // 2 - 4
                vis = m[v - h:v + h, u - h:u + h] == 0
                if vis.mean() >= 0.15:
                    d = np.abs(ref[v - h:v + h, u - h:u + h].astype(np.int16) - now[v - h:v + h, u - h:u + h].astype(np.int16))
                    if float(np.mean(d[vis] < 12)) < HIDDEN_UNCHANGED_MIN:      # the visible rest changed: really moved
                        real.append(e); continue
            doubted.append(e)
        return real, doubted

    def arrivals_by_change(self, errors, expected):
        """The move's own destination read 'empty' although its image changed strongly since the last confirmed
        position (a piece arrived) while every source square of the move reads empty as expected (2026-11-28: 1. e4
        placed dead centre, white pawn on a light square at 23 ms exposure read 'empty' - the game paused)."""
        c = self.changes_since_reference()
        if c is None or not self._move_sq:
            return []
        out = []
        for e in errors:
            try:
                sq, exp, seen = self.parse_error(e)
            except (IndexError, ValueError):
                continue
            if sq in self._move_sq and exp != "empty" and seen == "empty" and sq in expected and c[sq] >= ARRIVAL_CHANGE_MIN:
                out.append(e)
        others = [e for e in errors if e not in out]
        return out if len(others) == 0 else []

    def hidden_arrivals(self, errors, expected):
        """The errors that are the move's own destination read 'empty' (or the colour of the pieces hiding it) while
        hidden behind neighbouring pieces (share >= HIDDEN_DEST_MIN) and whose visible rest changed since the last
        confirmed position (2026-11-27: black bishop placed on e3, dark on a dark square, behind White's d3 bishop and
        e2 queen from the side camera)."""
        ref = getattr(self, "_ref", None); now = self.top_or_none() if ref is not None else None
        if ref is None or now is None:
            return []
        out = []
        for e in errors:
            try:
                sq, exp, seen = self.parse_error(e)
            except (IndexError, ValueError):
                continue
            if sq not in self._move_sq or exp == "empty" or exp == seen:
                continue
            share, m = self.hiding(sq, expected, seen)
            if share < HIDDEN_DEST_MIN:
                continue
            u, v = (int(round(c)) for c in square_centre_px(sq)); h = PX_PER_SQ // 2 - 4
            vis = m[v - h:v + h, u - h:u + h] == 0
            d = np.abs(ref[v - h:v + h, u - h:u + h].astype(np.int16) - now[v - h:v + h, u - h:u + h].astype(np.int16))
            if vis.mean() < 0.1 or float(np.mean(d[vis] > 12)) >= 0.3:
                out.append(e)
        return out

    def unexplained_hard(self, board, p, touched=frozenset()):
        """unexplained(), without squares nobody touched whose picture barely changed (misreads, see KNOCK_CHANGE_MIN)."""
        un = self.unexplained(board, p); c = self.changes_since_reference()
        if c is None:
            return un
        return [q for q in un if chess.parse_square(q) in touched or c[chess.parse_square(q)] >= KNOCK_CHANGE_MIN]

    def unexplained(self, board, p):
        """Squares where the camera disagrees with this position and that are NOT explained by a piece hidden behind
        its neighbours from this camera side (used to re-sync after a pause: the same hidden square stopped the game
        for good on 2026-11-27 - 'board mismatch c4 d4 b5' after 5. Bc4 with the knight on d4)."""
        exp = occupancy(board); seen_cls = np.asarray(p).argmax(1); out = []
        for name in disagree(exp, p):
            sq = chess.parse_square(name); e_name = CLASSES[exp.get(sq, CLS["empty"])]; s_name = CLASSES[int(seen_cls[sq])]
            if e_name != s_name and self.hiding(sq, exp, s_name)[0] >= OCCLUDED_MIN:
                continue
            out.append(name)
        return out

    def square_changed(self, sq, before, after, half=20):
        """Mean grey-level change of the square centre (40 x 40 px of the 64 px top-down square)."""
        u, v = (int(round(c)) for c in square_centre_px(sq))
        a = before[v - half:v + half, u - half:u + half].astype(np.int16); b = after[v - half:v + half, u - half:u + half].astype(np.int16)
        return float(np.mean(np.abs(a - b)))

    def pause_on_fault(self, exc, where):
        if not self.collect:
            return super().pause_on_fault(exc, where)
        self.log("fault", where=where, reason=str(exc))
        for side in [s for s in ("right", "left") if s not in self.disabled]:
            try:
                self.go_home(side)
            except Exception as e2:
                self.log("recover_failed", arm=self.arms[side].c["name"], reason=str(e2))
        raise SafetyFault(f"collect mode stops at the first problem ({where}): {exc}")

    # ---------- checks ----------
    def check(self, board, tags, label, wait_clear_s=10.0):
        """Every square must match. Disagreeing squares (hand / arm in view) are re-checked until wait_clear_s.
        Collect mode: the position is recorded and the classifier's opinion only logged."""
        if self.collect:
            errors, on = self._check_once(board, tags, label)
            self.log("classifier_eval", position=label, wrong=len(errors), squares=[e.split(":")[0] for e in errors][:16])
            self.record(board, label)
            return [], on
        t_end = time.time() + wait_clear_s; told = False
        while True:
            errors, on = self._check_once(board, tags, label)
            with self._reuse_last_capture():
                if label.startswith("start"):
                    static = []                     # a new game: nothing is excused (a leftover piece also looks "unchanged")
                    if True:                        # new or resumed game: squares hidden behind leaning neighbours
                        exp0 = tag_colors(tags)     # (2026-11-29: f1 behind the e1 king asked for OK at every start)
                        hid = [e for e in errors if self._hidden_now(e, exp0)]
                        if hid:
                            self.log("start_doubt_occluded", squares=[e.split(":")[0] for e in hid])
                            errors = [e for e in errors if e not in hid]
                else:
                    errors, static = self.split_static(errors, self._move_sq)
                    exp_occ = tag_colors(tags)
                    errors, hidden = self.split_occluded(errors, exp_occ, protected=self._move_sq)
                    if hidden:
                        self.log("classifier_doubt_occluded", squares=[e.split(":")[0] for e in hidden][:8],
                                 note="hidden behind neighbouring pieces from this camera side; the visible rest is unchanged")
                    seen_arrive = self.arrivals_by_change(errors, exp_occ)
                    if seen_arrive:
                        self.log("destination_seen_by_change", squares=[e.split(":")[0] for e in seen_arrive],
                                 note="the classifier reads the move's destination empty (white on a light square in bright "
                                      "light), but the piece left its square and the destination image changed: it arrived")
                        errors = [e for e in errors if e not in seen_arrive]
                    c_all = self.changes_since_reference()
                    if c_all is not None:
                        # squares the robot did not touch: a misread there stops the game only with a clear picture change
                        # (a knocked piece); small changes come from the neighbouring move square / the arm parking again
                        # (2026-11-28 overhead camera: d1 under the parked arm 4.6, c2 next to d2 15.0 - both pieces there)
                        soft = [e for e in errors if chess.parse_square(e.split(":")[0]) not in self._move_sq
                                and c_all[chess.parse_square(e.split(":")[0])] < KNOCK_CHANGE_MIN]
                        if soft:
                            self.log("classifier_doubt_untouched", squares=[e.split(":")[0] for e in soft],
                                     changes=[round(float(c_all[chess.parse_square(e.split(':')[0])]), 1) for e in soft])
                            errors = [e for e in errors if e not in soft]
                    left = getattr(self, "_left_sq", frozenset())
                    gone_hidden = [e for e in errors if self._left_hidden(e, exp_occ, left)]
                    if gone_hidden:
                        # 2026-11-29: Bf1 picked (it arrived on c4), but the e1 king leaning over f1 keeps it 'white'
                        self.log("source_left_hidden_accepted", squares=[e.split(":")[0] for e in gone_hidden],
                                 note="the piece was picked from there (it arrived at its target); a neighbour hides the square")
                        errors = [e for e in errors if e not in gone_hidden]
                    arrived = self.hidden_arrivals(errors, exp_occ)
                    if arrived and len(arrived) == len(errors):
                        self.log("destination_hidden_accepted", squares=[e.split(":")[0] for e in arrived],
                                 note="the piece left its square (pick check), no other square changed, the destination is "
                                      "hidden behind neighbours from this camera side and its visible rest changed")
                        errors = []
                if static:
                    self.log("classifier_doubt_static", squares=[e.split(":")[0] for e in static][:8],
                             note="classifier disagrees, but nothing changed there since the last confirmed position")
                if not errors:
                    self.set_reference(); self._move_sq = frozenset(); self._left_sq = frozenset(); self.keep_confirmed(board, label)
                    return [], on
            if (not label.startswith("start") and getattr(getattr(self, "args", None), "mode", "") == "human"
                    and not any(chess.parse_square(e.split(":")[0]) in self._move_sq for e in errors)
                    and self.confirmed_move(board) is not None):
                # 2026-11-29: the human answered right after the robot's move; the check waited up to 10 s before the
                # caller took that move - the robot's own squares are fine, so hand it over now
                self.log("human_replied_during_check", squares=[e.split(":")[0] for e in errors][:6])
                return errors, on
            if time.time() > t_end:
                if not (label.startswith("start") and hasattr(self, "cmds")):
                    return errors, on
                # first check of a game: the operator may confirm a board the camera has doubts about
                if not told:
                    sq = " ".join(e.split(":")[0] for e in errors[:8])
                    print(f"Camera doubts squares {sq}: put those pieces exactly on their squares, or type OK + Enter "
                          "if the board is right", flush=True)
                    self.show(banner=f"Check squares {sq} - or type OK", banner_color=(0, 140, 255)); told = True
                    self.log("board_doubt_at_start", squares=[e.split(":")[0] for e in errors][:8])
                try:
                    c = self.cmds.get(timeout=1.0)
                except Exception:
                    c = None
                if c and c.strip().lower() in ("ok", "y", "yes", "go"):
                    self.log("operator_confirmed_board", squares=[e.split(":")[0] for e in errors][:8])
                    self.show(banner=None); self.set_reference(); return [], on
                if c:
                    self.cmds.put(c); return errors, on
                continue
            self.log("waiting_for_clear_view", squares=[e.split(":")[0] for e in errors][:8]); time.sleep(1.5)

    def _check_once(self, board, tags, label):
        self._last_frame = None; self._last_top = None
        p = self.probs(2); exp = tag_colors(tags); y = p.argmax(1)
        snap = self._last_frame
        if snap is None and hasattr(getattr(self, "vision", None), "grab"):
            snap = self.small(self.vision.grab())
        if snap is not None:
            cv2.imwrite(str(self.run_dir / "snapshots" / f"{label}.jpg"), snap)
        errors = [f"{sq}: expected {CLASSES[label_vector(exp)[chess.parse_square(sq)]]}, camera sees "
                  f"{CLASSES[y[chess.parse_square(sq)]]}" for sq in disagree(exp, p)]
        on = {t: (sq, square_xy(sq), 0.0) for sq, t in tags.items()}      # pieces are placed at the square centres
        return errors, on

    def piece_still_at(self, tag, src_xy, dst_xy=None):
        if max(abs(float(v)) for v in src_xy) > 4 * SQ_MM:        # off the board (spare queen): the camera cannot judge
            self.log("pick_check_skipped", xy=[round(float(v), 1) for v in src_xy], note="off the board; checked on the target")
            return False
        sq = min(chess.SQUARES, key=lambda s: float(np.hypot(*(np.asarray(square_xy(s)) - np.asarray(src_xy)))))
        if self.collect:
            self._last_top = None
            p_empty = float(self.probs(1)[sq][CLS["empty"]])
            now = self._last_top if self._last_top is not None else self.top_grey()
            frac = self.square_changed(sq, self._before, now)
            self.log("pick_check", square=chess.square_name(sq), mean_change=round(frac, 2), classifier_empty=round(p_empty, 2))
            return frac < PICK_MEAN_DIFF_MIN
        self._last_top = None
        p_empty = float(self.probs(1)[sq][CLS["empty"]])
        with self._reuse_last_capture():
            now = self.top_or_none() if self._before is not None else None
        frac = self.square_changed(sq, self._before, now) if now is not None else 0.0
        self.log("pick_check", square=chess.square_name(sq), mean_change=round(frac, 2), classifier_empty=round(p_empty, 2))
        if p_empty < PICK_SURE_THERE:
            # 2026-11-29 pick test, side camera: Ng1-f3 and h2-h4 were made at the first try, but the neighbour leaning
            # over the empty source (f1 bishop over g1, g2 pawn over h2) kept the classifier at "there"; the arm then
            # went 5 more times. A large change of the source AND a piece arriving at the target = it was picked.
            # 14:56 game: Bf1 went to c4 at the first try, the king on e1 leaning over f1 kept it "there" (change 5.2 <
            # 10): a piece arriving at the target is the proof - only the picked piece can arrive there
            if frac >= PICK_MEAN_DIFF_MIN and self.arrived_at(dst_xy, now):
                self.log("pick_check_source_hidden", square=chess.square_name(sq), mean_change=round(frac, 2),
                         note="classifier still sees a piece (neighbour leaning over it) but the piece arrived at the target")
                self._left_sq = getattr(self, "_left_sq", frozenset()) | {sq}
                return False
            # the classifier is sure the piece still stands there: the image change was the cup nudging it, not a pick
            # (2026-11-27: knight b8 / pawn c2 nudged by a missed pick, change 3.6-4.7, read as picked, never moved)
            return True
        # gone when either sees it: a wrong "gone" is caught by the check after the move (the source is a move square)
        return p_empty < 0.5 and frac < PICK_MEAN_DIFF_MIN

    def arrived_at(self, dst_xy, now):
        """After a transfer: did the target square change like a piece put down there? Unknown target or off the board
        (capture slot): no proof, False (the robot tries again as before)."""
        if dst_xy is None or max(abs(float(v)) for v in dst_xy) > 4 * SQ_MM:
            return False
        if now is None or self._before is None:
            return False
        dq = min(chess.SQUARES, key=lambda s: float(np.hypot(*(np.asarray(square_xy(s)) - np.asarray(dst_xy)))))
        ch = self.square_changed(dq, self._before, now)
        seen = 1.0 - float(self.probs(1)[dq][CLS["empty"]])      # the camera must also SEE a piece there
        self.log("pick_check_target", square=chess.square_name(dq), mean_change=round(ch, 2), piece_seen=round(seen, 2))
        # 2026-11-29 17:34: e4 changed 122 (hand / shadow) with no pawn there - the missed pick was taken as made
        return ch >= ARRIVAL_CHANGE_MIN and seen >= 0.5

    def execute(self, board, move, legs, tags, ply):
        self._left_sq = frozenset()
        self._board_now = board                                # the near-base clearance check needs the position
        self._move_sq = frozenset(move_squares(board, move) | {q for _, x, y in legs for q in (x, y) if isinstance(q, int)})
        for i, (side, a, b) in enumerate(legs):
            if a == "spare":                                   # promotion: the spare queen from beside the board
                tag = self.promoted_tag(tags, self.captured, board.turn)
                if not self.collect:
                    done = {q for _, x, y in legs[:i] for q in (x, y) if isinstance(q, int)}
                    self.wait_board_clear(self._move_sq | near(done), expected=label_vector(occupancy(board)))
                self._before = self.top_or_none()
                self.transfer(side, self.spare_xy(board.turn), square_xy(b), tag, f"ply{ply:02d}_promotion")
                tags = dict(tags); tags[b] = tag; self.log("promotion_queen_placed", square=chess.square_name(b), tag=tag)
                continue
            tag = tags.get(a)
            if b != "slot" and i > 0 and legs[i - 1][2] == a:          # relay second leg: piece now on the relay square
                tag = self.relay_tag
            if tag is None:
                raise SafetyFault(f"leg {i + 1}: no piece expected on {chess.square_name(a)}")
            want = COLOR_CLS[tag_identity(tag)[0]]; t_end = time.time() + 8.0
            self._last_top = None
            if not self.collect:
                # squares next to the robot's own earlier legs changed with them (the captured piece leaned into them)
                done = {q for _, x, y in legs[:i] for q in (x, y) if isinstance(q, int)}
                self.wait_board_clear(self._move_sq | near(done), expected=label_vector(occupancy(board)))
            with self._reuse_last_capture():
                self._before = self.top_or_none()                       # arms at home: reference for the pick check
            relay = i > 0 and legs[i - 1][2] == a          # the robot itself just put this piece there
            # 2026-11-29 18:29: the queen stood on the relay square c4 (piece seen 0.96) but read as the wrong colour, and
            # COM5's leg gave up - for a relay leg "a piece is there" is enough
            while not self.collect:
                self._last_top = None
                p_src = self.probs(2)[a]
                if (float(1.0 - p_src[CLS["empty"]]) if relay else float(p_src[want])) >= 0.5:
                    break
                # 30 Nov 18:19: Bxa6 leg 2 - the f1 bishop (hidden behind the leaning e1 king) "not seen", game paused.
                # Any leg whose source no earlier leg touched: unchanged there = the piece is there (pick check verifies)
                with self._reuse_last_capture():
                    c = self.changes_since_reference() if not relay else None
                if c is not None and c[a] < KNOCK_CHANGE_MIN:        # no real change there (a hidden / misread piece)
                    self.log("classifier_doubt_static", squares=[chess.square_name(a)], note="source of the robot move")
                    break
                if time.time() > t_end:
                    raise SafetyFault(f"leg {i + 1}: piece on {chess.square_name(a)} not seen")
                time.sleep(1.0)
            src_xy = square_xy(a)
            if b == "slot":
                k = self.free_slot(side)
                self.transfer(side, src_xy, SLOTS[side][k], tag, f"ply{ply:02d}_capture")
                self.captured[side].append(tag); tags = {sq: t for sq, t in tags.items() if t != tag}
            else:
                self.transfer(side, src_xy, square_xy(b), tag, f"ply{ply:02d}_leg{i + 1}")
                self.relay_tag = tag
        return tags

    # ---------- human moves ----------
    def wait_human_move(self, board, tags, engines):
        """The legal move that best explains the camera, stable for 1.5 s. A board that matches no legal move is
        reported (squares named) until it is fixed."""
        if self.collect:
            return self.wait_human_move_collect(board, engines)
        side = "White" if board.turn else "Black"
        guide = []
        if self.args.guide:
            best = engines["guide"].analyse(board, chess.engine.Limit(time=0.5))["pv"][0]
            guide = [f"GUIDE: suggested move {board.san(best)}  ({board.legal_moves.count()} legal moves)"]
            self.show(highlight=[(best.from_square, (0, 255, 0)), (best.to_square, (0, 255, 0))])
        else:
            self.show(highlight=[])
        self.show(title=f"YOUR MOVE ({side})", lines=self.status_lines(board, guide), banner=None)
        self.log("human_turn", side=side, guide=bool(guide))
        if hasattr(self, "cmds"):
            print(f"YOUR MOVE ({side}): make it on the board. Camera not seeing it? type it here (e.g. e7e5 or Nf6) + Enter",
                  flush=True)
        self.typed = None                                   # an answer typed during the robot's move is not this move
        if not self.collect:
            self.auto_brightness(board)                     # room light changed since the last move?
        prev, since, illegal = None, time.time(), False
        illegal_since, rechecked = None, False
        while True:
            c = self.poll_commands() if hasattr(self, "cmds") else None
            if c:
                self.cmds.put(c); return None
            t = self.take_typed()
            if t:
                mv = parse_typed_move(board, t)
                if mv is None:
                    print(f"'{t}' is not a legal move for {side} here - type it like e7e5 or Nf6", flush=True)
                else:
                    self.log("human_move_typed", move=mv.uci(), note="typed by the operator, camera not needed")
                    print(f"Your move {board.san(mv)} taken as typed (make sure it is on the board)", flush=True)
                    self.show(banner=None); self.set_reference()
                    return mv
            self._last_top = None
            p = self.probs(1)
            with self._reuse_last_capture():
                mv, info = self.infer(board, p)
            key = (info["status"], mv, tuple(info["disagree"]))
            if key != prev:
                prev, since = key, time.time()
                continue
            if time.time() - since < HUMAN_STILL_S:        # board still (hand away, piece put down); two reads agree
                time.sleep(0.2); continue
            if info["status"] == "ok" and mv is None:      # nothing moved (or the position was restored)
                if illegal:
                    illegal = False
                    self.show(banner="Position restored - your move", banner_color=(0, 140, 0)); self.log("illegal_undone")
                time.sleep(0.3); continue
            with self._reuse_last_capture():
                accepted = self.judge_human_move(board, mv, info)
            if accepted is not None:
                self.show(banner=None)
                with self._reuse_last_capture():
                    self.set_reference()
                return accepted
            # ROSCon 4 Dec: legal moves (f7f6, g8h6, b7b6) refused because only the arrival square read unsure; the
            # move itself was the camera's best / second guess. Board still 4 s and every doubtful square belongs to
            # that move -> take it.
            doubt_wait_s = 1.0 if (getattr(self, "cfg", None) or {}).get("venue_fast_turn") else 4.0
            ds = set(info.get("disagree") or []) if time.time() - since >= doubt_wait_s else set()
            for cand in (mv.uci() if mv is not None else None, info.get("runner_up")):
                if not cand or not ds:
                    continue
                m = chess.Move.from_uci(cand)
                if m in board.legal_moves and ds <= {chess.square_name(m.from_square), chess.square_name(m.to_square)}:
                    self.log("human_move_doubt_accepted", move=cand, squares=sorted(ds))
                    self.show(banner=None)
                    with self._reuse_last_capture():
                        self.set_reference()
                    return m
            if (getattr(self, "cfg", None) or {}).get("venue_fast_turn") and time.time() - since >= 2.0 and info["status"] != "ok":
                # Optional exhibition-hall fast-turn override: take best legal guess after 2 s still
                for cand in (mv.uci() if mv is not None else None, info.get("runner_up")):
                    if cand and chess.Move.from_uci(cand) in board.legal_moves:
                        self.log("human_move_best_guess", move=cand, squares=list(info.get("disagree") or [])[:8],
                                 status=info["status"])
                        self.show(banner=None)
                        with self._reuse_last_capture():
                            self.set_reference()
                        return chess.Move.from_uci(cand)
            if time.time() - since < 4.0:                   # unclear (hand in view, piece in the hand): keep looking
                time.sleep(0.2); continue
            if illegal and not rechecked and len(info["disagree"]) >= CAMERA_RECHECK_SQUARES \
                    and time.time() - illegal_since >= CAMERA_RECHECK_S:
                rechecked = True                            # once per turn: several squares at once = camera knocked?
                if self.recheck_camera():
                    prev = None; continue                   # read the board again with the new camera pose
            if not illegal:
                illegal = True; illegal_since = time.time()
                sq = " ".join(info["disagree"][:6]) or "(two moves look alike)"
                self.show(banner=f"Board does not match a legal move: {sq}", banner_color=(0, 0, 255))
                self.log("illegal_move", squares=info["disagree"], status=info["status"], runner_up=info.get("runner_up"))
                print(f"Board does not match a legal move - check squares {sq} (put the piece back or finish the move; "
                      "or type the move you made, e.g. e7e5)", flush=True)
            time.sleep(0.3)

    def recheck_camera(self):
        """The board suddenly matches no legal move on several squares: the camera may have been knocked (2026-11-27:
        the laptop moved and pulled the camera cable; 5 squares read wrong, a legal move was refused). Register it on
        the board again, as at the start. True when the new pose was taken; the old one is kept when that fails."""
        try:
            rep = self.correct_camera(frames=4, wait_s=3.0)
        except Exception as exc:                            # markers covered, board not readable: keep the old pose
            self.log("camera_recheck_failed", reason=str(exc)); return False
        self.log("camera_rechecked", change_mm=rep.get("change_mm"), mode=rep.get("mode"), rms_mm=rep.get("rms_mm"))
        print(f"Camera re-aligned on the board (moved {rep.get('change_mm')} mm) - reading the board again", flush=True)
        return True

    def judge_human_move(self, board, mv, info):
        """The human move to accept, or None. A confident classifier answer is taken as it is. When the classifier
        doubts some squares ("mismatch") the move is still accepted if those squares did not change in the image
        since the last confirmed position (a classifier error, not a hand or a misplaced piece), none of them belongs
        to the move, and the move's own squares did change."""
        if mv is None:
            return None
        if info["status"] == "ok":
            return mv
        if info["status"] != "mismatch" or info.get("margin", 0.0) < 2.0:
            return None
        c = self.changes_since_reference()
        if c is None:
            return None
        squares = move_squares(board, mv); bad = [chess.parse_square(n) for n in info["disagree"]]
        b2 = board.copy(); b2.push(mv)
        exp = {q: CLS["white" if pc.color else "black"] for q, pc in b2.piece_map().items()}

        def excused(q):
            # 30 Nov 15:32-15:36: f1 / g1 misread since Nf3 (leaning pieces, a captured knight beside g1) blocked the
            # human's h4-h3 for 4 minutes - an old doubt away from the move is excused when it barely changed or when
            # pieces lean over it in the picture
            if q == mv.to_square and not board.is_capture(mv):
                # 30 Nov 18:46: g7-g6 was the clear best guess, but the pawn on g6 hid behind its leaning neighbours.
                # The target may be hidden when it visibly changed and the from-square changed too
                return (c[q] >= STATIC_MAX and c[mv.from_square] >= STATIC_MAX
                        and max(self.hiding(q, exp, seen)[0] for seen in ("empty", "white", "black")) >= OCCLUDED_MIN)
            if q in squares:
                return False
            if c[q] < STATIC_DOUBT_MAX:
                return True
            return max(self.hiding(q, exp, seen)[0] for seen in ("empty", "white", "black")) >= OCCLUDED_MIN
        if bad and all(excused(q) for q in bad) and all(c[q] >= STATIC_MAX for q in squares):
            self.log("classifier_doubt_static", squares=info["disagree"][:8], note=f"human move {mv.uci()} accepted")
            return mv
        return None

    def wait_human_move_collect(self, board, engines):
        """Collect mode: the human plays the guide's move (or types another legal move in the terminal). The move is
        accepted when its from- and to-squares changed in the camera image and the board has been still for 2 s."""
        import queue
        side = "White" if board.turn else "Black"
        expected = engines["guide"].analyse(board, chess.engine.Limit(time=0.5))["pv"][0]

        def announce(mv, typed=False):
            san = board.san(mv)
            self.show(title=f"YOUR MOVE ({side}): play {san}", banner=f"Play {san}  ({mv.uci()})", banner_color=(0, 140, 0),
                      lines=self.status_lines(board, [f"{'YOUR' if typed else 'GUIDE'} move {san}: make it, then hands away"]),
                      highlight=[(mv.from_square, (0, 255, 0)), (mv.to_square, (0, 255, 0))])
            extra = ""
            if board.is_castling(mv):
                r_from, r_to = self.castling_rook(board, mv)
                extra = f" CASTLING: move the king AND the rook {chess.square_name(r_from)} -> {chess.square_name(r_to)}."
            print(f"YOUR MOVE ({side}): play {san} ({mv.uci()}) on the board, then take your hand away.{extra} "
                  "To play a different move, type it here (e.g. e7e5) + Enter; type 'done' if the move is made but not seen.",
                  flush=True)
            self.log("human_turn", side=side, expected=mv.uci(), typed=typed)

        announce(expected)
        before = self.top_grey(); prev = before; since = time.time(); asked = False
        while True:
            try:
                c = self.cmds.get_nowait()
            except queue.Empty:
                c = None
            if c and c.strip().lower() == "done":
                self.log("human_move_confirmed_by_operator", move=expected.uci())
                after = board.copy(); after.push(expected)
                self.record(after, f"ply{len(board.move_stack) + 1:02d}_human_{expected.uci()}")
                return expected
            if c:
                mv = None
                for parse in (board.parse_uci, board.parse_san):
                    try:
                        mv = parse(c); break
                    except ValueError:
                        pass
                if mv is not None:
                    expected = mv; announce(mv, typed=True)
                elif c.strip().lower() in self.COMMANDS:
                    self.cmds.put(c); return None
                else:
                    print(f"'{c}' is not a legal move here", flush=True)
            time.sleep(0.3); cur = self.top_grey()
            if float(np.mean(np.abs(cur.astype(np.int16) - prev.astype(np.int16)))) > BOARD_STILL_MAX:
                since = time.time()
            prev = cur
            if time.time() - since < 2.0:
                continue
            mv = self.collect_decide(board, expected, before, cur)
            if mv is not None:
                after = board.copy(); after.push(mv)
                self.record(after, f"ply{len(board.move_stack) + 1:02d}_human_{mv.uci()}")
                return mv
            if not asked and time.time() - since > 8.0 and self.something_changed(before, cur):
                asked = True
                self.log("human_move_unclear", expected=expected.uci())
                print("Camera is not sure which move was played: type the move (e.g. c5b4) + Enter, or 'done' if you "
                      f"played {board.san(expected)}.", flush=True)

    def something_changed(self, before, cur):
        ch = np.array([self.square_changed(q, before, cur) for q in chess.SQUARES])
        return float(np.max(ch - np.median(ch))) >= 10.0

    def collect_decide(self, board, expected, before, cur):
        """Collect mode: which move did the human make (None = not sure yet)? The classifier picks among ALL legal
        moves (2026-11-23: the human played cxb4 instead of the guide's c4; a shadow made c4 'change' and the old
        squares-changed test took c4). Without a confident classifier, the guide's move is taken only when its squares
        changed in the image AND the classifier agrees on each of them. Lighting changes are removed (median)."""
        probs = self.probs(2)
        mv, info = self.infer(board, probs)
        if info["status"] == "ok" and mv is not None:
            if self.confirmed_move(board, reads=1, frames=2) != mv:     # a second, fresh read must agree
                return None
            self.log("human_move_seen", move=mv.uci(), source="classifier", margin=info["margin"],
                     guide=expected.uci())
            return mv
        squares = sorted(move_squares(board, expected))
        all_ch = np.array([self.square_changed(q, before, cur) for q in chess.SQUARES]); med = float(np.median(all_ch))
        ch = [float(all_ch[q]) - med for q in squares]
        after = board.copy(); after.push(expected); y = label_vector(occupancy(after))
        agree = all(float(probs[q][y[q]]) >= 0.5 for q in squares)
        if min(ch) >= HUMAN_MEAN_DIFF_MIN and agree:
            self.log("human_move_seen", move=expected.uci(), source="image change + classifier on the move squares",
                     changes={chess.square_name(q): round(c, 1) for q, c in zip(squares, ch)}, classifier=info["status"])
            return expected
        return None

    @staticmethod
    def castling_rook(board, mv):
        """(rook from, rook to) of a castling move."""
        rank = chess.square_rank(mv.from_square)
        if board.is_kingside_castling(mv):
            return chess.square(7, rank), chess.square(5, rank)
        return chess.square(0, rank), chess.square(3, rank)

    def infer(self, board, probs):
        """infer_move, but a square the camera misreads because it hides behind neighbouring pieces (side camera) does
        not turn the reading into a 'mismatch' (2026-11-27: after 5. Bc4 the knight on d4 read 'white' for good)."""
        c = self.changes_since_reference() if hasattr(getattr(self, "vision", None), "T") else None
        if c is not None:
            # a square whose picture did not change since the last confirmed position keeps its known piece: only the
            # squares the human really touched decide the move (2026-11-28: g2 / e4 / b8 misread in bright light made
            # 1...Nc6 a 'mismatch')
            probs = np.array(probs, float, copy=True); exp = label_vector(occupancy(board))
            for sq in chess.SQUARES:
                if c[sq] < STATIC_MAX:
                    probs[sq] = 0.0; probs[sq][exp[sq]] = 1.0
        mv, info = infer_move(board, probs)
        if info["status"] == "mismatch" and hasattr(getattr(self, "vision", None), "T"):
            b = board.copy()
            if mv is not None:
                b.push(mv)
            if not self.unexplained(b, probs):
                info = dict(info, status="ok" if info["margin"] >= 2.0 else "ambiguous", hidden=info["disagree"], disagree=[])
        return mv, info

    def confirmed_move(self, board, reads=2, gap_s=0.4, frames=4):
        """The human move the classifier sees confidently in `reads` fresh camera reads in a row, else None. One read
        can be fooled (a hand, a shadow, a piece still in the air); a wrongly accepted human move makes the robot play
        twice in a row (2026-11-23, ply 12: a 'human' cxd3 nobody played, then the robot took its own pawn)."""
        first = None
        for i in range(reads):
            if i:
                time.sleep(gap_s)
            self._last_top = None
            p = self.probs(frames)
            with self._reuse_last_capture():
                mv, info = self.infer(board, p)
            if info["status"] != "ok" or mv is None or (first is not None and mv != first):
                return None
            first = mv
        return first

    def early_human_move(self, board_after, tags_after):
        return self.confirmed_move(board_after)

    def capture_leg_done(self, board, mv):
        """The game paused in the middle of a capture: the captured piece is already gone, the robot's own piece has
        not moved yet (2026-11-29 18:15, Qxd4: knight in the slot, queen still on d1 - the game waited for a hand)."""
        if mv is None or not board.is_capture(mv) or board.is_en_passant(mv):
            return False
        b = board.copy(); b.remove_piece_at(mv.to_square)
        try:
            self._last_top = None
            p = self.probs(4)
        except Exception:
            return False
        if float(p[mv.to_square][CLS["empty"]]) < 0.5:
            return False
        with self._reuse_last_capture():
            return not self.unexplained_hard(b, p, touched=frozenset({mv.to_square}))

    def resync(self, board, tags, pending):
        b, t, ok = self._resync(board, tags, pending)
        if ok:
            with self._reuse_last_capture():
                self.set_reference()
        return b, t, ok

    def _resync(self, board, tags, pending):
        self._last_top = None
        p = self.probs(4)
        was_wrong, self._mismatch = getattr(self, "_mismatch", None), None
        with self._reuse_last_capture():
            if not self.unexplained_hard(board, p):
                return board, tags, True
        if pending is not None:
            b2 = board.copy(); b2.push(pending); t2 = self.apply_tags(board, pending, tags)
            with self._reuse_last_capture():
                un = self.unexplained_hard(b2, p, touched=frozenset(move_squares(board, pending)))
                c = self.changes_since_reference()
            # never for a capture: there the change can be the captured piece leaving (30 Nov 18:20: Bxa6 taken as made
            # while the bishop still stood on f1 - the game then thought its bishop was on a6)
            if un and c is not None and not board.is_capture(pending) and all(
                    chess.parse_square(q) == pending.to_square and c[pending.to_square] >= ARRIVAL_CHANGE_MIN
                                           and np.asarray(p)[pending.from_square].argmax() == CLS["empty"] for q in un):
                self.log("resync_destination_seen_by_change", square=chess.square_name(pending.to_square)); un = []
            if not un:
                self.log("resync_move_completed", move=pending.uci()); return b2, t2, True
            if getattr(getattr(self, "args", None), "mode", "dual") == "human":
                mv = self.confirmed_move(b2)
                if mv is not None:
                    t3 = self.apply_tags(b2, mv, t2); hs = b2.san(mv); b2.push(mv)
                    self.log("resync_move_completed", move=pending.uci())
                    self.log("human_move", move=hs, uci=mv.uci(), note="made while the robot was checking")
                    return b2, t3, True
        diff = disagree(occupancy(board), p); now = time.time()
        if was_wrong is None:                               # a new mismatch: maybe the camera was just knocked
            self._mismatch_since, self._mismatch_rechecked = now, False
        if (len(diff) >= CAMERA_RECHECK_SQUARES and not getattr(self, "_mismatch_rechecked", True)
                and now - getattr(self, "_mismatch_since", now) >= CAMERA_RECHECK_S):
            self._mismatch_rechecked = True                 # 2026-11-27: d3 f3 h3 g6 'occupied' after the area was cleared
            if self.recheck_camera():
                self._mismatch = diff; return board, tags, False     # the next round reads with the new pose
        if diff != was_wrong:
            print(f"Board does not match the game: check squares {' '.join(diff)} "
                  "(it continues by itself once they are right; P pause, N new game, E end)", flush=True)
            self.log("board_mismatch", squares=diff)
        self._mismatch = diff
        self.show(banner="Board mismatch - fix " + " ".join(diff[:6]), banner_color=(0, 0, 255))
        return board, tags, False

    def play(self):
        self.log("untagged_mode", classifier=self.clf_path, device=self.clf.device)
        return super().play()
