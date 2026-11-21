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

import time

import chess
import chess.engine
import cv2
import numpy as np

from .piece_vision import CLASSES, CLS, BoardCamera, infer_move, label_vector, occupancy, square_centre_px
from .robot_demo import REPO, SIDE_OF, square_xy, tag_identity
from .robot_game import SLOTS, Game
from .safety import SafetyFault

WARP_WH = (1296, 972)        # the classifier was trained on half-resolution frames: classify at that size
BOARD_STILL_MAX = 1.2        # collect mode: mean grey change of the board between frames ~0.3 s apart below this = nothing moving
HUMAN_MEAN_DIFF_MIN = 2.0    # collect mode, human move: a square counts as changed at this mean grey change (a black
                             # queen d8 -> a5, dark square to dark square, stayed below 3.0; still squares 0.3-0.9)
PICK_MEAN_DIFF_MIN = 3.0     # collect mode: piece gone when the square centre's mean grey level change is at least this
                             # (measured 2026-11-21: black pawn lifted off dark c7 5.7; untouched squares 0.4-1.7;
                             # white pawn off light e2 far larger)
COLOR_CLS = {chess.WHITE: CLS["white"], chess.BLACK: CLS["black"]}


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
    collect = False                   # collect mode (set from --collect)

    def __init__(self, args):
        super().__init__(args)
        path = getattr(args, "classifier", None) or str(REPO / ".runtime" / "piece_model" / "latest.pt")
        from pathlib import Path
        if not Path(path).exists():
            raise SafetyFault(f"no square classifier at {path}: train it first (run-so101.ps1 train)")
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
            if (f.shape[1], f.shape[0]) != WARP_WH:
                f = cv2.resize(f, WARP_WH, interpolation=cv2.INTER_AREA)
            out.append(self.clf.board_probs(f, cam))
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
        board = chess.Board(); [board.push_uci(u) for u in st["moves"]]
        tags = {int(k): v for k, v in st["tags"].items()}; self.captured = st["captured"]
        if self.compare(placement, tags)[0]:
            return board, tags, "resumed saved game"
        for mv in board.legal_moves:
            t2 = self.apply_tags(board, mv, tags)
            if self.compare(placement, t2)[0]:
                cap = [t for t in tags.values() if t not in t2.values()]
                if cap:
                    self.captured[SIDE_OF[board.turn]].extend(cap)
                b2 = board.copy(); b2.push(mv)
                return b2, t2, f"resumed saved game + completed move {mv.uci()}"
        return None

    def load_position(self):
        """Collect mode, new game: the operator has set up the start position (the classifier does not know real pieces
        yet, so it cannot confirm it); everything else as in the tagged game."""
        if self.collect and self.args.new_game and not self.args.start_moves:
            from .robot_game import start_tags
            board, tags = chess.Board(), start_tags(); self.captured = {"right": [], "left": []}; self.save_state(board, tags)
            self.log("position", source="collect: start position set up by the operator (not camera-checked)", fen=board.fen())
            return board, tags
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

    def square_changed(self, sq, before, after, half=20):
        """Mean grey-level change of the square centre (40 x 40 px of the 64 px top-down square)."""
        u, v = (int(round(c)) for c in square_centre_px(sq))
        a = before[v - half:v + half, u - half:u + half].astype(np.int16); b = after[v - half:v + half, u - half:u + half].astype(np.int16)
        return float(np.mean(np.abs(a - b)))

    def pause_on_fault(self, exc, where):
        if not self.collect:
            return super().pause_on_fault(exc, where)
        self.log("fault", where=where, reason=str(exc))
        for side in ("right", "left"):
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
        t_end = time.time() + wait_clear_s
        while True:
            errors, on = self._check_once(board, tags, label)
            if not errors or time.time() > t_end:
                return errors, on
            self.log("waiting_for_clear_view", squares=[e.split(":")[0] for e in errors][:8]); time.sleep(1.5)

    def _check_once(self, board, tags, label):
        fr = self.vision.grab(); cv2.imwrite(str(self.run_dir / "snapshots" / f"{label}.jpg"), cv2.resize(fr, WARP_WH))
        p = self.probs(2); exp = tag_colors(tags); y = p.argmax(1)
        errors = [f"{sq}: expected {CLASSES[label_vector(exp)[chess.parse_square(sq)]]}, camera sees "
                  f"{CLASSES[y[chess.parse_square(sq)]]}" for sq in disagree(exp, p)]
        on = {t: (sq, square_xy(sq), 0.0) for sq, t in tags.items()}      # pieces are placed at the square centres
        return errors, on

    def piece_still_at(self, tag, src_xy):
        sq = min(chess.SQUARES, key=lambda s: float(np.hypot(*(np.asarray(square_xy(s)) - np.asarray(src_xy)))))
        if self.collect:
            p_empty = float(self.probs(1)[sq][CLS["empty"]])
            frac = self.square_changed(sq, self._before, self.top_grey())
            self.log("pick_check", square=chess.square_name(sq), mean_change=round(frac, 2), classifier_empty=round(p_empty, 2))
            return frac < PICK_MEAN_DIFF_MIN
        return float(self.probs(1)[sq][CLS["empty"]]) < 0.5

    def execute(self, board, move, legs, tags, ply):
        for i, (side, a, b) in enumerate(legs):
            tag = tags.get(a)
            if b != "slot" and i > 0 and legs[i - 1][2] == a:          # relay second leg: piece now on the relay square
                tag = self.relay_tag
            if tag is None:
                raise SafetyFault(f"leg {i + 1}: no piece expected on {chess.square_name(a)}")
            want = COLOR_CLS[tag_identity(tag)[0]]; t_end = time.time() + 8.0
            if self.collect:
                self._before = self.top_grey()                      # arms at home: reference for the pick check
            while not self.collect and float(self.probs(2)[a][want]) < 0.5:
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
        prev, since, illegal = None, time.time(), False
        while True:
            c = self.poll_commands() if hasattr(self, "cmds") else None
            if c:
                self.cmds.put(c); return None
            mv, info = infer_move(board, self.probs(2))
            key = (info["status"], mv, tuple(info["disagree"]))
            if key != prev:
                prev, since = key, time.time()
                continue
            if time.time() - since < 1.5:                  # board still for 1.5 s (hand away, piece put down)
                time.sleep(0.2); continue
            if info["status"] == "ok" and mv is None:      # nothing moved (or the position was restored)
                if illegal:
                    illegal = False
                    self.show(banner="Position restored - your move", banner_color=(0, 140, 0)); self.log("illegal_undone")
                time.sleep(0.3); continue
            if info["status"] == "ok":
                self.show(banner=None)
                return mv
            if time.time() - since < 4.0:                   # unclear (hand in view, piece in the hand): keep looking
                time.sleep(0.2); continue
            if not illegal:
                illegal = True
                sq = " ".join(info["disagree"][:6]) or "(two moves look alike)"
                self.show(banner=f"Board does not match a legal move: {sq}", banner_color=(0, 0, 255))
                self.log("illegal_move", squares=info["disagree"], status=info["status"], runner_up=info.get("runner_up"))
                print(f"Board does not match a legal move - check squares {sq} (put the piece back or finish the move)", flush=True)
            time.sleep(0.3)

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
        before = self.top_grey(); prev = before; since = time.time()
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
            squares = [expected.from_square, expected.to_square]
            if board.is_castling(expected):
                squares += list(self.castling_rook(board, expected))      # the rook must have moved too
            ch = [self.square_changed(q, before, cur) for q in squares]
            if min(ch) >= HUMAN_MEAN_DIFF_MIN:
                self.log("human_move_seen", move=expected.uci(), changes={chess.square_name(q): round(c, 1) for q, c in zip(squares, ch)})
                after = board.copy(); after.push(expected)
                self.record(after, f"ply{len(board.move_stack) + 1:02d}_human_{expected.uci()}")
                return expected

    @staticmethod
    def castling_rook(board, mv):
        """(rook from, rook to) of a castling move."""
        rank = chess.square_rank(mv.from_square)
        if board.is_kingside_castling(mv):
            return chess.square(7, rank), chess.square(5, rank)
        return chess.square(0, rank), chess.square(3, rank)

    def early_human_move(self, board_after, tags_after):
        mv, info = infer_move(board_after, self.probs(4))
        return mv if info["status"] == "ok" else None

    def resync(self, board, tags, pending):
        p = self.probs(4)
        was_wrong, self._mismatch = getattr(self, "_mismatch", None), None
        if not disagree(occupancy(board), p):
            return board, tags, True
        if pending is not None:
            b2 = board.copy(); b2.push(pending); t2 = self.apply_tags(board, pending, tags)
            if not disagree(occupancy(b2), p):
                self.log("resync_move_completed", move=pending.uci()); return b2, t2, True
            if getattr(getattr(self, "args", None), "mode", "dual") == "human":
                mv, info = infer_move(b2, p)
                if info["status"] == "ok" and mv is not None:
                    t3 = self.apply_tags(b2, mv, t2); hs = b2.san(mv); b2.push(mv)
                    self.log("resync_move_completed", move=pending.uci())
                    self.log("human_move", move=hs, uci=mv.uci(), note="made while the robot was checking")
                    return b2, t3, True
        diff = disagree(occupancy(board), p)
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
