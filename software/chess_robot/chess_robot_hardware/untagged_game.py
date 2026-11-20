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
"""
from __future__ import annotations

import time

import chess
import chess.engine
import cv2
import numpy as np

from .piece_vision import CLASSES, CLS, BoardCamera, infer_move, label_vector, occupancy
from .robot_demo import REPO, SIDE_OF, square_xy, tag_identity
from .robot_game import SLOTS, Game
from .safety import SafetyFault

WARP_WH = (1296, 972)        # the classifier was trained on half-resolution frames: classify at that size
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

    def __init__(self, args):
        super().__init__(args)
        path = getattr(args, "classifier", None) or str(REPO / ".runtime" / "piece_model" / "latest.pt")
        from pathlib import Path
        if not Path(path).exists():
            raise SafetyFault(f"no square classifier at {path}: train it first (run-so101.ps1 train)")
        from .piece_classifier import PieceClassifier
        self.clf = PieceClassifier(path); self.clf_path = path
        self._bc = None; self._bc_key = None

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

    def board_from_placement(self, placement, turn):
        raise SafetyFault("without tags the camera cannot tell which piece is which: start with -NewGame (start "
                          "position) or set the board exactly as the saved game and run again")

    # ---------- checks ----------
    def check(self, board, tags, label, wait_clear_s=10.0):
        """Every square must match. Disagreeing squares (hand / arm in view) are re-checked until wait_clear_s."""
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
        return float(self.probs(1)[sq][CLS["empty"]]) < 0.5

    def execute(self, board, move, legs, tags, ply):
        for i, (side, a, b) in enumerate(legs):
            tag = tags.get(a)
            if b != "slot" and i > 0 and legs[i - 1][2] == a:          # relay second leg: piece now on the relay square
                tag = self.relay_tag
            if tag is None:
                raise SafetyFault(f"leg {i + 1}: no piece expected on {chess.square_name(a)}")
            want = COLOR_CLS[tag_identity(tag)[0]]; t_end = time.time() + 8.0
            while float(self.probs(2)[a][want]) < 0.5:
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
