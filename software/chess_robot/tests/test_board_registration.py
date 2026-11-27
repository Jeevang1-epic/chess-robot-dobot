"""Camera pose from the printed chessboard (venue set-up): synthetic camera images with a known pose.

Covers what has to hold at a new venue: the stand moved (in-plane correction), the camera re-mounted (full pose from
the empty board), and the dangerous cases that must be refused instead of silently accepted: a tilt change with
pieces on the board and no markers, a pose matched two squares off (a checkerboard repeats every two squares), and
table markers that disagree with the board.
"""
import json
import math

import chess
import cv2
import numpy as np
import pytest

from chess_robot_hardware import board_registration as br
from chess_robot_hardware.piece_vision import SQ_MM, BoardCamera, square_xy
from chess_robot_hardware.robot_demo import CFG_PATH, REPO

CFG = json.loads(CFG_PATH.read_text())
CFG.update(json.loads((CFG_PATH.parents[1] / "tests" / "data" / "camera_reference.json").read_text()))   # fixed pose, not the live one
INTR = json.loads((REPO / CFG["intrinsics_path"]).read_text())
WH = (1296, 972)
T_TRUE = np.array(CFG["camera_T_board"], float)
START = {sq for sq in chess.SQUARES if chess.square_rank(sq) in (0, 1, 6, 7)}


def cam_for(T):
    return BoardCamera(INTR["camera_matrix_K"], INTR["distortion_coeffs"], T, WH, tuple(INTR.get("resolution_wh", (2592, 1944))))


def render(T, occupied=(), seed=0):
    """Grey camera image of the board (table, paper margin, squares) with pieces drawn as a base disc + top plate."""
    cam = cam_for(T); ss = 4; img = np.full((WH[1] * ss, WH[0] * ss), 150, np.uint8)

    def poly(pts_mm, val, z=0.0):
        # rendered 4x supersampled and area-averaged: exact pixel-centre geometry (OpenCV's anti-aliased polygons are
        # biased by ~0.35 px, which would look like a registration error of ~0.35 mm)
        uv = (cam.project([(x, y, z) for x, y in pts_mm]) + 0.5) * ss - 0.5
        cv2.fillPoly(img, [(uv * 16).round().astype(np.int32)], int(val), lineType=cv2.LINE_8, shift=4)
    m = 4 * SQ_MM + 12
    poly([(-m, -m), (m, -m), (m, m), (-m, m)], 205)                       # paper margin around the squares
    for sq in chess.SQUARES:
        x, y = square_xy(sq); h = SQ_MM / 2; f, r = chess.square_file(sq), chess.square_rank(sq)
        poly([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)], 25 if (f + r) % 2 == 0 else 185)
    for sq in occupied:
        x, y = square_xy(sq); white = chess.square_rank(sq) < 4; c = 235 if white else 15
        poly([(x + 12 * math.cos(a), y + 12 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24)], c)
        poly([(x - 13.8, y - 13.8), (x + 13.8, y - 13.8), (x + 13.8, y + 13.8), (x - 13.8, y + 13.8)], c, z=42.0)
    img = cv2.GaussianBlur(cv2.resize(img, WH, interpolation=cv2.INTER_AREA), (3, 3), 0.8)
    noise = np.random.default_rng(seed).normal(0, 2.0, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def inplane(T, dx, dy, deg):
    C = np.eye(4); t = math.radians(deg); C[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    C[:2, 3] = [dx / 1000.0, dy / 1000.0]
    return T @ np.linalg.inv(C)


def tilt(T, deg, axis=0):
    r = np.zeros(3); r[axis] = math.radians(deg); D = np.eye(4); D[:3, :3] = cv2.Rodrigues(r)[0]
    return D @ T


def error_mm(Ta, Tb):
    """Largest disagreement of two poses over the board corners, at board level and 80 mm up (cup height)."""
    a, b = cam_for(Ta), cam_for(Tb)
    pts = [(x, y, z) for x in (-122.0, 122.0) for y in (-122.0, 122.0) for z in (0.0, 80.0)]
    return max(float(np.linalg.norm(b.ray(a.project([p])[0], p[2]) - np.array(p[:2]))) for p in pts)


def test_stand_moved_is_corrected_in_plane_with_pieces_on_the_board():
    frames = [render(T_TRUE, START, seed=k) for k in range(2)]
    cam = cam_for(inplane(T_TRUE, 22.0, -14.0, 2.0))
    rep = br.register(frames, cam)
    assert rep["ok"] and rep["mode"] == "in-plane", rep
    assert error_mm(cam.T, T_TRUE) < 0.5


def test_re_mounted_camera_full_pose_from_the_empty_board():
    frames = [render(T_TRUE, (), seed=k) for k in range(2)]
    T0 = tilt(inplane(T_TRUE, 12.0, 8.0, 1.0), 1.5, 1); T0[2, 3] += 0.03
    cam = cam_for(T0)
    rep = br.register(frames, cam)
    assert rep["ok"] and rep["mode"] == "full pose", rep
    assert error_mm(cam.T, T_TRUE) < 0.8


def marker_px(T, ids=("41", "43")):
    return {int(k): cam_for(T).project([(*CFG["board_anchors_mm"][k], 0.0)])[0] for k in ids}


def test_tilt_change_with_pieces_is_refused_when_a_marker_is_in_view():
    """A 3 degree tilt moves the board image ~75 mm: the corner fit then latches onto the pattern two squares off,
    which the picture alone cannot reveal (pieces along the edge hide the board-edge cue). A visible table marker
    reveals it; the game therefore requires at least one marker in view (Game.correct_camera)."""
    frames = [render(T_TRUE, START)]
    T0 = tilt(T_TRUE, 3.0); cam = cam_for(T0)
    rep = br.register(frames, cam, anchor_px=marker_px(T_TRUE), anchors_mm=CFG["board_anchors_mm"])
    assert not rep["ok"] and np.allclose(cam.T, T0), rep


def test_match_two_squares_off_is_refused_by_the_board_edge():
    frames = [render(T_TRUE, ())]
    T0 = inplane(T_TRUE, 2 * SQ_MM, 0.0, 0.0); cam = cam_for(T0)       # same pattern, wrong squares
    rep = br.register(frames, cam)
    assert not rep["ok"] and "whole squares" in rep["reason"], rep
    assert np.allclose(cam.T, T0)


def test_markers_that_disagree_with_the_board_are_refused():
    frames = [render(T_TRUE, START)]
    anchors_mm = {str(k): v for k, v in CFG["board_anchors_mm"].items()}
    px = {int(k): cam_for(T_TRUE).project([(v[0], v[1], 0.0)])[0] for k, v in anchors_mm.items()}
    moved = dict(anchors_mm); moved["41"] = [anchors_mm["41"][0] + 35.0, anchors_mm["41"][1]]
    cam = cam_for(T_TRUE)
    assert br.register(frames, cam, anchor_px=px, anchors_mm=anchors_mm)["ok"]
    rep = br.register(frames, cam_for(T_TRUE), anchor_px=px, anchors_mm=moved)
    assert not rep["ok"] and "41" in rep["reason"]


def test_too_few_visible_corners_is_refused():
    everything = set(chess.SQUARES) - {chess.D4, chess.E4, chess.D5, chess.E5}
    rep = br.register([render(T_TRUE, everything)], cam_for(T_TRUE))
    assert not rep["ok"]


def test_empty_board_alone_gives_the_pose_at_a_new_place():
    """Set-up at a new place: camera moved 60 mm and turned 8 deg, markers not where they were. The empty board alone
    (chessboard detector + the stored pose for which way round the board is) gives a first estimate the corner fit
    refines; a board turned 180 deg (same pattern) is not taken because the stored pose says where White is."""
    T_new = tilt(inplane(T_TRUE, 60.0, -40.0, 8.0), 2.0, 1)
    frame = render(T_new, ())
    cam = cam_for(T_TRUE)
    T0 = br.pose_from_empty_board(frame, cam.K, cam.dist, T_TRUE)
    assert T0 is not None and error_mm(T0, T_new) < 5.0
    cam = cam_for(T0)
    rep = br.register([frame], cam)
    assert rep["ok"] and error_mm(cam.T, T_new) < 1.0, rep


def test_markers_put_down_anew_are_accepted_only_in_the_set_up():
    frame = render(T_TRUE, ())
    anchors_mm = {str(k): v for k, v in CFG["board_anchors_mm"].items()}
    px = {int(k): cam_for(T_TRUE).project([(v[0] + 25.0, v[1] + 25.0, 0.0)])[0] for k, v in anchors_mm.items()}
    assert not br.register([frame], cam_for(T_TRUE), anchor_px=px, anchors_mm=anchors_mm)["ok"]
    rep = br.register([frame], cam_for(T_TRUE), anchor_px=px, anchors_mm=anchors_mm, markers_may_move=True)
    assert rep["ok"] and rep.get("markers_moved"), rep


def test_a_board_turned_a_quarter_turn_is_recognised():
    """2026-11-27: the new board was put down turned 90 deg (a1 light): the set-up says so."""
    frame = render(T_TRUE, ())
    assert not br.colours_swapped(cam_for(T_TRUE), frame)
    assert br.colours_swapped(cam_for(inplane(T_TRUE, SQ_MM, 0.0, 0.0)), frame)   # one square off = colours swapped


def test_camera_turned_a_quarter_turn_still_gives_a_correctly_coloured_board():
    """At a venue the camera may hang any way round: of the 4 turns the chessboard detector allows, a correctly
    coloured one (a1 dark) is taken; which end is White is then read from the white pieces (Game.orient_by_pieces)."""
    T_new = inplane(T_TRUE, 0.0, 0.0, 90.0)
    frame = render(T_new, ())
    cam = cam_for(T_TRUE)
    T0 = br.pose_from_empty_board(frame, cam.K, cam.dist, T_TRUE, wh=WH)
    assert T0 is not None and not br.colours_swapped(cam_for(T0), frame)
    flip = T_new @ np.diag([-1.0, -1.0, 1.0, 1.0])
    assert min(error_mm(T0, T_new), error_mm(T0, flip)) < 5.0


def test_white_pieces_at_the_far_end_turn_the_board_frame_round():
    import chess_robot_hardware.robot_game as rg
    from chess_robot_hardware.piece_vision import CLS
    g = rg.Game.__new__(rg.Game); g.cfg = json.loads(CFG_PATH.read_text()); g.log = lambda *a, **k: None
    T = np.array(g.cfg["camera_T_board"], float)
    g.vision = type("V", (), {"T": T})(); g.cam = type("C", (), {"geometry": type("G", (), {"T": T})()})()
    p = np.zeros((64, 3)); p[:, CLS["empty"]] = 1.0
    for q in chess.SQUARES:
        if chess.square_rank(q) >= 6:
            p[q] = [0.0, 1.0, 0.0]                                # white pieces seen on ranks 7-8
    g.probs = lambda frames=4: p
    written = []
    import chess_robot_hardware.robot_game as mod
    orig = mod.CFG_PATH
    class P:
        def write_text(self, s): written.append(s)
    mod.CFG_PATH = P()
    try:
        g.orient_by_pieces()
    finally:
        mod.CFG_PATH = orig
    assert np.allclose(g.vision.T, T @ np.diag([-1.0, -1.0, 1.0, 1.0])) and written


def test_start_position_alone_gives_the_pose_without_markers():
    """2026-11-27, real photo (new board, camera beside it): markers and board disagreed by 2 cm after pieces were
    handled; a new game's empty middle (ranks 3-6) gives the camera pose from the board itself."""
    frame = cv2.imread(str(CFG_PATH.parents[1] / "tests" / "data" / "new_board_start_side_camera.jpg"))
    cam = cam_for(T_TRUE)
    T0 = br.pose_from_start_position(frame, cam.K, cam.dist)
    assert T0 is not None
    c = cam_for(T0); rep = br.register([frame], c, coarse_max_mm=6.0)
    assert rep["ok"] and rep["corners"] >= 15 and rep["rms_mm"] < 0.8, rep
    assert not br.colours_swapped(c, frame)          # a1 dark: the board frame is the right way round
    # where the camera really hangs (table markers, same photo): a pose one or two ranks off keeps the colours and
    # the grid fit - only the position tells (2026-11-27: a band search had put it two ranks off)
    pos = -T0[:3, :3].T @ T0[:3, 3] * 1000.0
    assert np.linalg.norm(pos - np.array([-474.0, -178.0, 1272.0])) < 12.0, pos


def test_start_position_pose_refuses_a_game_in_progress():
    frame = cv2.imread(str(CFG_PATH.parents[1] / "tests" / "data" / "new_board_midgame_side_camera.jpg"))
    cam = cam_for(T_TRUE)
    assert br.pose_from_start_position(frame, cam.K, cam.dist) is None
