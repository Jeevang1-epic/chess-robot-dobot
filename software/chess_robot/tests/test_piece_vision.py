"""Offline tests for the camera geometry, labels and move inference used with real (untagged) pieces."""

import json
import math
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from chess_robot_hardware.piece_vision import (CLS, CROP_PX, BoardCamera, board_camera_from_frame, infer_move, label_vector,
                                               occupancy, pose_from_anchors, square_centre_px, square_crops, square_xy,
                                               tag_occupancy)

CFG = json.loads((Path(__file__).resolve().parents[1] / "config/robot_demo_calibration.json").read_text())
CFG.update(json.loads((Path(__file__).resolve().parent / "data" / "camera_reference.json").read_text()))   # fixed pose, not the live one
INTR = json.loads((Path(__file__).resolve().parents[3] / CFG["intrinsics_path"]).read_text())


def cam(wh=(1296, 972)):
    return BoardCamera(INTR["camera_matrix_K"], INTR["distortion_coeffs"], CFG["camera_T_board"], wh)


def probs_for(board, p=0.97):
    pr = np.full((64, 3), (1 - p) / 2); y = label_vector(occupancy(board)); pr[np.arange(64), y] = p
    return pr


def test_project_and_ray_are_inverse_at_any_height():
    c = cam()
    for x, y, h in ((0, 0, 0), (120, -100, 27.13), (-140, 140, 60)):
        uv = c.project([[x, y, h]])[0]
        assert np.allclose(c.ray(uv, h), [x, y], atol=0.05)


def test_frames_must_be_a_scaled_copy_of_the_calibration():
    with pytest.raises(ValueError):
        cam((1280, 720))


def test_top_down_warp_puts_each_square_centre_at_its_pixel():
    c = cam(); frame = np.zeros((972, 1296, 3), np.uint8)
    sq = chess.E4; uv = c.project([[*square_xy(sq), 0.0]])[0]
    cv2.circle(frame, (int(round(uv[0])), int(round(uv[1]))), 6, (255, 255, 255), -1)
    top = c.warp(frame); u, v = square_centre_px(sq)
    ys, xs = np.nonzero(top[..., 0] > 128)
    assert math.dist((xs.mean(), ys.mean()), (u, v)) < 2.0
    crops = square_crops(top)
    assert crops.shape == (64, CROP_PX, CROP_PX, 3) and crops[sq].max() == 255 and crops[chess.A1].max() == 0


def test_pose_from_four_anchors_recovers_the_camera():
    c = cam(); anchors = CFG["board_anchors_mm"]
    px = {k: c.project([[*v, 0.0]])[0] for k, v in anchors.items()}
    T = pose_from_anchors(c.K, c.dist, px, anchors)
    c2 = cam(); c2.T = T; c2._maps = None
    for sq in (chess.A1, chess.H8, chess.D5):
        assert np.allclose(c2.project([[*square_xy(sq), 0.0]]), c.project([[*square_xy(sq), 0.0]]), atol=0.5)


def test_board_camera_falls_back_to_the_stored_pose():
    class NoTags:
        def detectMarkers(self, im):
            return (), None, ()
    frame = np.zeros((972, 1296, 3), np.uint8)
    bc, how = board_camera_from_frame(frame, INTR, CFG["camera_T_board"], CFG["board_anchors_mm"], NoTags())
    assert "stored pose" in how and np.allclose(bc.T, CFG["camera_T_board"])
    with pytest.raises(ValueError):
        board_camera_from_frame(frame, INTR, None, CFG["board_anchors_mm"], NoTags())


def test_tag_labels_from_detections():
    c = cam(); h = CFG["cube_top_mm"]
    tags = {100: c.project([[*square_xy(chess.A2), h]])[0], 124: c.project([[*square_xy(chess.A8), h]])[0],
            40: c.project([[150.0, 161.7, 0.0]])[0]}
    assert tag_occupancy(c, tags, h) == {chess.A2: CLS["white"], chess.A8: CLS["black"]}
    tags[101] = tags[100] + 1.0                                   # two tags on one square -> unusable frame
    assert tag_occupancy(c, tags, h) is None


def test_human_moves_are_inferred_from_square_classes():
    b = chess.Board()
    for uci in ("e2e4", "g8f6"):
        after = b.copy(); after.push_uci(uci)
        mv, info = infer_move(b, probs_for(after))
        assert mv.uci() == uci and info["status"] == "ok"
        b.push_uci(uci)
    mv, info = infer_move(b, probs_for(b))                        # nothing moved yet
    assert mv is None and info["status"] == "ok"


def test_captures_castling_and_en_passant_are_recognised():
    b = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    after = b.copy(); after.push_uci("e4d5")                     # capture: d5 changes colour, e4 empties
    assert infer_move(b, probs_for(after))[0].uci() == "e4d5"
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"); after = b.copy(); after.push_uci("e1g1")
    assert infer_move(b, probs_for(after))[0].uci() == "e1g1"
    b = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"); after = b.copy(); after.push_uci("e5d6")
    assert infer_move(b, probs_for(after))[0].uci() == "e5d6"


def test_a_knocked_over_piece_is_a_mismatch_not_a_move():
    b = chess.Board(); pr = probs_for(b); pr[chess.D1] = [0.97, 0.015, 0.015]   # queen gone, no legal move explains it
    mv, info = infer_move(b, pr)
    assert info["status"] == "mismatch" and "d1" in info["disagree"]
