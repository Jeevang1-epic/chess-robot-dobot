"""Crash-safe segmented video recording (no camera, no robot)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from chess_robot_hardware.camera_pipeline import cv2
from chess_robot_hardware.live_sessions import (
    SEGMENT_DIR_NAME,
    _Recorder,
    concatenate_video_segments,
    recover_video_segments,
)
from chess_robot_hardware.safety import SafetyFault

pytestmark = pytest.mark.skipif(cv2 is None, reason="OpenCV not installed")


def _frame(i: int) -> np.ndarray:
    img = np.zeros((96, 128, 3), dtype=np.uint8)
    img[:, :, 1] = (i * 9) % 255
    return img


def _count(p) -> int:
    cap = cv2.VideoCapture(str(p))
    n = 0
    while True:
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        n += 1
    cap.release()
    return n


def test_segments_rotate_and_each_closed_segment_is_playable(tmp_path):
    rec = _Recorder(tmp_path / "run", fps=5.0, segment_seconds=2.0)  # 10 frames per segment
    for i in range(25):
        rec.frame(_frame(i), _frame(i))
    # two segments are finalized while the process is still running
    assert [s["frames"] for s in rec.segments] == [10, 10]
    man = json.loads((rec.segment_dir / "segments.json").read_text(encoding="utf-8"))
    assert len(man["finalized_segments"]) == 2 and man["open_segment"]["index"] == 2
    for p in rec.segment_paths("annotated") + rec.segment_paths("raw"):
        assert _count(p) == 10
    rec.close()
    assert [s["frames"] for s in rec.segments] == [10, 10, 5]
    man = json.loads((rec.segment_dir / "segments.json").read_text(encoding="utf-8"))
    assert man["open_segment"] is None and len(man["finalized_segments"]) == 3


def test_killed_process_keeps_finalized_segments(tmp_path):
    run = tmp_path / "run"
    rec = _Recorder(run, fps=5.0, segment_seconds=1.0)
    for i in range(12):
        rec.frame(_frame(i), _frame(i))
    # simulate a hard kill: never call close(); the open writer is abandoned
    rec.raw_w = rec.ann_w = None
    rep = recover_video_segments(run)
    names = {d["file"] for d in rep["playable"]}
    assert {"annotated_seg0000.mp4", "annotated_seg0001.mp4",
            "raw_camera_feed_seg0000.mp4", "raw_camera_feed_seg0001.mp4"} <= names


def test_concatenate_and_never_overwrite(tmp_path):
    rec = _Recorder(tmp_path / "run", fps=5.0, segment_seconds=1.0)
    for i in range(13):
        rec.frame(_frame(i), _frame(i))
    rec.close()
    out = tmp_path / "run" / "annotated.mp4"
    res = concatenate_video_segments(rec.segment_paths("annotated"), out, rec.fps)
    assert res["status"] == "CONCATENATED" and res["frames"] == 13 and _count(out) == 13
    with pytest.raises(SafetyFault):
        concatenate_video_segments(rec.segment_paths("annotated"), out, rec.fps)
    with pytest.raises(SafetyFault, match="Refusing to overwrite"):
        _Recorder(tmp_path / "run", segment_seconds=1.0)


def test_legacy_single_file_mode_unchanged(tmp_path):
    rec = _Recorder(tmp_path / "run", fps=5.0)
    for i in range(4):
        rec.frame(_frame(i), _frame(i))
    rec.close()
    assert (tmp_path / "run" / "annotated.mp4").is_file()
    assert not (tmp_path / "run" / SEGMENT_DIR_NAME).exists()


def test_invalid_segment_length_rejected(tmp_path):
    with pytest.raises(ValueError):
        _Recorder(tmp_path / "run", segment_seconds=0)
