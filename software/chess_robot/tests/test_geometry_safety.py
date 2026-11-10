from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from chess_robot_hardware.geometry import BoardCalibration, fit_rigid, transform
from chess_robot_hardware.safety import Feedback, FeedbackGuard, SafetyFault
from chess_robot_hardware.observation import BoardObservation


def test_all_squares_and_fr3_contract():
    t = np.eye(4)
    t[:3, 3] = [0.45, 0, 0.01]
    b = BoardCalibration(0.05, 0.02, tuple(map(tuple, t)), "synthetic_test_fixture")
    assert b.square("e2") == pytest.approx([0.475, -0.125, 0.02])
    assert b.square("e4") == pytest.approx([0.475, -0.025, 0.02])
    assert len({tuple(b.square(f + r)) for f in "abcdefgh" for r in "12345678"}) == 64


def test_rigid_fit_and_inverse():
    a = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0], [0.03, 0.04, 0]])
    r = Rotation.from_euler("xyz", [0.1, -0.2, 0.6]).as_matrix()
    b = a @ r.T + [0.1, -0.2, 0.4]
    t, errors = fit_rigid(a, b, max_error_m=1e-8)
    assert max(errors) < 1e-12
    cal = BoardCalibration(0.03, 0.01, tuple(map(tuple, t)), "measured_unqualified")
    assert cal.board_point(b[2]) == pytest.approx(a[2])


@pytest.mark.parametrize("kind", ["collinear", "scale", "nan", "too_few"])
def test_invalid_fit(kind):
    a = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    b = a.copy()
    if kind == "collinear":
        a[:, 1] = 0
        b = a.copy()
    if kind == "scale":
        b *= 2
    if kind == "nan":
        b[0, 0] = float("nan")
    if kind == "too_few":
        a = a[:3]
        b = b[:3]
    with pytest.raises(ValueError):
        fit_rigid(a, b, max_error_m=0.001)


@pytest.mark.parametrize("kind", ["reflection", "scale", "nonfinite", "bad_row"])
def test_bad_transform(kind):
    t = np.eye(4)
    if kind == "reflection":
        t[0, 0] = -1
    if kind == "scale":
        t[0, 0] = 2
    if kind == "nonfinite":
        t[0, 3] = float("inf")
    if kind == "bad_row":
        t[3, 2] = 0.1
    with pytest.raises(ValueError):
        transform(t)


def sample(stamp=1, sequence=1):
    return Feedback(sequence, stamp, (0, 0, 30, 0, 0, 100), (0,) * 6, None, False, {})


@pytest.mark.parametrize(
    "kind",
    [
        "stale",
        "future",
        "backward",
        "duplicate",
        "velocity",
        "acceleration",
        "bounds",
        "nonfinite",
        "tracking",
        "fault",
        "gap",
    ],
)
def test_feedback_rejections(fixture, kind):
    _, limits = fixture
    guard = FeedbackGuard(limits)
    guard.check(sample(), 1)
    s = sample(1.02, 2)
    now = 1.02
    desired = None
    if kind == "stale":
        now = 2
    if kind == "future":
        now = 1
    if kind == "backward":
        s = sample(0.9, 2)
    if kind == "duplicate":
        s = sample(1, 2)
    if kind == "gap":
        s = sample(1.6, 2)
        now = 1.6
    if kind == "velocity":
        s = replace(s, velocity=(11, 0, 0, 0, 0, 0))
    if kind == "acceleration":
        s = replace(s, velocity=(1, 0, 0, 0, 0, 0))
    if kind == "bounds":
        s = replace(s, positions=(-61, 0, 30, 0, 0, 100))
    if kind == "nonfinite":
        s = replace(s, velocity=(float("nan"), 0, 0, 0, 0, 0))
    if kind == "tracking":
        desired = np.array([1, 0, 30, 0, 0, 100])
    if kind == "fault":
        s = replace(s, fault="injected")
    with pytest.raises((ValueError, SafetyFault)):
        guard.check(s, now, desired)


def test_quintic_extrema(fixture):
    _, limits = fixture
    start = np.array([0, 0, 30, 0, 0, 100])
    target = np.array([2, 3, 15, 0, 0, 35])
    path = limits.trajectory(start, target)
    t = path[-1][0]
    d = abs(target - start)
    assert np.all(1.875 * d / t <= limits.velocity)
    assert np.all((10 / np.sqrt(3)) * d / t**2 <= limits.acceleration)
    assert path[0][1] == pytest.approx(start) and path[-1][1] == pytest.approx(target)


@pytest.mark.parametrize(
    "kind", ["stale", "future", "low_confidence", "wrong_piece", "unknown_piece"]
)
def test_camera_observation_fails_closed(kind):
    s = BoardObservation(1, {"e2": "P"}, "camera-test", 1)
    if kind == "stale":
        s = replace(s, stamp=0)
    if kind == "future":
        s = replace(s, stamp=2)
    if kind == "low_confidence":
        s = replace(s, confidence=0.5)
    if kind == "wrong_piece":
        s = replace(s, pieces={"e2": "p"})
    if kind == "unknown_piece":
        s = replace(s, pieces={"e2": "?"})
    with pytest.raises(SafetyFault):
        s.verify({"e2": "P"}, now=1)
