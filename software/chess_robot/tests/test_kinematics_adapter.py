from types import SimpleNamespace
import numpy as np
import pytest
from chess_robot_hardware.kinematics import URDFKinematics, ServoMapping
from chess_robot_hardware.lerobot_adapter import (
    LeRobotTransport,
    KEYS,
    decode_positions,
)
from chess_robot_hardware.safety import SafetyFault
from chess_robot_hardware.model_path import cartesian_segment
from chess_robot_hardware.safety import Limits


def chain_xml():
    # An explicit mathematical fixture, never advertised as an SO-101 model.
    links = "".join(f'<link name="l{i}"/>' for i in range(6))
    joints = ""
    for i, axis in enumerate(["0 0 1", "0 1 0", "0 1 0", "0 1 0", "1 0 0"]):
        joints += f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i + 1}"/><origin xyz="0.04 0 0.02"/><axis xyz="{axis}"/><limit lower="-2" upper="2" velocity="1"/></joint>'
    return '<robot name="synthetic">' + links + joints + "</robot>"


def test_fk_ik_roundtrip():
    k = URDFKinematics(chain_xml(), "l0", "l5")
    q = np.array([0.2, -0.3, 0.5, -0.4, 0.1])
    t = k.fk(q)
    result = k.ik(
        t[:3, 3], t[:3, 2], q + 0.01, position_tolerance=1e-7, axis_tolerance=1e-6
    )
    actual = k.fk(result)
    assert actual[:3, 3] == pytest.approx(t[:3, 3], abs=1e-7)
    assert actual[:3, 2] == pytest.approx(t[:3, 2], abs=1e-6)


def test_unreachable_and_out_of_bounds():
    k = URDFKinematics(chain_xml(), "l0", "l5")
    with pytest.raises(SafetyFault):
        k.ik(
            [5, 5, 5],
            [0, 0, 1],
            [0] * 5,
            position_tolerance=0.001,
            axis_tolerance=0.001,
        )
    with pytest.raises(SafetyFault):
        k.fk([3] * 5)


def test_urdf_velocity_cannot_be_overridden():
    model = URDFKinematics(chain_xml(), "l0", "l5")
    mapping = ServoMapping([0] * 5, [1] * 5)
    limits = Limits(
        (-120,) * 5 + (0,), (120,) * 5 + (100,), (60,) * 6, (20,) * 6, (0.01,) * 6
    )
    start = np.array([0, 0, 0, 0, 0, 50.0])
    pose = model.fk([0] * 5)
    with pytest.raises(SafetyFault, match="URDF velocity"):
        cartesian_segment(
            model,
            mapping,
            limits,
            start,
            pose[:3, 3],
            pose[:3, 2],
            collision_checker=lambda q: True,
            joint_order=model.names,
            step_m=0.001,
            position_tolerance_m=0.001,
            axis_tolerance_rad=0.001,
        )
    with pytest.raises(ValueError, match="URDF joint limits"):
        URDFKinematics(chain_xml().replace(' velocity="1"', ""), "l0", "l5")


@pytest.mark.parametrize(
    "change", ["bad_axis", "missing_limit", "missing_frame", "mimic"]
)
def test_bad_model(change):
    xml = chain_xml()
    tip = "l5"
    if change == "bad_axis":
        xml = xml.replace("0 0 1", "0 0 0")
    if change == "missing_limit":
        xml = xml.replace('<limit lower="-2" upper="2" velocity="1"/>', "")
    if change == "missing_frame":
        tip = "unknown"
    if change == "mimic":
        xml = xml.replace("<axis", '<mimic joint="other"/><axis', 1)
    with pytest.raises(ValueError):
        URDFKinematics(xml, "l0", tip)


def test_servo_units_and_offsets():
    mapping = ServoMapping([10, -20, 30, 0, 5], [1, -1, 1, -1, 1])
    q = [5, 6, 7, 8, 9]
    assert mapping.to_servo(mapping.to_model(q)) == pytest.approx(q)
    with pytest.raises(ValueError):
        ServoMapping([0] * 5, [0] * 5)


@pytest.mark.parametrize("collision", ["clear", "collision", "unknown", "missing"])
def test_model_path_requires_collision_evidence(collision):
    model = URDFKinematics(chain_xml(), "l0", "l5")
    mapping = ServoMapping([0] * 5, [1] * 5)
    limits = Limits(
        (-120,) * 5 + (0,), (120,) * 5 + (100,), (10,) * 6, (20,) * 6, (0.01,) * 6
    )
    start = np.r_[np.rad2deg([0.2, -0.3, 0.5, -0.4, 0.1]), 50.0]
    pose = model.fk(mapping.to_model(start[:5]))
    # A stationary geometric segment isolates collision-callback admission.
    checker = {
        "clear": lambda q: True,
        "collision": lambda q: False,
        "unknown": lambda q: None,
        "missing": None,
    }[collision]

    def run():
        return cartesian_segment(
            model,
            mapping,
            limits,
            start,
            pose[:3, 3],
            pose[:3, 2],
            collision_checker=checker,
            joint_order=model.names,
            step_m=0.001,
            position_tolerance_m=1e-6,
            axis_tolerance_rad=1e-6,
        )

    if collision == "clear":
        path = run()
        assert path.collision_checks > 1 and not path.execution_authorized
    else:
        with pytest.raises(SafetyFault):
            run()


def test_model_cartesian_nonzero_displacement():
    model = URDFKinematics(chain_xml(), "l0", "l5")
    mapping = ServoMapping([0] * 5, [1] * 5)
    limits = Limits(
        (-120,) * 5 + (0,), (120,) * 5 + (100,), (10,) * 6, (20,) * 6, (0.01,) * 6
    )
    start = np.r_[np.rad2deg([0.2, -0.3, 0.5, -0.4, 0.1]), 50.0]
    pose = model.fk(mapping.to_model(start[:5]))
    target = pose[:3, 3] + [0, 0, 0.0002]
    path = cartesian_segment(
        model,
        mapping,
        limits,
        start,
        target,
        pose[:3, 2],
        collision_checker=lambda q: True,
        joint_order=model.names,
        step_m=0.0001,
        position_tolerance_m=1e-6,
        axis_tolerance_rad=1e-5,
    )
    assert (
        np.linalg.norm(
            model.fk(mapping.to_model(path.positions[-1][:5]))[:3, 3] - target
        )
        < 1e-6
    )
    assert path.times_s[-1] > 0 and path.positions[-1][5] == 50


class FakeLeRobot:
    # Matches the verified official API. No serial object is created.
    is_connected = True
    is_calibrated = True
    action_features = dict.fromkeys(KEYS, float)
    config = SimpleNamespace(use_degrees=True)

    def __init__(self):
        self.q = dict(zip(KEYS, [0, 0, 30, 0, 0, 100]))
        self.writes = []

    def get_observation(self):
        return dict(self.q)

    def send_action(self, action):
        self.writes.append(dict(action))
        self.q = dict(action)
        return dict(action)


def test_default_never_writes(fixture):
    robot = FakeLeRobot()
    port = LeRobotTransport(robot, fixture[1], clock=lambda: 1)
    obs = port.read()
    assert obs.provenance == "host_serial_read_interval_not_device_timestamp"
    with pytest.raises(SafetyFault):
        port.write(obs.positions, observed=obs, period_s=0.02)
    assert robot.writes == []


def test_fake_driver_official_contract(fixture):
    robot = FakeLeRobot()
    port = LeRobotTransport(robot, fixture[1], allow_writes=True, clock=lambda: 1)
    obs = port.read()
    target = list(obs.positions)
    target[0] += 0.01
    assert port.write(target, observed=obs, period_s=0.02) == dict(zip(KEYS, target))
    assert port.read().positions == tuple(target)


def test_no_silent_clipping(fixture):
    robot = FakeLeRobot()
    robot.send_action = lambda a: dict(zip(KEYS, [0] * 6))
    port = LeRobotTransport(robot, fixture[1], allow_writes=True, clock=lambda: 1)
    obs = port.read()
    with pytest.raises(SafetyFault, match="clipped"):
        port.write(obs.positions, observed=obs, period_s=0.02)
    assert port.faulted


def test_same_read_cannot_authorize_two_writes(fixture):
    robot = FakeLeRobot()
    port = LeRobotTransport(robot, fixture[1], allow_writes=True, clock=lambda: 1)
    obs = port.read()
    port.write(obs.positions, observed=obs, period_s=0.02)
    with pytest.raises(SafetyFault, match="latest read"):
        port.write(obs.positions, observed=obs, period_s=0.02)
    assert len(robot.writes) == 1


@pytest.mark.parametrize("grip", [-0.001, 100.001, float("inf")])
def test_gripper_units_fail_closed(grip):
    data = dict(zip(KEYS, [0, 0, 0, 0, 0, grip]))
    with pytest.raises(SafetyFault):
        decode_positions(data)


@pytest.mark.parametrize(
    "kind",
    [
        "slow",
        "incomplete",
        "nan",
        "overspeed",
        "expired",
        "not_calibrated",
        "wrong_units",
    ],
)
def test_hardware_contract_rejections(fixture, kind):
    robot = FakeLeRobot()
    clock = lambda: 1
    if kind == "not_calibrated":
        robot.is_calibrated = False
    if kind == "wrong_units":
        robot.config = SimpleNamespace(use_degrees=False)
    if kind in ("not_calibrated", "wrong_units"):
        with pytest.raises(SafetyFault):
            LeRobotTransport(robot, fixture[1])
        return
    if kind == "slow":
        clock = iter([1, 2]).__next__
    if kind == "incomplete":
        robot.q.pop(KEYS[0])
    if kind == "nan":
        robot.q[KEYS[0]] = float("nan")
    port = LeRobotTransport(robot, fixture[1], allow_writes=True, clock=clock)
    if kind in ("slow", "incomplete", "nan"):
        with pytest.raises(SafetyFault):
            port.read()
    else:
        obs = port.read()
        target = list(obs.positions)
        if kind == "overspeed":
            target[0] = 10
        if kind == "expired":
            port.clock = lambda: 2
        with pytest.raises(SafetyFault):
            port.write(target, observed=obs, period_s=0.02)
    assert not robot.writes
