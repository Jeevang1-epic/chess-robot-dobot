"""Offline tests for the end effectors (suction cup, two-finger gripper) used by robot_game."""

import json
from pathlib import Path

import pytest

from chess_robot_hardware.end_effector import GRIPPER_TEST_STEPS, Gripper, Suction, make_effector
from chess_robot_hardware.guarded_motion import plan_program
from chess_robot_hardware.robot_demo import Arm
from chess_robot_hardware.safety import SafetyFault

CFG_FILE = json.loads((Path(__file__).resolve().parents[1] / "config/robot_demo_calibration.json").read_text(encoding="utf-8"))
BASE = {"pick_z_mm": -48.0, "retry_pick_z_mm": -50.0, "cup_height_offset_mm": 70.2, "suction_dwell_s": 2.5, "cube_top_mm": 27.13,
        "limits": {"max_flange_radius_mm": 265.0, "max_j2_deg_at_pick": 80.0}}
MEASURED = {"length_vs_cup_mm": 10.0, "reach_vs_cup_mm": 2.0, "grip_height_mm": 12.0, "retry_grip_height_mm": 8.0}


def test_suction_steps_are_the_ones_used_in_play_so_far():
    s = make_effector(BASE)
    assert isinstance(s, Suction) and s.pick_z == -48.0 and s.retry_z == -50.0 and s.reach_extra == 0.0
    assert s.before_descend() == [{"type": "suction", "on": True}]
    assert s.grasp() == [{"type": "wait", "s": 2.5}]
    assert s.release() == [{"type": "suction", "on": False}, {"type": "wait", "s": 0.6}]
    assert s.after_release() == [] and s.off() == [{"type": "suction", "on": False}]
    assert s.hover_correction and s.camera_calibration
    s.check_travel(-40.0, 27.13)                                  # suction keeps its verified travel height: no new check


def test_shipped_config_defaults_to_suction_and_gripper_is_not_measured_yet():
    assert CFG_FILE["end_effector"] == "suction" and isinstance(make_effector(CFG_FILE), Suction)
    with pytest.raises(SafetyFault, match="gripper not measured"):
        make_effector(CFG_FILE, "gripper")
    with pytest.raises(SafetyFault, match="unknown end effector"):
        make_effector(CFG_FILE, "magnet")


def test_gripper_heights_from_measured_length():
    g = make_effector(dict(BASE, gripper=MEASURED), "gripper")
    assert isinstance(g, Gripper)
    assert g.height_offset == pytest.approx(60.2)                  # fingertips 10 mm lower than the cup tip
    assert g.pick_z == pytest.approx(12.0 - 60.2) and g.retry_z == pytest.approx(8.0 - 60.2)
    assert g.reach_extra == 2.0 and not g.hover_correction and not g.camera_calibration
    assert g.before_descend()[0] == {"type": "gripper", "state": "open"}
    assert g.grasp()[0] == {"type": "gripper", "state": "close"}
    assert g.release()[0] == {"type": "gripper", "state": "open"} and g.after_release() == [{"type": "gripper", "state": "off"}]
    g.check_travel(0.0, 27.13)                                     # tips 33 mm over the pieces
    with pytest.raises(SafetyFault, match="raise transit_z_mm"):
        make_effector(dict(BASE, gripper=dict(MEASURED, length_vs_cup_mm=40.0)), "gripper").check_travel(0.0, 27.13)


@pytest.mark.parametrize("bad", [{"grip_height_mm": 25.0}, {"retry_grip_height_mm": 2.0}, {"retry_grip_height_mm": 13.0},
                                 {"reach_vs_cup_mm": 45.0}])
def test_gripper_rejects_unsafe_settings(bad):
    with pytest.raises(SafetyFault):
        make_effector(dict(BASE, gripper=dict(MEASURED, **bad)), "gripper")


def test_arm_uses_effector_reach_and_pick_height():
    c = {"name": "COM6", "axis": [-7.0, -330.0], "yaw": 88.4, "tool": 69.7, "transit_z_mm": 0.0}
    arm = Arm("right", c, BASE)
    f0 = arm.b2f(0.0, -100.0)
    arm.reach_extra = 2.0
    f1 = arm.b2f(0.0, -100.0)
    assert float((f0 ** 2).sum() ** 0.5 - (f1 ** 2).sum() ** 0.5) == pytest.approx(2.0, abs=1e-6)   # flange 2 mm nearer
    assert arm.f2b(*f1) == pytest.approx([0.0, -100.0], abs=1e-6)
    assert arm.reachable(0.0, -100.0)[0]
    arm.pick_z = -200.0                                            # a pick height the arm cannot reach is refused
    assert not arm.reachable(0.0, -100.0)[0]


def test_gripper_pick_and_bench_test_programs_plan():
    start = {"x_mm": 175.4968, "y_mm": 6.6225, "z_mm": 5.3218, "r_deg": 4.7118,
             "j1_deg": 2.1611, "j2_deg": 33.6738, "j3_deg": 46.7247, "j4_deg": 2.5507}
    g = make_effector(dict(BASE, gripper=MEASURED), "gripper"); dz = start["z_mm"] - g.pick_z
    down, up = [{"type": "descend", "dz": dz / 2}] * 2, [{"type": "lift", "dz": dz / 2}] * 2
    steps = g.before_descend() + down + g.grasp() + up + g.release() + g.after_release()
    plan = plan_program(start, steps, bias=[0.0, 0.0, 0.0], z_floor_mm=g.pick_z, max_vertical_step_mm=50.0)
    assert min(p["expected_xyz_mm"][2] for p in plan) == pytest.approx(g.pick_z, abs=0.01)
    assert all(p["ptp_mode"] is None for p in plan_program(start, GRIPPER_TEST_STEPS, bias=[0.0, 0.0, 0.0]))
