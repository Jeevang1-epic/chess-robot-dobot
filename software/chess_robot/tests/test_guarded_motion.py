"""Offline tests for the guarded-motion program planner (no serial port, no hardware)."""

import pytest

from chess_robot_hardware.guarded_motion import plan_program
from chess_robot_hardware.safety import SafetyFault

# COM6 hover pose recorded on 2026-11-15 (controller frame, EEPROM bias 0).
START = {"x_mm": 175.4968, "y_mm": 6.6225, "z_mm": 5.3218, "r_deg": 4.7118,
         "j1_deg": 2.1611, "j2_deg": 33.6738, "j3_deg": 46.7247, "j4_deg": 2.5507}
BIAS = [0.0, 0.0, 0.0]


def _plan(steps, **kw):
    return plan_program(START, steps, bias=BIAS, **kw)


def test_pick_sequence_plans_and_returns_to_hover():
    steps = ([{"type": "suction", "on": True}] + [{"type": "descend", "dz": 10.0}] * 5
             + [{"type": "descend", "dz": 1.3218}, {"type": "wait", "s": 3.0}]
             + [{"type": "lift", "dz": 10.0}] * 5 + [{"type": "lift", "dz": 1.3218}])
    plan = _plan(steps, z_floor_mm=-46.0)
    lowest = min(s["expected_xyz_mm"][2] for s in plan)
    assert lowest == pytest.approx(-46.0, abs=0.01)
    assert plan[-1]["expected_xyz_mm"][2] == pytest.approx(START["z_mm"], abs=0.01)
    # xy unchanged through a vertical pick
    assert plan[-1]["expected_xyz_mm"][0] == pytest.approx(START["x_mm"], abs=0.01)


def test_gripper_steps_plan_without_motion_and_bad_state_is_rejected():
    steps = [{"type": "gripper", "state": "open"}, {"type": "descend", "dz": 10.0}, {"type": "gripper", "state": "close"},
             {"type": "lift", "dz": 10.0}, {"type": "gripper", "state": "off"}]
    plan = _plan(steps, z_floor_mm=-10.0)
    assert [p["target"] for p in plan if p["step"]["type"] == "gripper"] == [{"state": "open"}, {"state": "close"}, {"state": "off"}]
    assert plan[0]["ptp_mode"] is None and plan[0]["expected_xyz_mm"][2] == pytest.approx(START["z_mm"], abs=0.01)
    with pytest.raises(SafetyFault):
        _plan([{"type": "gripper", "state": "half"}])


def test_end_effector_commands_and_fault_release():
    from chess_robot_hardware.dobot_adapter import CMD_SET_END_EFFECTOR_GRIPPER, CMD_SET_END_EFFECTOR_SUCTION_CUP
    from chess_robot_hardware.guarded_motion import end_effector_command, release_command
    assert end_effector_command({"type": "gripper", "state": "close"}) == (CMD_SET_END_EFFECTOR_GRIPPER, bytes([1, 1]))
    assert end_effector_command({"type": "gripper", "state": "open"}) == (CMD_SET_END_EFFECTOR_GRIPPER, bytes([1, 0]))
    assert end_effector_command({"type": "gripper", "state": "off"}) == (CMD_SET_END_EFFECTOR_GRIPPER, bytes([0, 0]))
    assert end_effector_command({"type": "suction", "on": True}) == (CMD_SET_END_EFFECTOR_SUCTION_CUP, bytes([1, 1]))
    # a fault stops the pump the way the program uses it; suction programs keep the old command exactly
    assert release_command([{"type": "suction", "on": True}]) == (CMD_SET_END_EFFECTOR_SUCTION_CUP, bytes([1, 0]))
    assert release_command([{"type": "wait", "s": 1}]) == (CMD_SET_END_EFFECTOR_SUCTION_CUP, bytes([1, 0]))
    assert release_command([{"type": "gripper", "state": "close"}]) == (CMD_SET_END_EFFECTOR_GRIPPER, bytes([0, 0]))


def test_descend_below_floor_is_rejected():
    with pytest.raises(SafetyFault, match="floor"):
        _plan([{"type": "descend", "dz": 10.0}], z_floor_mm=0.0)


def test_descend_below_start_without_explicit_floor_is_rejected():
    with pytest.raises(SafetyFault):
        _plan([{"type": "descend", "dz": 5.0}])


@pytest.mark.parametrize("step", [{"type": "lift", "dz": 10.5}, {"type": "lift", "dz": 0.0},
                                  {"type": "j1", "dj1": 25.0}, {"type": "move", "dx": 70.0, "dy": 0.0},
                                  {"type": "teleport"}])
def test_out_of_envelope_steps_are_rejected(step):
    with pytest.raises(SafetyFault):
        _plan([step], min_lift_for_rotation_mm=0.0)


def test_lateral_move_only_at_or_above_session_start_height():
    with pytest.raises(SafetyFault, match="lateral"):
        _plan([{"type": "descend", "dz": 10.0}, {"type": "move", "dx": 10.0, "dy": 0.0}], z_floor_mm=-20.0)


def test_j1_rotation_keeps_radius_and_height():
    plan = _plan([{"type": "j1", "dj1": 15.0}], min_lift_for_rotation_mm=0.0)
    r0 = (START["x_mm"] ** 2 + START["y_mm"] ** 2) ** 0.5
    assert plan[0]["expected_radius_mm"] == pytest.approx(r0, abs=0.01)
    assert plan[0]["expected_xyz_mm"][2] == pytest.approx(START["z_mm"], abs=0.01)
    assert plan[0]["expected_joints_deg"][0] == pytest.approx(START["j1_deg"] + 15.0, abs=1e-6)


def test_lateral_move_keeps_tool_orientation():
    plan = _plan([{"type": "move", "dx": 30.0, "dy": 0.0}])
    j1, _, _, j4 = plan[0]["expected_joints_deg"]
    assert j1 + j4 == pytest.approx(START["j1_deg"] + START["j4_deg"], abs=1e-3)


def test_program_profile_defaults_are_conservative_and_caps_enforced():
    from chess_robot_hardware.guarded_motion import program_profile
    d = program_profile({})
    assert d == {"max_vertical_step_mm": 10.0, "max_lateral_mm": 60.0, "coord_speed_mm_s": 10.0, "coord_accel_mm_s2": 10.0,
                 "joint_speed_deg_s": 15.0, "ratio_pct": 25.0}
    assert program_profile({"coord_speed_mm_s": 40})["coord_accel_mm_s2"] == 40      # old configs: accel = speed
    assert program_profile({"coord_speed_mm_s": 100, "coord_accel_mm_s2": 150})["coord_accel_mm_s2"] == 150
    fast = program_profile({"max_vertical_step_mm": 50, "max_lateral_mm": 150, "coord_speed_mm_s": 40,
                            "joint_speed_deg_s": 45, "ratio_pct": 50})
    assert fast["coord_speed_mm_s"] == 40 and fast["ratio_pct"] == 50
    for bad in ({"max_vertical_step_mm": 80}, {"max_lateral_mm": 200}, {"coord_speed_mm_s": 410},
                {"coord_accel_mm_s2": 1050}, {"coord_accel_mm_s2": 0},
                {"joint_speed_deg_s": 310}, {"ratio_pct": 110}, {"ratio_pct": 0}):
        with pytest.raises(SafetyFault):
            program_profile(bad)


def test_shipped_game_profiles_are_within_caps():
    import json
    from pathlib import Path
    from chess_robot_hardware.guarded_motion import program_profile
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config/robot_demo_calibration.json").read_text(encoding="utf-8"))
    for prof in (cfg["profile"], {**cfg["profile"], **cfg["fast_profile"]}):
        p = program_profile(prof)
        assert p["coord_accel_mm_s2"] == prof["coord_accel_mm_s2"] and p["coord_speed_mm_s"] == prof["coord_speed_mm_s"]


def test_large_vertical_step_allowed_only_with_profile():
    with pytest.raises(SafetyFault):
        _plan([{"type": "lift", "dz": 30.0}])
    plan = _plan([{"type": "descend", "dz": 45.0}], z_floor_mm=-46.0, max_vertical_step_mm=50.0)
    assert plan[0]["expected_xyz_mm"][2] == pytest.approx(START["z_mm"] - 45.0, abs=0.01)


def test_wrist_rotation_keeps_position_and_respects_j4_limit():
    plan = _plan([{"type": "wrist", "dj4": 120.0}])
    assert plan[0]["expected_xyz_mm"] == pytest.approx([START["x_mm"], START["y_mm"], START["z_mm"]], abs=0.01)
    assert plan[0]["expected_joints_deg"][3] == pytest.approx(START["j4_deg"] + 120.0)
    with pytest.raises(SafetyFault):
        _plan([{"type": "wrist", "dj4": 150.0}])           # J4 would exceed +140 deg
