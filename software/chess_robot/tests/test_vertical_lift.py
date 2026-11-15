"""Pure +Z vertical-lift guarded step (controller frame, EEPROM bias 0) on MockDobotSerial."""

import pytest

from chess_robot_hardware.dobot_adapter import (
    CMD_SET_PTP_CMD,
    CMD_SET_QUEUED_CMD_CLEAR,
    DobotLimits,
    DobotPose,
    MockDobotSerial,
    RIGHT_DOBOT_USB_SERIAL,
    LEFT_DOBOT_USB_SERIAL,
    SafetyFault,
    SingleDobotCommissioningController,
)

# Live COM6 pose read on 2026-11-15 18:27 (controller bias 0 => flange frame).
LIVE = dict(x=103.35, y=1.9579, z=-16.2796)


def _ctrl():
    return SingleDobotCommissioningController(
        connected_port="COM6",
        connected_serial=RIGHT_DOBOT_USB_SERIAL,
        connected_arm_side="right",
        disconnected_port="COM5",
        disconnected_serial=LEFT_DOBOT_USB_SERIAL,
    )


def _sim():
    ctrl_frame = DobotLimits(tool_offset_r_mm=0.0, radial_reach_mm=(50.0, 280.0))
    return MockDobotSerial(ctrl_frame, initial_xyz_mm=(LIVE["x"], LIVE["y"], LIVE["z"]),
                           initial_r_deg=0.0, device_sn="DT1426010182")


def _pose(sim):
    return DobotPose(*sim.pose_mm_deg, 0.0, 0.0)


def _cmd_ids(sim):
    return [f[3] for f in sim.frames_received if len(f) > 3]


def test_vertical_lift_plan_and_execute_on_mock():
    ctrl, sim = _ctrl(), _sim()
    plan = ctrl.plan_vertical_lift_step_mm(_pose(sim), controller_tool_bias_mm=[0.0, 0.0, 0.0], dz_mm=5.0)
    assert plan["vertical_lift_only"] is True and plan["hardware_commands"] == 0
    assert plan["delta_xyz_mm"] == [0.0, 0.0, 5.0]
    assert abs(plan["joint_delta_deg"][0]) < 1e-6
    assert plan["target_pose_mm_deg"]["z_mm"] == pytest.approx(LIVE["z"] + 5.0, abs=1e-3)

    res = ctrl.execute_guarded_free_space_step_mm(
        sim, plan, operator_confirmation="GO", operator_present=True, workspace_clear=True, clock=sim.clock
    )
    assert res["motion_commands_sent"] == 1 and res["vertical_lift_only"] is True
    dx, dy, dz = res["controller_estimated_delta_xyz_mm"]
    assert abs(dx) < 0.01 and abs(dy) < 0.01 and dz == pytest.approx(5.0, abs=0.01)
    ids = _cmd_ids(sim)
    assert CMD_SET_QUEUED_CMD_CLEAR in ids
    assert ids.count(CMD_SET_PTP_CMD) == 1
    assert ids.index(CMD_SET_QUEUED_CMD_CLEAR) < ids.index(CMD_SET_PTP_CMD)


@pytest.mark.parametrize("dz", [-5.0, 0.0, 10.5])
def test_vertical_lift_rejects_down_zero_or_large(dz):
    ctrl, sim = _ctrl(), _sim()
    with pytest.raises(SafetyFault):
        ctrl.plan_vertical_lift_step_mm(_pose(sim), controller_tool_bias_mm=[0.0, 0.0, 0.0], dz_mm=dz)


def test_vertical_lift_rejects_wrong_frame_bias():
    # With the 59.7 mm tool assumed, the live joints no longer reproduce the live pose.
    ctrl, sim = _ctrl(), _sim()
    with pytest.raises(SafetyFault):
        ctrl.plan_vertical_lift_step_mm(_pose(sim), controller_tool_bias_mm=[59.7, 0.0, 0.0], dz_mm=5.0)


def test_vertical_lift_execute_rejects_tampered_xy_and_bias_change():
    ctrl, sim = _ctrl(), _sim()
    plan = ctrl.plan_vertical_lift_step_mm(_pose(sim), controller_tool_bias_mm=[0.0, 0.0, 0.0], dz_mm=5.0)
    bad = dict(plan, delta_xyz_mm=[1.0, 0.0, 5.0])
    with pytest.raises(SafetyFault, match="pure upward"):
        ctrl.execute_guarded_free_space_step_mm(sim, bad, operator_confirmation="GO",
                                                operator_present=True, workspace_clear=True, clock=sim.clock)
    assert CMD_SET_PTP_CMD not in _cmd_ids(sim)
    sim2 = _sim()
    plan2 = dict(plan, controller_tool_bias_mm=[0.0, 0.0, 0.0])
    sim2.limits = DobotLimits(tool_offset_r_mm=59.7)  # controller now reports 59.7 bias
    with pytest.raises(SafetyFault, match="tool bias"):
        ctrl.execute_guarded_free_space_step_mm(sim2, plan2, operator_confirmation="GO",
                                                operator_present=True, workspace_clear=True, clock=sim2.clock)
    assert CMD_SET_PTP_CMD not in _cmd_ids(sim2)
