"""End effectors for the robot-game arms: the suction cup (used in all games so far) and the two-finger gripper.

Each effector turns "grasp" and "release" into guarded_motion steps and knows its own pick heights, so the
pick-and-place code in robot_game does not depend on the tool that is mounted.

Gripper geometry is measured once with a ruler and written to the "gripper" block of the calibration config:
  length_vs_cup_mm  how much LOWER the closed fingertips reach below the flange than the suction-cup tip did
                    (negative if the gripper is shorter);
  reach_vs_cup_mm   how much FURTHER from the arm's base axis the finger centre is than the cup centre (usually ~0).
The suction cup tip sits at board height = flange z + cup_height_offset_mm (camera-measured), so the fingertips
sit at flange z + cup_height_offset_mm - length_vs_cup_mm.
"""
from __future__ import annotations

from .safety import SafetyFault

EFFECTORS = ("suction", "gripper")


class Suction:
    name = "suction"
    hover_correction = True        # the camera finds the round cup over the piece
    camera_calibration = True      # J1 sweep and board calibration track the round cup

    def __init__(self, cfg):
        self.pick_z = float(cfg["pick_z_mm"]); self.retry_z = float(cfg["retry_pick_z_mm"])
        self.height_offset = float(cfg["cup_height_offset_mm"]); self.dwell = float(cfg["suction_dwell_s"])
        self.reach_extra = 0.0

    def before_descend(self):
        return [{"type": "suction", "on": True}]

    def grasp(self):
        return [{"type": "wait", "s": self.dwell}]

    def release(self):
        return [{"type": "suction", "on": False}, {"type": "wait", "s": 0.6}]

    def after_release(self):
        return []

    def off(self):
        return [{"type": "suction", "on": False}]

    def check_travel(self, travel_z, cube_top):
        return None


class Gripper:
    name = "gripper"
    hover_correction = False       # no round cup to find: the stored calibration is used as it is
    camera_calibration = False     # calibrate with the suction cup mounted, then swap tools without power-cycling

    def __init__(self, cfg):
        g = cfg.get("gripper") or {}
        missing = [k for k in ("length_vs_cup_mm", "reach_vs_cup_mm") if g.get(k) is None]
        if missing:
            raise SafetyFault(f"gripper not measured yet: set {', '.join(missing)} in the 'gripper' block of "
                              "software/chess_robot/config/robot_demo_calibration.json (see docs/hardware/RUN_CHESS_WINDOWS.md)")
        cube_top = float(cfg["cube_top_mm"])
        grip, retry = float(g["grip_height_mm"]), float(g["retry_grip_height_mm"])
        if not 3.0 <= retry <= grip <= cube_top - 5.0:
            raise SafetyFault(f"gripper heights must satisfy 3 <= retry_grip_height_mm ({retry}) <= grip_height_mm ({grip}) "
                              f"<= cube top - 5 ({cube_top - 5.0:.1f}) mm")
        self.height_offset = float(cfg["cup_height_offset_mm"]) - float(g["length_vs_cup_mm"])   # fingertip = flange z + this
        self.pick_z = grip - self.height_offset; self.retry_z = retry - self.height_offset
        self.reach_extra = float(g["reach_vs_cup_mm"])
        if abs(self.reach_extra) > 30.0:
            raise SafetyFault(f"gripper reach_vs_cup_mm {self.reach_extra} looks wrong (more than 30 mm)")
        self.open_s = float(g.get("open_dwell_s", 0.8)); self.close_s = float(g.get("close_dwell_s", 1.0))
        self.min_clear = float(g.get("min_travel_clearance_mm", 10.0))

    def before_descend(self):
        return [{"type": "gripper", "state": "open"}, {"type": "wait", "s": self.open_s}]

    def grasp(self):
        return [{"type": "gripper", "state": "close"}, {"type": "wait", "s": self.close_s}]

    def release(self):
        return [{"type": "gripper", "state": "open"}, {"type": "wait", "s": self.open_s}]

    def after_release(self):
        return [{"type": "gripper", "state": "off"}]     # pump off once the fingers are clear of the piece

    def off(self):
        return [{"type": "gripper", "state": "off"}]

    def check_travel(self, travel_z, cube_top):
        clear = travel_z + self.height_offset - cube_top
        if clear < self.min_clear:
            raise SafetyFault(f"gripper fingertips would pass only {clear:.1f} mm over the pieces at travel height "
                              f"(need {self.min_clear:.0f} mm): raise transit_z_mm of the arms")


def make_effector(cfg, name=None):
    name = name or cfg.get("end_effector", "suction")
    if name not in EFFECTORS:
        raise SafetyFault(f"unknown end effector {name!r} (choose {' or '.join(EFFECTORS)})")
    return Suction(cfg) if name == "suction" else Gripper(cfg)


GRIPPER_TEST_STEPS = [{"type": "gripper", "state": "open"}, {"type": "wait", "s": 1.5},
                      {"type": "gripper", "state": "close"}, {"type": "wait", "s": 1.5},
                      {"type": "gripper", "state": "open"}, {"type": "wait", "s": 1.5},
                      {"type": "gripper", "state": "off"}]
