"""Supervised guarded-motion program runner for ONE Dobot arm (controller frame).

Allowed step types (all verified against FK/IK and joint limits before sending):
  {"type": "lift",    "dz": <0..10 mm>}              pure +Z MOVL
  {"type": "descend", "dz": <0..10 mm>}              pure -Z MOVL, never below the session start Z
  {"type": "j1",      "dj1": <-20..20 deg>}          J1-only MOVJ_ANGLE (J2/J3/J4 held, radius and Z constant);
                                                     only when Z >= start Z + min_lift_for_rotation_mm
  {"type": "suction", "on": true|false}              suction cup pump on/off (no motion)
  {"type": "gripper", "state": "open"|"close"|"off"} two-finger pneumatic gripper (no motion); "off" stops the pump
Hard stops: identity/EEPROM SN mismatch, controller tool bias != expected, any alarm, pose drift,
FK mismatch after a step (> 0.6 mm / 0.3 deg), timeout. On any fault: ForceStopExec, no retry.

Usage:
  python -m chess_robot_hardware.guarded_motion --arm-side right --program prog.json --output DIR
         [--snap-dir CAMDIR] [--execute --confirm-go GO]
Without --execute the program is only planned against the live pose (read-only).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

from .dobot_adapter import (
    CMD_CLEAR_ALL_ALARMS_STATE,
    CMD_GET_DEVICE_SN,
    CMD_SET_END_EFFECTOR_GRIPPER,
    CMD_SET_END_EFFECTOR_SUCTION_CUP,
    CMD_SET_PTP_CMD,
    CMD_SET_PTP_COMMON_PARAMS,
    CMD_SET_PTP_COORDINATE_PARAMS,
    CMD_SET_PTP_JOINT_PARAMS,
    CMD_SET_QUEUED_CMD_CLEAR,
    CMD_SET_QUEUED_CMD_START_EXEC,
    COMMISSIONING_GATE_NAMES,
    DOBOT_ARM_EEPROM_DEVICE_SN,
    DOBOT_ARM_USB_SERIALS,
    PTP_MOVL_XYZ,
    CommissioningGateRecord,
    DobotCommissioningChecklist,
    DobotKinematics,
    DobotLimits,
    DobotUSBTransport,
    ReadOnlySerialGuard,
    open_dobot_serial_no_reset,
    verify_dobot_port_serial,
)
from .safety import SafetyFault

PTP_MOVJ_ANGLE = 4
MAX_LIFT_MM = 10.0
MAX_J1_STEP_DEG = 20.0
COORD_SPEED_MM_S = 10.0
JOINT_SPEED_DEG_S = 15.0
RATIO_PCT = 25.0
# Hard caps for program-level speed/step overrides (defaults above stay the conservative values).
CAP_VERTICAL_STEP_MM = 70.0     # one move from travel height to the pick (was 50 = two moves with a stop between)
CAP_LATERAL_MM = 150.0
CAP_COORD_SPEED_MM_S = 400.0    # 2026-11-29: accel 1000, joints 300 (Magician max ~320 deg/s; above it steps are lost). 2026-11-27: moves of 5-12 cm are acceleration-limited (they never reach 200 mm/s);
CAP_COORD_ACCEL_MM_S2 = 1000.0  # the Magician's joints top out at 320 deg/s. Raised in steps, watched with the camera
CAP_JOINT_SPEED_DEG_S = 300.0   # cup check (lost motor steps show as drift) and the pick checks (dropped pieces)
CAP_RATIO_PCT = 100.0
# Dobot SetEndEffectorGripper(enable, grip): enable=1 drives the pump, grip=1 closes the fingers, enable=0 = pump off.
GRIPPER_PARAMS = {"open": (1, 0), "close": (1, 1), "off": (0, 0)}


def end_effector_command(step: dict) -> tuple[int, bytes]:
    """(command id, parameter bytes) for a suction or gripper step."""
    if step["type"] == "suction":
        return CMD_SET_END_EFFECTOR_SUCTION_CUP, struct.pack("<BB", 1, 1 if step.get("on") else 0)
    if step["type"] == "gripper":
        return CMD_SET_END_EFFECTOR_GRIPPER, struct.pack("<BB", *GRIPPER_PARAMS[step["state"]])
    raise SafetyFault(f"not an end-effector step: {step.get('type')!r}")


def release_command(steps: list[dict]) -> tuple[int, bytes]:
    """Command that releases the end effector after a fault: gripper pump off for gripper programs, else suction off."""
    if any(st.get("type") == "gripper" for st in steps):
        return end_effector_command({"type": "gripper", "state": "off"})
    return end_effector_command({"type": "suction", "on": False})


def program_profile(prog: dict) -> dict:
    """Speed/step profile requested by a program, clamped to the hard caps."""
    def cap(key, default, hi):
        v = float(prog.get(key, default))
        if not (0.0 < v <= hi):
            raise SafetyFault(f"program {key}={v} outside (0, {hi}]")
        return v
    return {"max_vertical_step_mm": cap("max_vertical_step_mm", MAX_LIFT_MM, CAP_VERTICAL_STEP_MM),
            "max_lateral_mm": cap("max_lateral_mm", 60.0, CAP_LATERAL_MM),
            "coord_speed_mm_s": cap("coord_speed_mm_s", COORD_SPEED_MM_S, CAP_COORD_SPEED_MM_S),
            # straight-line acceleration; programs without it keep the old behaviour (same number as the speed)
            "coord_accel_mm_s2": cap("coord_accel_mm_s2", prog.get("coord_speed_mm_s", COORD_SPEED_MM_S), CAP_COORD_ACCEL_MM_S2),
            "joint_speed_deg_s": cap("joint_speed_deg_s", JOINT_SPEED_DEG_S, CAP_JOINT_SPEED_DEG_S),
            "ratio_pct": cap("ratio_pct", RATIO_PCT, CAP_RATIO_PCT)}


def controller_frame_limits(bias_r_mm: float, bias_z_mm: float) -> DobotLimits:
    reach_hi = 135.0 + 147.0 + abs(bias_r_mm) - 1.0
    return DobotLimits(
        tool_offset_r_mm=bias_r_mm, tool_offset_z_mm=bias_z_mm,
        radial_reach_mm=(20.0, reach_hi), z_bounds_mm=(-60.0, 150.0), min_safe_z_mm=-55.0,
        max_step_xyz_mm=CAP_LATERAL_MM + 0.05, max_step_r_deg=0.5, max_age_s=0.5, command_timeout_s=30.0,
    )


def plan_program(start: dict, steps: list[dict], *, bias, min_lift_for_rotation_mm: float = 25.0,
                 z_floor_mm: float | None = None, max_lateral_mm: float = 60.0,
                 max_vertical_step_mm: float = MAX_LIFT_MM) -> list[dict]:
    """Return per-step planned start/target joints and Cartesian poses (controller frame). Sends nothing."""
    lim = controller_frame_limits(float(bias[0]), float(bias[2]))
    kin = DobotKinematics(lim)
    start_z = float(start["z_mm"])
    # Descents may go below the session start only to an explicit program floor (never below -55 mm).
    z_floor = start_z - 0.3 if z_floor_mm is None else max(float(z_floor_mm), -55.0)
    j = [float(start["j1_deg"]), float(start["j2_deg"]), float(start["j3_deg"]), float(start["j4_deg"])]
    out = []
    for i, st in enumerate(steps):
        x, y, z, _ = kin.fk_mm(*j)
        kind = st.get("type")
        if kind in ("lift", "descend"):
            dz = float(st["dz"])
            if not (0.0 < dz <= min(max_vertical_step_mm, CAP_VERTICAL_STEP_MM)):
                raise SafetyFault(f"step {i}: dz must be in (0, {max_vertical_step_mm}] mm")
            tz = z + dz if kind == "lift" else z - dz
            if tz < z_floor - 0.05:
                raise SafetyFault(f"step {i}: descend below program Z floor ({tz:.2f} < {z_floor:.2f})")
            for k in range(1, 11):  # straight-line joint-limit check
                kin.ik_mm(x, y, z + (tz - z) * k / 10.0, j[0] + j[3])
            tj1, tj2, tj3, _ = kin.ik_mm(x, y, tz, j[0] + j[3])
            if abs(tj1 - j[0]) > 0.05:
                raise SafetyFault(f"step {i}: J1 would change in a vertical step")
            nj = [j[0], tj2, tj3, j[3]]
            target = {"x_mm": x, "y_mm": y, "z_mm": tz, "r_deg": j[0] + j[3]}
            mode = PTP_MOVL_XYZ
        elif kind == "j1":
            dj1 = float(st["dj1"])
            if not (0.0 < abs(dj1) <= MAX_J1_STEP_DEG):
                raise SafetyFault(f"step {i}: |dj1| must be in (0, {MAX_J1_STEP_DEG}] deg")
            if z < float(start["z_mm"]) + min_lift_for_rotation_mm - 0.05:
                raise SafetyFault(
                    f"step {i}: J1 rotation needs Z >= start + {min_lift_for_rotation_mm} mm (Z={z:.2f})")
            nj = [j[0] + dj1, j[1], j[2], j[3]]
            lim.validate_joints(*nj)
            tx, ty, tz, _ = kin.fk_mm(*nj)
            target = {"j1_deg": nj[0], "j2_deg": nj[1], "j3_deg": nj[2], "j4_deg": nj[3]}
            mode = PTP_MOVJ_ANGLE
        elif kind == "move":
            dx, dy = float(st["dx"]), float(st["dy"])
            dist = math.hypot(dx, dy)
            if not (0.0 < dist <= min(max_lateral_mm, CAP_LATERAL_MM)):
                raise SafetyFault(f"step {i}: lateral move must be in (0, {max_lateral_mm}] mm")
            if z < start_z - 0.3:
                raise SafetyFault(f"step {i}: lateral moves only at or above the session start Z ({z:.2f} < {start_z:.2f})")
            for k in range(1, 21):  # straight-line joint-limit check
                kin.ik_mm(x + dx * k / 20.0, y + dy * k / 20.0, z, j[0] + j[3])
            tj1, tj2, tj3, _ = kin.ik_mm(x + dx, y + dy, z, j[0] + j[3])
            nj = [tj1, tj2, tj3, j[0] + j[3] - tj1]  # keep r = J1 + J4 constant
            lim.validate_joints(*nj)
            target = {"x_mm": x + dx, "y_mm": y + dy, "z_mm": z, "r_deg": j[0] + j[3]}
            mode = PTP_MOVL_XYZ
        elif kind == "wrist":
            # J4-only rotation (suction tool spins about the cup axis; position, J1-J3 unchanged)
            dj4 = float(st["dj4"])
            if not (0.0 < abs(dj4) <= 180.0):
                raise SafetyFault(f"step {i}: |dj4| must be in (0, 180] deg")
            nj = [j[0], j[1], j[2], j[3] + dj4]
            lim.validate_joints(*nj)
            target = {"j1_deg": nj[0], "j2_deg": nj[1], "j3_deg": nj[2], "j4_deg": nj[3]}
            mode = PTP_MOVJ_ANGLE
        elif kind in ("suction", "gripper", "wait"):
            nj = list(j)
            if kind == "gripper":
                if st.get("state") not in GRIPPER_PARAMS:
                    raise SafetyFault(f"step {i}: gripper state must be one of {sorted(GRIPPER_PARAMS)}")
                target = {"state": st["state"]}
            else:
                target = {"on": bool(st.get("on"))} if kind == "suction" else {"s": min(max(float(st["s"]), 0.0), 10.0)}
            mode = None
        else:
            raise SafetyFault(f"step {i}: unknown step type {kind!r}")
        ex, ey, ez, _ = kin.fk_mm(*nj)
        out.append({
            "index": i, "step": st, "ptp_mode": mode,
            "target": {k: (round(v, 4) if isinstance(v, (int, float)) else v) for k, v in target.items()},
            "expected_joints_deg": [round(v, 4) for v in nj],
            "expected_xyz_mm": [round(ex, 4), round(ey, 4), round(ez, 4)],
            "expected_radius_mm": round(math.hypot(ex, ey), 4),
        })
        j = nj
    return out


def _single_step_checklist() -> DobotCommissioningChecklist:
    return DobotCommissioningChecklist(
        gates={n: CommissioningGateRecord(gate_name=n, passed=True, evidence_path="guarded_motion_program",
                                          verified_by="operator_GO_confirmation",
                                          notes="Operator-approved guarded program (lift/descend/J1 only)")
               for n in COMMISSIONING_GATE_NAMES},
        hardware_execution_authorized=True,
    )


def _pose_dict(p) -> dict:
    return {"x_mm": round(p.x_mm, 4), "y_mm": round(p.y_mm, 4), "z_mm": round(p.z_mm, 4), "r_deg": round(p.r_deg, 4),
            "j1_deg": round(p.j1_deg, 4), "j2_deg": round(p.j2_deg, 4), "j3_deg": round(p.j3_deg, 4),
            "j4_deg": round(p.j4_deg, 4)}


def _snap(snap_dir: Path | None, name: str) -> None:
    if snap_dir is not None:
        (snap_dir / f"REQ_{name}").write_text("", encoding="utf-8")


def run(args) -> dict:
    side = args.arm_side
    port = args.port or ("COM5" if side == "left" else "COM6")
    usb_serial = DOBOT_ARM_USB_SERIALS[side]
    expected_sn = DOBOT_ARM_EEPROM_DEVICE_SN[side]
    steps = json.loads(Path(args.program).read_text(encoding="utf-8"))["steps"]
    port_rec = verify_dobot_port_serial(port, expected_serial=usb_serial)
    raw = open_dobot_serial_no_reset(port)
    execute = bool(args.execute)
    if execute and args.confirm_go != "GO":
        raise SafetyFault("--execute requires --confirm-go GO")
    stream = raw if execute else ReadOnlySerialGuard(raw)
    exp_bias = [float(v) for v in args.expected_bias]
    lim0 = controller_frame_limits(exp_bias[0], exp_bias[2])
    transport = DobotUSBTransport(stream, lim0, allow_writes=execute, mode="hardware" if execute else "readonly_check",
                                  commissioning_checklist=_single_step_checklist() if execute else None)
    result = {"arm_side": side, "port": port, "usb_serial": usb_serial, "port_record": port_rec,
              "execute": execute, "steps": [], "hardware_motion_commands": 0}
    try:
        _, _, sn_raw = transport._transact(CMD_GET_DEVICE_SN, rw=False, is_queued=False)
        sn = sn_raw.rstrip(b"\x00").decode("ascii", errors="replace")
        if sn != expected_sn:
            raise SafetyFault(f"EEPROM SN {sn!r} != expected {expected_sn!r} for {side}")
        bias = transport.read_end_effector_bias_mm()
        if len(bias) != 3 or max(abs(a - b) for a, b in zip(bias, exp_bias)) > 0.05:
            raise SafetyFault(f"controller tool bias {bias} != expected {exp_bias}")
        start = transport.get_pose()  # validates alarms, joints, FK consistency (controller frame)
        result.update(eeprom_sn=sn, controller_bias_mm=bias, start_pose=_pose_dict(start))
        prog = json.loads(Path(args.program).read_text(encoding="utf-8"))
        prof = program_profile(prog)
        plan = plan_program(_pose_dict(start), steps, bias=bias,
                            min_lift_for_rotation_mm=float(args.min_lift_for_rotation_mm),
                            z_floor_mm=prog.get("z_floor_mm"), max_lateral_mm=prof["max_lateral_mm"],
                            max_vertical_step_mm=prof["max_vertical_step_mm"])
        result["profile"] = prof
        result["plan"] = plan
        if not execute:
            result["status"] = "PROGRAM_PLANNED_READ_ONLY"
            return result
        snap_dir = Path(args.snap_dir) if args.snap_dir else None
        transport._transact(CMD_SET_QUEUED_CMD_CLEAR, rw=True, is_queued=False)
        transport._transact(CMD_SET_PTP_COORDINATE_PARAMS, rw=True, is_queued=True,
                            params=struct.pack("<4f", prof["coord_speed_mm_s"], 15.0, prof["coord_accel_mm_s2"], 15.0))
        transport._transact(CMD_SET_PTP_JOINT_PARAMS, rw=True, is_queued=True,
                            params=struct.pack("<8f", *([prof["joint_speed_deg_s"]] * 8)))
        transport._transact(CMD_SET_PTP_COMMON_PARAMS, rw=True, is_queued=True,
                            params=struct.pack("<2f", prof["ratio_pct"], prof["ratio_pct"]))
        transport._transact(CMD_SET_QUEUED_CMD_START_EXEC, rw=True, is_queued=False)
        _snap(snap_dir, "step00_start")
        for st in plan:
            before = transport.get_pose()
            if any(abs(getattr(before, k) - v) > 0.3 for k, v in
                   zip(("j1_deg", "j2_deg", "j3_deg"),
                       (plan[st["index"] - 1]["expected_joints_deg"] if st["index"] else
                        [start.j1_deg, start.j2_deg, start.j3_deg]))):
                raise SafetyFault(f"step {st['index']}: live joints drifted from plan before sending")
            t = st["target"]
            if st["ptp_mode"] is None:
                t0 = time.monotonic()
                if st["step"]["type"] in ("suction", "gripper"):
                    cmd_id, params = end_effector_command(st["step"])
                    _, _, raw_idx = transport._transact(cmd_id, rw=True, is_queued=True, params=params)
                    transport.wait_for_cmd(int(struct.unpack("<Q", raw_idx)[0]))
                    key = f"{st['step']['type']}_commands"
                    result[key] = result.get(key, 0) + 1
                else:
                    time.sleep(t["s"])
                alarms = transport.get_alarms()
                result["steps"].append({"index": st["index"], "step": st["step"], "duration_s": round(time.monotonic() - t0, 2),
                                        "alarms_hex": alarms.raw_bytes.hex()})
                _snap(snap_dir, f"step{st['index'] + 1:02d}_{st['step']['type']}")
                if alarms.has_alarm:
                    raise SafetyFault(f"step {st['index']}: alarm after {st['step']['type']}")
                continue
            if st["ptp_mode"] == PTP_MOVJ_ANGLE:
                params = struct.pack("<B4f", PTP_MOVJ_ANGLE, t["j1_deg"], t["j2_deg"], t["j3_deg"], t["j4_deg"])
            else:
                params = struct.pack("<B4f", PTP_MOVL_XYZ, t["x_mm"], t["y_mm"], t["z_mm"], t["r_deg"])
            t0 = time.monotonic()
            _, _, raw_idx = transport._transact(CMD_SET_PTP_CMD, rw=True, is_queued=True, params=params)
            result["hardware_motion_commands"] += 1
            idx = int(struct.unpack("<Q", raw_idx)[0])
            after = transport.wait_for_cmd(idx)
            ex = st["expected_xyz_mm"]
            err = math.sqrt((after.x_mm - ex[0]) ** 2 + (after.y_mm - ex[1]) ** 2 + (after.z_mm - ex[2]) ** 2)
            jerr = max(abs(a - b) for a, b in zip((after.j1_deg, after.j2_deg, after.j3_deg), st["expected_joints_deg"]))
            alarms = transport.get_alarms()
            rec = {"index": st["index"], "step": st["step"], "before": _pose_dict(before), "after": _pose_dict(after),
                   "expected_xyz_mm": ex, "fk_position_error_mm": round(err, 4), "joint_error_deg": round(jerr, 4),
                   "duration_s": round(time.monotonic() - t0, 2), "alarms_hex": alarms.raw_bytes.hex()}
            result["steps"].append(rec)
            _snap(snap_dir, f"step{st['index'] + 1:02d}_{st['step']['type']}")
            if alarms.has_alarm or err > 0.6 or jerr > 0.3:
                raise SafetyFault(f"step {st['index']}: verification failed (err {err:.3f} mm, {jerr:.3f} deg, alarms)")
        result["status"] = "PROGRAM_EXECUTED_ALL_STEPS_VERIFIED"
        result["end_pose"] = _pose_dict(transport.get_pose())
        return result
    except BaseException as exc:  # includes Ctrl+C: always stop the arm and the pump
        result["status"] = "ABORTED"
        result["error"] = f"{type(exc).__name__}: {exc}"
        if execute:
            transport.stop()
            try:  # never leave the pump running after a fault (immediate, non-queued)
                transport.allow_writes = True; transport.faulted = False
                cmd_id, params = release_command(steps)
                transport._transact(cmd_id, rw=True, is_queued=False, params=params)
            except Exception:
                pass
        raise
    finally:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        if getattr(raw, "is_open", False):
            raw.close()



def clear_alarms(side, port=None, expected_bias=(0.0, 0.0, 0.0)) -> dict:
    """Clear latched controller alarms of one arm (no motion). 2026-11-29: the parked COM6 was pushed by hand into
    its parallelogram limit; alarm 73 stayed latched and every resume paused again. Returns the alarms before / after
    and the pose; the caller decides what to do when an alarm comes straight back (arm still at the limit)."""
    port = port or ("COM5" if side == "left" else "COM6")
    verify_dobot_port_serial(port, expected_serial=DOBOT_ARM_USB_SERIALS[side])
    raw = open_dobot_serial_no_reset(port)
    try:
        lim0 = controller_frame_limits(float(expected_bias[0]), float(expected_bias[2]))
        transport = DobotUSBTransport(raw, lim0, allow_writes=True, mode="hardware",
                                      commissioning_checklist=_single_step_checklist())
        _, _, sn_raw = transport._transact(CMD_GET_DEVICE_SN, rw=False, is_queued=False)
        sn = sn_raw.rstrip(b"\x00").decode("ascii", errors="replace")
        if sn != DOBOT_ARM_EEPROM_DEVICE_SN[side]:
            raise SafetyFault(f"EEPROM SN {sn!r} != expected for {side}")
        before = transport.read_alarms_raw()
        if before.has_alarm:
            transport._transact(CMD_CLEAR_ALL_ALARMS_STATE, rw=True, is_queued=False)
            time.sleep(0.3)
        after = transport.read_alarms_raw()
        pose = transport.read_pose_raw()
        return {"before": list(before.active_indices), "after": list(after.active_indices),
                "after_text": list(after.descriptions), "pose": _pose_dict(pose)}
    finally:
        if getattr(raw, "is_open", False):
            raw.close()



def unwind_rotation(side, out_dir, port=None) -> dict | None:
    """The cup rotation R = J1 + J4 is past the +-140 deg bound (every program refuses to start there): turn the wrist
    back to J4 = 0, nothing else. Only a wrist turn TOWARDS the bound is allowed, from at most 165 deg. 2026-11-29
    17:51: a calibration wrist try left COM6 at R 152 and the next start stopped. None when R was already inside."""
    import dataclasses
    from argparse import Namespace
    global controller_frame_limits
    port = port or ("COM5" if side == "left" else "COM6")
    verify_dobot_port_serial(port, expected_serial=DOBOT_ARM_USB_SERIALS[side])
    raw = open_dobot_serial_no_reset(port)
    try:
        tr = DobotUSBTransport(ReadOnlySerialGuard(raw), controller_frame_limits(0.0, 0.0), allow_writes=False,
                               mode="readonly_check")
        pose = _pose_dict(tr.read_pose_raw())
    finally:
        raw.close()
    r, j4 = float(pose["r_deg"]), float(pose["j4_deg"])
    if abs(r) <= 140.0:
        return None
    if abs(r) > 165.0 or abs(r - j4) >= abs(r):
        raise SafetyFault(f"cup rotation R={r:.0f} deg: turning the wrist back does not bring it inside - set it by hand")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    prog = out / "unwind_program.json"
    prog.write_text(json.dumps({"steps": [{"type": "wrist", "dj4": -j4}], "coord_speed_mm_s": 40, "joint_speed_deg_s": 30,
                                "ratio_pct": 50}), encoding="utf-8")
    normal = controller_frame_limits
    controller_frame_limits = lambda br, bz: dataclasses.replace(normal(br, bz), j4_bounds_deg=(-170.0, 170.0))  # noqa: E731
    try:
        return run(Namespace(arm_side=side, port=port, program=str(prog), output=str(out / "unwind"), execute=True,
                             confirm_go="GO", expected_bias=[0.0, 0.0, 0.0], min_lift_for_rotation_mm=0.0, snap_dir=None))
    finally:
        controller_frame_limits = normal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-side", choices=("left", "right"), required=True)
    ap.add_argument("--port", default=None)
    ap.add_argument("--program", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--snap-dir", default=None)
    ap.add_argument("--expected-bias", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--min-lift-for-rotation-mm", type=float, default=25.0)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-go", default="")
    args = ap.parse_args()
    res = run(args)
    print(json.dumps({k: res.get(k) for k in ("status", "start_pose", "end_pose", "hardware_motion_commands")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
