"""Modular Dobot Magician adapter and verified V2 binary USB protocol driver.

Completely separate from FR3 and SO-101/LeRobot. Real hardware movement is
disabled by default; no serial port is opened on import or config construction.
"""

from dataclasses import dataclass
import math
import struct
import time
import numpy as np

from .geometry import vector
from .safety import Feedback, SafetyFault

# Official Dobot Magician V2 protocol framing constants
HEADER_BYTES = b"\xaa\xaa"
CMD_GET_POSE = 10
CMD_GET_ALARMS_STATE = 20
CMD_CLEAR_ALL_ALARMS_STATE = 21
CMD_SET_HOME_CMD = 31
CMD_SET_END_EFFECTOR_SUCTION_CUP = 62
CMD_SET_END_EFFECTOR_GRIPPER = 63
CMD_SET_PTP_JOINT_PARAMS = 80
CMD_SET_PTP_COORDINATE_PARAMS = 81
CMD_SET_PTP_JUMP_PARAMS = 82
CMD_SET_PTP_COMMON_PARAMS = 83
CMD_SET_PTP_CMD = 84
CMD_SET_QUEUED_CMD_START_EXEC = 240
CMD_SET_QUEUED_CMD_STOP_EXEC = 241
CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC = 242
CMD_SET_QUEUED_CMD_CLEAR = 245
CMD_GET_QUEUED_CMD_CURRENT_INDEX = 246

# Dobot PTP modes (Dobot Magician Protocol V1.1.5)
PTP_JUMP_XYZ = 0
PTP_MOVJ_XYZ = 1
PTP_MOVL_XYZ = 2

# Known USB-UART bridge VID:PID pairs used by Dobot Magician (CP210x, CH340, and WCH CH9102)
DOBOT_USB_VID_PIDS = frozenset(
    {
        ("10c4", "ea60"),  # Silicon Labs CP210x
        ("1a86", "7523"),  # WCH CH340
        ("1a86", "55d4"),  # WCH CH9102 (confirmed on physical Left COM5 and Right COM6 arms)
    }
)

# Confirmed physical dual-Dobot Magician USB identities captured on 2026-11-10
DOBOT_CONFIRMED_HARDWARE_ARMS = {
    "left": {
        "windows_port": "COM5",
        "vid": "1a86",
        "pid": "55d4",
        "serial_number": "598C001199",
        "usb_location": "1-2",
        "description": "USB-Enhanced-SERIAL CH9102 (COM5)",
    },
    "right": {
        "windows_port": "COM6",
        "vid": "1a86",
        "pid": "55d4",
        "serial_number": "58E9040942",
        "usb_location": "1-3",
        "description": "USB-Enhanced-SERIAL CH9102 (COM6)",
    },
}

# Nominal Dobot Magician link lengths in millimetres (parallel 4-bar linkage)
DOBOT_REAR_ARM_MM = 135.0
DOBOT_FOREARM_MM = 147.0

ALARM_DESCRIPTIONS = {
    0x01: "Reset/configuration alarm",
    0x02: "Undefined instruction alarm",
    0x04: "File system alarm",
    0x08: "Communications watchdog alarm",
    0x10: "Angle sensor read alarm",
    0x20: "Plan/interpolation inverse kinematics alarm",
    0x21: "Plan/interpolation radial reach limit alarm",
    0x22: "Plan/interpolation singularity alarm",
    0x23: "Plan/interpolation joint limit alarm",
    0x24: "Plan/interpolation jump parameter alarm",
    0x30: "Move inverse kinematics alarm",
    0x31: "Move radial reach limit alarm",
    0x32: "Move singularity alarm",
    0x33: "Move joint limit alarm",
    0x40: "Overspeed alarm",
    0x50: "Joint 1 positive limit alarm",
    0x51: "Joint 1 negative limit alarm",
    0x52: "Joint 2 positive limit alarm",
    0x53: "Joint 2 negative limit alarm",
    0x54: "Joint 3 positive limit alarm",
    0x55: "Joint 3 negative limit alarm",
    0x56: "Joint 4 positive limit alarm",
    0x57: "Joint 4 negative limit alarm",
    0x58: "Parallel linkage coupling limit alarm",
}


def compute_checksum(payload: bytes) -> int:
    """Two's complement checksum over [id, ctrl, params...] per Dobot V2 spec."""
    if not payload:
        raise ValueError("Dobot packet payload cannot be empty")
    return (256 - (sum(payload) & 0xFF)) & 0xFF


def encode_packet(
    cmd_id: int, *, rw: bool = False, is_queued: bool = False, params: bytes = b""
) -> bytes:
    """Encode a Dobot Magician V2 binary frame: 0xAA 0xAA | len | id | ctrl | params | checksum."""
    if not 0 <= int(cmd_id) <= 255:
        raise ValueError(f"Invalid Dobot command ID: {cmd_id}")
    ctrl = (1 if rw else 0) | (2 if is_queued else 0)
    payload = bytes([int(cmd_id), ctrl]) + bytes(params)
    if len(payload) > 254:
        raise ValueError("Dobot payload exceeds 254-byte frame limit")
    chk = compute_checksum(payload)
    return HEADER_BYTES + bytes([len(payload)]) + payload + bytes([chk])


def decode_packet(frame: bytes) -> tuple[int, int, bytes]:
    """Verify header, length and checksum of a Dobot V2 frame, returning (id, ctrl, params)."""
    raw = bytes(frame)
    if len(raw) < 4 or raw[:2] != HEADER_BYTES:
        raise SafetyFault("Malformed Dobot packet header")
    length = raw[2]
    if length < 2 or len(raw) != length + 4:
        raise SafetyFault(
            f"Dobot packet length mismatch: header declared {length}, frame has {len(raw)} bytes"
        )
    payload = raw[3 : 3 + length]
    expected_chk = compute_checksum(payload)
    actual_chk = raw[-1]
    if actual_chk != expected_chk:
        raise SafetyFault(
            f"Dobot packet checksum mismatch: expected 0x{expected_chk:02x}, got 0x{actual_chk:02x}"
        )
    return payload[0], payload[1], payload[2:]


def discover_dobot_ports(
    *, dev_root="/dev", sys_tty_root="/sys/class/tty"
):
    """Passively filter discovered OS serial ports for Dobot USB bridge identifiers."""
    from pathlib import Path
    from .commissioning import discover_serial_ports

    all_ports = discover_serial_ports(dev_root=dev_root, sys_tty_root=sys_tty_root)
    matched = []
    for p in all_ports:
        vid = p.usb_metadata.get("idVendor", "").lower()
        pid = p.usb_metadata.get("idProduct", "").lower()
        link_names = " ".join(Path(link).name.lower() for link in p.by_id_links)
        if (
            (vid, pid) in DOBOT_USB_VID_PIDS
            or "cp210" in link_names
            or "ch340" in link_names
            or "ch9102" in link_names
            or "dobot" in link_names
            or "silicon_labs" in link_names
        ):
            matched.append(p)
    return tuple(matched)


@dataclass(frozen=True)
class DobotPose:
    x_mm: float
    y_mm: float
    z_mm: float
    r_deg: float
    j1_deg: float
    j2_deg: float
    j3_deg: float
    j4_deg: float
    read_started: float
    read_completed: float

    @property
    def xyz_m(self) -> np.ndarray:
        return np.array([self.x_mm, self.y_mm, self.z_mm], dtype=float) / 1000.0

    @property
    def joints_deg(self) -> tuple[float, float, float, float]:
        return (self.j1_deg, self.j2_deg, self.j3_deg, self.j4_deg)


@dataclass(frozen=True)
class DobotAlarmState:
    raw_bytes: bytes
    active_indices: tuple[int, ...]
    descriptions: tuple[str, ...]

    @property
    def has_alarm(self) -> bool:
        return len(self.active_indices) > 0

    @classmethod
    def from_bytes(cls, data: bytes) -> "DobotAlarmState":
        raw = bytes(data)
        if len(raw) != 16:
            raise SafetyFault(
                f"Expected 16-byte Dobot alarm bitmask, received {len(raw)} bytes"
            )
        active = []
        descs = []
        for byte_idx, val in enumerate(raw):
            for bit_idx in range(8):
                if val & (1 << bit_idx):
                    code = byte_idx * 8 + bit_idx
                    active.append(code)
                    descs.append(
                        ALARM_DESCRIPTIONS.get(code, f"Alarm bit 0x{code:02x}")
                    )
        return cls(raw, tuple(active), tuple(descs))


@dataclass(frozen=True)
class DobotLimits:
    """Explicit Cartesian and joint workspace bounds for Dobot Magician."""

    j1_bounds_deg: tuple[float, float] = (-125.0, 125.0)
    j2_bounds_deg: tuple[float, float] = (-5.0, 85.0)
    j3_bounds_deg: tuple[float, float] = (-10.0, 90.0)
    j4_bounds_deg: tuple[float, float] = (-140.0, 140.0)
    coupling_j3_minus_j2_bounds_deg: tuple[float, float] = (-60.0, 85.0)
    radial_reach_mm: tuple[float, float] = (115.0, 310.0)
    z_bounds_mm: tuple[float, float] = (-60.0, 150.0)
    min_safe_z_mm: float = -40.0
    max_step_xyz_mm: float = 150.0
    max_step_r_deg: float = 90.0
    position_tolerance_mm: float = 0.5
    r_tolerance_deg: float = 1.0
    max_age_s: float = 0.5
    command_timeout_s: float = 5.0
    tool_offset_r_mm: float = 59.7
    tool_offset_z_mm: float = 0.0
    base_z_offset_mm: float = 0.0

    def __post_init__(self):
        for name in (
            "j1_bounds_deg",
            "j2_bounds_deg",
            "j3_bounds_deg",
            "j4_bounds_deg",
            "coupling_j3_minus_j2_bounds_deg",
            "radial_reach_mm",
            "z_bounds_mm",
        ):
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"Invalid Dobot bound '{name}': {(lo, hi)}")
        if self.radial_reach_mm[0] <= 0 or self.radial_reach_mm[1] > (
            DOBOT_REAR_ARM_MM + DOBOT_FOREARM_MM + abs(self.tool_offset_r_mm)
        ):
            raise ValueError("Invalid Dobot radial reach limits")
        if not (
            self.z_bounds_mm[0] <= self.min_safe_z_mm < self.z_bounds_mm[1]
            and self.max_step_xyz_mm > 0
            and self.max_step_r_deg > 0
            and self.position_tolerance_mm > 0
            and self.r_tolerance_deg > 0
            and 0 < self.max_age_s <= 0.5
            and self.command_timeout_s > 0
        ):
            raise ValueError("Invalid Dobot safety parameters")

    def validate_joints(self, j1: float, j2: float, j3: float, j4: float) -> None:
        vals = (j1, j2, j3, j4)
        if not all(math.isfinite(v) for v in vals):
            raise SafetyFault("Nonfinite Dobot joint angles")
        for idx, (val, bounds) in enumerate(
            zip(
                vals,
                (
                    self.j1_bounds_deg,
                    self.j2_bounds_deg,
                    self.j3_bounds_deg,
                    self.j4_bounds_deg,
                ),
            ),
            start=1,
        ):
            if not bounds[0] <= val <= bounds[1]:
                raise SafetyFault(
                    f"Dobot J{idx}={val:.2f} deg outside configured bounds {bounds}"
                )
        diff = j3 - j2
        lo_c, hi_c = self.coupling_j3_minus_j2_bounds_deg
        if not lo_c <= diff <= hi_c:
            raise SafetyFault(
                f"Dobot parallel linkage (J3 - J2)={diff:.2f} deg outside coupling bounds {(lo_c, hi_c)}"
            )

    def validate_cartesian_mm(
        self, x_mm: float, y_mm: float, z_mm: float, r_deg: float = 0.0
    ) -> None:
        if not all(math.isfinite(v) for v in (x_mm, y_mm, z_mm, r_deg)):
            raise SafetyFault("Nonfinite Dobot Cartesian target")
        radius = math.hypot(x_mm, y_mm)
        if not self.radial_reach_mm[0] <= radius <= self.radial_reach_mm[1]:
            raise SafetyFault(
                f"Dobot radial reach {radius:.2f} mm outside workspace {self.radial_reach_mm} mm"
            )
        if not self.z_bounds_mm[0] <= z_mm <= self.z_bounds_mm[1]:
            raise SafetyFault(
                f"Dobot Z={z_mm:.2f} mm outside vertical bounds {self.z_bounds_mm} mm"
            )
        if z_mm < self.min_safe_z_mm:
            raise SafetyFault(
                f"Dobot Z={z_mm:.2f} mm violates minimum safe plane {self.min_safe_z_mm:.2f} mm"
            )
        if not self.j4_bounds_deg[0] <= r_deg <= self.j4_bounds_deg[1]:
            raise SafetyFault(
                f"Dobot R={r_deg:.2f} deg outside rotation bounds {self.j4_bounds_deg}"
            )


class DobotKinematics:
    """Analytical 4-DOF parallel-linkage FK/IK for Dobot Magician.

    Follows the Dobot Magician geometric convention:
      - J1: base rotation atan2(y, x) in degrees
      - J2: rear arm elevation from vertical (degrees, 0=vertical up, +forward)
      - J3: forearm angle from horizontal (degrees, 0=horizontal forward, +down/up per linkage)
        Specifically in Dobot coordinates:
          radial_arm = L_rear * sin(j2) + L_forearm * cos(j3) + tool_offset_r
          z_arm      = base_z + L_rear * cos(j2) - L_forearm * sin(j3) + tool_offset_z
      - J4: wrist rotation r_deg
    """

    def __init__(self, limits: DobotLimits):
        self.limits = limits

    def fk_mm(
        self, j1_deg: float, j2_deg: float, j3_deg: float, j4_deg: float = 0.0
    ) -> tuple[float, float, float, float]:
        self.limits.validate_joints(j1_deg, j2_deg, j3_deg, j4_deg)
        j1 = math.radians(j1_deg)
        j2 = math.radians(j2_deg)
        j3 = math.radians(j3_deg)
        radial = (
            DOBOT_REAR_ARM_MM * math.sin(j2)
            + DOBOT_FOREARM_MM * math.cos(j3)
            + self.limits.tool_offset_r_mm
        )
        z_mm = (
            self.limits.base_z_offset_mm
            + DOBOT_REAR_ARM_MM * math.cos(j2)
            - DOBOT_FOREARM_MM * math.sin(j3)
            + self.limits.tool_offset_z_mm
        )
        x_mm = radial * math.cos(j1)
        y_mm = radial * math.sin(j1)
        return (x_mm, y_mm, z_mm, float(j4_deg))

    def ik_mm(
        self, x_mm: float, y_mm: float, z_mm: float, r_deg: float = 0.0
    ) -> tuple[float, float, float, float]:
        self.limits.validate_cartesian_mm(x_mm, y_mm, z_mm, r_deg)
        j1_deg = math.degrees(math.atan2(y_mm, x_mm))
        radial_total = math.hypot(x_mm, y_mm)
        r_arm = radial_total - self.limits.tool_offset_r_mm
        z_arm = (
            z_mm - self.limits.base_z_offset_mm - self.limits.tool_offset_z_mm
        )
        if r_arm <= 0:
            raise SafetyFault("Target inside Dobot inner column singularity")
        d_sq = r_arm * r_arm + z_arm * z_arm
        dist = math.sqrt(d_sq)
        l1 = DOBOT_REAR_ARM_MM
        l2 = DOBOT_FOREARM_MM
        if dist > l1 + l2 or dist < abs(l1 - l2):
            raise SafetyFault(
                f"Target ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm unreachable by Dobot linkage"
            )
        cos_alpha = np.clip((l1 * l1 + d_sq - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
        alpha = math.acos(float(cos_alpha))
        beta = math.atan2(r_arm, z_arm)
        j2_rad = beta - alpha

        # Forearm: r_arm - l1*sin(j2) = l2*cos(j3), l1*cos(j2) - z_arm = l2*sin(j3)
        rem_r = r_arm - l1 * math.sin(j2_rad)
        rem_z = l1 * math.cos(j2_rad) - z_arm
        j3_rad = math.atan2(rem_z, rem_r)

        j2_deg = math.degrees(j2_rad)
        j3_deg = math.degrees(j3_rad)
        self.limits.validate_joints(j1_deg, j2_deg, j3_deg, float(r_deg))
        return (j1_deg, j2_deg, j3_deg, float(r_deg))

    def fk(self, q) -> np.ndarray:
        """Return tool (x, y, z) in metres from 4-DOF joint angles (or 6-element Compatibility vector)."""
        arr = np.asarray(q, dtype=float)
        if arr.shape not in ((4,), (6,)):
            raise ValueError("Expected 4 (or 6) joint values")
        x_mm, y_mm, z_mm, _ = self.fk_mm(arr[0], arr[1], arr[2], arr[3])
        return np.array([x_mm, y_mm, z_mm], dtype=float) / 1000.0

    def ik(self, xyz_m, seed=None, *, r_deg: float = 0.0) -> np.ndarray:
        """Solve 4-DOF joint angles in degrees for target (x, y, z) in metres."""
        xyz_mm = vector(xyz_m, 3) * 1000.0
        j1, j2, j3, j4 = self.ik_mm(xyz_mm[0], xyz_mm[1], xyz_mm[2], r_deg)
        return np.array([j1, j2, j3, j4], dtype=float)


class MockDobotSerial:
    """Deterministic in-memory Dobot Magician V2 binary protocol responder.

    Parses real 0xAA 0xAA binary packets, validates checksums, updates simulated
    4-DOF kinematics, queue index, alarms and end-effector state, and returns
    binary response frames. Never opens any physical device.
    """

    def __init__(
        self,
        limits: DobotLimits | None = None,
        *,
        initial_xyz_mm=(200.0, 0.0, 60.0),
        initial_r_deg: float = 0.0,
        faults: tuple[str, ...] | list[str] = (),
        read_latency_s: float = 0.002,
    ):
        self.limits = limits or DobotLimits()
        self.kinematics = DobotKinematics(self.limits)
        j1, j2, j3, j4 = self.kinematics.ik_mm(
            initial_xyz_mm[0], initial_xyz_mm[1], initial_xyz_mm[2], initial_r_deg
        )
        self.pose_mm_deg = [
            float(initial_xyz_mm[0]),
            float(initial_xyz_mm[1]),
            float(initial_xyz_mm[2]),
            float(initial_r_deg),
            j1,
            j2,
            j3,
            j4,
        ]
        self.faults = set(faults)
        self.read_latency_s = float(read_latency_s)
        self.now_s = 10.0
        self.is_open = True
        self.alarm_bytes = bytearray(16)
        if "alarm_active" in self.faults:
            self.alarm_bytes[4] = 0x01  # 0x20: Plan/interpolation IK alarm
        self.queued_index = 100
        self.executed_index = 100
        self.queue_running = True
        self.force_stopped = False
        self.suction_enabled = False
        self.suction_active = False
        self.gripper_enabled = False
        self.gripper_closed = False
        self.frames_received: list[bytes] = []
        self._rx_buffer = bytearray()

    def clock(self) -> float:
        return self.now_s

    def close(self) -> None:
        self.is_open = False

    def write(self, data: bytes) -> int:
        if not self.is_open or "serial_disconnect" in self.faults:
            raise OSError("Simulated Dobot USB serial disconnect on write")
        if "keyboard_interrupt" in self.faults:
            raise KeyboardInterrupt("Simulated operator interrupt during Dobot write")
        cmd_id, ctrl, params = decode_packet(data)
        self.frames_received.append(bytes(data))
        self.now_s += self.read_latency_s

        if cmd_id == CMD_GET_POSE:
            vals = list(self.pose_mm_deg)
            if "nan_pose" in self.faults:
                vals[0] = float("nan")
            resp_params = struct.pack("<8f", *vals)
        elif cmd_id == CMD_GET_ALARMS_STATE:
            resp_params = bytes(self.alarm_bytes)
        elif cmd_id == CMD_CLEAR_ALL_ALARMS_STATE:
            self.alarm_bytes = bytearray(16)
            resp_params = b""
        elif cmd_id == CMD_SET_PTP_CMD:
            if len(params) != 17:
                raise SafetyFault("SET_PTP_CMD requires 17 parameter bytes")
            ptp_mode, x_mm, y_mm, z_mm, r_deg = struct.unpack("<B4f", params)
            if ptp_mode not in (PTP_JUMP_XYZ, PTP_MOVJ_XYZ, PTP_MOVL_XYZ):
                raise SafetyFault(f"Unsupported Dobot PTP mode: {ptp_mode}")
            self.queued_index += 1
            if "queue_stuck" not in self.faults and not self.force_stopped:
                if "pose_tracking_error" in self.faults:
                    x_mm += 10.0
                j1, j2, j3, j4 = self.kinematics.ik_mm(x_mm, y_mm, z_mm, r_deg)
                self.pose_mm_deg = [x_mm, y_mm, z_mm, r_deg, j1, j2, j3, j4]
                self.executed_index = self.queued_index
            resp_params = struct.pack("<Q", self.queued_index)
        elif cmd_id == CMD_SET_END_EFFECTOR_GRIPPER:
            if len(params) != 2:
                raise SafetyFault("SET_END_EFFECTOR_GRIPPER requires 2 parameter bytes")
            enable, grip = struct.unpack("<BB", params)
            self.gripper_enabled = bool(enable)
            self.gripper_closed = bool(grip)
            self.queued_index += 1
            if "queue_stuck" not in self.faults and not self.force_stopped:
                self.executed_index = self.queued_index
            resp_params = struct.pack("<Q", self.queued_index)
        elif cmd_id == CMD_SET_END_EFFECTOR_SUCTION_CUP:
            if len(params) != 2:
                raise SafetyFault("SET_END_EFFECTOR_SUCTION_CUP requires 2 parameter bytes")
            enable, suck = struct.unpack("<BB", params)
            self.suction_enabled = bool(enable)
            self.suction_active = bool(suck)
            self.queued_index += 1
            if "queue_stuck" not in self.faults and not self.force_stopped:
                self.executed_index = self.queued_index
            resp_params = struct.pack("<Q", self.queued_index)
        elif cmd_id == CMD_GET_QUEUED_CMD_CURRENT_INDEX:
            resp_params = struct.pack("<Q", self.executed_index)
        elif cmd_id == CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC:
            self.force_stopped = True
            self.queue_running = False
            resp_params = b""
        elif cmd_id in (
            CMD_SET_QUEUED_CMD_START_EXEC,
            CMD_SET_QUEUED_CMD_STOP_EXEC,
            CMD_SET_QUEUED_CMD_CLEAR,
            CMD_SET_PTP_JOINT_PARAMS,
            CMD_SET_PTP_COORDINATE_PARAMS,
            CMD_SET_PTP_JUMP_PARAMS,
            CMD_SET_PTP_COMMON_PARAMS,
        ):
            resp_params = struct.pack("<Q", self.queued_index)
        else:
            raise SafetyFault(f"Unsupported command ID {cmd_id} in MockDobotSerial")

        response = bytearray(
            encode_packet(
                cmd_id,
                rw=bool(ctrl & 0x01),
                is_queued=bool(ctrl & 0x02),
                params=resp_params,
            )
        )
        if "corrupt_checksum" in self.faults:
            response[-1] ^= 0xFF
        self._rx_buffer.extend(response)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        if not self.is_open or "serial_disconnect" in self.faults:
            raise OSError("Simulated Dobot USB serial disconnect on read")
        if "serial_timeout" in self.faults:
            self.now_s += 1.0
            return b""
        if "slow_serial_read" in self.faults:
            self.now_s += 1.0
        chunk = bytes(self._rx_buffer[:size])
        del self._rx_buffer[:size]
        return chunk


class DobotUSBTransport:
    """Fail-closed Dobot Magician V2 USB serial transport.

    Requires an explicitly connected serial stream; writes are disabled by default.
    """

    def __init__(
        self,
        serial_stream,
        limits: DobotLimits,
        *,
        allow_writes: bool = False,
        clock=time.monotonic,
    ):
        if type(allow_writes) is not bool:
            raise ValueError("allow_writes must be an explicit boolean")
        if serial_stream is None or not getattr(serial_stream, "is_open", False):
            raise SafetyFault("Open Dobot serial stream required")
        self.serial = serial_stream
        self.limits = limits
        self.kinematics = DobotKinematics(limits)
        self.allow_writes = allow_writes
        self.clock = clock
        self.faulted = False
        self.latest_pose: DobotPose | None = None

    def _transact(
        self,
        cmd_id: int,
        *,
        rw: bool = False,
        is_queued: bool = False,
        params: bytes = b"",
    ) -> tuple[float, float, bytes]:
        if self.faulted and cmd_id != CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC:
            raise SafetyFault("Dobot transport latched after fault")
        if (rw or is_queued) and not self.allow_writes and cmd_id != CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC:
            raise SafetyFault("Dobot hardware writes are disabled")
        frame = encode_packet(cmd_id, rw=rw, is_queued=is_queued, params=params)
        try:
            start = self.clock()
            self.serial.write(frame)
            header_and_len = self.serial.read(3)
            if len(header_and_len) != 3 or header_and_len[:2] != HEADER_BYTES:
                raise SafetyFault("Dobot serial read timeout or invalid frame header")
            length = header_and_len[2]
            rest = self.serial.read(length + 1)
            if len(rest) != length + 1:
                raise SafetyFault("Truncated Dobot response frame")
            end = self.clock()
            if not 0 <= end - start <= self.limits.max_age_s:
                raise SafetyFault("Dobot serial transaction exceeded freshness budget")
            rx_id, _, rx_params = decode_packet(header_and_len + rest)
            if rx_id != cmd_id:
                raise SafetyFault(
                    f"Dobot response ID mismatch: sent {cmd_id}, received {rx_id}"
                )
            return start, end, rx_params
        except Exception:
            self.faulted = True
            raise

    def get_alarms(self) -> DobotAlarmState:
        _, _, raw = self._transact(CMD_GET_ALARMS_STATE, rw=False, is_queued=False)
        state = DobotAlarmState.from_bytes(raw)
        if state.has_alarm:
            self.faulted = True
            raise SafetyFault(
                f"Active Dobot hardware alarms {state.active_indices}: {state.descriptions}"
            )
        return state

    def get_pose(self) -> DobotPose:
        self.get_alarms()
        start, end, raw = self._transact(CMD_GET_POSE, rw=False, is_queued=False)
        if len(raw) != 32:
            self.faulted = True
            raise SafetyFault(f"Expected 32-byte Dobot GetPose payload, got {len(raw)}")
        vals = struct.unpack("<8f", raw)
        if not all(math.isfinite(v) for v in vals):
            self.faulted = True
            raise SafetyFault("Nonfinite Dobot pose/joint readback")
        x_mm, y_mm, z_mm, r_deg, j1, j2, j3, j4 = vals
        try:
            self.limits.validate_cartesian_mm(x_mm, y_mm, z_mm, r_deg)
            self.limits.validate_joints(j1, j2, j3, j4)
            fk_x, fk_y, fk_z, _ = self.kinematics.fk_mm(j1, j2, j3, j4)
            if math.hypot(fk_x - x_mm, fk_y - y_mm) > 2.0 or abs(fk_z - z_mm) > 2.0:
                raise SafetyFault("Dobot Cartesian pose disagrees with joint readback")
        except Exception:
            self.faulted = True
            raise
        pose = DobotPose(x_mm, y_mm, z_mm, r_deg, j1, j2, j3, j4, start, end)
        self.latest_pose = pose
        return pose

    def get_queued_cmd_index(self) -> int:
        _, _, raw = self._transact(
            CMD_GET_QUEUED_CMD_CURRENT_INDEX, rw=False, is_queued=False
        )
        if len(raw) != 8:
            self.faulted = True
            raise SafetyFault("Invalid GetQueuedCmdCurrentIndex response length")
        return int(struct.unpack("<Q", raw)[0])

    def wait_for_cmd(self, target_index: int) -> DobotPose:
        deadline = self.clock() + self.limits.command_timeout_s
        while self.clock() <= deadline:
            current_idx = self.get_queued_cmd_index()
            if current_idx >= target_index:
                return self.get_pose()
        self.stop()
        raise SafetyFault(
            f"Timed out waiting for Dobot queued command {target_index} to complete"
        )

    def move_ptp_mm(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        r_deg: float = 0.0,
        *,
        mode: int = PTP_MOVL_XYZ,
    ) -> DobotPose:
        if not self.allow_writes or self.faulted:
            raise SafetyFault("Dobot writes are disabled or transport faulted")
        start_pose = self.get_pose()
        self.limits.validate_cartesian_mm(x_mm, y_mm, z_mm, r_deg)
        self.kinematics.ik_mm(x_mm, y_mm, z_mm, r_deg)
        step_dist = math.sqrt(
            (x_mm - start_pose.x_mm) ** 2
            + (y_mm - start_pose.y_mm) ** 2
            + (z_mm - start_pose.z_mm) ** 2
        )
        if step_dist > self.limits.max_step_xyz_mm:
            self.faulted = True
            raise SafetyFault(
                f"Requested PTP step {step_dist:.1f} mm exceeds max_step_xyz_mm {self.limits.max_step_xyz_mm:.1f} mm"
            )
        if abs(r_deg - start_pose.r_deg) > self.limits.max_step_r_deg:
            self.faulted = True
            raise SafetyFault("Requested rotation step exceeds max_step_r_deg")
        params = struct.pack("<B4f", int(mode), float(x_mm), float(y_mm), float(z_mm), float(r_deg))
        _, _, raw = self._transact(
            CMD_SET_PTP_CMD, rw=True, is_queued=True, params=params
        )
        cmd_idx = int(struct.unpack("<Q", raw)[0])
        final_pose = self.wait_for_cmd(cmd_idx)
        pos_err = math.sqrt(
            (final_pose.x_mm - x_mm) ** 2
            + (final_pose.y_mm - y_mm) ** 2
            + (final_pose.z_mm - z_mm) ** 2
        )
        if (
            pos_err > self.limits.position_tolerance_mm
            or abs(final_pose.r_deg - r_deg) > self.limits.r_tolerance_deg
        ):
            self.stop()
            raise SafetyFault(
                f"Dobot endpoint tracking error {pos_err:.3f} mm exceeds tolerance {self.limits.position_tolerance_mm} mm"
            )
        return final_pose

    def set_end_effector(
        self, end_effector_type: str, *, active: bool, enabled: bool = True
    ) -> int:
        if not self.allow_writes or self.faulted:
            raise SafetyFault("Dobot writes are disabled or transport faulted")
        self.get_alarms()
        params = struct.pack("<BB", 1 if enabled else 0, 1 if active else 0)
        if end_effector_type == "gripper":
            cmd_id = CMD_SET_END_EFFECTOR_GRIPPER
        elif end_effector_type == "suction":
            cmd_id = CMD_SET_END_EFFECTOR_SUCTION_CUP
        else:
            self.faulted = True
            raise ValueError(f"Unknown Dobot end-effector type: {end_effector_type!r}")
        _, _, raw = self._transact(cmd_id, rw=True, is_queued=True, params=params)
        cmd_idx = int(struct.unpack("<Q", raw)[0])
        self.wait_for_cmd(cmd_idx)
        return cmd_idx

    def stop(self) -> None:
        self.faulted = True
        self.allow_writes = False
        try:
            if getattr(self.serial, "is_open", False):
                self._transact(
                    CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC, rw=True, is_queued=False
                )
        except Exception:
            pass

    def disconnect(self) -> None:
        self.stop()
        if getattr(self.serial, "is_open", False):
            self.serial.close()


class DobotDriver:
    """Planner-compatible Dobot Magician driver for dry-run and guarded execution."""

    def __init__(
        self,
        transport: DobotUSBTransport,
        board,
        planner,
        *,
        end_effector_type: str = "gripper",
        mode: str = "dry_run",
        faults: tuple[str, ...] | list[str] = (),
    ):
        if end_effector_type not in ("gripper", "suction"):
            raise ValueError("end_effector_type must be 'gripper' or 'suction'")
        if mode not in ("dry_run", "hardware"):
            raise ValueError("DobotDriver mode must be 'dry_run' or 'hardware'")
        self.transport = transport
        self.planner = planner
        self.end_effector_type = end_effector_type
        self.mode = mode
        self.kinematics = transport.kinematics
        self.faults = set(faults)
        from .chess_logic import occupancy

        self.world = occupancy(board)
        self.held: str | None = None
        self.gripper_percent = 100.0
        self.commands = 0
        self.sequence = 0
        self.stopped = False
        pose = self.transport.get_pose()
        self.last_xyz_m = pose.xyz_m
        self.last_stamp = pose.read_completed

        locations = [f"{f}{r}" for f in "abcdefgh" for r in "12345678"] + list(
            planner.capture_slots
        )
        self.surfaces = {
            k: planner.calibration.board_point(planner.surface(k)) for k in locations
        }

    def now(self) -> float:
        return self.transport.clock()

    def supported_location(self) -> str | None:
        if self.held is None or "support" in self.faults:
            return None
        pose = self.transport.latest_pose
        if pose is None:
            return None
        xyz = pose.xyz_m
        locations = [f"{f}{r}" for f in "abcdefgh" for r in "12345678"] + list(
            self.planner.capture_slots
        )
        for loc in locations:
            if np.linalg.norm(xyz - self.planner.tool_at(loc, self.held)) < 1e-4:
                return loc
        return None

    def execute_stage_point(
        self, xyz_m: np.ndarray | None, gripper_percent: float | None, *, r_deg: float = 0.0
    ) -> DobotPose:
        if self.stopped or self.transport.faulted:
            raise SafetyFault("DobotDriver is stopped or faulted")
        if self.mode == "hardware":
            raise SafetyFault(
                "Physical Dobot movement is disabled: robot is unpowered and campus measurements are pending"
            )
        self.commands += 1
        if xyz_m is not None:
            target_mm = vector(xyz_m, 3) * 1000.0
            pose = self.transport.move_ptp_mm(
                target_mm[0], target_mm[1], target_mm[2], r_deg, mode=PTP_MOVL_XYZ
            )
        else:
            pose = self.transport.get_pose()

        if gripper_percent is not None:
            if not 0.0 <= float(gripper_percent) <= 100.0:
                raise SafetyFault("Gripper percent outside [0, 100]")
            self.gripper_percent = float(gripper_percent)
            closing = self.gripper_percent < 50.0
            self.transport.set_end_effector(
                self.end_effector_type, active=closing, enabled=True
            )
            if self.held is None and closing:
                for loc, piece in list(self.world.items()):
                    if (
                        "grasp" not in self.faults
                        and np.linalg.norm(
                            pose.xyz_m - self.planner.tool_at(loc, piece)
                        )
                        < 1e-4
                    ):
                        self.held = self.world.pop(loc)
                        break
            elif self.held is not None and not closing:
                loc = self.supported_location()
                if loc is None or loc in self.world:
                    self.stop()
                    raise SafetyFault("Dobot release without empty supported square")
                self.world[loc], self.held = self.held, None
            pose = self.transport.get_pose()
        return pose

    def read(self) -> Feedback:
        pose = self.transport.get_pose()
        self.sequence += 1
        dt = max(1e-6, pose.read_completed - self.last_stamp)
        vel_xyz = (pose.xyz_m - self.last_xyz_m) / dt
        self.last_xyz_m = pose.xyz_m
        self.last_stamp = pose.read_completed
        j1, j2, j3, j4 = pose.joints_deg
        return Feedback(
            sequence=self.sequence,
            stamp=pose.read_completed,
            positions=(j1, j2, j3, j4, 0.0, self.gripper_percent),
            velocity=(
                float(vel_xyz[0]),
                float(vel_xyz[1]),
                float(vel_xyz[2]),
                0.0,
                0.0,
                0.0,
            ),
            held_piece=self.held,
            supported=self.supported_location() is not None,
            board=dict(self.world),
        )

    def validate_waypoint_xyz(
        self, xyz_m, stage, transfer, *, world_override: dict[str, str] | None = None
    ) -> None:
        xyz = vector(xyz_m, 3)
        xyz_mm = xyz * 1000.0
        self.transport.limits.validate_cartesian_mm(xyz_mm[0], xyz_mm[1], xyz_mm[2], 0.0)
        self.kinematics.ik_mm(xyz_mm[0], xyz_mm[1], xyz_mm[2], 0.0)
        local = self.planner.calibration.board_point(xyz)
        if local[2] < self.planner.calibration.thickness_m / 2:
            raise SafetyFault("Dobot tool waypoint below board surface plane")
        active_world = self.world if world_override is None else world_override
        for loc, piece in active_world.items():
            if loc == transfer.source and stage.name in (
                "approach",
                "open",
                "descend",
                "grasp",
            ):
                continue
            if loc == transfer.destination and stage.name in ("release", "retreat"):
                continue
            offset = local - self.surfaces[loc]
            spec = self.planner.pieces[piece.lower()]
            if (
                np.linalg.norm(offset[:2]) < spec.radius_m + 0.004
                and offset[2] < spec.height_m
            ):
                raise SafetyFault(f"Dobot tool collision with piece at {loc}")
        if "collision" in self.faults:
            raise SafetyFault("Injected Dobot collision fault")

    def stop(self) -> None:
        self.stopped = True
        self.transport.stop()


COORDINATE_FRAMES = ("camera", "board", "left_robot_base", "right_robot_base")


def resolve_dual_dobot_ports_from_records(
    port_records: list[dict] | tuple[dict, ...],
    *,
    left_serial: str = "598C001199",
    right_serial: str = "58E9040942",
) -> dict[str, str]:
    """Resolve current OS port names for Left and Right Dobot arms by persistent USB serial number.

    Prevents Left/Right arm swap if Windows or Linux reassigns COM/ttyUSB numbers after USB reconnection.
    """
    by_serial: dict[str, str] = {}
    for rec in port_records:
        ser = (
            rec.get("serial_number")
            or rec.get("usb_metadata", {}).get("serial")
            or ""
        ).strip()
        dev = rec.get("device") or rec.get("path") or ""
        if ser and dev:
            by_serial[ser] = str(dev)
    missing = []
    if left_serial not in by_serial:
        missing.append(f"left (serial={left_serial})")
    if right_serial not in by_serial:
        missing.append(f"right (serial={right_serial})")
    if missing:
        raise SafetyFault(
            f"Unable to resolve dual Dobot ports by USB serial number; missing: {', '.join(missing)}"
        )
    if by_serial[left_serial] == by_serial[right_serial]:
        raise SafetyFault("Left and Right Dobot serial numbers resolved to the same port")
    return {
        "left": by_serial[left_serial],
        "right": by_serial[right_serial],
    }


@dataclass(frozen=True)
class DualDobotWorkspaceConfig:
    """Explicit separation of Left (COM5) and Right (COM6) Dobot coordinate frames.

    Unmeasured transforms (`base_left_T_board`, `base_right_T_board`) remain None
    until supervised physical board-touch and camera-to-robot calibration.
    """

    left_port: str = "COM5"
    left_serial_number: str = "598C001199"
    right_port: str = "COM6"
    right_serial_number: str = "58E9040942"
    base_left_T_board: np.ndarray | None = None
    base_right_T_board: np.ndarray | None = None

    def __post_init__(self):
        if self.left_port == self.right_port:
            raise ValueError("Left and Right Dobot arms must use distinct serial ports")
        if self.left_serial_number == self.right_serial_number:
            raise ValueError("Left and Right Dobot arms must have distinct USB serial numbers")

    def is_arm_calibrated(self, arm_side: str) -> bool:
        if arm_side == "left":
            return self.base_left_T_board is not None
        if arm_side == "right":
            return self.base_right_T_board is not None
        raise ValueError(f"Unknown Dobot arm side: {arm_side!r} (expected 'left' or 'right')")

    def require_arm_transform(self, arm_side: str) -> np.ndarray:
        if arm_side == "left":
            mat = self.base_left_T_board
        elif arm_side == "right":
            mat = self.base_right_T_board
        else:
            raise ValueError(f"Unknown Dobot arm side: {arm_side!r} (expected 'left' or 'right')")
        if mat is None:
            raise SafetyFault(
                f"NOT CALIBRATED: Dobot '{arm_side}' arm board transform (base_{arm_side}_T_board) is UNKNOWN / unmeasured"
            )
        from .geometry import transform

        try:
            return transform(mat)
        except Exception as exc:
            raise SafetyFault(
                f"Invalid rigid 4x4 transform for Dobot '{arm_side}' arm: {exc}"
            ) from exc


class DualDobotPerceptionMapper:
    """Perception-only coordinate transformer across camera, board, left_robot_base, and right_robot_base.

    Strictly prohibits physical robot motion or hardware register writes.
    Fails closed with 'NOT CALIBRATED' whenever unmeasured calibration transforms are requested.
    """

    def __init__(
        self,
        workspace_config: DualDobotWorkspaceConfig | None = None,
        *,
        left_limits: DobotLimits | None = None,
        right_limits: DobotLimits | None = None,
    ):
        self.workspace = workspace_config or DualDobotWorkspaceConfig()
        self.left_limits = left_limits or DobotLimits()
        self.right_limits = right_limits or DobotLimits()
        self.allow_writes = False
        self.hardware_commands = 0

    def camera_to_board_xyz_m(
        self, localization, u: float, v: float, *, z_board_m: float = 0.0
    ) -> np.ndarray:
        """Transform image pixel (u, v) into 3D board coordinates (x_m, y_m, z_board_m) in 'board' frame."""
        if localization is None:
            raise SafetyFault(
                "NOT CALIBRATED: board localization is missing; cannot convert camera pixel to board coordinates"
            )
        if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(z_board_m)):
            raise SafetyFault("Non-finite camera pixel or board Z coordinate")
        from .camera_pipeline import pixel_to_board_xy

        x_m, y_m = pixel_to_board_xy(localization, float(u), float(v))
        return np.array([x_m, y_m, float(z_board_m)], dtype=float)

    def board_to_robot_mm(
        self,
        arm_side: str,
        board_xyz_m,
        *,
        validate_workspace: bool = True,
    ) -> np.ndarray:
        """Transform 3D board point (meters) into 'left_robot_base' or 'right_robot_base' coordinates (mm).

        Raises SafetyFault('NOT CALIBRATED: ...') if the arm's robot-to-board transform is unmeasured.
        """
        t_base_board = self.workspace.require_arm_transform(arm_side)
        pt_board_m = vector(board_xyz_m, 3)
        pt_base_m = t_base_board[:3, :3] @ pt_board_m + t_base_board[:3, 3]
        pt_base_mm = pt_base_m * 1000.0
        if validate_workspace:
            limits = self.left_limits if arm_side == "left" else self.right_limits
            limits.validate_cartesian_mm(
                float(pt_base_mm[0]),
                float(pt_base_mm[1]),
                float(pt_base_mm[2]),
                0.0,
            )
        return pt_base_mm

    def board_to_left_robot_mm(
        self, board_xyz_m, *, validate_workspace: bool = True
    ) -> np.ndarray:
        return self.board_to_robot_mm(
            "left", board_xyz_m, validate_workspace=validate_workspace
        )

    def board_to_right_robot_mm(
        self, board_xyz_m, *, validate_workspace: bool = True
    ) -> np.ndarray:
        return self.board_to_robot_mm(
            "right", board_xyz_m, validate_workspace=validate_workspace
        )

    def milestone_readiness_report(
        self,
        *,
        apriltag_detection_verified: bool = False,
        camera_intrinsics=None,
        board_localization=None,
    ) -> dict:
        """Report the distinct readiness states for Milestones A through E."""
        cam_cal = camera_intrinsics is not None
        board_loc = board_localization is not None
        left_cal = self.workspace.is_arm_calibrated("left")
        right_cal = self.workspace.is_arm_calibrated("right")
        return {
            "coordinate_frames": list(COORDINATE_FRAMES),
            "milestones": {
                "A_apriltag_detection_working": bool(apriltag_detection_verified),
                "B_camera_calibration_completed": cam_cal,
                "C_board_localization_completed": board_loc,
                "D_robot_to_board_calibration_completed": bool(left_cal and right_cal),
                "E_physical_chess_movement_validated": False,
            },
            "left_arm_status": "CALIBRATED" if left_cal else "NOT_CALIBRATED",
            "right_arm_status": "CALIBRATED" if right_cal else "NOT_CALIBRATED",
            "overall_calibration_status": (
                "CALIBRATED"
                if (cam_cal and board_loc and left_cal and right_cal)
                else "NOT_CALIBRATED"
            ),
            "allow_writes": False,
            "hardware_commands": 0,
        }


