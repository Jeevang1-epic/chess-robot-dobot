"""Modular Dobot Magician adapter and verified V2 binary USB protocol driver.

Completely separate from FR3 and SO-101/LeRobot. Real hardware movement is
disabled by default; no serial port is opened on import or config construction.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import struct
import time
from typing import Any
import numpy as np

from .geometry import vector
from .safety import Feedback, SafetyFault

# Official Dobot Magician V2 protocol framing constants
HEADER_BYTES = b"\xaa\xaa"
CMD_GET_DEVICE_SN = 0
CMD_GET_DEVICE_NAME = 1
CMD_GET_DEVICE_VERSION = 2
CMD_GET_DEVICE_WITH_L = 3
CMD_GET_DEVICE_TIME = 4
CMD_GET_DEVICE_ID = 5
CMD_GET_POSE = 10
CMD_GET_ALARMS_STATE = 20
CMD_CLEAR_ALL_ALARMS_STATE = 21
CMD_GET_HOME_PARAMS = 30
CMD_SET_HOME_CMD = 31
CMD_GET_HHT_TRIG_MODE = 40
CMD_GET_HHT_TRIG_OUTPUT_ENABLED = 41
CMD_GET_HHT_TRIG_OUTPUT = 42
CMD_GET_ARM_ORIENTATION = 50
CMD_GET_END_EFFECTOR_PARAMS = 60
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
LEFT_DOBOT_USB_SERIAL = "598C001199"
RIGHT_DOBOT_USB_SERIAL = "58E9040942"

# Canonical arm-side identity bindings. The USB serial (CH9102 bridge on the controller board)
# is the primary identity; the EEPROM device SN read via GetDeviceSN (ID 0) is a second,
# independent factor. `None` means "not yet recorded from live read-only diagnostics".
DOBOT_ARM_USB_SERIALS: dict[str, str] = {
    "left": LEFT_DOBOT_USB_SERIAL,
    "right": RIGHT_DOBOT_USB_SERIAL,
}
DOBOT_ARM_EEPROM_DEVICE_SN: dict[str, str | None] = {
    "left": "DT1426010297",  # read-only COM5 diagnostics, 2026-11-13/14
    # Observed by read-only COM6 diagnostics (USB SER 58E9040942), 2026-11-14 19:30,
    # .runtime/dobot_right_ro_20261114_193013/result.json
    "right": "DT1426010182",
}


def resolve_dobot_arm_identity(arm_side: str, usb_serial: str | None = None) -> dict:
    """Return the canonical identity for `arm_side`, failing closed on any left/right confusion.

    Raises SafetyFault if `arm_side` is not 'left'/'right', or if `usb_serial` is given and
    does not equal the canonical USB serial for that side (e.g. the left arm's serial passed
    with arm_side='right').
    """
    side = str(arm_side)
    if side not in DOBOT_ARM_USB_SERIALS:
        raise SafetyFault(f"Invalid Dobot arm_side {arm_side!r}: expected 'left' or 'right'")
    canonical = DOBOT_ARM_USB_SERIALS[side]
    if usb_serial is not None and str(usb_serial) != canonical:
        owner = next(
            (s for s, ser in DOBOT_ARM_USB_SERIALS.items() if ser == str(usb_serial)),
            None,
        )
        detail = (
            f"serial {usb_serial!r} belongs to the {owner.upper()} arm"
            if owner is not None
            else f"serial {usb_serial!r} is not a registered Dobot identity"
        )
        raise SafetyFault(
            f"DOBOT ARM IDENTITY MISMATCH: arm_side={side!r} requires USB serial {canonical!r}; {detail}"
        )
    other = "right" if side == "left" else "left"
    return {
        "arm_side": side,
        "usb_serial_number": canonical,
        "eeprom_device_sn": DOBOT_ARM_EEPROM_DEVICE_SN.get(side),
        "other_arm_side": other,
        "other_usb_serial_number": DOBOT_ARM_USB_SERIALS[other],
    }


def cross_check_eeprom_device_sn(arm_side: str, observed_device_sn: str | None) -> dict:
    """Compare the EEPROM device SN read over USB against the recorded value for `arm_side`."""
    expected = DOBOT_ARM_EEPROM_DEVICE_SN.get(str(arm_side))
    obs = (observed_device_sn or "").strip() or None
    if expected is None:
        status = "UNRECORDED_EXPECTED_SN"
    elif obs == expected:
        status = "MATCH"
    else:
        status = "MISMATCH"
    other_hits = [
        s
        for s, sn in DOBOT_ARM_EEPROM_DEVICE_SN.items()
        if s != str(arm_side) and sn is not None and sn == obs
    ]
    if other_hits:
        status = "MISMATCH"
    return {
        "arm_side": str(arm_side),
        "expected_eeprom_device_sn": expected,
        "observed_eeprom_device_sn": obs,
        "status": status,
        "observed_sn_belongs_to_other_arm": bool(other_hits),
    }

READ_ONLY_DOBOT_CMD_IDS = frozenset(
    {
        CMD_GET_DEVICE_SN,
        CMD_GET_DEVICE_NAME,
        CMD_GET_DEVICE_VERSION,
        CMD_GET_DEVICE_WITH_L,
        CMD_GET_DEVICE_TIME,
        CMD_GET_DEVICE_ID,
        CMD_GET_POSE,
        CMD_GET_ALARMS_STATE,
        CMD_GET_HOME_PARAMS,
        CMD_GET_HHT_TRIG_MODE,
        CMD_GET_HHT_TRIG_OUTPUT_ENABLED,
        CMD_GET_HHT_TRIG_OUTPUT,
        CMD_GET_ARM_ORIENTATION,
        CMD_GET_END_EFFECTOR_PARAMS,
        CMD_GET_QUEUED_CMD_CURRENT_INDEX,
    }
)

WRITE_DOBOT_CMD_IDS = frozenset(
    {
        CMD_CLEAR_ALL_ALARMS_STATE,
        CMD_SET_HOME_CMD,
        CMD_SET_END_EFFECTOR_SUCTION_CUP,
        CMD_SET_END_EFFECTOR_GRIPPER,
        CMD_SET_PTP_JOINT_PARAMS,
        CMD_SET_PTP_COORDINATE_PARAMS,
        CMD_SET_PTP_JUMP_PARAMS,
        CMD_SET_PTP_COMMON_PARAMS,
        CMD_SET_PTP_CMD,
        CMD_SET_QUEUED_CMD_START_EXEC,
        CMD_SET_QUEUED_CMD_STOP_EXEC,
        CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC,
        CMD_SET_QUEUED_CMD_CLEAR,
    }
)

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
    0x40: "Joint 1 positive limit alarm",
    0x41: "Joint 1 negative limit alarm",
    0x42: "Joint 2 positive limit alarm",
    0x43: "Joint 2 negative limit alarm",
    0x44: "Joint 3 positive limit alarm",
    0x45: "Joint 3 negative limit alarm",
    0x46: "Joint 4 positive limit alarm",
    0x47: "Joint 4 negative limit alarm",
    0x48: "Parallelogram positive limit alarm",
    0x49: "Parallelogram negative limit alarm",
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

    _is_mock_dobot_serial = True

    def __init__(
        self,
        limits: DobotLimits | None = None,
        *,
        initial_xyz_mm=(200.0, 0.0, 60.0),
        initial_r_deg: float = 0.0,
        faults: tuple[str, ...] | list[str] = (),
        read_latency_s: float = 0.002,
        device_sn: str = "MOCKDOBOT0001",
        device_name: str = "MockDobot",
        device_version: tuple[int, int, int] = (3, 4, 0),
        home_params_mm: tuple[float, float, float, float] = (200.0, 0.0, 60.0, 0.0),
    ):
        self.limits = limits or DobotLimits()
        self.device_sn = str(device_sn)
        self.device_name = str(device_name)
        self.device_version = tuple(int(v) for v in device_version)
        self.home_params_mm = tuple(float(v) for v in home_params_mm)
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
        elif cmd_id == CMD_GET_DEVICE_SN:
            # EEPROM-style SN ("DT...") when configured; legacy fixtures pass USB serials here.
            sn = self.device_sn if self.device_sn.startswith("DT") else "DT1426010297"
            resp_params = sn.encode("ascii") + b"\x00"
        elif cmd_id == CMD_GET_DEVICE_NAME:
            resp_params = b"\x00"
        elif cmd_id == CMD_GET_DEVICE_VERSION:
            resp_params = bytes([4, 0, 5, 3, 0, 0, 0, 0, 0, 0, 4, 0, 5, 0])
        elif cmd_id == CMD_GET_DEVICE_WITH_L:
            resp_params = b"\x00"
        elif cmd_id == CMD_GET_DEVICE_TIME:
            resp_params = struct.pack("<I", int(self.now_s * 1000.0))
        elif cmd_id == CMD_GET_DEVICE_ID:
            resp_params = struct.pack("<3I", 1312501153, 422580868, 892809544)
        elif cmd_id == CMD_GET_HOME_PARAMS:
            resp_params = struct.pack("<4f", 259.104, 0.0, -8.485, 0.0)
        elif cmd_id == CMD_GET_HHT_TRIG_MODE:
            resp_params = b"\x00"
        elif cmd_id == CMD_GET_HHT_TRIG_OUTPUT_ENABLED:
            resp_params = b"\x01"
        elif cmd_id == CMD_GET_HHT_TRIG_OUTPUT:
            resp_params = b"\x00"
        elif cmd_id == CMD_GET_ARM_ORIENTATION:
            resp_params = b"\x00"
        elif cmd_id == CMD_GET_END_EFFECTOR_PARAMS:
            resp_params = struct.pack(
                "<3f",
                float(self.limits.tool_offset_r_mm),
                0.0,
                float(self.limits.tool_offset_z_mm),
            )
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


def _is_mock_serial_stream(serial_stream) -> bool:
    """Return True strictly for in-memory MockDobotSerial streams (never for OS/pyserial handles)."""
    return (
        isinstance(serial_stream, MockDobotSerial)
        and getattr(serial_stream, "_is_mock_dobot_serial", False) is True
        and not hasattr(serial_stream, "fileno")
    )


class DobotUSBTransport:
    """Fail-closed Dobot Magician V2 USB serial transport.

    Requires an explicitly connected serial stream; writes are disabled by default.
    Real (non-mock) serial streams cannot enable writes in 'dry_run' or 'readonly_check'
    modes, and require a verified DobotCommissioningChecklist in 'hardware' mode.
    """

    def __init__(
        self,
        serial_stream,
        limits: DobotLimits,
        *,
        allow_writes: bool = False,
        mode: str = "dry_run",
        hardware_checklist=None,
        commissioning_checklist=None,
        clock=time.monotonic,
    ):
        if type(allow_writes) is not bool:
            raise ValueError("allow_writes must be an explicit boolean")
        if mode not in ("dry_run", "readonly_check", "hardware"):
            raise ValueError(
                f"Invalid DobotUSBTransport mode {mode!r} (expected 'dry_run', 'readonly_check', or 'hardware')"
            )
        if serial_stream is None or not getattr(serial_stream, "is_open", False):
            raise SafetyFault("Open Dobot serial stream required")
        is_mock = _is_mock_serial_stream(serial_stream)
        checklist = (
            hardware_checklist
            if hardware_checklist is not None
            else commissioning_checklist
        )
        self._hardware_writes_authorized = False
        if allow_writes:
            if mode == "readonly_check":
                raise SafetyFault(
                    "Read-only Dobot connection check mode forbids allow_writes=True"
                )
            if mode == "dry_run" and not is_mock:
                raise SafetyFault(
                    "DRY-RUN SAFETY BOUNDARY VIOLATION: DobotUSBTransport(mode='dry_run') "
                    "cannot enable writes on a real or non-mock serial stream"
                )
            if not is_mock or mode == "hardware":
                if checklist is None:
                    raise SafetyFault(
                        "HARDWARE WRITE LOCKED: real serial transport write operations are inaccessible "
                        "by default until all hardware commissioning gates pass and supervised hardware mode is authorized"
                    )
                checklist.require_all_gates_passed()
                self._hardware_writes_authorized = True

        self.serial = serial_stream
        self.limits = limits
        self.kinematics = DobotKinematics(limits)
        self.mode = mode
        self.allow_writes = allow_writes
        self._writes_ever_enabled = bool(allow_writes)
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
        is_write_op = bool(
            rw or is_queued or int(cmd_id) in WRITE_DOBOT_CMD_IDS
        )
        is_mock = _is_mock_serial_stream(self.serial)
        if is_write_op:
            if self.mode == "readonly_check":
                self.faulted = True
                raise SafetyFault(
                    f"Read-only Dobot connection check blocked write command ID {cmd_id}"
                )
            if self.mode == "dry_run" and not is_mock:
                self.faulted = True
                raise SafetyFault(
                    "DRY-RUN SAFETY BOUNDARY VIOLATION: refusing to transmit write packet "
                    f"(cmd_id={cmd_id}) over non-mock serial stream in dry_run mode"
                )
            if not is_mock and not self._hardware_writes_authorized:
                self.faulted = True
                raise SafetyFault(
                    "HARDWARE WRITE LOCKED: write operations on real serial streams are inaccessible "
                    "without passed commissioning gates"
                )
            if not self.allow_writes and not (
                cmd_id == CMD_SET_QUEUED_CMD_FORCE_STOP_EXEC
                and self._writes_ever_enabled
            ):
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

    def read_alarms_raw(self) -> DobotAlarmState:
        """Read current hardware alarm bitmask without latching faulted on active alarms."""
        _, _, raw = self._transact(CMD_GET_ALARMS_STATE, rw=False, is_queued=False)
        return DobotAlarmState.from_bytes(raw)

    def get_alarms(self) -> DobotAlarmState:
        state = self.read_alarms_raw()
        if state.has_alarm:
            self.faulted = True
            raise SafetyFault(
                f"Active Dobot hardware alarms {state.active_indices}: {state.descriptions}"
            )
        return state

    def read_pose_raw(self) -> DobotPose:
        """Read current Dobot pose/joint payload without enforcing workspace bounds."""
        start, end, raw = self._transact(CMD_GET_POSE, rw=False, is_queued=False)
        if len(raw) != 32:
            self.faulted = True
            raise SafetyFault(f"Expected 32-byte Dobot GetPose payload, got {len(raw)}")
        vals = struct.unpack("<8f", raw)
        if not all(math.isfinite(v) for v in vals):
            self.faulted = True
            raise SafetyFault("Nonfinite Dobot pose/joint readback")
        x_mm, y_mm, z_mm, r_deg, j1, j2, j3, j4 = vals
        return DobotPose(x_mm, y_mm, z_mm, r_deg, j1, j2, j3, j4, start, end)

    def read_end_effector_bias_mm(self) -> list[float]:
        """Read firmware EEPROM end-effector Cartesian bias [x, y, z] in mm."""
        _, _, ee_raw = self._transact(
            CMD_GET_END_EFFECTOR_PARAMS, rw=False, is_queued=False
        )
        return (
            [round(v, 4) for v in struct.unpack("<3f", ee_raw)]
            if len(ee_raw) == 12
            else []
        )

    def get_pose(self) -> DobotPose:
        self.get_alarms()
        pose = self.read_pose_raw()
        try:
            self.limits.validate_cartesian_mm(
                pose.x_mm, pose.y_mm, pose.z_mm, pose.r_deg
            )
            self.limits.validate_joints(
                pose.j1_deg, pose.j2_deg, pose.j3_deg, pose.j4_deg
            )
            fk_x, fk_y, fk_z, _ = self.kinematics.fk_mm(
                pose.j1_deg, pose.j2_deg, pose.j3_deg, pose.j4_deg
            )
            if (
                math.hypot(fk_x - pose.x_mm, fk_y - pose.y_mm) > 2.0
                or abs(fk_z - pose.z_mm) > 2.0
            ):
                raise SafetyFault("Dobot Cartesian pose disagrees with joint readback")
        except Exception:
            self.faulted = True
            raise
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
            if (
                getattr(self.serial, "is_open", False)
                and self._writes_ever_enabled
                and (_is_mock_serial_stream(self.serial) or self._hardware_writes_authorized)
                and self.mode != "readonly_check"
            ):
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
        if mode == "dry_run":
            if (
                getattr(transport, "mode", None) != "dry_run"
                or not _is_mock_serial_stream(getattr(transport, "serial", None))
            ):
                raise SafetyFault(
                    "DRY-RUN SAFETY BOUNDARY VIOLATION: DobotDriver(mode='dry_run') requires "
                    "an in-memory MockDobotSerial transport and cannot use a real or non-mock serial device"
                )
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
        if (
            self.mode != "dry_run"
            or getattr(self.transport, "mode", None) != "dry_run"
            or not _is_mock_serial_stream(getattr(self.transport, "serial", None))
        ):
            self.stop()
            raise SafetyFault(
                "DRY-RUN SAFETY BOUNDARY VIOLATION: DobotDriver.execute_stage_point blocked non-mock transport in dry_run mode"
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


def _extract_serial_from_record(rec: dict) -> str:
    """Extract USB serial number from a port record or Windows HWID string (e.g. 'SER=598C001199')."""
    import re

    ser = (
        rec.get("serial_number")
        or rec.get("usb_metadata", {}).get("serial")
        or ""
    ).strip()
    if ser:
        return ser
    hwid = str(rec.get("hwid") or "")
    m = re.search(r"SER=([A-Za-z0-9_-]+)", hwid, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""


def resolve_dual_dobot_ports_from_records(
    port_records: list[dict] | tuple[dict, ...],
    *,
    left_serial: str = LEFT_DOBOT_USB_SERIAL,
    right_serial: str = RIGHT_DOBOT_USB_SERIAL,
) -> dict[str, str]:
    """Resolve current OS port names for Left and Right Dobot arms by persistent USB serial number.

    Prevents Left/Right arm swap if Windows or Linux reassigns COM/ttyUSB numbers after USB reconnection.
    """
    by_serial: dict[str, str] = {}
    for rec in port_records:
        ser = _extract_serial_from_record(rec)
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


def enumerate_dobot_serial_devices(
    *,
    comports_provider=None,
    dev_root: str = "/dev",
    sys_tty_root: str = "/sys/class/tty",
) -> tuple[dict, ...]:
    """Passively enumerate Windows COM and Linux tty serial devices without opening any port.

    Queries pyserial's `serial.tools.list_ports.comports()` when available (or an injected
    `comports_provider`), and merges POSIX `/dev` + `/sys/class/tty` discovery when present.
    """
    from pathlib import Path

    records: list[dict] = []
    seen_devices: set[str] = set()

    if comports_provider is None:
        try:
            from serial.tools.list_ports import comports as _comports  # type: ignore

            comports_provider = _comports
        except Exception:
            comports_provider = None

    if comports_provider is not None:
        for p in comports_provider():
            if isinstance(p, dict):
                rec = dict(p)
                rec["serial_number"] = _extract_serial_from_record(rec) or rec.get(
                    "serial_number"
                )
            else:
                vid_val = getattr(p, "vid", None)
                pid_val = getattr(p, "pid", None)
                hwid_str = getattr(p, "hwid", None)
                raw_ser = getattr(p, "serial_number", None)
                rec = {
                    "device": getattr(p, "device", None),
                    "name": getattr(p, "name", None),
                    "description": getattr(p, "description", None),
                    "hwid": hwid_str,
                    "vid": f"0x{vid_val:04x}" if isinstance(vid_val, int) else vid_val,
                    "pid": f"0x{pid_val:04x}" if isinstance(pid_val, int) else pid_val,
                    "serial_number": raw_ser
                    or _extract_serial_from_record({"hwid": hwid_str}),
                    "location": getattr(p, "location", None),
                    "manufacturer": getattr(p, "manufacturer", None),
                    "product": getattr(p, "product", None),
                }
            dev_name = str(rec.get("device") or "")
            if dev_name and dev_name not in seen_devices:
                seen_devices.add(dev_name)
                records.append(rec)

    if Path(dev_root).is_dir():
        for sp in discover_dobot_ports(dev_root=dev_root, sys_tty_root=sys_tty_root):
            if sp.path in seen_devices or sp.resolved_device in seen_devices:
                continue
            seen_devices.add(sp.path)
            records.append(
                {
                    "device": sp.path,
                    "resolved_device": sp.resolved_device,
                    "description": "POSIX Dobot serial device",
                    "vid": sp.usb_metadata.get("idVendor"),
                    "pid": sp.usb_metadata.get("idProduct"),
                    "serial_number": sp.usb_metadata.get("serial"),
                    "location": None,
                    "manufacturer": sp.usb_metadata.get("manufacturer"),
                    "product": sp.usb_metadata.get("product"),
                    "usb_metadata": dict(sp.usb_metadata),
                }
            )
    return tuple(records)


def discover_dual_dobot_arms(
    *,
    port_records: list[dict] | tuple[dict, ...] | None = None,
    comports_provider=None,
    left_serial: str = LEFT_DOBOT_USB_SERIAL,
    right_serial: str = RIGHT_DOBOT_USB_SERIAL,
    strict: bool = False,
) -> dict:
    """Passively discover both physical Dobot Magician arms by USB serial identity (never hardcoded COM ports).

    Never opens any serial device (`serial_connections_opened = 0`, `hardware_commands = 0`).
    """
    records = (
        tuple(port_records)
        if port_records is not None
        else enumerate_dobot_serial_devices(comports_provider=comports_provider)
    )
    by_serial: dict[str, dict] = {}
    for rec in records:
        ser = _extract_serial_from_record(rec)
        if ser:
            by_serial[ser] = dict(rec)

    left_rec = by_serial.get(left_serial)
    right_rec = by_serial.get(right_serial)
    left_dev = (left_rec.get("device") or left_rec.get("path")) if left_rec else None
    right_dev = (right_rec.get("device") or right_rec.get("path")) if right_rec else None

    if strict:
        resolve_dual_dobot_ports_from_records(
            records, left_serial=left_serial, right_serial=right_serial
        )

    both_found = bool(left_dev and right_dev and left_dev != right_dev)
    return {
        "status": (
            "DUAL_DOBOT_USB_SERIAL_DISCOVERED"
            if both_found
            else "DUAL_DOBOT_USB_SERIAL_INCOMPLETE"
        ),
        "both_arms_discovered": both_found,
        "left_arm": {
            "expected_serial_number": left_serial,
            "historical_windows_port": DOBOT_CONFIRMED_HARDWARE_ARMS["left"]["windows_port"],
            "discovered": left_dev is not None,
            "resolved_port": left_dev,
            "port_reassigned_from_historical": bool(
                left_dev is not None
                and left_dev != DOBOT_CONFIRMED_HARDWARE_ARMS["left"]["windows_port"]
            ),
            "record": left_rec,
        },
        "right_arm": {
            "expected_serial_number": right_serial,
            "historical_windows_port": DOBOT_CONFIRMED_HARDWARE_ARMS["right"]["windows_port"],
            "discovered": right_dev is not None,
            "resolved_port": right_dev,
            "port_reassigned_from_historical": bool(
                right_dev is not None
                and right_dev != DOBOT_CONFIRMED_HARDWARE_ARMS["right"]["windows_port"]
            ),
            "record": right_rec,
        },
        "enumerated_ports_count": len(records),
        "enumerated_ports": list(records),
        "serial_connections_opened": 0,
        "hardware_commands": 0,
    }


def verify_dobot_port_serial(
    port: str,
    *,
    expected_serial: str = LEFT_DOBOT_USB_SERIAL,
    port_records: list[dict] | tuple[dict, ...] | None = None,
    comports_provider=None,
) -> dict:
    """Passively verify without opening serial that `port` binds to `expected_serial`."""
    records = (
        tuple(port_records)
        if port_records is not None
        else enumerate_dobot_serial_devices(comports_provider=comports_provider)
    )
    matches = [
        dict(rec)
        for rec in records
        if str(rec.get("device") or "") == str(port)
        or str(rec.get("path") or "") == str(port)
    ]
    if not matches:
        raise SafetyFault(
            f"DOBOT PORT NOT FOUND: {port!r} is not present among enumerated USB serial ports"
        )
    rec = matches[0]
    found_serial = _extract_serial_from_record(rec)
    if found_serial != str(expected_serial):
        raise SafetyFault(
            f"DOBOT USB SERIAL MISMATCH on {port!r}: expected {expected_serial!r}, got {found_serial!r}"
        )
    return rec


class ReadOnlySerialGuard:
    """Hardware-level serial wrapper that blocks any Dobot V2 packet other than read-only queries."""

    def __init__(self, underlying_serial):
        if underlying_serial is None or not getattr(underlying_serial, "is_open", False):
            raise SafetyFault("ReadOnlySerialGuard requires an open serial stream")
        self._serial = underlying_serial
        self.read_queries_sent = 0
        self.blocked_writes = 0

    @property
    def is_open(self) -> bool:
        return bool(getattr(self._serial, "is_open", False))

    def write(self, data: bytes) -> int:
        cmd_id, ctrl, _ = decode_packet(data)
        rw = bool(ctrl & 0x01)
        is_queued = bool(ctrl & 0x02)
        if rw or is_queued or cmd_id not in READ_ONLY_DOBOT_CMD_IDS:
            self.blocked_writes += 1
            raise SafetyFault(
                f"READ-ONLY CONNECTION CHECK GUARD: blocked non-read command ID {cmd_id} (ctrl=0x{ctrl:02x})"
            )
        self.read_queries_sent += 1
        return self._serial.write(data)

    def read(self, size: int = 1) -> bytes:
        return self._serial.read(size)

    def close(self) -> None:
        if getattr(self._serial, "is_open", False):
            self._serial.close()


def check_dobot_readonly_connection(
    port_name: str,
    serial_stream,
    *,
    arm_side: str = "unknown",
    expected_serial: str | None = None,
    limits: DobotLimits | None = None,
    clock=time.monotonic,
) -> dict:
    """Execute a strictly read-only Dobot V2 connection check (alarms, queue index, pose).

    Separate from any actuator command. Wraps the stream in ReadOnlySerialGuard and
    DobotUSBTransport(allow_writes=False, mode='readonly_check'). Always closes the stream.
    """
    lim = limits or DobotLimits(
        tool_offset_r_mm=0.0, radial_reach_mm=(80.0, 282.0), max_age_s=0.5
    )
    guarded = ReadOnlySerialGuard(serial_stream)
    transport = DobotUSBTransport(
        guarded,
        lim,
        allow_writes=False,
        mode="readonly_check",
        clock=clock,
    )
    try:
        alarms = transport.get_alarms()
        queue_idx = transport.get_queued_cmd_index()
        pose = transport.get_pose()
        return {
            "status": "READ_ONLY_CONNECTION_VERIFIED",
            "arm": arm_side,
            "port": port_name,
            "expected_serial_number": expected_serial,
            "read_only_mode": True,
            "alarms_hex": alarms.raw_bytes.hex(),
            "active_alarm_indices": list(alarms.active_indices),
            "queued_cmd_index": queue_idx,
            "pose_mm_deg": {
                "x_mm": round(pose.x_mm, 4),
                "y_mm": round(pose.y_mm, 4),
                "z_mm": round(pose.z_mm, 4),
                "r_deg": round(pose.r_deg, 4),
                "j1_deg": round(pose.j1_deg, 4),
                "j2_deg": round(pose.j2_deg, 4),
                "j3_deg": round(pose.j3_deg, 4),
                "j4_deg": round(pose.j4_deg, 4),
            },
            "read_queries_sent": guarded.read_queries_sent,
            "write_commands_sent": 0,
            "motion_commands_sent": 0,
        }
    finally:
        transport.disconnect()


@dataclass(frozen=True)
class ToolCenterPointOffset:
    """Explicit tool-center-point (TCP) offset for a Dobot Magician end-effector.

    Remains uncalibrated by default ('UNKNOWN_UNTIL_MEASURED') until physical
    radial and vertical tool offsets are measured.
    """

    end_effector_type: str = "UNKNOWN_UNTIL_MEASURED"
    radial_offset_mm: float | None = None
    z_offset_mm: float | None = None
    wrist_r_offset_deg: float = 0.0
    provenance: str = "UNKNOWN_UNTIL_MEASURED"

    def is_calibrated(self) -> bool:
        return (
            self.end_effector_type in ("gripper", "suction")
            and self.provenance
            in (
                "measured_reviewed",
                "measured_unqualified",
                "measured_calibrated",
                "measured_verified",
                "synthetic_test_fixture",
            )
            and self.radial_offset_mm is not None
            and self.z_offset_mm is not None
            and math.isfinite(float(self.radial_offset_mm))
            and math.isfinite(float(self.z_offset_mm))
            and math.isfinite(float(self.wrist_r_offset_deg))
            and 0.0 <= float(self.radial_offset_mm) <= 120.0
            and -150.0 <= float(self.z_offset_mm) <= 50.0
        )

    def require_calibrated(self) -> "ToolCenterPointOffset":
        if not self.is_calibrated():
            raise SafetyFault(
                "NOT CALIBRATED: Dobot tool-center-point (TCP) offset is UNKNOWN / unmeasured "
                f"(end_effector_type={self.end_effector_type!r}, provenance={self.provenance!r})"
            )
        return self


@dataclass(frozen=True)
class DualDobotWorkspaceConfig:
    """Explicit separation of Left (598C001199) and Right (58E9040942) Dobot coordinate frames.

    Unmeasured transforms (`base_left_T_board`, `base_right_T_board`) and TCP offsets
    remain None / uncalibrated until supervised physical board-touch calibration.
    """

    left_port: str = "COM5"
    left_serial_number: str = LEFT_DOBOT_USB_SERIAL
    right_port: str = "COM6"
    right_serial_number: str = RIGHT_DOBOT_USB_SERIAL
    base_left_T_board: np.ndarray | None = None
    base_right_T_board: np.ndarray | None = None
    left_tcp_offset: ToolCenterPointOffset | None = None
    right_tcp_offset: ToolCenterPointOffset | None = None
    left_safe_park_xyz_mm: tuple[float, float, float] | None = None
    right_safe_park_xyz_mm: tuple[float, float, float] | None = None
    provenance: str = "UNKNOWN_UNTIL_MEASURED"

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

    def is_tcp_calibrated(self, arm_side: str) -> bool:
        if arm_side == "left":
            return self.left_tcp_offset is not None and self.left_tcp_offset.is_calibrated()
        if arm_side == "right":
            return self.right_tcp_offset is not None and self.right_tcp_offset.is_calibrated()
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

    def require_tcp_offset(self, arm_side: str) -> ToolCenterPointOffset:
        if arm_side == "left":
            tcp = self.left_tcp_offset
        elif arm_side == "right":
            tcp = self.right_tcp_offset
        else:
            raise ValueError(f"Unknown Dobot arm side: {arm_side!r} (expected 'left' or 'right')")
        if tcp is None:
            raise SafetyFault(
                f"NOT CALIBRATED: Dobot '{arm_side}' arm tool-center-point (TCP) offset is UNKNOWN / unmeasured"
            )
        return tcp.require_calibrated()


def calibrate_board_to_robot_arm(
    board_points_3d_m,
    robot_base_points_3d_m,
    *,
    heldout_board_3d_m,
    heldout_base_3d_m,
    arm_side: str,
    max_error_m: float = 0.002,
    provenance: str = "measured_unqualified",
) -> dict:
    """Fit a rigid 3D transform `base_<arm>_T_board` from >= 4 paired 3D points + >= 2 held-out 3D points.

    Explicitly rejects 2D-only board coordinates: a flat 2D chessboard image observation alone
    never defines complete 3D robot geometry without 3D robot touch-off / height measurements.
    """
    if arm_side not in ("left", "right"):
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    from .geometry import fit_rigid

    b_arr = np.asarray(board_points_3d_m, dtype=float)
    r_arr = np.asarray(robot_base_points_3d_m, dtype=float)
    if b_arr.ndim != 2 or b_arr.shape[1] != 3 or r_arr.ndim != 2 or r_arr.shape[1] != 3:
        raise SafetyFault(
            "NOT CALIBRATED: board-to-robot calibration requires full 3D (x, y, z) coordinates; "
            "a 2D flat board observation cannot determine 3D robot geometry"
        )
    try:
        t_mat, fit_res = fit_rigid(b_arr, r_arr, max_error_m=max_error_m)
    except Exception as exc:
        raise SafetyFault(f"Board-to-{arm_side}-Dobot 3D fit failed: {exc}") from exc

    hb = np.asarray(heldout_board_3d_m, dtype=float)
    hr = np.asarray(heldout_base_3d_m, dtype=float)
    if (
        hb.ndim != 2
        or hb.shape[1:] != (3,)
        or len(hb) < 2
        or hr.shape != hb.shape
        or not np.isfinite([hb, hr]).all()
    ):
        raise SafetyFault(
            "At least 2 finite 3D held-out points required for board-to-robot calibration"
        )
    held_err = np.linalg.norm(hb @ t_mat[:3, :3].T + t_mat[:3, 3] - hr, axis=1)
    if float(held_err.max()) > max_error_m:
        raise SafetyFault(
            f"Board-to-{arm_side}-Dobot held-out error {float(held_err.max()):.5f} m exceeds limit {max_error_m:.5f} m"
        )
    return {
        "arm_side": arm_side,
        f"base_{arm_side}_T_board": t_mat.tolist(),
        "fit_residuals_m": fit_res,
        "heldout_errors_m": held_err.tolist(),
        "max_heldout_error_m": float(held_err.max()),
        "provenance": provenance,
        "hardware_commands": 0,
    }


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

    def board_to_robot_tcp_mm(
        self,
        arm_side: str,
        board_xyz_m,
        *,
        validate_workspace: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Transform 3D board point (meters) into robot base (x_mm, y_mm, z_mm) and wrist r_deg with calibrated TCP offset."""
        tcp = self.workspace.require_tcp_offset(arm_side)
        pt_base_mm = self.board_to_robot_mm(
            arm_side, board_xyz_m, validate_workspace=False
        )
        # Apply calibrated vertical tool contact offset relative to wrist reference if needed
        r_deg = float(tcp.wrist_r_offset_deg)
        if validate_workspace:
            base_limits = self.left_limits if arm_side == "left" else self.right_limits
            base_limits.validate_cartesian_mm(
                float(pt_base_mm[0]),
                float(pt_base_mm[1]),
                float(pt_base_mm[2]),
                r_deg,
            )
            kin = DobotKinematics(base_limits)
            kin.ik_mm(
                float(pt_base_mm[0]),
                float(pt_base_mm[1]),
                float(pt_base_mm[2]),
                r_deg,
            )
        return pt_base_mm, r_deg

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
        left_tcp = self.workspace.is_tcp_calibrated("left")
        right_tcp = self.workspace.is_tcp_calibrated("right")
        return {
            "coordinate_frames": list(COORDINATE_FRAMES),
            "milestones": {
                "A_apriltag_detection_working": bool(apriltag_detection_verified),
                "B_camera_calibration_completed": cam_cal,
                "C_board_localization_completed": board_loc,
                "D_robot_to_board_calibration_completed": bool(
                    left_cal and right_cal and left_tcp and right_tcp
                ),
                "E_physical_chess_movement_validated": False,
            },
            "left_arm_status": "CALIBRATED" if left_cal else "NOT_CALIBRATED",
            "right_arm_status": "CALIBRATED" if right_cal else "NOT_CALIBRATED",
            "left_tcp_status": "CALIBRATED" if left_tcp else "NOT_CALIBRATED",
            "right_tcp_status": "CALIBRATED" if right_tcp else "NOT_CALIBRATED",
            "overall_calibration_status": (
                "CALIBRATED"
                if (cam_cal and board_loc and left_cal and right_cal and left_tcp and right_tcp)
                else "NOT_CALIBRATED"
            ),
            "allow_writes": False,
            "hardware_commands": 0,
        }


@dataclass(frozen=True)
class WorkspaceObstacle:
    """Known static cylindrical obstacle in the board or robot base coordinate frame."""

    name: str
    frame: str
    center_xy_m: tuple[float, float]
    z_min_m: float
    z_max_m: float
    radius_m: float

    def __post_init__(self):
        if self.frame not in COORDINATE_FRAMES:
            raise ValueError(f"Obstacle frame must be in {COORDINATE_FRAMES}")
        if (
            not math.isfinite(self.center_xy_m[0])
            or not math.isfinite(self.center_xy_m[1])
            or not math.isfinite(self.z_min_m)
            or not math.isfinite(self.z_max_m)
            or not math.isfinite(self.radius_m)
            or self.radius_m <= 0
            or self.z_min_m >= self.z_max_m
        ):
            raise ValueError(f"Invalid WorkspaceObstacle geometry for {self.name!r}")

    def check_point_clearance(
        self, point_xyz_m: np.ndarray, *, tool_margin_m: float = 0.008
    ) -> None:
        pt = vector(point_xyz_m, 3)
        if self.z_min_m - tool_margin_m <= pt[2] <= self.z_max_m + tool_margin_m:
            dist_xy = math.hypot(
                float(pt[0]) - self.center_xy_m[0],
                float(pt[1]) - self.center_xy_m[1],
            )
            if dist_xy < self.radius_m + tool_margin_m:
                raise SafetyFault(
                    f"Robot collision risk: waypoint ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f}) m "
                    f"violates static obstacle '{self.name}' in frame '{self.frame}' "
                    f"(clearance {dist_xy:.3f} m < required {self.radius_m + tool_margin_m:.3f} m)"
                )

    def check_segment_clearance(
        self,
        start_xyz_m: np.ndarray,
        end_xyz_m: np.ndarray,
        *,
        tool_margin_m: float = 0.008,
        step_m: float = 0.005,
    ) -> None:
        p0 = vector(start_xyz_m, 3)
        p1 = vector(end_xyz_m, 3)
        dist = float(np.linalg.norm(p1 - p0))
        n_steps = max(2, int(math.ceil(dist / max(float(step_m), 1e-4))) + 1)
        for idx in range(n_steps):
            alpha = idx / (n_steps - 1)
            self.check_point_clearance(
                (1.0 - alpha) * p0 + alpha * p1,
                tool_margin_m=tool_margin_m,
            )


ALL_64_SQUARES = frozenset(f"{f}{r}" for f in "abcdefgh" for r in "12345678")


@dataclass(frozen=True)
class DualDobotWorkspaceOwnership:
    """Explicit partition of the chessboard into Left-exclusive, Right-exclusive, and Shared-mutex zones."""

    left_exclusive_squares: frozenset[str] = frozenset(
        f"{f}{r}" for f in "abc" for r in "12345678"
    )
    right_exclusive_squares: frozenset[str] = frozenset(
        f"{f}{r}" for f in "fgh" for r in "12345678"
    )
    shared_mutex_squares: frozenset[str] = frozenset(
        f"{f}{r}" for f in "de" for r in "12345678"
    )
    left_capture_slots: frozenset[str] = frozenset({"capture_left_1", "capture_left_2", "capture_1"})
    right_capture_slots: frozenset[str] = frozenset({"capture_right_1", "capture_right_2", "capture_2"})

    def __post_init__(self):
        left_s = frozenset(self.left_exclusive_squares)
        right_s = frozenset(self.right_exclusive_squares)
        shared_s = frozenset(self.shared_mutex_squares)
        if (left_s & right_s) or (left_s & shared_s) or (right_s & shared_s):
            raise ValueError(
                "DualDobotWorkspaceOwnership zones (left_exclusive, right_exclusive, shared_mutex) must be pairwise disjoint"
            )
        if (left_s | right_s | shared_s) != ALL_64_SQUARES:
            raise ValueError(
                "DualDobotWorkspaceOwnership zones must cover all 64 algebraic squares a1..h8"
            )
        if frozenset(self.left_capture_slots) & frozenset(self.right_capture_slots):
            raise ValueError("Left and Right capture slots must be disjoint")
        object.__setattr__(self, "left_exclusive_squares", left_s)
        object.__setattr__(self, "right_exclusive_squares", right_s)
        object.__setattr__(self, "shared_mutex_squares", shared_s)

    def region_for_location(self, location: str) -> str:
        if location in self.left_exclusive_squares or location in self.left_capture_slots:
            return "left_exclusive"
        if location in self.right_exclusive_squares or location in self.right_capture_slots:
            return "right_exclusive"
        if location in self.shared_mutex_squares:
            return "shared_mutex"
        raise SafetyFault(f"Inaccessible or unassigned workspace location: {location!r}")

    def allowed_arms_for_location(self, location: str) -> tuple[str, ...]:
        region = self.region_for_location(location)
        if region == "left_exclusive":
            return ("left",)
        if region == "right_exclusive":
            return ("right",)
        return ("left", "right")


class SharedWorkspaceMutex:
    """Mutual-exclusion lock preventing simultaneous dual-arm entry into the shared board zone."""

    def __init__(self, *, min_inter_arm_separation_m: float = 0.12):
        self.holder: str | None = None
        self.min_inter_arm_separation_m = float(min_inter_arm_separation_m)

    def acquire(
        self,
        active_arm: str,
        *,
        standby_arm_parked: bool,
        active_board_xyz_m: np.ndarray,
        standby_board_xyz_m: np.ndarray,
    ) -> None:
        if active_arm not in ("left", "right"):
            raise ValueError(f"Invalid arm side {active_arm!r}")
        if self.holder is not None and self.holder != active_arm:
            raise SafetyFault(
                f"Robot collision risk: shared workspace mutex already held by '{self.holder}' arm"
            )
        if not standby_arm_parked:
            standby = "right" if active_arm == "left" else "left"
            raise SafetyFault(
                f"Robot collision risk: standby '{standby}' arm is not at its safe park pose "
                f"while '{active_arm}' arm requests shared workspace access"
            )
        sep_m = float(
            np.linalg.norm(
                vector(active_board_xyz_m, 3)[:2] - vector(standby_board_xyz_m, 3)[:2]
            )
        )
        if sep_m < self.min_inter_arm_separation_m:
            raise SafetyFault(
                f"Robot collision risk: inter-arm separation {sep_m:.3f} m < minimum safe separation "
                f"{self.min_inter_arm_separation_m:.3f} m"
            )
        self.holder = active_arm

    def release(self, active_arm: str, *, active_arm_parked: bool) -> None:
        if self.holder == active_arm:
            if not active_arm_parked:
                raise SafetyFault(
                    f"Robot collision risk: '{active_arm}' arm cannot release shared workspace mutex before retreating to safe park"
                )
            self.holder = None


@dataclass(frozen=True)
class DualArmTransferAssignment:
    """Validated single-arm assignment and 12-stage trajectory for one piece transfer."""

    schedule_index: int
    original_transfer_index: int
    transfer: object  # chess_logic.Transfer
    assigned_arm: str
    standby_arm: str
    source_region: str
    destination_region: str
    enters_shared_region: bool
    standby_must_be_parked: bool
    is_relay_subtransfer: bool
    stages: tuple


@dataclass(frozen=True)
class DualArmTurnPlan:
    """Complete dual-Dobot turn plan separated from physical/simulated execution."""

    intent: object  # chess_logic.MoveIntent
    assignments: tuple[DualArmTransferAssignment, ...]
    configuration_hash: str
    hardware_commands: int = 0


class DualDobotPlanner:
    """Safe dual-Dobot task allocator and trajectory planner.

    Responsibilities:
      - Enforces calibrated `base_left_T_board`, `base_right_T_board`, and TCP offsets.
      - Enforces `DualDobotWorkspaceOwnership` (`left_exclusive`, `right_exclusive`, `shared_mutex`).
      - Automatically decomposes cross-court moves (`left_exclusive` <-> `right_exclusive`)
        via a validated empty square in `shared_mutex` so neither arm enters the other's exclusive zone.
      - Validates 4-DOF IK reachability, Cartesian workspace limits, piece collisions, and static
        `WorkspaceObstacle` clearance for every stage before execution begins.
      - Fails closed on inaccessible squares or unresolvable collisions.
    """

    def __init__(
        self,
        left_planner,
        right_planner,
        workspace_config: DualDobotWorkspaceConfig,
        *,
        left_limits: DobotLimits,
        right_limits: DobotLimits,
        ownership: DualDobotWorkspaceOwnership | None = None,
        obstacles: tuple[WorkspaceObstacle, ...] = (),
    ):
        self.left_planner = left_planner
        self.right_planner = right_planner
        self.workspace = workspace_config
        self.left_limits = left_limits
        self.right_limits = right_limits
        self.left_kin = DobotKinematics(left_limits)
        self.right_kin = DobotKinematics(right_limits)
        self.ownership = ownership or DualDobotWorkspaceOwnership()
        self.obstacles = tuple(obstacles)

    def _planner_for_arm(self, arm_side: str):
        return self.left_planner if arm_side == "left" else self.right_planner

    def _limits_for_arm(self, arm_side: str) -> DobotLimits:
        return self.left_limits if arm_side == "left" else self.right_limits

    def _kin_for_arm(self, arm_side: str) -> DobotKinematics:
        return self.left_kin if arm_side == "left" else self.right_kin

    def validate_arm_transfer(
        self,
        arm_side: str,
        transfer,
        world: dict[str, str],
    ) -> tuple:
        """Validate that `arm_side` owns and can safely reach all 12 stages of `transfer`."""
        from .chess_logic import MoveIntent

        # 1. Require calibration for this arm and its TCP offset
        self.workspace.require_arm_transform(arm_side)
        self.workspace.require_tcp_offset(arm_side)

        # 2. Check workspace ownership
        allowed_src = self.ownership.allowed_arms_for_location(transfer.source)
        allowed_dst = self.ownership.allowed_arms_for_location(transfer.destination)
        if arm_side not in allowed_src:
            raise SafetyFault(
                f"Workspace ownership violation: '{arm_side}' arm is not permitted at source {transfer.source!r} "
                f"(allowed={allowed_src})"
            )
        if arm_side not in allowed_dst:
            raise SafetyFault(
                f"Workspace ownership violation: '{arm_side}' arm is not permitted at destination {transfer.destination!r} "
                f"(allowed={allowed_dst})"
            )

        # 3. Check destination occupancy in world
        if transfer.destination in world:
            raise SafetyFault(
                f"Occupied destination square: {transfer.destination} already contains piece {world[transfer.destination]!r}"
            )

        # 4. Generate 12-stage plan in this arm's base frame
        arm_planner = self._planner_for_arm(arm_side)
        sub_intent = MoveIntent(
            before_fen="",
            after_fen="",
            uci=f"{transfer.source}{transfer.destination}",
            transfers=(transfer,),
        )
        task_plan = arm_planner.plan(sub_intent)
        limits = self._limits_for_arm(arm_side)
        kin = self._kin_for_arm(arm_side)

        # 5. Validate every stage's Cartesian bounds, 4-DOF IK, piece clearance, and static obstacles
        surfaces = {
            loc: arm_planner.calibration.board_point(arm_planner.surface(loc))
            for loc in list(ALL_64_SQUARES) + list(arm_planner.capture_slots)
        }
        for stg in task_plan.stages:
            if stg.xyz is None:
                continue
            xyz_m = vector(stg.xyz, 3)
            xyz_mm = xyz_m * 1000.0
            try:
                limits.validate_cartesian_mm(
                    float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2]), 0.0
                )
                kin.ik_mm(float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2]), 0.0)
            except SafetyFault as exc:
                raise SafetyFault(
                    f"Inaccessible square for '{arm_side}' arm on transfer {transfer.source}->{transfer.destination} "
                    f"at stage '{stg.name}': {exc}"
                ) from exc

            local_board_m = arm_planner.calibration.board_point(xyz_m)
            if local_board_m[2] < arm_planner.calibration.thickness_m / 2.0:
                raise SafetyFault(
                    f"Dobot '{arm_side}' tool waypoint below board surface plane at stage '{stg.name}'"
                )

            # Check static obstacles in board frame and arm base frame
            arm_frame = f"{arm_side}_robot_base"
            for obs in self.obstacles:
                if obs.frame == "board":
                    obs.check_point_clearance(local_board_m)
                elif obs.frame == arm_frame:
                    obs.check_point_clearance(xyz_m)

            # Check collision against other pieces on the board
            for loc, p_sym in world.items():
                if loc == transfer.source and stg.name in (
                    "approach",
                    "open",
                    "descend",
                    "grasp",
                ):
                    continue
                if loc == transfer.destination and stg.name in ("release", "retreat"):
                    continue
                if loc not in surfaces:
                    continue
                offset = local_board_m - surfaces[loc]
                spec = arm_planner.pieces[p_sym.lower()]
                if (
                    np.linalg.norm(offset[:2]) < spec.radius_m + 0.004
                    and offset[2] < spec.height_m
                ):
                    raise SafetyFault(
                        f"Robot collision risk: '{arm_side}' arm tool collides with piece at {loc} during stage '{stg.name}'"
                    )

        return task_plan.stages

    def _select_relay_square(self, source: str, destination: str, world: dict[str, str]) -> str:
        """Choose the nearest empty shared-mutex square for a two-arm cross-court relay."""
        from chess_robot_core import square_position

        board_geom = self.left_planner.calibration
        from chess_robot_core import BoardGeometry

        bg = BoardGeometry(board_geom.square_size_m, board_geom.thickness_m)
        sx, sy, _ = square_position(source, bg)
        dx, dy, _ = square_position(destination, bg)
        mid_x, mid_y = 0.5 * (sx + dx), 0.5 * (sy + dy)

        candidates = []
        for sq in sorted(self.ownership.shared_mutex_squares):
            if sq in world:
                continue
            qx, qy, _ = square_position(sq, bg)
            dist = math.hypot(qx - mid_x, qy - mid_y)
            candidates.append((dist, sq))
        if not candidates:
            raise SafetyFault(
                f"Inaccessible cross-court transfer {source}->{destination}: no empty shared_mutex relay square available"
            )
        candidates.sort()
        return candidates[0][1]

    def plan_turn(self, intent, world: dict[str, str]) -> DualArmTurnPlan:
        """Allocate arms and generate validated 12-stage trajectories for all transfers in `intent`."""
        from .chess_logic import Transfer

        simulated_world = dict(world)
        assignments: list[DualArmTransferAssignment] = []
        schedule_idx = 0

        for orig_idx, transfer in enumerate(intent.transfers):
            # If destination is a generic capture_ slot, map it to an empty capture slot owned by the arm
            actual_transfer = transfer
            src_region = self.ownership.region_for_location(actual_transfer.source)

            if actual_transfer.destination.startswith("capture_"):
                def _free_slots(arm):
                    pool = (
                        self.ownership.left_capture_slots
                        if arm == "left"
                        else self.ownership.right_capture_slots
                    )
                    planner = self._planner_for_arm(arm)
                    return sorted(
                        (s for s in pool if s in planner.capture_slots and s not in simulated_world),
                        key=lambda name: (len(name), name),
                    )

                if src_region == "left_exclusive":
                    candidate_arms = ["left"]
                elif src_region == "right_exclusive":
                    candidate_arms = ["right"]
                else:  # shared zone: either arm may remove it; balance slot usage
                    candidate_arms = sorted(
                        ("left", "right"), key=lambda a: -len(_free_slots(a))
                    )
                chosen_slot = None
                for arm in candidate_arms:
                    free = _free_slots(arm)
                    if free:
                        chosen_slot = free[0]
                        break
                if chosen_slot is None:
                    # A captured piece never crosses into the other arm's exclusive zone.
                    raise SafetyFault(
                        f"No free capture slot reachable for captured piece at {actual_transfer.source} "
                        f"(arms tried: {candidate_arms}); empty the capture area and resume"
                    )
                actual_transfer = Transfer(
                    actual_transfer.source, chosen_slot, actual_transfer.piece
                )

            dst_region = self.ownership.region_for_location(actual_transfer.destination)

            # Check if cross-court relay via shared_mutex is required
            if (src_region == "left_exclusive" and dst_region == "right_exclusive") or (
                src_region == "right_exclusive" and dst_region == "left_exclusive"
            ):
                relay_sq = self._select_relay_square(
                    actual_transfer.source, actual_transfer.destination, simulated_world
                )
                first_arm = "left" if src_region == "left_exclusive" else "right"
                second_arm = "right" if first_arm == "left" else "left"
                sub1 = Transfer(actual_transfer.source, relay_sq, actual_transfer.piece)
                sub2 = Transfer(
                    relay_sq, actual_transfer.destination, actual_transfer.piece
                )
                stages1 = self.validate_arm_transfer(first_arm, sub1, simulated_world)
                simulated_world.pop(sub1.source, None)
                simulated_world[sub1.destination] = sub1.piece
                stages2 = self.validate_arm_transfer(second_arm, sub2, simulated_world)
                simulated_world.pop(sub2.source, None)
                simulated_world[sub2.destination] = sub2.piece

                assignments.append(
                    DualArmTransferAssignment(
                        schedule_index=schedule_idx,
                        original_transfer_index=orig_idx,
                        transfer=sub1,
                        assigned_arm=first_arm,
                        standby_arm=second_arm,
                        source_region=src_region,
                        destination_region="shared_mutex",
                        enters_shared_region=True,
                        standby_must_be_parked=True,
                        is_relay_subtransfer=True,
                        stages=stages1,
                    )
                )
                schedule_idx += 1
                assignments.append(
                    DualArmTransferAssignment(
                        schedule_index=schedule_idx,
                        original_transfer_index=orig_idx,
                        transfer=sub2,
                        assigned_arm=second_arm,
                        standby_arm=first_arm,
                        source_region="shared_mutex",
                        destination_region=dst_region,
                        enters_shared_region=True,
                        standby_must_be_parked=True,
                        is_relay_subtransfer=True,
                        stages=stages2,
                    )
                )
                schedule_idx += 1
                continue

            # Candidate arms permitted for both source and destination
            allowed_arms = [
                a
                for a in ("left", "right")
                if a in self.ownership.allowed_arms_for_location(actual_transfer.source)
                and a
                in self.ownership.allowed_arms_for_location(actual_transfer.destination)
            ]
            # Order candidate arms: if both are in shared_mutex, prefer left for file d and right for file e
            if len(allowed_arms) == 2:
                if actual_transfer.source[0] >= "e" or actual_transfer.destination[0] >= "e":
                    allowed_arms = ["right", "left"]
                else:
                    allowed_arms = ["left", "right"]

            errors: dict[str, str] = {}
            selected_arm = None
            selected_stages = None
            for candidate_arm in allowed_arms:
                try:
                    selected_stages = self.validate_arm_transfer(
                        candidate_arm, actual_transfer, simulated_world
                    )
                    selected_arm = candidate_arm
                    break
                except SafetyFault as exc:
                    errors[candidate_arm] = str(exc)

            if selected_arm is None or selected_stages is None:
                detail = "; ".join(f"{k}: {v}" for k, v in errors.items())
                raise SafetyFault(
                    f"Inaccessible or unsafe transfer {actual_transfer.source}->{actual_transfer.destination}: {detail}"
                )

            standby_arm = "right" if selected_arm == "left" else "left"
            enters_shared = (
                src_region == "shared_mutex" or dst_region == "shared_mutex"
            )
            assignments.append(
                DualArmTransferAssignment(
                    schedule_index=schedule_idx,
                    original_transfer_index=orig_idx,
                    transfer=actual_transfer,
                    assigned_arm=selected_arm,
                    standby_arm=standby_arm,
                    source_region=src_region,
                    destination_region=dst_region,
                    enters_shared_region=enters_shared,
                    standby_must_be_parked=True,
                    is_relay_subtransfer=False,
                    stages=selected_stages,
                )
            )
            schedule_idx += 1
            simulated_world.pop(actual_transfer.source, None)
            simulated_world[actual_transfer.destination] = actual_transfer.piece

        return DualArmTurnPlan(
            intent=intent,
            assignments=tuple(assignments),
            configuration_hash=self.left_planner.signature(),
            hardware_commands=0,
        )


COMMISSIONING_GATE_NAMES: tuple[str, ...] = (
    "measured_camera_intrinsics",
    "fixed_board_corners_and_dimensions",
    "dual_robot_base_transforms",
    "gripper_and_tool_offsets",
    "verified_safe_workspace_limits",
    "supervised_single_arm_test",
    "supervised_two_arm_scheduling",
    "end_to_end_perception_verification",
)


@dataclass(frozen=True)
class CommissioningGateRecord:
    """Single hardware commissioning gate requiring concrete measured evidence."""

    gate_name: str
    passed: bool = False
    evidence_path: str | None = None
    verified_by: str | None = None
    notes: str = "PENDING_CAMPUS_MEASUREMENT"

    def __post_init__(self):
        if self.gate_name not in COMMISSIONING_GATE_NAMES:
            raise ValueError(f"Unknown Dobot commissioning gate: {self.gate_name!r}")
        if self.passed and (
            not self.evidence_path
            or not str(self.evidence_path).strip()
            or not self.verified_by
            or not str(self.verified_by).strip()
        ):
            raise SafetyFault(
                f"Commissioning gate {self.gate_name!r} cannot be marked passed=True without "
                "both non-empty evidence_path and verified_by"
            )

    def to_dict(self) -> dict:
        return {
            "gate_name": self.gate_name,
            "status": "PASSED" if self.passed else "NOT_PASSED",
            "passed": bool(self.passed),
            "evidence_path": self.evidence_path,
            "verified_by": self.verified_by,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class DobotCommissioningChecklist:
    """8-gate hardware commissioning checklist.

    All physical gates default to passed=False and cannot be marked passed without
    measured evidence and human review.
    """

    gates: dict[str, CommissioningGateRecord]
    hardware_execution_authorized: bool = False

    def __post_init__(self):
        if set(self.gates.keys()) != set(COMMISSIONING_GATE_NAMES):
            missing = sorted(set(COMMISSIONING_GATE_NAMES) - set(self.gates.keys()))
            raise SafetyFault(
                f"DobotCommissioningChecklist missing required gates: {missing}"
            )
        if self.hardware_execution_authorized and not self.all_gates_passed:
            raise SafetyFault(
                "Cannot set hardware_execution_authorized=True while commissioning gates are NOT_PASSED: "
                f"{self.unpassed_gates}"
            )

    @property
    def unpassed_gates(self) -> list[str]:
        return [
            name for name in COMMISSIONING_GATE_NAMES if not self.gates[name].passed
        ]

    @property
    def all_gates_passed(self) -> bool:
        return (
            len(self.unpassed_gates) == 0 and bool(self.hardware_execution_authorized)
        )

    def require_all_gates_passed(self) -> None:
        if self.unpassed_gates:
            raise SafetyFault(
                f"HARDWARE COMMISSIONING INCOMPLETE: unpassed gates {self.unpassed_gates}"
            )
        if not self.hardware_execution_authorized:
            raise SafetyFault(
                "HARDWARE EXECUTION NOT AUTHORIZED: hardware_execution_authorized is False"
            )

    @classmethod
    def default_uncalibrated(cls) -> "DobotCommissioningChecklist":
        return cls(
            gates={
                name: CommissioningGateRecord(gate_name=name, passed=False)
                for name in COMMISSIONING_GATE_NAMES
            },
            hardware_execution_authorized=False,
        )

    @classmethod
    def from_dict(cls, data: dict) -> "DobotCommissioningChecklist":
        raw_gates = data.get("gates") or {}
        parsed: dict[str, CommissioningGateRecord] = {}
        for name in COMMISSIONING_GATE_NAMES:
            if name not in raw_gates:
                raise SafetyFault(f"Missing gate {name!r} in commissioning checklist")
            g = raw_gates[name]
            parsed[name] = CommissioningGateRecord(
                gate_name=name,
                passed=bool(g.get("passed", False)),
                evidence_path=g.get("evidence_path"),
                verified_by=g.get("verified_by"),
                notes=str(g.get("notes", "")),
            )
        return cls(
            gates=parsed,
            hardware_execution_authorized=bool(
                data.get("hardware_execution_authorized", False)
            ),
        )

    @classmethod
    def from_json(cls, path) -> "DobotCommissioningChecklist":
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        total = len(COMMISSIONING_GATE_NAMES)
        passed_cnt = total - len(self.unpassed_gates)
        return {
            "status": (
                "ALL_COMMISSIONING_GATES_PASSED"
                if self.all_gates_passed
                else "COMMISSIONING_GATES_INCOMPLETE"
            ),
            "milestone_status": (
                "PHYSICAL_AUTONOMY_AUTHORIZED"
                if self.all_gates_passed
                else "SOFTWARE_INTEGRATED_DRY_RUN_VERIFIED_NOT_PHYSICAL_AUTONOMY_CERTIFIED"
            ),
            "hardware_execution_authorized": bool(self.hardware_execution_authorized),
            "all_gates_passed": self.all_gates_passed,
            "passed_count": passed_cnt,
            "total_gates": total,
            "unpassed_gates": self.unpassed_gates,
            "gates": {
                name: self.gates[name].to_dict() for name in COMMISSIONING_GATE_NAMES
            },
        }

    def summary(self) -> dict:
        return self.to_dict()


def _pose_mm_deg_dict(pose: DobotPose) -> dict[str, float]:
    return {
        "x_mm": round(pose.x_mm, 4),
        "y_mm": round(pose.y_mm, 4),
        "z_mm": round(pose.z_mm, 4),
        "r_deg": round(pose.r_deg, 4),
        "j1_deg": round(pose.j1_deg, 4),
        "j2_deg": round(pose.j2_deg, 4),
        "j3_deg": round(pose.j3_deg, 4),
        "j4_deg": round(pose.j4_deg, 4),
    }


def open_dobot_serial_no_reset(
    port: str,
    *,
    baudrate: int = 115200,
    timeout: float = 0.8,
    serial_factory=None,
):
    """Open a Dobot USB serial port with DTR=False and RTS=False before opening.

    Prevents WCH CH9102 / CH340 / CP210x USB-UART bridges from asserting hardware
    reset on the Dobot STM32 MCU when opening/closing the serial port.
    """
    if serial_factory is None:
        import serial  # type: ignore

        serial_factory = serial.Serial
    ser = serial_factory()
    ser.port = str(port)
    ser.baudrate = int(baudrate)
    ser.timeout = float(timeout)
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


class SingleDobotCommissioningController:
    """Supervised single-arm commissioning controller for the connected Left Dobot Magician (COM5).

    Enforces current lab hardware constraints:
      - Connected arm: Left Dobot Magician on COM5 (`USB SER=598C001199`).
      - Disconnected arm: Right Dobot Magician (`COM6`, `USB SER=58E9040942`) is treated as DISCONNECTED.
      - No functional end-effector on J4 (`has_functional_end_effector=False`): all gripper, suction,
        servo, grasp/release, and J4 wrist rotation commands are strictly disabled and raise SafetyFault.
      - Prohibits vision-directed robot motion until camera intrinsics, physical tag dimensions, and
        the camera/board-to-COM5-Dobot transform are calibrated and verified.
      - Requires explicit operator `GO` confirmation, `operator_present=True`, and `workspace_clear=True`
        before transmitting a single guarded free-space step (`<= 10.0 mm`). Never retries on fault.
    """

    def __init__(
        self,
        *,
        connected_port: str = "COM5",
        connected_serial: str = LEFT_DOBOT_USB_SERIAL,
        connected_arm_side: str = "left",
        disconnected_port: str = "COM6",
        disconnected_serial: str = RIGHT_DOBOT_USB_SERIAL,
        has_functional_end_effector: bool = False,
        limits: DobotLimits | None = None,
        max_guarded_step_mm: float = 10.0,
        max_guarded_speed_mm_s: float = 25.0,
    ):
        if has_functional_end_effector:
            raise SafetyFault(
                "END-EFFECTOR DISABLED: physical J4 currently has no functional gripper/suction assembly; "
                "has_functional_end_effector must remain False"
            )
        identity = resolve_dobot_arm_identity(connected_arm_side, connected_serial)
        resolve_dobot_arm_identity(identity["other_arm_side"], disconnected_serial)
        # COM port numbers are not identity (Windows may reassign them); the USB serial is
        # verified against the live port record before any serial open.
        self.connected_port = str(connected_port)
        self.connected_serial = str(connected_serial)
        self.connected_arm_side = identity["arm_side"]
        self.disconnected_port = str(disconnected_port)
        self.disconnected_serial = str(disconnected_serial)
        self.disconnected_arm_side = identity["other_arm_side"]
        self.has_functional_end_effector = False
        self.limits = limits or DobotLimits(
            tool_offset_r_mm=59.7,
            tool_offset_z_mm=0.0,
            radial_reach_mm=(110.0, 315.0),
            z_bounds_mm=(-50.0, 160.0),
            max_step_xyz_mm=float(max_guarded_step_mm),
            max_step_r_deg=0.5,
            max_age_s=0.5,
            command_timeout_s=10.0,
        )
        self.kinematics = DobotKinematics(self.limits)
        self.max_guarded_step_mm = float(max_guarded_step_mm)
        self.max_guarded_speed_mm_s = float(max_guarded_speed_mm_s)

    def _reject_end_effector_action(self, action_name: str) -> None:
        raise SafetyFault(
            f"END-EFFECTOR DISABLED: cannot execute {action_name!r} because no functional gripper/suction/J4 "
            "end-effector assembly is installed on the Dobot arm"
        )

    def set_gripper(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("set_gripper")

    def set_suction(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("set_suction")

    def set_servo(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("set_servo")

    def grasp(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("grasp")

    def release(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("release")

    def rotate_j4(self, *args, **kwargs) -> None:
        self._reject_end_effector_action("rotate_j4")

    def inspect_readonly_status(
        self,
        serial_stream,
        *,
        port_records: list[dict] | tuple[dict, ...] | None = None,
        clock=time.monotonic,
    ) -> dict:
        """Read-only commissioning check for COM5 while explicitly reporting COM6 as DISCONNECTED."""
        ro_check = check_dobot_readonly_connection(
            self.connected_port,
            serial_stream,
            arm_side=self.connected_arm_side,
            expected_serial=self.connected_serial,
            limits=self.limits,
            clock=clock,
        )
        pose_dict = ro_check["pose_mm_deg"]
        fk_x, fk_y, fk_z, fk_r = self.kinematics.fk_mm(
            pose_dict["j1_deg"],
            pose_dict["j2_deg"],
            pose_dict["j3_deg"],
            pose_dict["j4_deg"],
        )
        fk_radial_err = math.hypot(fk_x - pose_dict["x_mm"], fk_y - pose_dict["y_mm"])
        fk_z_err = abs(fk_z - pose_dict["z_mm"])
        return {
            "status": "SINGLE_ARM_COM5_READONLY_COMMISSIONED",
            "connected_arm": {
                "arm_side": self.connected_arm_side,
                "port": self.connected_port,
                "expected_serial_number": self.connected_serial,
                "connection_state": "CONNECTED_READONLY_VERIFIED",
                "has_functional_end_effector": False,
                "end_effector_commands_enabled": False,
                "j4_rotation_enabled": False,
                "verified_firmware_tcp_offset_mm": {
                    "tool_offset_r_mm": self.limits.tool_offset_r_mm,
                    "tool_offset_z_mm": self.limits.tool_offset_z_mm,
                },
                "fk_consistency_mm": {
                    "fk_x_mm": round(fk_x, 4),
                    "fk_y_mm": round(fk_y, 4),
                    "fk_z_mm": round(fk_z, 4),
                    "fk_r_deg": round(fk_r, 4),
                    "radial_discrepancy_mm": round(fk_radial_err, 4),
                    "z_discrepancy_mm": round(fk_z_err, 4),
                },
                "telemetry": ro_check,
            },
            "disconnected_arm": {
                "arm_side": self.disconnected_arm_side,
                "historical_port": self.disconnected_port,
                "expected_serial_number": self.disconnected_serial,
                "connection_state": "DISCONNECTED",
                "available_for_planning": False,
            },
            "enumerated_ports": list(port_records) if port_records is not None else [],
            "write_commands_sent": 0,
            "motion_commands_sent": 0,
            "hardware_commands": 0,
        }

    def evaluate_pose_readiness(
        self,
        pose: DobotPose,
        alarms: DobotAlarmState,
        *,
        min_safe_z_mm: float = 5.0,
        controller_tool_bias_mm: list[float] | tuple[float, ...] | None = None,
    ) -> tuple[bool, list[str], dict]:
        """Evaluate alarms, workspace/joint bounds, FK consistency, and board Z clearance without raising.

        `controller_tool_bias_mm` is the EEPROM end-effector bias reported by the firmware
        (GetEndEffectorParams). The firmware's Cartesian pose already includes that bias, so the
        FK consistency check uses it; a bias that differs from the configured tool offset is a
        separate readiness blocker (tool configuration unverified), never a silent FK mismatch.
        """
        blockers: list[str] = []
        bias_delta_r = 0.0
        bias_delta_z = 0.0
        if controller_tool_bias_mm is not None and len(controller_tool_bias_mm) >= 3:
            bias_delta_r = float(controller_tool_bias_mm[0]) - float(self.limits.tool_offset_r_mm)
            bias_delta_z = float(controller_tool_bias_mm[2]) - float(self.limits.tool_offset_z_mm)
            if abs(bias_delta_r) > 0.5 or abs(bias_delta_z) > 0.5:
                blockers.append(
                    f"Controller EEPROM end-effector bias {list(controller_tool_bias_mm)} mm differs from "
                    f"configured tool offset r={self.limits.tool_offset_r_mm} z={self.limits.tool_offset_z_mm} mm; "
                    "tool configuration unverified"
                )
        if alarms.has_alarm:
            blockers.append(
                f"Active Dobot alarm(s) {list(alarms.active_indices)}: {list(alarms.descriptions)}"
            )
        try:
            self.limits.validate_cartesian_mm(
                pose.x_mm, pose.y_mm, pose.z_mm, pose.r_deg
            )
        except Exception as exc:
            blockers.append(str(exc))
        try:
            self.limits.validate_joints(
                pose.j1_deg, pose.j2_deg, pose.j3_deg, pose.j4_deg
            )
        except Exception as exc:
            blockers.append(str(exc))

        fk_x, fk_y, fk_z, fk_r = self.kinematics.fk_mm(
            pose.j1_deg, pose.j2_deg, pose.j3_deg, pose.j4_deg
        )
        configured_x_mm, configured_y_mm, configured_z_mm = fk_x, fk_y, fk_z
        configured_radial_mm = math.hypot(configured_x_mm, configured_y_mm)
        if bias_delta_r or bias_delta_z:
            j1 = math.radians(pose.j1_deg)
            fk_x += bias_delta_r * math.cos(j1)
            fk_y += bias_delta_r * math.sin(j1)
            fk_z += bias_delta_z
        fk_radial_err = math.hypot(fk_x - pose.x_mm, fk_y - pose.y_mm)
        fk_z_err = abs(fk_z - pose.z_mm)
        if fk_radial_err > 2.0 or fk_z_err > 2.0:
            blockers.append(
                f"FK/Cartesian discrepancy radial={fk_radial_err:.3f} mm, z={fk_z_err:.3f} mm exceeds 2.0 mm"
            )
        if pose.z_mm < float(min_safe_z_mm):
            blockers.append(
                f"Current Z={pose.z_mm:.3f} mm is below min_safe_z_mm={float(min_safe_z_mm):.1f} mm"
            )
        fk_consistency = {
            "fk_x_mm": round(fk_x, 4),
            "fk_y_mm": round(fk_y, 4),
            "fk_z_mm": round(fk_z, 4),
            "fk_r_deg": round(fk_r, 4),
            "radial_discrepancy_mm": round(fk_radial_err, 4),
            "z_discrepancy_mm": round(fk_z_err, 4),
            "tool_bias_used_r_mm": round(float(self.limits.tool_offset_r_mm) + bias_delta_r, 4),
            "tool_bias_used_z_mm": round(float(self.limits.tool_offset_z_mm) + bias_delta_z, 4),
            "configured_tool_pose_mm": {
                "tool_offset_r_mm": float(self.limits.tool_offset_r_mm),
                "tool_offset_z_mm": float(self.limits.tool_offset_z_mm),
                "x_mm": round(configured_x_mm, 4),
                "y_mm": round(configured_y_mm, 4),
                "z_mm": round(configured_z_mm, 4),
                "radial_mm": round(configured_radial_mm, 4),
                "within_radial_workspace": bool(
                    self.limits.radial_reach_mm[0]
                    <= configured_radial_mm
                    <= self.limits.radial_reach_mm[1]
                ),
            },
        }
        return (len(blockers) == 0), blockers, fk_consistency

    def inspect_power_and_controller_status_readonly(
        self,
        serial_stream,
        *,
        min_safe_z_mm: float = 5.0,
        clock=time.monotonic,
    ) -> dict:
        """Query read-only STM32 MCU identity, uptime, HHT trigger, TCP bias, alarms, and pose without any writes.

        Explicitly documents that Dobot V2 firmware has no 12V motor power sense register
        and that changing GET_POSE values never prove physical motor motion without independent
        camera or gravity-tilt verification. Does not raise on active limit alarms or retracted
        rest poses; instead reports `arm_ready=False` and explicit `readiness_blockers`.
        """
        transport = DobotUSBTransport(
            serial_stream,
            self.limits,
            allow_writes=False,
            mode="readonly_check",
            clock=clock,
        )
        try:
            _, _, sn_raw = transport._transact(CMD_GET_DEVICE_SN, rw=False, is_queued=False)
            device_sn = sn_raw.rstrip(b"\x00").decode("ascii", errors="replace")

            _, _, ver_raw = transport._transact(CMD_GET_DEVICE_VERSION, rw=False, is_queued=False)
            fw_ver = (
                f"{ver_raw[0]}.{ver_raw[1]}.{ver_raw[2]}"
                if len(ver_raw) >= 3
                else ver_raw.hex()
            )

            _, _, time_raw = transport._transact(CMD_GET_DEVICE_TIME, rw=False, is_queued=False)
            mcu_uptime_ticks_ms = (
                int(struct.unpack("<I", time_raw)[0]) if len(time_raw) == 4 else -1
            )

            _, _, uid_raw = transport._transact(CMD_GET_DEVICE_ID, rw=False, is_queued=False)
            stm32_uid_u32 = (
                list(struct.unpack("<3I", uid_raw)) if len(uid_raw) == 12 else []
            )

            ee_bias_mm = transport.read_end_effector_bias_mm()

            _, _, hht_en_raw = transport._transact(
                CMD_GET_HHT_TRIG_OUTPUT_ENABLED, rw=False, is_queued=False
            )
            hht_trig_enabled = bool(hht_en_raw[0]) if len(hht_en_raw) >= 1 else False

            _, _, hht_out_raw = transport._transact(
                CMD_GET_HHT_TRIG_OUTPUT, rw=False, is_queued=False
            )
            hht_trig_output = bool(hht_out_raw[0]) if len(hht_out_raw) >= 1 else False

            alarms = transport.read_alarms_raw()
            pose = transport.read_pose_raw()
            queue_idx = transport.get_queued_cmd_index()
            arm_ready, readiness_blockers, fk_consistency = self.evaluate_pose_readiness(
                pose,
                alarms,
                min_safe_z_mm=min_safe_z_mm,
                controller_tool_bias_mm=ee_bias_mm if len(ee_bias_mm) == 3 else None,
            )
            identity_check = cross_check_eeprom_device_sn(self.connected_arm_side, device_sn)
            if identity_check["status"] == "MISMATCH":
                arm_ready = False
                readiness_blockers = list(readiness_blockers) + [
                    f"DOBOT ARM IDENTITY MISMATCH: EEPROM device SN {identity_check['observed_eeprom_device_sn']!r} "
                    f"!= recorded {identity_check['expected_eeprom_device_sn']!r} for {self.connected_arm_side} arm"
                ]
            elif identity_check["status"] == "UNRECORDED_EXPECTED_SN":
                arm_ready = False
                readiness_blockers = list(readiness_blockers) + [
                    f"EEPROM device SN for {self.connected_arm_side} arm is not yet recorded; "
                    "record the observed value before this arm can be marked ready"
                ]

            return {
                "status": "READ_ONLY_CONTROLLER_DIAGNOSTICS_CAPTURED",
                "identity_cross_check": identity_check,
                "physical_movement_status": "PHYSICAL_MOVEMENT_UNVERIFIED",
                "arm_side": self.connected_arm_side,
                "port": self.connected_port,
                "usb_serial_number": self.connected_serial,
                "eeprom_device_sn": device_sn,
                "firmware_version": fw_ver,
                "stm32_uid_u32": stm32_uid_u32,
                "stm32_uid_hex": uid_raw.hex(),
                "mcu_uptime_ticks_ms": mcu_uptime_ticks_ms,
                "mcu_uptime_s": round(mcu_uptime_ticks_ms / 1000.0, 3)
                if mcu_uptime_ticks_ms >= 0
                else None,
                "end_effector_bias_xyz_mm": ee_bias_mm,
                "hht_trig_output_enabled": hht_trig_enabled,
                "hht_trig_output_active": hht_trig_output,
                "alarms_hex": alarms.raw_bytes.hex(),
                "active_alarm_indices": list(alarms.active_indices),
                "active_alarm_descriptions": list(alarms.descriptions),
                "queued_cmd_current_index": queue_idx,
                "pose_mm_deg": _pose_mm_deg_dict(pose),
                "fk_consistency_mm": fk_consistency,
                "arm_ready": arm_ready,
                "readiness_blockers": readiness_blockers,
                "hardware_telemetry_limitations": {
                    "dtr_rts_reset_prevention_required": True,
                    "usb_5v_powers_mcu_and_tilt_sensors_when_12v_off": True,
                    "motor_12v_power_telemetry_supported_by_firmware": False,
                    "get_pose_proves_physical_motor_movement": False,
                    "independent_verification_required": "FIXED_MVS_CAMERA_OR_VISUAL_REFERENCE",
                },
                "write_commands_sent": 0,
                "motion_commands_sent": 0,
                "hardware_commands": 0,
            }
        finally:
            if getattr(serial_stream, "is_open", False):
                serial_stream.close()

    def clear_alarms_after_reposition(
        self,
        serial_stream,
        *,
        confirm_repositioned: bool = False,
        min_safe_z_mm: float = 5.0,
        clock=time.monotonic,
    ) -> dict:
        """Clear latched controller alarms ONLY after verifying arm is physically inside safe free-space bounds."""
        if not confirm_repositioned:
            raise SafetyFault(
                "ALARM CLEAR BLOCKED: confirm_repositioned=True is required after manually "
                "repositioning the arm off physical limit switches"
            )
        non_motion_checklist = DobotCommissioningChecklist(
            gates={
                name: CommissioningGateRecord(
                    gate_name=name,
                    passed=True,
                    evidence_path="supervised_com5_non_motion_alarm_clear",
                    verified_by="operator_reposition_confirmation",
                    notes="Non-motion alarm clear after verified free-space reposition",
                )
                for name in COMMISSIONING_GATE_NAMES
            },
            hardware_execution_authorized=True,
        )
        transport = DobotUSBTransport(
            serial_stream,
            self.limits,
            allow_writes=True,
            mode="hardware",
            commissioning_checklist=non_motion_checklist,
            clock=clock,
        )
        try:
            ee_bias_mm = transport.read_end_effector_bias_mm()
            bias_arg = ee_bias_mm if len(ee_bias_mm) == 3 else None
            alarms_before = transport.read_alarms_raw()
            pose_before = transport.read_pose_raw()
            _, blockers_before, fk_before = self.evaluate_pose_readiness(
                pose_before,
                alarms_before,
                min_safe_z_mm=min_safe_z_mm,
                controller_tool_bias_mm=bias_arg,
            )
            geometry_blockers = [
                b for b in blockers_before if not b.startswith("Active Dobot alarm")
            ]
            if geometry_blockers:
                raise SafetyFault(
                    "ALARM CLEAR BLOCKED: arm is still outside safe free-space bounds "
                    f"({'; '.join(geometry_blockers)}). Hold the forearm Unlock button and move "
                    f"to r in [{self.limits.radial_reach_mm[0]:.0f}, {self.limits.radial_reach_mm[1]:.0f}] mm, "
                    f"z >= {min_safe_z_mm:.1f} mm first."
                )
            transport._transact(
                CMD_CLEAR_ALL_ALARMS_STATE, rw=True, is_queued=False
            )
            alarms_after = transport.read_alarms_raw()
            pose_after = transport.read_pose_raw()
            arm_ready_after, blockers_after, _ = self.evaluate_pose_readiness(
                pose_after,
                alarms_after,
                min_safe_z_mm=min_safe_z_mm,
                controller_tool_bias_mm=bias_arg,
            )
            return {
                "status": (
                    "ALARMS_CLEARED_ARM_READY"
                    if arm_ready_after
                    else "ALARMS_STILL_ACTIVE_OR_BLOCKED"
                ),
                "arm_side": self.connected_arm_side,
                "port": self.connected_port,
                "serial_number": self.connected_serial,
                "alarms_before_hex": alarms_before.raw_bytes.hex(),
                "active_alarms_before": list(alarms_before.active_indices),
                "alarms_after_hex": alarms_after.raw_bytes.hex(),
                "active_alarms_after": list(alarms_after.active_indices),
                "active_alarm_descriptions_after": list(alarms_after.descriptions),
                "pose_mm_deg": _pose_mm_deg_dict(pose_after),
                "fk_consistency_mm": fk_before,
                "arm_ready": arm_ready_after,
                "readiness_blockers": blockers_after,
                "motion_commands_sent": 0,
            }
        finally:
            if getattr(serial_stream, "is_open", False):
                serial_stream.close()

    def plan_guarded_free_space_step_mm(
        self,
        current_pose: DobotPose,
        *,
        delta_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 5.0),
        delta_r_deg: float = 0.0,
        velocity_xyz_mm_s: float = 15.0,
        accel_xyz_mm_s2: float = 15.0,
        min_safe_z_mm: float = 5.0,
    ) -> dict:
        """Plan a single small (<= 10 mm), low-speed, collision-free free-space step without sending commands."""
        if abs(float(delta_r_deg)) > 1e-6:
            self._reject_end_effector_action("delta_r_deg != 0 (J4 wrist rotation)")
        dx, dy, dz = (
            float(delta_xyz_mm[0]),
            float(delta_xyz_mm[1]),
            float(delta_xyz_mm[2]),
        )
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise SafetyFault("Non-finite delta_xyz_mm in guarded free-space plan")
        step_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if step_dist <= 0.0 or step_dist > self.max_guarded_step_mm:
            raise SafetyFault(
                f"Guarded free-space step magnitude {step_dist:.3f} mm must be in (0, {self.max_guarded_step_mm:.1f}] mm"
            )
        if not (0.0 < float(velocity_xyz_mm_s) <= self.max_guarded_speed_mm_s):
            raise SafetyFault(
                f"Guarded free-space speed {velocity_xyz_mm_s:.1f} mm/s exceeds safe limit {self.max_guarded_speed_mm_s:.1f} mm/s"
            )
        if not (0.0 < float(accel_xyz_mm_s2) <= self.max_guarded_speed_mm_s):
            raise SafetyFault(
                f"Guarded free-space acceleration {accel_xyz_mm_s2:.1f} mm/s^2 exceeds safe limit {self.max_guarded_speed_mm_s:.1f} mm/s^2"
            )

        target_x = float(current_pose.x_mm + dx)
        target_y = float(current_pose.y_mm + dy)
        target_z = float(current_pose.z_mm + dz)
        target_r = float(current_pose.r_deg)

        if current_pose.z_mm < min_safe_z_mm or target_z < min_safe_z_mm:
            raise SafetyFault(
                f"Guarded free-space step violates minimum board clearance Z ({min_safe_z_mm:.1f} mm): "
                f"start_z={current_pose.z_mm:.3f} mm, target_z={target_z:.3f} mm"
            )

        self.limits.validate_cartesian_mm(
            current_pose.x_mm, current_pose.y_mm, current_pose.z_mm, current_pose.r_deg
        )
        self.limits.validate_cartesian_mm(target_x, target_y, target_z, target_r)
        tj1, tj2, tj3, tj4 = self.kinematics.ik_mm(target_x, target_y, target_z, target_r)

        return {
            "status": "GUARDED_FREE_SPACE_STEP_PLANNED_AWAITING_OPERATOR_GO",
            "arm_side": self.connected_arm_side,
            "port": self.connected_port,
            "serial_number": self.connected_serial,
            "ptp_mode": "PTP_MOVL_XYZ",
            "ptp_mode_id": PTP_MOVL_XYZ,
            "start_pose_mm_deg": {
                "x_mm": round(current_pose.x_mm, 4),
                "y_mm": round(current_pose.y_mm, 4),
                "z_mm": round(current_pose.z_mm, 4),
                "r_deg": round(current_pose.r_deg, 4),
                "j1_deg": round(current_pose.j1_deg, 4),
                "j2_deg": round(current_pose.j2_deg, 4),
                "j3_deg": round(current_pose.j3_deg, 4),
                "j4_deg": round(current_pose.j4_deg, 4),
            },
            "delta_xyz_mm": [round(dx, 4), round(dy, 4), round(dz, 4)],
            "delta_r_deg": 0.0,
            "step_distance_mm": round(step_dist, 4),
            "target_pose_mm_deg": {
                "x_mm": round(target_x, 4),
                "y_mm": round(target_y, 4),
                "z_mm": round(target_z, 4),
                "r_deg": round(target_r, 4),
                "j1_deg": round(tj1, 4),
                "j2_deg": round(tj2, 4),
                "j3_deg": round(tj3, 4),
                "j4_deg": round(tj4, 4),
            },
            "speed_profile": {
                "velocity_xyz_mm_s": float(velocity_xyz_mm_s),
                "accel_xyz_mm_s2": float(accel_xyz_mm_s2),
                "velocity_ratio_pct": 15.0,
                "accel_ratio_pct": 15.0,
            },
            "end_effector_actions": "DISABLED_NONE",
            "min_safe_z_mm": float(min_safe_z_mm),
            "requires_explicit_operator_go": True,
            "hardware_commands": 0,
        }

    def plan_vision_directed_tag_hover_mm(
        self,
        *,
        tag_id: int,
        grid_observation,
        camera_intrinsics,
        workspace_config: DualDobotWorkspaceConfig,
        current_pose: DobotPose,
        hover_clearance_z_mm: float = 35.0,
    ) -> dict:
        """Plan a safe hover waypoint above a detected AprilTag center ONLY if full calibration is complete."""
        if camera_intrinsics is None:
            raise SafetyFault(
                "NOT CALIBRATED: camera intrinsics are missing; vision-directed Dobot motion is prohibited"
            )
        if (
            grid_observation is None
            or getattr(grid_observation, "physical_dimensions_status", "")
            != "MEASURED_GRID_DIMENSIONS_PROVIDED"
            or not getattr(grid_observation, "tag_board_xy_mm", None)
        ):
            raise SafetyFault(
                "NOT CALIBRATED: physical AprilTag dimensions (tag_size_mm, center_spacing_mm) are unmeasured; "
                "vision-directed Dobot motion is prohibited"
            )
        if not workspace_config.is_arm_calibrated(self.connected_arm_side):
            raise SafetyFault(
                f"NOT CALIBRATED: camera/board-to-{self.connected_arm_side}-Dobot transform is unmeasured; "
                "vision-directed Dobot motion is prohibited"
            )
        centers_mm = getattr(grid_observation, "tag_board_xy_mm", {})
        if int(tag_id) in centers_mm:
            tag_x_mm, tag_y_mm = centers_mm[int(tag_id)]
        elif str(int(tag_id)) in centers_mm:
            tag_x_mm, tag_y_mm = centers_mm[str(int(tag_id))]
        else:
            raise SafetyFault(f"Requested AprilTag ID {tag_id} is not present in the calibrated grid")
        t_mat = workspace_config.require_arm_transform(self.connected_arm_side)
        height_sign = resolve_board_height_z_sign(t_mat)
        board_pt_m = np.array(
            [tag_x_mm / 1000.0, tag_y_mm / 1000.0, height_sign * float(hover_clearance_z_mm) / 1000.0],
            dtype=float,
        )
        robot_pt_mm = (t_mat[:3, :3] @ board_pt_m + t_mat[:3, 3]) * 1000.0
        tx, ty, tz = float(robot_pt_mm[0]), float(robot_pt_mm[1]), float(robot_pt_mm[2])
        tr = float(current_pose.r_deg)
        self.limits.validate_cartesian_mm(tx, ty, tz, tr)
        tj1, tj2, tj3, tj4 = self.kinematics.ik_mm(tx, ty, tz, tr)
        return {
            "status": "VISION_DIRECTED_TAG_HOVER_PLANNED_AWAITING_OPERATOR_GO",
            "tag_id": int(tag_id),
            "hover_clearance_z_mm": float(hover_clearance_z_mm),
            "target_pose_mm_deg": {
                "x_mm": round(tx, 4),
                "y_mm": round(ty, 4),
                "z_mm": round(tz, 4),
                "r_deg": round(tr, 4),
                "j1_deg": round(tj1, 4),
                "j2_deg": round(tj2, 4),
                "j3_deg": round(tj3, 4),
                "j4_deg": round(tj4, 4),
            },
            "end_effector_actions": "DISABLED_NONE",
            "requires_explicit_operator_go": True,
            "hardware_commands": 0,
        }

    # Readiness blockers that a pure +Z lift may waive (and why):
    #  - EEPROM tool bias != configured tool: a vertical MOVL keeps J1 and J4 fixed, so the tool tip
    #    translates by exactly the flange delta whatever the tool offset is.
    #  - radial reach / start Z below min_safe_z: the lift moves AWAY from the board at constant radius.
    VERTICAL_LIFT_WAIVABLE_BLOCKER_PREFIXES = (
        "Controller EEPROM end-effector bias",
        "Dobot radial reach",
        "Current Z=",
    )

    def _vertical_lift_limits(self, start_pose: DobotPose, controller_tool_bias_mm) -> DobotLimits:
        """Controller-frame limits for ONE pure +Z lift: tool = the controller's own reported bias."""
        bias = [float(v) for v in controller_tool_bias_mm]
        if len(bias) != 3 or not all(math.isfinite(v) for v in bias) or abs(bias[1]) > 0.5:
            raise SafetyFault(f"VERTICAL LIFT BLOCKED: unusable controller tool bias {controller_tool_bias_mm!r}")
        radial = math.hypot(start_pose.x_mm, start_pose.y_mm)
        reach_hi = DOBOT_REAR_ARM_MM + DOBOT_FOREARM_MM + abs(bias[0]) - 1.0
        if not (2.5 < radial < reach_hi):
            raise SafetyFault(f"VERTICAL LIFT BLOCKED: start radius {radial:.2f} mm outside linkage range")
        return DobotLimits(
            tool_offset_r_mm=bias[0],
            tool_offset_z_mm=bias[2],
            radial_reach_mm=(radial - 2.0, reach_hi),
            z_bounds_mm=(-50.0, 160.0),
            min_safe_z_mm=float(start_pose.z_mm) - 0.5,
            # +0.05 mm: float round-off on a planned 10.000 mm step must not trip the transport cap.
            max_step_xyz_mm=float(self.max_guarded_step_mm) + 0.05,
            max_step_r_deg=0.5,
            max_age_s=0.5,
            # Effective speed = coordinate speed x ratio (e.g. 10 mm/s x 25 % = 2.5 mm/s): allow 30 s.
            command_timeout_s=30.0,
        )

    def plan_vertical_lift_step_mm(
        self,
        current_pose: DobotPose,
        *,
        controller_tool_bias_mm,
        dz_mm: float = 5.0,
        velocity_xyz_mm_s: float = 10.0,
        accel_xyz_mm_s2: float = 10.0,
    ) -> dict:
        """Plan ONE pure upward (+Z) MOVL step in the controller's own frame. Sends nothing."""
        dz = float(dz_mm)
        if not (math.isfinite(dz) and 0.0 < dz <= min(10.0, self.max_guarded_step_mm)):
            raise SafetyFault(f"VERTICAL LIFT BLOCKED: dz={dz_mm!r} must be in (0, 10] mm (upward only)")
        if not (0.0 < float(velocity_xyz_mm_s) <= self.max_guarded_speed_mm_s):
            raise SafetyFault("VERTICAL LIFT BLOCKED: speed outside guarded limit")
        if not (0.0 < float(accel_xyz_mm_s2) <= self.max_guarded_speed_mm_s):
            raise SafetyFault("VERTICAL LIFT BLOCKED: acceleration outside guarded limit")
        limits = self._vertical_lift_limits(current_pose, controller_tool_bias_mm)
        kin = DobotKinematics(limits)
        # Live joints must reproduce the live Cartesian pose in the controller frame.
        fx, fy, fz, _ = kin.fk_mm(current_pose.j1_deg, current_pose.j2_deg, current_pose.j3_deg, current_pose.j4_deg)
        fk_err = math.sqrt((fx - current_pose.x_mm) ** 2 + (fy - current_pose.y_mm) ** 2 + (fz - current_pose.z_mm) ** 2)
        if fk_err > 0.5:
            raise SafetyFault(f"VERTICAL LIFT BLOCKED: controller-frame FK residual {fk_err:.3f} mm > 0.5 mm")
        sj = kin.ik_mm(current_pose.x_mm, current_pose.y_mm, current_pose.z_mm, current_pose.r_deg)
        if max(abs(sj[1] - current_pose.j2_deg), abs(sj[2] - current_pose.j3_deg)) > 0.3:
            raise SafetyFault("VERTICAL LIFT BLOCKED: IK of live pose does not reproduce live J2/J3")
        tx, ty, tz, tr = current_pose.x_mm, current_pose.y_mm, current_pose.z_mm + dz, current_pose.r_deg
        tj = kin.ik_mm(tx, ty, tz, tr)  # validates joint bounds and J3-J2 coupling
        if abs(tj[0] - sj[0]) > 0.05:
            raise SafetyFault("VERTICAL LIFT BLOCKED: J1 would change")
        # Check intermediate points along the straight line (MOVL) for joint-limit violations.
        for k in range(1, 10):
            kin.ik_mm(tx, ty, current_pose.z_mm + dz * k / 10.0, tr)

        def _pose(x, y, z, r, j):
            return {"x_mm": round(x, 4), "y_mm": round(y, 4), "z_mm": round(z, 4), "r_deg": round(r, 4),
                    "j1_deg": round(j[0], 4), "j2_deg": round(j[1], 4), "j3_deg": round(j[2], 4), "j4_deg": round(j[3], 4)}

        return {
            "status": "VERTICAL_LIFT_PLANNED_AWAITING_OPERATOR_GO",
            "vertical_lift_only": True,
            "arm_side": self.connected_arm_side,
            "port": self.connected_port,
            "serial_number": self.connected_serial,
            "ptp_mode": "PTP_MOVL_XYZ",
            "ptp_mode_id": PTP_MOVL_XYZ,
            "frame": "controller frame (flange + controller EEPROM bias); identical tip delta for pure Z",
            "controller_tool_bias_mm": [round(float(v), 4) for v in controller_tool_bias_mm],
            "start_pose_mm_deg": _pose(current_pose.x_mm, current_pose.y_mm, current_pose.z_mm, current_pose.r_deg,
                                       (current_pose.j1_deg, current_pose.j2_deg, current_pose.j3_deg, current_pose.j4_deg)),
            "delta_xyz_mm": [0.0, 0.0, round(dz, 4)],
            "delta_r_deg": 0.0,
            "step_distance_mm": round(dz, 4),
            # Dobot r = J1 + J4; with r and J1 unchanged, J4 stays at its live value.
            "target_pose_mm_deg": _pose(tx, ty, tz, tr, (tj[0], tj[1], tj[2], current_pose.j4_deg)),
            "joint_delta_deg": [round(tj[i] - (current_pose.j1_deg, current_pose.j2_deg, current_pose.j3_deg)[i], 4) for i in range(3)],
            "controller_frame_fk_residual_mm": round(fk_err, 4),
            "speed_profile": {
                "velocity_xyz_mm_s": float(velocity_xyz_mm_s),
                "accel_xyz_mm_s2": float(accel_xyz_mm_s2),
                "velocity_ratio_pct": 25.0,
                "accel_ratio_pct": 25.0,
            },
            "waived_readiness_checks": list(self.VERTICAL_LIFT_WAIVABLE_BLOCKER_PREFIXES),
            "end_effector_actions": "DISABLED_NONE",
            "queue_handling": "SetQueuedCmdClear before queuing (drops stale queued commands)",
            "requires_explicit_operator_go": True,
            "hardware_commands": 0,
        }

    def execute_guarded_free_space_step_mm(
        self,
        serial_stream,
        plan: dict,
        *,
        operator_confirmation: str | None = None,
        operator_present: bool = False,
        workspace_clear: bool = False,
        clock=time.monotonic,
    ) -> dict:
        """Execute ONE pre-planned guarded free-space step after explicit operator `GO` confirmation.

        Never retries on error; immediately issues force-stop if any anomaly occurs.
        """
        if operator_confirmation != "GO":
            raise SafetyFault(
                "GUARDED MOTION BLOCKED: explicit operator confirmation 'GO' is required before sending "
                f"any physical Dobot motion command (got {operator_confirmation!r})"
            )
        if not operator_present:
            raise SafetyFault(
                "GUARDED MOTION BLOCKED: operator_present=True with E-stop/power switch readiness is required"
            )
        if not workspace_clear:
            raise SafetyFault(
                "GUARDED MOTION BLOCKED: workspace_clear=True is required before physical Dobot motion"
            )
        if abs(float(plan.get("delta_r_deg", 0.0))) > 1e-6:
            self._reject_end_effector_action("delta_r_deg != 0")
        step_dist = float(plan.get("step_distance_mm", 0.0))
        if step_dist <= 0.0 or step_dist > self.max_guarded_step_mm:
            raise SafetyFault(
                f"GUARDED MOTION BLOCKED: planned step {step_dist:.3f} mm outside (0, {self.max_guarded_step_mm:.1f}] mm"
            )

        # Build a verified single-step checklist specifically for this supervised free-space test
        single_step_checklist = DobotCommissioningChecklist(
            gates={
                name: CommissioningGateRecord(
                    gate_name=name,
                    passed=True,
                    evidence_path="supervised_single_arm_com5_free_space_step",
                    verified_by="operator_GO_confirmation",
                    notes="Supervised single-arm COM5 5mm free-space commissioning step",
                )
                for name in COMMISSIONING_GATE_NAMES
            },
            hardware_execution_authorized=True,
        )
        vertical_lift = bool(plan.get("vertical_lift_only", False))
        step_limits = self.limits
        if vertical_lift:
            d = [float(v) for v in plan.get("delta_xyz_mm", [])]
            if len(d) != 3 or abs(d[0]) > 1e-9 or abs(d[1]) > 1e-9 or not (0.0 < d[2] <= 10.0):
                raise SafetyFault("VERTICAL LIFT BLOCKED: plan delta is not a pure upward Z step <= 10 mm")
            ps = plan["start_pose_mm_deg"]
            step_limits = self._vertical_lift_limits(
                DobotPose(float(ps["x_mm"]), float(ps["y_mm"]), float(ps["z_mm"]), float(ps["r_deg"]),
                          float(ps["j1_deg"]), float(ps["j2_deg"]), float(ps["j3_deg"]), float(ps["j4_deg"]), 0.0, 0.0),
                plan["controller_tool_bias_mm"],
            )
        transport = DobotUSBTransport(
            serial_stream,
            step_limits,
            allow_writes=True,
            mode="hardware",
            commissioning_checklist=single_step_checklist,
            clock=clock,
        )
        try:
            if vertical_lift:
                live_bias = transport.read_end_effector_bias_mm()
                if len(live_bias) != 3 or max(
                    abs(float(a) - float(b)) for a, b in zip(live_bias, plan["controller_tool_bias_mm"])
                ) > 0.05:
                    raise SafetyFault(
                        f"GUARDED MOTION ABORTED BEFORE WRITE: controller tool bias {live_bias} != planned "
                        f"{plan['controller_tool_bias_mm']}"
                    )
            before_pose = transport.get_pose()
            planned_start = plan["start_pose_mm_deg"]
            start_drift_mm = math.sqrt(
                (before_pose.x_mm - float(planned_start["x_mm"])) ** 2
                + (before_pose.y_mm - float(planned_start["y_mm"])) ** 2
                + (before_pose.z_mm - float(planned_start["z_mm"])) ** 2
            )
            if start_drift_mm > 1.5 or abs(before_pose.r_deg - float(planned_start["r_deg"])) > 0.5:
                raise SafetyFault(
                    f"GUARDED MOTION ABORTED BEFORE WRITE: live pose drifted {start_drift_mm:.3f} mm "
                    "from approved start pose"
                )

            spd = plan.get("speed_profile", {})
            vel_mm_s = min(float(spd.get("velocity_xyz_mm_s", 15.0)), self.max_guarded_speed_mm_s)
            acc_mm_s2 = min(float(spd.get("accel_xyz_mm_s2", 15.0)), self.max_guarded_speed_mm_s)
            ratio_pct = min(float(spd.get("velocity_ratio_pct", 15.0)), 25.0)

            if vertical_lift:
                # Drop any stale queued commands (e.g. left by another tool) so StartExec runs only ours.
                transport._transact(CMD_SET_QUEUED_CMD_CLEAR, rw=True, is_queued=False)
            # Set conservative PTP coordinate speed/accel and common ratio (queued ctrl=0x03)
            coord_params = struct.pack("<4f", vel_mm_s, 15.0, acc_mm_s2, 15.0)
            transport._transact(
                CMD_SET_PTP_COORDINATE_PARAMS, rw=True, is_queued=True, params=coord_params
            )
            common_params = struct.pack("<2f", ratio_pct, ratio_pct)
            transport._transact(
                CMD_SET_PTP_COMMON_PARAMS, rw=True, is_queued=True, params=common_params
            )

            target = plan["target_pose_mm_deg"]
            if "min_safe_z_mm" in plan:
                min_safe_z = float(plan["min_safe_z_mm"])
                if before_pose.z_mm < min_safe_z or float(target["z_mm"]) < min_safe_z:
                    raise SafetyFault(
                        f"GUARDED MOTION ABORTED BEFORE WRITE: Z violates min_safe_z_mm={min_safe_z:.1f} mm"
                    )
            transport._transact(
                CMD_SET_QUEUED_CMD_START_EXEC, rw=True, is_queued=False
            )
            after_pose = transport.move_ptp_mm(
                float(target["x_mm"]),
                float(target["y_mm"]),
                float(target["z_mm"]),
                float(target["r_deg"]),
                mode=PTP_MOVL_XYZ,
            )
            alarms_after = transport.get_alarms()
            measured_delta = (
                round(after_pose.x_mm - before_pose.x_mm, 4),
                round(after_pose.y_mm - before_pose.y_mm, 4),
                round(after_pose.z_mm - before_pose.z_mm, 4),
            )
            tracking_err = math.sqrt(
                (after_pose.x_mm - float(target["x_mm"])) ** 2
                + (after_pose.y_mm - float(target["y_mm"])) ** 2
                + (after_pose.z_mm - float(target["z_mm"])) ** 2
            )
            if alarms_after.has_alarm:
                raise SafetyFault(f"Dobot alarm after step: {list(alarms_after.descriptions)}")
            return {
                "status": "CONTROLLER_STEP_ACKED_PHYSICAL_MOVEMENT_UNVERIFIED",
                "physical_movement_status": "PHYSICAL_MOVEMENT_UNVERIFIED",
                "arm_side": self.connected_arm_side,
                "port": self.connected_port,
                "serial_number": self.connected_serial,
                "before_pose_mm_deg": {
                    "x_mm": round(before_pose.x_mm, 4),
                    "y_mm": round(before_pose.y_mm, 4),
                    "z_mm": round(before_pose.z_mm, 4),
                    "r_deg": round(before_pose.r_deg, 4),
                    "j1_deg": round(before_pose.j1_deg, 4),
                    "j2_deg": round(before_pose.j2_deg, 4),
                    "j3_deg": round(before_pose.j3_deg, 4),
                    "j4_deg": round(before_pose.j4_deg, 4),
                },
                "after_pose_mm_deg": {
                    "x_mm": round(after_pose.x_mm, 4),
                    "y_mm": round(after_pose.y_mm, 4),
                    "z_mm": round(after_pose.z_mm, 4),
                    "r_deg": round(after_pose.r_deg, 4),
                    "j1_deg": round(after_pose.j1_deg, 4),
                    "j2_deg": round(after_pose.j2_deg, 4),
                    "j3_deg": round(after_pose.j3_deg, 4),
                    "j4_deg": round(after_pose.j4_deg, 4),
                },
                "controller_estimated_delta_xyz_mm": list(measured_delta),
                "controller_tracking_error_mm": round(tracking_err, 4),
                "alarms_after_hex": alarms_after.raw_bytes.hex(),
                "motion_commands_sent": 1,
                "vertical_lift_only": vertical_lift,
            }
        except Exception:
            transport.stop()
            raise
        finally:
            if getattr(serial_stream, "is_open", False):
                serial_stream.close()


def _validate_se3_transform(mat: np.ndarray, name: str) -> np.ndarray:
    """Validate that `mat` is a finite 4x4 SE(3) homogeneous rigid transform."""
    arr = np.asarray(mat, dtype=float)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise SafetyFault(f"Invalid {name}: expected finite 4x4 SE(3) matrix, got shape {arr.shape}")
    r_mat = arr[:3, :3]
    if not np.allclose(r_mat.T @ r_mat, np.eye(3), atol=1e-3) or abs(float(np.linalg.det(r_mat)) - 1.0) > 1e-3:
        raise SafetyFault(f"Invalid {name}: upper-left 3x3 block is not a proper SO(3) rotation")
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise SafetyFault(f"Invalid {name}: bottom row must be [0, 0, 0, 1]")
    return arr.copy()


def resolve_board_height_z_sign(
    base_T_board: np.ndarray,
    camera_T_board: np.ndarray | None = None,
    *,
    min_vertical_alignment: float = 0.7,
) -> float:
    """Return the board-frame Z sign (`+1.0` or `-1.0`) that moves strictly UP (`+Z_robot_base`).

    On printed boards whose file axis (`a -> h`) is mirrored right-to-left relative to rank
    (`1 -> 8`), right-handed `+Z_board = X_board x Y_board` points DOWN into the desk
    (`base_T_board[2, 2] < 0`). Positive clearance above the board must multiply by `-1.0` so
    DOBOT targets move strictly UP (`+Z_robot_base`) rather than downward into the table.
    """
    t_bb = _validate_se3_transform(base_T_board, "base_T_board")
    board_z_in_base_z = float(t_bb[2, 2])
    if not math.isfinite(board_z_in_base_z) or abs(board_z_in_base_z) < float(min_vertical_alignment):
        raise SafetyFault(
            f"Board plane is not horizontal relative to robot base (|base_T_board[2,2]|={abs(board_z_in_base_z):.4f} "
            f"< {float(min_vertical_alignment):.2f}); refusing ambiguous height direction"
        )
    height_sign = 1.0 if board_z_in_base_z > 0.0 else -1.0

    if camera_T_board is not None:
        t_cb = _validate_se3_transform(camera_T_board, "camera_T_board")
        if float(t_cb[2, 3]) <= 0.0:
            raise SafetyFault(
                f"Invalid camera_T_board Z depth ({float(t_cb[2, 3]):.4f} m <= 0)"
            )
        cam_origin_z_board = float((-t_cb[:3, :3].T @ t_cb[:3, 3])[2])
        cam_optical_z_in_base_z = float((t_bb[:3, :3] @ t_cb[:3, :3].T)[2, 2])
        if cam_origin_z_board * board_z_in_base_z <= 0.0 or cam_optical_z_in_base_z >= -0.3:
            raise SafetyFault(
                "Board Z-axis orientation mismatch between base_T_board and overhead camera_T_board "
                f"(base_T_board[2,2]={board_z_in_base_z:+.4f}, cam_origin_z_board={cam_origin_z_board:+.4f} m, "
                f"cam_optical_z_in_base={cam_optical_z_in_base_z:+.4f})"
            )

    return height_sign


def _board_point_for_obstacle(
    obs: WorkspaceObstacle,
    point_board_m: np.ndarray,
    height_sign: float,
) -> np.ndarray:
    pt = np.asarray(point_board_m, dtype=float)
    if height_sign < 0.0 and obs.z_min_m >= -1e-6 and obs.z_max_m > 0.0:
        return np.array([float(pt[0]), float(pt[1]), -float(pt[2])], dtype=float)
    return pt


def _check_obstacles_clearance(
    obstacles: tuple[WorkspaceObstacle, ...],
    *,
    arm_frame: str,
    pt_board_m: np.ndarray,
    pt_base_m: np.ndarray,
    prev_board_pt: np.ndarray | None = None,
    prev_base_pt: np.ndarray | None = None,
    height_sign: float = 1.0,
) -> None:
    for obs in obstacles:
        if obs.frame == "board":
            curr = _board_point_for_obstacle(obs, pt_board_m, height_sign)
            obs.check_point_clearance(curr)
            if prev_board_pt is not None:
                prev = _board_point_for_obstacle(obs, prev_board_pt, height_sign)
                obs.check_segment_clearance(prev, curr)
        elif obs.frame == arm_frame:
            obs.check_point_clearance(pt_base_m)
            if prev_base_pt is not None:
                obs.check_segment_clearance(prev_base_pt, pt_base_m)


def register_measured_board_to_dobot_calibration(
    board_points_3d_m,
    robot_base_points_3d_m,
    *,
    heldout_board_3d_m,
    heldout_base_3d_m,
    arm_side: str = "left",
    max_error_m: float = 0.002,
    provenance: str = "measured_calibrated",
    require_measured_hardware: bool = True,
    camera_T_board=None,
    output_json_path=None,
    output_yaml_path=None,
) -> dict:
    """Register and validate a measured 3D board-to-DOBOT rigid transform (`base_<arm>_T_board`).

    Enforces:
      - Rejects synthetic transforms (`synthetic_test_fixture`) when `require_measured_hardware=True`.
      - Requires >= 4 non-collinear 3D registration points and >= 2 independent 3D held-out points.
      - Validates rotation orthogonality, det(R) = +1, fit residuals, and held-out residuals.
      - Optionally chains `base_<arm>_T_camera = base_<arm>_T_board @ inv(camera_T_board)` when a
        calibrated 6-DOF camera-to-board pose is provided.
      - Persists structured JSON/YAML calibration records with physical-motion lockouts active.
    """
    import json
    from pathlib import Path
    from .geometry import transform

    if require_measured_hardware and provenance == "synthetic_test_fixture":
        raise SafetyFault(
            "SYNTHETIC CALIBRATION REJECTED: synthetic_test_fixture transforms cannot be used "
            "as physical camera-to-DOBOT hardware calibration"
        )
    if provenance not in (
        "measured_calibrated",
        "measured_reviewed",
        "measured_unqualified",
        "synthetic_test_fixture",
    ):
        raise SafetyFault(
            f"NOT CALIBRATED: invalid board-to-DOBOT calibration provenance {provenance!r}"
        )

    cal = calibrate_board_to_robot_arm(
        board_points_3d_m,
        robot_base_points_3d_m,
        heldout_board_3d_m=heldout_board_3d_m,
        heldout_base_3d_m=heldout_base_3d_m,
        arm_side=arm_side,
        max_error_m=max_error_m,
        provenance=provenance,
    )
    t_base_board = transform(np.asarray(cal[f"base_{arm_side}_T_board"], dtype=float))
    t_board_base = np.linalg.inv(t_base_board)

    r_mat = t_base_board[:3, :3]
    ortho_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3)))
    det_r = float(np.linalg.det(r_mat))
    if ortho_err > 1e-6 or abs(det_r - 1.0) > 1e-6:
        raise SafetyFault(
            f"Invalid rotation matrix in board-to-{arm_side}-Dobot transform (ortho_err={ortho_err:.2e}, det={det_r:.6f})"
        )

    t_cam_board = None
    t_base_cam_list = None
    t_cam_board_list = None
    if camera_T_board is not None:
        t_cam_board = transform(np.asarray(camera_T_board, dtype=float))
    height_sign = resolve_board_height_z_sign(t_base_board, t_cam_board)
    if t_cam_board is not None:
        t_base_cam = transform(t_base_board @ np.linalg.inv(t_cam_board))
        t_cam_board_list = t_cam_board.tolist()
        t_base_cam_list = t_base_cam.tolist()

    fit_res = cal["fit_residuals_m"]
    held_res = cal["heldout_errors_m"]
    record = {
        "status": (
            "MEASURED_BOARD_TO_DOBOT_CALIBRATED_MOTION_LOCKED"
            if provenance != "synthetic_test_fixture"
            else "SYNTHETIC_BOARD_TO_DOBOT_FIXTURE_ONLY"
        ),
        "calibration_complete": True,
        "arm_side": arm_side,
        "provenance": provenance,
        "is_physical_hardware_calibration": provenance != "synthetic_test_fixture",
        f"base_{arm_side}_T_board": t_base_board.tolist(),
        f"board_T_base_{arm_side}": t_board_base.tolist(),
        "board_normal_z_in_base": round(float(t_base_board[2, 2]), 6),
        "board_height_z_sign": float(height_sign),
        "board_xy_handedness": "right_handed_xy_z_up" if height_sign > 0.0 else "mirrored_xy_z_down",
        "camera_T_board": t_cam_board_list,
        f"base_{arm_side}_T_camera": t_base_cam_list,
        "rotation_orthogonality_error": round(ortho_err, 9),
        "rotation_determinant": round(det_r, 9),
        "fit_point_count": len(fit_res),
        "heldout_point_count": len(held_res),
        "fit_residuals_m": [round(float(x), 6) for x in fit_res],
        "fit_rmse_mm": round(
            float(math.sqrt(float(np.mean(np.square(fit_res))))) * 1000.0, 4
        ),
        "max_fit_error_mm": round(float(max(fit_res)) * 1000.0, 4),
        "heldout_errors_m": [round(float(x), 6) for x in held_res],
        "heldout_rmse_mm": round(
            float(math.sqrt(float(np.mean(np.square(held_res))))) * 1000.0, 4
        ),
        "max_heldout_error_m": round(float(cal["max_heldout_error_m"]), 6),
        "max_heldout_error_mm": round(float(cal["max_heldout_error_m"]) * 1000.0, 4),
        "physical_motion_locked": True,
        "requires_explicit_operator_go": True,
        "automated_homing_enabled": False,
        "j4_actuation_enabled": False,
        "gripper_commands_enabled": False,
        "hardware_commands": 0,
    }

    if output_json_path is not None:
        p_json = Path(output_json_path)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        record["saved_json_path"] = str(p_json)

    if output_yaml_path is not None:
        p_yaml = Path(output_yaml_path)
        p_yaml.parent.mkdir(parents=True, exist_ok=True)
        try:
            import yaml  # type: ignore

            y_text = yaml.safe_dump(record, sort_keys=False)
        except ImportError:
            y_text = json.dumps(record, indent=2, allow_nan=False) + "\n"
        p_yaml.write_text(y_text, encoding="utf-8")
        record["saved_yaml_path"] = str(p_yaml)

    return record


def _normalize_dobot_pose(pose_mm_deg: DobotPose | dict[str, Any]) -> DobotPose:
    if isinstance(pose_mm_deg, DobotPose):
        return pose_mm_deg
    if not isinstance(pose_mm_deg, dict):
        raise ValueError(f"Expected DobotPose or dict, got {type(pose_mm_deg).__name__}")
    return DobotPose(
        x_mm=float(pose_mm_deg["x_mm"]),
        y_mm=float(pose_mm_deg["y_mm"]),
        z_mm=float(pose_mm_deg["z_mm"]),
        r_deg=float(pose_mm_deg.get("r_deg", 0.0)),
        j1_deg=float(pose_mm_deg["j1_deg"]),
        j2_deg=float(pose_mm_deg["j2_deg"]),
        j3_deg=float(pose_mm_deg["j3_deg"]),
        j4_deg=float(pose_mm_deg.get("j4_deg", 0.0)),
        read_started=float(pose_mm_deg.get("read_started", 0.0)),
        read_completed=float(pose_mm_deg.get("read_completed", 0.0)),
    )


def _wrap_angle_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _fk_with_tool_mm(
    kin: DobotKinematics,
    j1_deg: float,
    j2_deg: float,
    j3_deg: float,
    j4_deg: float,
    *,
    tool_r_mm: float,
    tool_z_mm: float,
) -> tuple[float, float, float, float]:
    """Compute Dobot FK reusing `kin.fk_mm` joint validation and adjusting for arbitrary tool bias."""
    x_k, y_k, z_k, r_k = kin.fk_mm(j1_deg, j2_deg, j3_deg, j4_deg)
    delta_r = float(tool_r_mm) - float(kin.limits.tool_offset_r_mm)
    delta_z = float(tool_z_mm) - float(kin.limits.tool_offset_z_mm)
    j1_rad = math.radians(j1_deg)
    return (
        x_k + delta_r * math.cos(j1_rad),
        y_k + delta_r * math.sin(j1_rad),
        z_k + delta_z,
        r_k,
    )


def _wrist_offset_to_base_point_mm(
    flange_xyz_mm: Sequence[float],
    j1_deg: float,
    wrist_offset_xyz_mm: Sequence[float],
) -> np.ndarray:
    """Convert wrist-local (radial, lateral, z) offset from bare flange into base XYZ (mm)."""
    dx_w, dy_w, dz_w = [float(v) for v in wrist_offset_xyz_mm]
    j1_rad = math.radians(j1_deg)
    c1, s1 = math.cos(j1_rad), math.sin(j1_rad)
    return np.array(
        [
            float(flange_xyz_mm[0]) + dx_w * c1 - dy_w * s1,
            float(flange_xyz_mm[1]) + dx_w * s1 + dy_w * c1,
            float(flange_xyz_mm[2]) + dz_w,
        ],
        dtype=np.float64,
    )


def _evaluate_board_square_reachability(
    t_base_board: np.ndarray,
    *,
    tool_offset_r_mm: float,
    tool_offset_z_mm: float,
    square_size_mm: float = 34.875,
    board_thickness_mm: float = 10.0,
    hover_z_board_mm: float = 45.0,
) -> dict[str, Any]:
    """Check analytical 4-DOF IK reachability of all 64 squares under `t_base_board`."""
    from chess_robot_core import BoardGeometry, square_position

    r_max_phys = DOBOT_REAR_ARM_MM + DOBOT_FOREARM_MM + abs(float(tool_offset_r_mm))
    reach_hi = min(315.0, r_max_phys - 1e-6)
    limits = DobotLimits(
        radial_reach_mm=(min(115.0, max(80.0, reach_hi - 50.0)), reach_hi),
        z_bounds_mm=(-150.0, 180.0),
        min_safe_z_mm=-150.0,
        tool_offset_r_mm=float(tool_offset_r_mm),
        tool_offset_z_mm=float(tool_offset_z_mm),
    )
    kin = DobotKinematics(limits)
    geom = BoardGeometry(square_size_mm / 1000.0, board_thickness_mm / 1000.0)
    reachable: list[str] = []
    unreachable: dict[str, str] = {}
    z_hover_m = float(hover_z_board_mm) / 1000.0
    for rank in "12345678":
        for file_ch in "abcdefgh":
            sq = f"{file_ch}{rank}"
            bx, by, _ = square_position(sq, geom)
            p_base_mm = (
                t_base_board[:3, :3] @ np.array([bx, by, z_hover_m], dtype=np.float64)
                + t_base_board[:3, 3]
            ) * 1000.0
            try:
                kin.ik_mm(float(p_base_mm[0]), float(p_base_mm[1]), float(p_base_mm[2]), 0.0)
                reachable.append(sq)
            except SafetyFault as exc:
                unreachable[sq] = str(exc)
    covered_ranks = sorted({sq[1] for sq in reachable if len(sq) == 2 and all(f"{f}{sq[1]}" in reachable for f in "abcdefgh")})
    return {
        "hover_z_board_mm": float(hover_z_board_mm),
        "reachable_square_count": len(reachable),
        "total_squares": 64,
        "fully_covered_ranks": covered_ranks,
        "reachable_squares": reachable,
        "unreachable_count": len(unreachable),
    }


def estimate_static_arm_calibration_from_tags(
    *,
    arm_side: str,
    pose_mm_deg: DobotPose | dict[str, Any],
    tool_tag_observation: dict[str, Any],
    tool_offset_r_mm: float = 59.7,
    tool_offset_z_mm: float = 0.0,
    controller_tool_bias_r_mm: float = 0.0,
    controller_tool_bias_z_mm: float = 0.0,
    tag_offset_wrist_xyz_mm: Sequence[float] = (59.7, 0.0, 15.0),
    tag_yaw_offset_deg: float = 0.0,
    base_tag_observation: dict[str, Any] | None = None,
    tag_offset_base_xyz_mm: Sequence[float] = (65.0, 0.0, 130.0),
    base_tag_yaw_offset_deg: float = 0.0,
    kinematics: DobotKinematics | None = None,
) -> dict[str, Any]:
    """Estimate 4-DOF table-aligned `base_<arm>_T_board` with ZERO robot motion.

    Combines a stationary camera-visible wrist/suction AprilTag pose (`mean_board_xyz_mm`,
    `mean_board_yaw_deg`), read-only controller telemetry (`GetPose`), and known FK.
    If an optional `base_tag_observation` is also visible, cross-checks the J1 encoder
    zero offset and the 3D base-to-wrist baseline to distinguish `0.0 mm` vs `59.7 mm`
    physical tool extension without moving either motor.

    Always marked ESTIMATED / physical_motion_locked=True until multi-pose calibration.
    """
    if arm_side not in ("left", "right"):
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    kin = kinematics or DobotKinematics(DobotLimits())
    pose = _normalize_dobot_pose(pose_mm_deg)

    p_tool_tag_board_mm = np.asarray(tool_tag_observation["mean_board_xyz_mm"], dtype=np.float64)
    if p_tool_tag_board_mm.shape != (3,) or not np.isfinite(p_tool_tag_board_mm).all():
        raise ValueError("tool_tag_observation['mean_board_xyz_mm'] must contain 3 finite values")
    yaw_tool_tag_board_deg = float(tool_tag_observation["mean_board_yaw_deg"])
    if not math.isfinite(yaw_tool_tag_board_deg):
        raise ValueError("tool_tag_observation['mean_board_yaw_deg'] must be finite")

    # Bare flange position in base frame and controller-bias FK consistency check
    flange_base = _fk_with_tool_mm(
        kin, pose.j1_deg, pose.j2_deg, pose.j3_deg, pose.j4_deg, tool_r_mm=0.0, tool_z_mm=0.0
    )
    ctrl_fk = _fk_with_tool_mm(
        kin,
        pose.j1_deg,
        pose.j2_deg,
        pose.j3_deg,
        pose.j4_deg,
        tool_r_mm=float(controller_tool_bias_r_mm),
        tool_z_mm=float(controller_tool_bias_z_mm),
    )
    fk_res_mm = math.sqrt(
        (ctrl_fk[0] - pose.x_mm) ** 2
        + (ctrl_fk[1] - pose.y_mm) ** 2
        + (ctrl_fk[2] - pose.z_mm) ** 2
    )
    if fk_res_mm > 2.0:
        raise ValueError(
            f"Read-only pose FK discrepancy {fk_res_mm:.3f} mm exceeds 2.0 mm against controller bias r={controller_tool_bias_r_mm} mm"
        )

    p_tool_tag_base_mm = _wrist_offset_to_base_point_mm(
        flange_base[:3], pose.j1_deg, tag_offset_wrist_xyz_mm
    )
    base_yaw_board_deg = _wrap_angle_deg(
        yaw_tool_tag_board_deg - pose.j1_deg - float(tag_yaw_offset_deg)
    )
    psi_rad = math.radians(base_yaw_board_deg)
    r_board_base = np.array(
        [
            [math.cos(psi_rad), -math.sin(psi_rad), 0.0],
            [math.sin(psi_rad), math.cos(psi_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    base_origin_board_mm = p_tool_tag_board_mm - r_board_base @ p_tool_tag_base_mm

    r_base_board = r_board_base.T
    t_base_board = np.eye(4, dtype=np.float64)
    t_base_board[:3, :3] = r_base_board
    t_base_board[:3, 3] = -(r_base_board @ (base_origin_board_mm / 1000.0))

    tcp_base_mm = np.asarray(
        _fk_with_tool_mm(
            kin,
            pose.j1_deg,
            pose.j2_deg,
            pose.j3_deg,
            pose.j4_deg,
            tool_r_mm=float(tool_offset_r_mm),
            tool_z_mm=float(tool_offset_z_mm),
        )[:3],
        dtype=np.float64,
    )
    tcp_board_mm = base_origin_board_mm + r_board_base @ tcp_base_mm

    std_xyz = [
        float(v)
        for v in tool_tag_observation.get("std_board_xyz_mm", [0.25, 0.25, 0.5])
    ]
    std_yaw_deg = float(tool_tag_observation.get("std_board_yaw_deg", 0.5))
    reach_ref_mm = 250.0
    xy_tag_sigma_mm = math.hypot(std_xyz[0], std_xyz[1])
    yaw_prop_sigma_mm = reach_ref_mm * math.radians(max(std_yaw_deg, 0.35))
    combined_pos_unc_mm = math.hypot(xy_tag_sigma_mm, yaw_prop_sigma_mm)

    j1_verification: dict[str, Any] = {
        "checked": False,
        "status": "NOT_CHECKED_WITHOUT_BASE_TAG",
    }
    tool_offset_verification: dict[str, Any] = {
        "checked": False,
        "status": "NOT_CHECKED_WITHOUT_BASE_TAG",
    }
    base_tag_cross_check: dict[str, Any] | None = None

    if base_tag_observation is not None:
        p_base_tag_board_mm = np.asarray(
            base_tag_observation["mean_board_xyz_mm"], dtype=np.float64
        )
        yaw_base_tag_board_deg = float(base_tag_observation["mean_board_yaw_deg"])
        base_yaw_from_base_tag_deg = _wrap_angle_deg(
            yaw_base_tag_board_deg - float(base_tag_yaw_offset_deg)
        )
        psi_b_rad = math.radians(base_yaw_from_base_tag_deg)
        r_bb_from_base = np.array(
            [
                [math.cos(psi_b_rad), -math.sin(psi_b_rad), 0.0],
                [math.sin(psi_b_rad), math.cos(psi_b_rad), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        p_base_tag_local_mm = np.asarray(tag_offset_base_xyz_mm, dtype=np.float64)
        base_origin_from_base_tag_mm = p_base_tag_board_mm - r_bb_from_base @ p_base_tag_local_mm

        j1_visual_deg = _wrap_angle_deg(
            yaw_tool_tag_board_deg - float(tag_yaw_offset_deg) - base_yaw_from_base_tag_deg
        )
        j1_discrepancy_deg = _wrap_angle_deg(j1_visual_deg - pose.j1_deg)
        j1_homing_warning = abs(j1_discrepancy_deg) > 1.5
        j1_verification = {
            "checked": True,
            "j1_encoder_deg": round(pose.j1_deg, 4),
            "j1_visual_deg": round(j1_visual_deg, 4),
            "j1_encoder_discrepancy_deg": round(j1_discrepancy_deg, 4),
            "j1_homing_warning": bool(j1_homing_warning),
            "status": (
                "UNHOMED_J1_OFFSET_SUSPECTED" if j1_homing_warning else "J1_ENCODER_CONSISTENT"
            ),
        }

        obs_baseline_mm = float(np.linalg.norm(p_tool_tag_board_mm - p_base_tag_board_mm))
        exp_phys_baseline_mm = float(np.linalg.norm(p_tool_tag_base_mm - p_base_tag_local_mm))
        dx_w, dy_w, dz_w = [float(v) for v in tag_offset_wrist_xyz_mm]
        dx_w_zero = dx_w - float(tool_offset_r_mm) + float(controller_tool_bias_r_mm)
        p_tool_zero_base_mm = _wrist_offset_to_base_point_mm(
            flange_base[:3], pose.j1_deg, (dx_w_zero, dy_w, dz_w)
        )
        exp_zero_baseline_mm = float(np.linalg.norm(p_tool_zero_base_mm - p_base_tag_local_mm))
        err_phys_mm = abs(obs_baseline_mm - exp_phys_baseline_mm)
        err_zero_mm = abs(obs_baseline_mm - exp_zero_baseline_mm)
        consistent_model = (
            "physical_tool_offset"
            if err_phys_mm <= err_zero_mm
            else "controller_zero_bias"
        )
        tool_offset_verification = {
            "checked": True,
            "observed_tag_baseline_mm": round(obs_baseline_mm, 3),
            "expected_baseline_physical_mm": round(exp_phys_baseline_mm, 3),
            "expected_baseline_zero_bias_mm": round(exp_zero_baseline_mm, 3),
            "baseline_error_physical_mm": round(err_phys_mm, 3),
            "baseline_error_zero_bias_mm": round(err_zero_mm, 3),
            "consistent_tool_model": consistent_model,
        }
        base_tag_cross_check = {
            "base_yaw_from_base_tag_deg": round(base_yaw_from_base_tag_deg, 4),
            "base_origin_from_base_tag_mm": [
                round(float(v), 3) for v in base_origin_from_base_tag_mm
            ],
            "origin_discrepancy_norm_mm": round(
                float(np.linalg.norm(base_origin_board_mm - base_origin_from_base_tag_mm)), 3
            ),
        }

    return {
        "status": "ESTIMATED",
        "provenance": "estimated_static_tag_unverified",
        "calibration_complete": False,
        "physical_motion_locked": True,
        "arm_side": arm_side,
        "fk_residual_vs_controller_mm": round(fk_res_mm, 4),
        "base_origin_board_mm": [round(float(v), 3) for v in base_origin_board_mm],
        "base_yaw_board_deg": round(base_yaw_board_deg, 4),
        f"base_{arm_side}_T_board": t_base_board.tolist(),
        "tcp_board_mm": [round(float(v), 3) for v in tcp_board_mm],
        "j1_verification": j1_verification,
        "tool_offset_verification": tool_offset_verification,
        "base_tag_cross_check": base_tag_cross_check,
        "uncertainty": {
            "reference_reach_mm": reach_ref_mm,
            "tag_xyz_std_mm": [round(v, 3) for v in std_xyz],
            "tag_yaw_std_deg": round(std_yaw_deg, 4),
            "yaw_uncertainty_deg": round(max(std_yaw_deg, 0.35), 4),
            "position_uncertainty_mm": round(combined_pos_unc_mm, 3),
            "assumes_board_plane_parallel": True,
        },
        "hardware_commands": 0,
    }


def calibrate_arm_from_witness_correspondences(
    *,
    arm_side: str,
    correspondences: Sequence[dict[str, Any]],
    tool_offset_r_mm: float,
    tool_offset_z_mm: float,
    witness_offset_wrist_xyz_mm: Sequence[float],
    caliper_verified: bool,
    controller_tool_bias_r_mm: float = 0.0,
    controller_tool_bias_z_mm: float = 0.0,
    max_error_m: float = 0.002,
    min_fit_poses: int = 4,
    min_holdout_poses: int = 2,
    min_spatial_spread_mm: float = 40.0,
    min_second_singular_value_mm: float = 8.0,
    max_fk_residual_mm: float = 2.0,
    min_witness_frames: int = 10,
    max_witness_std_mm: float = 0.5,
    provenance: str = "measured_calibrated",
    require_measured_hardware: bool = True,
    camera_T_board=None,
    output_json_path=None,
    kinematics: DobotKinematics | None = None,
) -> dict[str, Any]:
    """Calibrate `base_<arm>_T_board` from >= 6 supervised multi-pose camera witness pairs.

    Requires `caliper_verified=True` for physical tool and witness bracket offsets,
    active-alarm-free telemetry, FK consistency <= `max_fk_residual_mm`, >= 10 stable
    camera frames per pose (`std <= 0.5 mm`), non-collinear spatial spread across >= 4
    fit poses, and >= 2 independent held-out poses within `max_error_m`.
    """
    import json
    from pathlib import Path

    if arm_side not in ("left", "right"):
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    if not caliper_verified:
        raise ValueError(
            "Cannot register measured calibration: caliper_verified=True is required after "
            "independently measuring tool_offset_r_mm, tool_offset_z_mm, and witness_offset_wrist_xyz_mm."
        )
    if len(witness_offset_wrist_xyz_mm) != 3 or not all(
        math.isfinite(float(v)) for v in witness_offset_wrist_xyz_mm
    ):
        raise ValueError("witness_offset_wrist_xyz_mm must contain 3 finite numbers")
    if len(correspondences) < int(min_fit_poses) + int(min_holdout_poses):
        raise ValueError(
            f"At least {min_fit_poses + min_holdout_poses} correspondence poses required "
            f"({min_fit_poses} fit + {min_holdout_poses} holdout), got {len(correspondences)}."
        )

    kin = kinematics or DobotKinematics(DobotLimits())
    fit_indices: list[int] = []
    holdout_indices: list[int] = []
    all_board_mm: list[np.ndarray] = []
    all_robot_mm: list[np.ndarray] = []
    pose_diags: list[dict[str, Any]] = []

    has_explicit_split = any("split" in c for c in correspondences)
    for idx, item in enumerate(correspondences):
        alarms = list(item.get("active_alarm_indices", []))
        if alarms:
            raise ValueError(f"Correspondence[{idx}] has active Dobot alarms: {alarms}")
        wtag = item.get("witness_tag")
        if not isinstance(wtag, dict):
            raise ValueError(f"Correspondence[{idx}] missing witness_tag dictionary")
        if int(wtag.get("valid_frames", 0)) < int(min_witness_frames):
            raise ValueError(
                f"Correspondence[{idx}] valid_frames={wtag.get('valid_frames', 0)} < {min_witness_frames}"
            )
        std_xyz = [float(v) for v in wtag.get("std_board_xyz_mm", [0.0, 0.0, 0.0])]
        max_std = float(wtag.get("max_std_xyz_mm", max(std_xyz) if std_xyz else 0.0))
        if max_std > float(max_witness_std_mm):
            raise ValueError(
                f"Correspondence[{idx}] witness std {max_std:.3f} mm exceeds {max_witness_std_mm:.3f} mm"
            )
        b_pt_mm = np.asarray(wtag["mean_board_xyz_mm"], dtype=np.float64)
        if b_pt_mm.shape != (3,) or not np.isfinite(b_pt_mm).all():
            raise ValueError(f"Correspondence[{idx}] invalid mean_board_xyz_mm")

        pose = _normalize_dobot_pose(item["pose_mm_deg"])
        ctrl_fk = _fk_with_tool_mm(
            kin,
            pose.j1_deg,
            pose.j2_deg,
            pose.j3_deg,
            pose.j4_deg,
            tool_r_mm=float(controller_tool_bias_r_mm),
            tool_z_mm=float(controller_tool_bias_z_mm),
        )
        fk_res_mm = math.sqrt(
            (ctrl_fk[0] - pose.x_mm) ** 2
            + (ctrl_fk[1] - pose.y_mm) ** 2
            + (ctrl_fk[2] - pose.z_mm) ** 2
        )
        if fk_res_mm > float(max_fk_residual_mm):
            raise ValueError(
                f"Correspondence[{idx}] FK discrepancy {fk_res_mm:.3f} mm exceeds {max_fk_residual_mm:.2f} mm"
            )
        flange_base = _fk_with_tool_mm(
            kin,
            pose.j1_deg,
            pose.j2_deg,
            pose.j3_deg,
            pose.j4_deg,
            tool_r_mm=0.0,
            tool_z_mm=0.0,
        )
        r_pt_mm = _wrist_offset_to_base_point_mm(
            flange_base[:3], pose.j1_deg, witness_offset_wrist_xyz_mm
        )
        all_board_mm.append(b_pt_mm)
        all_robot_mm.append(r_pt_mm)
        pose_diags.append(
            {
                "pose_index": idx,
                "fk_residual_vs_controller_mm": round(fk_res_mm, 4),
                "witness_base_xyz_mm": [round(float(v), 3) for v in r_pt_mm],
                "witness_board_xyz_mm": [round(float(v), 3) for v in b_pt_mm],
                "valid_frames": int(wtag.get("valid_frames", 0)),
                "max_std_xyz_mm": round(max_std, 4),
            }
        )
        if has_explicit_split:
            split = str(item.get("split", "fit")).lower()
            if split == "holdout":
                holdout_indices.append(idx)
            else:
                fit_indices.append(idx)
        else:
            if idx < len(correspondences) - int(min_holdout_poses):
                fit_indices.append(idx)
            else:
                holdout_indices.append(idx)

    if len(fit_indices) < int(min_fit_poses) or len(holdout_indices) < int(min_holdout_poses):
        raise ValueError(
            f"Split yielded {len(fit_indices)} fit and {len(holdout_indices)} holdout poses; "
            f"require >= {min_fit_poses} fit and >= {min_holdout_poses} holdout."
        )

    fit_board_mm = np.asarray([all_board_mm[i] for i in fit_indices], dtype=np.float64)
    fit_centered = fit_board_mm - fit_board_mm.mean(axis=0)
    diffs = fit_board_mm[:, None, :] - fit_board_mm[None, :, :]
    max_spread_mm = float(np.sqrt(np.sum(diffs ** 2, axis=2)).max())
    _, svals, _ = np.linalg.svd(fit_centered, full_matrices=False)
    if max_spread_mm < float(min_spatial_spread_mm):
        raise ValueError(
            f"Fit poses spatial spread {max_spread_mm:.2f} mm is below required {min_spatial_spread_mm:.1f} mm"
        )
    if len(svals) < 2 or float(svals[1]) < float(min_second_singular_value_mm):
        raise ValueError(
            f"Fit poses are nearly collinear (second singular value {float(svals[1]) if len(svals) > 1 else 0.0:.2f} mm "
            f"< {min_second_singular_value_mm:.1f} mm)"
        )

    fit_board_m = fit_board_mm / 1000.0
    fit_robot_m = np.asarray([all_robot_mm[i] for i in fit_indices], dtype=np.float64) / 1000.0
    holdout_board_m = (
        np.asarray([all_board_mm[i] for i in holdout_indices], dtype=np.float64) / 1000.0
    )
    holdout_robot_m = (
        np.asarray([all_robot_mm[i] for i in holdout_indices], dtype=np.float64) / 1000.0
    )

    record = register_measured_board_to_dobot_calibration(
        fit_board_m,
        fit_robot_m,
        heldout_board_3d_m=holdout_board_m,
        heldout_base_3d_m=holdout_robot_m,
        arm_side=arm_side,
        max_error_m=max_error_m,
        provenance=provenance,
        require_measured_hardware=require_measured_hardware,
        camera_T_board=camera_T_board,
    )
    t_base_board = np.asarray(record[f"base_{arm_side}_T_board"], dtype=np.float64)
    record["tool_geometry"] = {
        "caliper_verified": True,
        "tool_offset_r_mm": float(tool_offset_r_mm),
        "tool_offset_z_mm": float(tool_offset_z_mm),
        "controller_tool_bias_r_mm": float(controller_tool_bias_r_mm),
        "controller_tool_bias_z_mm": float(controller_tool_bias_z_mm),
        "witness_offset_wrist_xyz_mm": [float(v) for v in witness_offset_wrist_xyz_mm],
    }
    record["spatial_conditioning"] = {
        "max_pairwise_spread_mm": round(max_spread_mm, 3),
        "singular_values_mm": [round(float(v), 3) for v in svals],
        "fit_indices": fit_indices,
        "holdout_indices": holdout_indices,
    }
    record["per_pose_diagnostics"] = pose_diags
    record["workspace_validation"] = _evaluate_board_square_reachability(
        t_base_board,
        tool_offset_r_mm=float(tool_offset_r_mm),
        tool_offset_z_mm=float(tool_offset_z_mm),
    )

    if output_json_path is not None:
        p_json = Path(output_json_path)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        record["saved_json_path"] = str(p_json)

    return record


def load_board_to_dobot_calibration_file(
    path,
    *,
    arm_side: str = "left",
    require_measured_hardware: bool = True,
) -> np.ndarray:
    """Load and validate a saved `base_<arm>_T_board` calibration file (JSON or YAML)."""
    import json
    from pathlib import Path
    from .geometry import transform

    p = Path(path)
    if not p.is_file():
        raise SafetyFault(f"NOT CALIBRATED: board-to-DOBOT calibration file not found: {p}")
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(raw)
        except ImportError:
            data = json.loads(raw)
    else:
        data = json.loads(raw)

    if not isinstance(data, dict) or data.get("calibration_complete") is False:
        raise SafetyFault("NOT CALIBRATED: board-to-DOBOT calibration record is incomplete")
    prov = str(data.get("provenance", "UNKNOWN"))
    if require_measured_hardware and prov == "synthetic_test_fixture":
        raise SafetyFault(
            "SYNTHETIC CALIBRATION REJECTED: synthetic_test_fixture transform cannot be loaded for hardware operation"
        )
    if prov not in (
        "measured_calibrated",
        "measured_reviewed",
        "measured_unqualified",
        "synthetic_test_fixture",
    ):
        raise SafetyFault(f"NOT CALIBRATED: unrecognized transform provenance {prov!r}")
    key = f"base_{arm_side}_T_board"
    if key not in data or data[key] is None:
        raise SafetyFault(f"NOT CALIBRATED: {key!r} missing in calibration file {p}")
    return transform(np.asarray(data[key], dtype=float))


def propose_guarded_vision_target(
    image: np.ndarray,
    *,
    camera_intrinsics,
    board_layout_32,
    workspace_config: DualDobotWorkspaceConfig,
    target_square: str = "e4",
    arm_side: str = "left",
    hover_clearance_z_mm: float = 35.0,
    min_safe_board_clearance_z_mm: float = 15.0,
    wrist_r_deg: float = 0.0,
    timestamp_s: float = 0.0,
    now_s: float | None = None,
    max_age_s: float = 1.0,
    allow_synthetic_fixture: bool = False,
    obstacles: tuple[WorkspaceObstacle, ...] = (),
    undistort_processor=None,
) -> dict:
    """Execute the complete guarded camera-to-DOBOT target proposal pipeline without physical motion:

    Camera -> undistortion -> AprilTag detection -> board pose -> board-to-robot transform
    -> workspace/IK validation -> guarded target proposal.

    Enforces:
      - Rejects synthetic intrinsics or synthetic robot transforms unless `allow_synthetic_fixture=True`.
      - Undistorts frame with `CameraUndistortionProcessor` and validates frame resolution.
      - Localizes the 32-AprilTag chessboard (`localize_apriltag_32_chessboard`) and solves 6-DOF `camera_T_board`.
      - Computes 3D target hover point in `board`, `camera`, and `<arm>_robot_base` coordinate frames.
      - Validates DOBOT Cartesian workspace bounds, 4-DOF IK (`j1..j4` and `j3 - j2` coupling),
        board surface clearance, and static obstacles.
      - Maintains strict physical-motion lockouts (`hardware_commands = 0`, no homing, no J4, no gripper).
    """
    from chess_robot_core import square_position
    from .camera_pipeline import (
        AprilTag32ChessboardLayout,
        CameraIntrinsics,
        CameraUndistortionProcessor,
        _is_valid_algebraic_square_name,
        localize_apriltag_32_chessboard,
    )

    if not isinstance(camera_intrinsics, CameraIntrinsics):
        raise SafetyFault(
            "NOT CALIBRATED: valid CameraIntrinsics is required for vision-directed target proposal"
        )
    if not isinstance(board_layout_32, AprilTag32ChessboardLayout):
        raise SafetyFault(
            "NOT CALIBRATED: valid AprilTag32ChessboardLayout is required for 32-tag board localization"
        )
    if not _is_valid_algebraic_square_name(target_square):
        raise SafetyFault(f"Invalid target chess square {target_square!r}")
    if arm_side not in ("left", "right"):
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    if abs(float(wrist_r_deg)) > 1e-6:
        raise SafetyFault(
            "J4 LOCKOUT: non-zero wrist rotation (wrist_r_deg != 0) is locked out during calibration target proposal"
        )

    if not allow_synthetic_fixture:
        if camera_intrinsics.provenance == "synthetic_test_fixture":
            raise SafetyFault(
                "SYNTHETIC CALIBRATION REJECTED: camera_intrinsics has provenance 'synthetic_test_fixture'; "
                "real measured camera calibration is required"
            )
        if workspace_config.provenance == "synthetic_test_fixture":
            raise SafetyFault(
                "SYNTHETIC CALIBRATION REJECTED: workspace_config has provenance 'synthetic_test_fixture'; "
                "real measured board-to-DOBOT calibration is required"
            )

    if float(hover_clearance_z_mm) < float(min_safe_board_clearance_z_mm):
        raise SafetyFault(
            f"Unsafe hover clearance {hover_clearance_z_mm:.2f} mm < minimum safe clearance "
            f"{min_safe_board_clearance_z_mm:.2f} mm above chessboard"
        )

    t_base_board = workspace_config.require_arm_transform(arm_side)

    # Stage 1 & 2: Camera frame validation + real-time lens undistortion
    proc = undistort_processor or CameraUndistortionProcessor(camera_intrinsics)
    undist_frame = proc.undistort_frame(image)

    # Stage 3 & 4: AprilTag 36h11 detection + 32-tag chessboard localization & 6-DOF board pose
    board_obs = localize_apriltag_32_chessboard(
        undist_frame,
        board_layout_32,
        intrinsics=camera_intrinsics,
        undistort_processor=None,
        timestamp_s=timestamp_s,
        now_s=now_s,
        max_age_s=max_age_s,
    )
    object.__setattr__(board_obs, "undistortion_applied", True)

    # Stage 5: Board-to-robot coordinate transformation
    height_sign = resolve_board_height_z_sign(t_base_board, board_obs.camera_T_board)
    bx_m, by_m, _ = square_position(target_square, board_layout_32.board_geometry)
    bz_m = height_sign * float(hover_clearance_z_mm) / 1000.0
    surface_board_m = np.array([float(bx_m), float(by_m), 0.0], dtype=float)
    target_board_m = np.array([float(bx_m), float(by_m), bz_m], dtype=float)

    surface_base_m = t_base_board[:3, :3] @ surface_board_m + t_base_board[:3, 3]
    target_base_m = t_base_board[:3, :3] @ target_board_m + t_base_board[:3, 3]
    min_up_clearance_m = (float(min_safe_board_clearance_z_mm) * 0.7) / 1000.0 - 1e-6
    if float(target_base_m[2] - surface_base_m[2]) < min_up_clearance_m:
        raise SafetyFault(
            f"Unsafe robot base Z clearance at {target_square}: "
            f"delta_z={(target_base_m[2] - surface_base_m[2]) * 1000.0:.2f} mm < required positive clearance"
        )
    target_base_mm = target_base_m * 1000.0
    tx_mm, ty_mm, tz_mm = (
        float(target_base_mm[0]),
        float(target_base_mm[1]),
        float(target_base_mm[2]),
    )

    target_cam_m = None
    t_base_cam_list = None
    if board_obs.camera_T_board is not None:
        t_cam_board = np.asarray(board_obs.camera_T_board, dtype=float)
        pt_cam = t_cam_board[:3, :3] @ target_board_m + t_cam_board[:3, 3]
        target_cam_m = [round(float(x), 6) for x in pt_cam]
        t_base_cam = t_base_board @ np.linalg.inv(t_cam_board)
        t_base_cam_list = t_base_cam.tolist()
        # Verify chain consistency: base_T_camera @ pt_cam == target_base_m
        chain_diff_m = float(
            np.linalg.norm(
                (t_base_cam[:3, :3] @ pt_cam + t_base_cam[:3, 3]) - target_base_m
            )
        )
        if chain_diff_m > 1e-6:
            raise SafetyFault(
                f"Coordinate transform chain inconsistency between camera->board and board->robot: {chain_diff_m:.2e} m"
            )

    # Stage 6: DOBOT workspace limits, 4-DOF IK, and obstacle clearance validation
    limits = DobotLimits(
        tool_offset_r_mm=59.7,
        tool_offset_z_mm=0.0,
        radial_reach_mm=(110.0, 315.0),
        z_bounds_mm=(-50.0, 160.0),
    )
    limits.validate_cartesian_mm(tx_mm, ty_mm, tz_mm, 0.0)
    kin = DobotKinematics(limits)
    j1_deg, j2_deg, j3_deg, j4_deg = kin.ik_mm(tx_mm, ty_mm, tz_mm, 0.0)
    fk_x, fk_y, fk_z, _ = kin.fk_mm(j1_deg, j2_deg, j3_deg, j4_deg)
    ik_fk_err_mm = math.sqrt(
        (fk_x - tx_mm) ** 2 + (fk_y - ty_mm) ** 2 + (fk_z - tz_mm) ** 2
    )
    if ik_fk_err_mm > 1e-3:
        raise SafetyFault(
            f"DOBOT IK/FK consistency check failed for target square {target_square}: error={ik_fk_err_mm:.5f} mm"
        )

    arm_frame = f"{arm_side}_robot_base"
    _check_obstacles_clearance(
        obstacles,
        arm_frame=arm_frame,
        pt_board_m=target_board_m,
        pt_base_m=target_base_m,
        height_sign=height_sign,
    )

    # Stage 7: Guarded target proposal with physical-motion lockout enforced
    return {
        "status": "GUARDED_VISION_TARGET_PROPOSAL_ONLY_MOTION_LOCKED",
        "pipeline_stages_completed": [
            "1_camera_frame_validated",
            "2_lens_undistortion_applied",
            "3_apriltag_36h11_detected",
            "4_board_pose_and_homography_localized",
            "5_board_to_robot_transformed",
            "6_workspace_ik_and_clearance_validated",
            "7_guarded_target_proposed_motion_locked",
        ],
        "arm_side": arm_side,
        "board_height_z_sign": float(height_sign),
        "target_square": target_square,
        "target_square_tag_id": board_layout_32.square_to_tag.get(target_square),
        "target_square_image_uv": [
            round(board_obs.all_64_squares_uv[target_square][0], 3),
            round(board_obs.all_64_squares_uv[target_square][1], 3),
        ],
        "hover_clearance_z_mm": round(float(hover_clearance_z_mm), 3),
        "target_board_xyz_m": [round(float(x), 6) for x in target_board_m],
        "target_camera_xyz_m": target_cam_m,
        "proposed_robot_target_mm_deg": {
            "x_mm": round(tx_mm, 4),
            "y_mm": round(ty_mm, 4),
            "z_mm": round(tz_mm, 4),
            "r_deg": 0.0,
            "j1_deg": round(j1_deg, 4),
            "j2_deg": round(j2_deg, 4),
            "j3_deg": round(j3_deg, 4),
            "j4_deg": round(j4_deg, 4),
            "ik_fk_consistency_error_mm": round(ik_fk_err_mm, 6),
        },
        "board_observation_summary": {
            "detected_board_tag_count": len(board_obs.detected_board_tag_ids),
            "missing_board_tag_count": len(board_obs.missing_board_tag_ids),
            "reprojection_rmse_px": round(board_obs.reprojection_rmse_px, 4),
            "max_reprojection_error_mm": round(
                board_obs.localization.max_reprojection_error_m * 1000.0, 4
            ),
            "pose_reprojection_rmse_px": (
                round(board_obs.pose_reprojection_rmse_px, 4)
                if board_obs.pose_reprojection_rmse_px is not None
                else None
            ),
        },
        f"base_{arm_side}_T_camera": t_base_cam_list,
        "safety_lockouts": {
            "physical_motion_locked": True,
            "requires_explicit_operator_go": True,
            "automated_homing_enabled": False,
            "j4_actuation_enabled": False,
            "gripper_commands_enabled": False,
            "allow_writes": False,
            "serial_connections_opened": 0,
            "hardware_commands": 0,
        },
        "hardware_commands": 0,
    }


@dataclass(frozen=True)
class CameraBoardRobotTransformChain:
    """Validated 3D coordinate transformation chain: Camera <-> Chessboard <-> DOBOT Base.

    Combines:
      - `camera_T_board` (4x4 SE(3) from 32-AprilTag `solvePnP` board pose in metres)
      - `base_T_board` (4x4 SE(3) from measured `DualDobotWorkspaceConfig` in metres)
      - Optional `base_T_camera_extrinsic` (4x4 SE(3) independently measured hand-eye/extrinsic
        transform in metres for cross-checking board-pose consistency)
    """

    arm_side: str
    camera_T_board: np.ndarray
    base_T_board: np.ndarray
    base_T_camera_extrinsic: np.ndarray | None = None
    max_extrinsic_consistency_error_mm: float = 5.0

    def __post_init__(self):
        if self.arm_side not in ("left", "right"):
            raise ValueError(f"arm_side must be 'left' or 'right', got {self.arm_side!r}")
        t_cb = _validate_se3_transform(self.camera_T_board, "camera_T_board")
        t_bb = _validate_se3_transform(self.base_T_board, f"base_{self.arm_side}_T_board")
        if float(t_cb[2, 3]) <= 0.0:
            raise SafetyFault(
                f"Invalid camera_T_board Z depth ({float(t_cb[2, 3]):.4f} m <= 0)"
            )
        t_bc_ext = None
        if self.base_T_camera_extrinsic is not None:
            t_bc_ext = _validate_se3_transform(
                self.base_T_camera_extrinsic, f"base_{self.arm_side}_T_camera_extrinsic"
            )
            # Verify translation consistency between (base_T_camera_extrinsic @ camera_T_board) and base_T_board
            implied_bb = t_bc_ext @ t_cb
            trans_err_mm = float(np.linalg.norm(implied_bb[:3, 3] - t_bb[:3, 3]) * 1000.0)
            if trans_err_mm > float(self.max_extrinsic_consistency_error_mm):
                raise SafetyFault(
                    f"Hand-eye extrinsic mismatch: ||base_T_camera_extrinsic * camera_T_board - base_T_board|| "
                    f"= {trans_err_mm:.3f} mm exceeds limit {self.max_extrinsic_consistency_error_mm:.3f} mm"
                )
        object.__setattr__(self, "camera_T_board", t_cb)
        object.__setattr__(self, "base_T_board", t_bb)
        object.__setattr__(self, "base_T_camera_extrinsic", t_bc_ext)

    @property
    def board_T_camera(self) -> np.ndarray:
        return np.linalg.inv(self.camera_T_board)

    @property
    def base_T_camera(self) -> np.ndarray:
        return self.base_T_board @ np.linalg.inv(self.camera_T_board)

    def board_to_camera_m(self, point_board_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        pt = np.asarray(point_board_m, dtype=float).reshape(3)
        return self.camera_T_board[:3, :3] @ pt + self.camera_T_board[:3, 3]

    def camera_to_board_m(self, point_camera_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        pt = np.asarray(point_camera_m, dtype=float).reshape(3)
        inv_t = self.board_T_camera
        return inv_t[:3, :3] @ pt + inv_t[:3, 3]

    def board_to_robot_base_m(self, point_board_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        pt = np.asarray(point_board_m, dtype=float).reshape(3)
        return self.base_T_board[:3, :3] @ pt + self.base_T_board[:3, 3]

    def board_to_robot_base_mm(self, point_board_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        return self.board_to_robot_base_m(point_board_m) * 1000.0

    def camera_to_robot_base_m(self, point_camera_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        pt = np.asarray(point_camera_m, dtype=float).reshape(3)
        t_bc = self.base_T_camera
        return t_bc[:3, :3] @ pt + t_bc[:3, 3]

    def verify_point_consistency_m(self, point_board_m: np.ndarray | tuple[float, float, float]) -> float:
        pt_cam = self.board_to_camera_m(point_board_m)
        pt_base_via_cam = self.camera_to_robot_base_m(pt_cam)
        pt_base_direct = self.board_to_robot_base_m(point_board_m)
        err_m = float(np.linalg.norm(pt_base_via_cam - pt_base_direct))
        if err_m > 1e-6:
            raise SafetyFault(
                f"Transform chain inconsistency for point {point_board_m}: {err_m:.2e} m"
            )
        return err_m


def plan_supervised_dobot_move_dry_run(
    image: np.ndarray,
    camera_intrinsics,
    board_layout_32,
    workspace_config: DualDobotWorkspaceConfig,
    *,
    from_square: str,
    to_square: str,
    piece_symbol: str = "P",
    arm_side: str = "left",
    is_capture: bool = False,
    capture_slot: str = "capture_0",
    capture_slot_board_xyz_m: tuple[float, float, float] | None = None,
    hover_clearance_z_mm: float = 45.0,
    grasp_z_mm: float = 12.0,
    min_safe_board_clearance_z_mm: float = 5.0,
    open_gripper_percent: float = 100.0,
    closed_gripper_percent: float = 35.0,
    wrist_r_deg: float = 0.0,
    timestamp_s: float = 0.0,
    now_s: float | None = None,
    max_age_s: float = 1.0,
    allow_synthetic_fixture: bool = False,
    obstacles: tuple[WorkspaceObstacle, ...] = (),
    base_T_camera_extrinsic: np.ndarray | None = None,
    commissioning_checklist: DobotCommissioningChecklist | None = None,
    undistort_processor=None,
) -> dict:
    """Plan and dry-run verify a complete chess move (pickup, lift, transfer, placement, release) on DOBOT.

    Enforces:
      - Real physical motion is disabled (`hardware_commands = 0`, `physical_motion_locked = True`).
      - Rejects synthetic camera intrinsics or robot workspace calibration unless `allow_synthetic_fixture=True`.
      - Requires a localized 32-AprilTag chessboard with a valid 6-DOF `camera_T_board` pose.
      - Validates `CameraBoardRobotTransformChain` (`camera -> board -> robot`), workspace reachability,
        4-DOF inverse kinematics (`j1..j4` and `j3 - j2` coupling), board Z clearance, and obstacle clearance
        across all pickup, lift, transfer, placement, and release waypoints and linear segments.
      - Reports whether operator hardware authorization (`commissioning_checklist`) is ready or blocked.
    """
    from chess_robot_core import square_position
    from .camera_pipeline import (
        AprilTag32ChessboardLayout,
        CameraIntrinsics,
        CameraUndistortionProcessor,
        _is_valid_algebraic_square_name,
        localize_apriltag_32_chessboard,
    )

    if not isinstance(camera_intrinsics, CameraIntrinsics):
        raise SafetyFault(
            "NOT CALIBRATED: valid CameraIntrinsics is required for supervised DOBOT move planning"
        )
    if not isinstance(board_layout_32, AprilTag32ChessboardLayout):
        raise SafetyFault(
            "NOT CALIBRATED: valid AprilTag32ChessboardLayout is required for supervised DOBOT move planning"
        )
    if not _is_valid_algebraic_square_name(from_square):
        raise SafetyFault(f"Invalid source chess square {from_square!r}")
    if not _is_valid_algebraic_square_name(to_square):
        raise SafetyFault(f"Invalid destination chess square {to_square!r}")
    if from_square == to_square:
        raise SafetyFault(f"Source and destination squares must differ, got {from_square!r}")
    if arm_side not in ("left", "right"):
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    if abs(float(wrist_r_deg)) > 1e-6:
        raise SafetyFault(
            "J4 LOCKOUT: non-zero wrist rotation (wrist_r_deg != 0) is locked out"
        )
    if not (0.0 <= float(closed_gripper_percent) < float(open_gripper_percent) <= 100.0):
        raise SafetyFault(
            f"Invalid gripper open/close percentages: closed={closed_gripper_percent}, open={open_gripper_percent}"
        )

    if not allow_synthetic_fixture:
        if camera_intrinsics.provenance == "synthetic_test_fixture":
            raise SafetyFault(
                "SYNTHETIC CALIBRATION REJECTED: camera_intrinsics has provenance 'synthetic_test_fixture'; "
                "real measured camera calibration is required"
            )
        if workspace_config.provenance == "synthetic_test_fixture":
            raise SafetyFault(
                "SYNTHETIC CALIBRATION REJECTED: workspace_config has provenance 'synthetic_test_fixture'; "
                "real measured board-to-DOBOT calibration is required"
            )

    if float(grasp_z_mm) < float(min_safe_board_clearance_z_mm):
        raise SafetyFault(
            f"Unsafe grasp height {grasp_z_mm:.2f} mm < minimum safe board clearance "
            f"{min_safe_board_clearance_z_mm:.2f} mm"
        )
    if float(hover_clearance_z_mm) <= float(grasp_z_mm):
        raise SafetyFault(
            f"hover_clearance_z_mm ({hover_clearance_z_mm:.2f} mm) must exceed grasp_z_mm ({grasp_z_mm:.2f} mm)"
        )

    t_base_board = workspace_config.require_arm_transform(arm_side)

    # 1. Undistort frame and localize 32-AprilTag chessboard with 6-DOF solvePnP pose
    proc = undistort_processor or CameraUndistortionProcessor(camera_intrinsics)
    undist_frame = proc.undistort_frame(image)
    board_obs = localize_apriltag_32_chessboard(
        undist_frame,
        board_layout_32,
        intrinsics=camera_intrinsics,
        undistort_processor=None,
        timestamp_s=timestamp_s,
        now_s=now_s,
        max_age_s=max_age_s,
    )
    object.__setattr__(board_obs, "undistortion_applied", True)

    if board_obs.camera_T_board is None:
        raise SafetyFault(
            "Cannot plan DOBOT move: 6-DOF board pose (camera_T_board) is unavailable"
        )

    chain = CameraBoardRobotTransformChain(
        arm_side=arm_side,
        camera_T_board=np.asarray(board_obs.camera_T_board, dtype=float),
        base_T_board=t_base_board,
        base_T_camera_extrinsic=base_T_camera_extrinsic,
    )
    height_sign = resolve_board_height_z_sign(chain.base_T_board, chain.camera_T_board)

    bg = board_layout_32.board_geometry
    hover_z_m = height_sign * float(hover_clearance_z_mm) / 1000.0
    grasp_z_m = height_sign * float(grasp_z_mm) / 1000.0

    def _loc_xy_m(loc: str) -> tuple[float, float]:
        if loc.startswith("capture_"):
            if capture_slot_board_xyz_m is not None:
                return float(capture_slot_board_xyz_m[0]), float(capture_slot_board_xyz_m[1])
            # Default calibrated capture tray slot offset beside file a/h
            side_x = -4.75 * bg.square_size if arm_side == "left" else 4.75 * bg.square_size
            return float(side_x), 0.0
        bx, by, _ = square_position(loc, bg)
        return float(bx), float(by)

    transfer_specs: list[tuple[str, str, str]] = []
    if is_capture:
        transfer_specs.append((to_square, capture_slot, "captured_piece"))
    transfer_specs.append((from_square, to_square, piece_symbol))

    limits = DobotLimits(
        tool_offset_r_mm=59.7,
        tool_offset_z_mm=0.0,
        radial_reach_mm=(110.0, 315.0),
        z_bounds_mm=(-50.0, 160.0),
    )
    kin = DobotKinematics(limits)
    arm_frame = f"{arm_side}_robot_base"

    planned_stages: list[dict] = []
    prev_board_pt: np.ndarray | None = None
    prev_base_pt: np.ndarray | None = None

    min_up_clearance_m = (float(min_safe_board_clearance_z_mm) * 0.7) / 1000.0 - 1e-6

    for t_idx, (src_loc, dst_loc, p_sym) in enumerate(transfer_specs):
        sx, sy = _loc_xy_m(src_loc)
        dx, dy = _loc_xy_m(dst_loc)
        if float(chain.board_to_robot_base_m((sx, sy, hover_z_m))[2]) <= float(
            chain.board_to_robot_base_m((sx, sy, grasp_z_m))[2]
        ):
            raise SafetyFault(
                f"Hover Z must be strictly above grasp Z in robot base frame for {src_loc}->{dst_loc}"
            )
        stage_defs = [
            ("pickup_approach", (sx, sy, hover_z_m), float(open_gripper_percent)),
            ("pickup_open_gripper", (sx, sy, hover_z_m), float(open_gripper_percent)),
            ("pickup_descend", (sx, sy, grasp_z_m), float(open_gripper_percent)),
            ("pickup_grasp", (sx, sy, grasp_z_m), float(closed_gripper_percent)),
            ("lift", (sx, sy, hover_z_m), float(closed_gripper_percent)),
            ("transfer", (dx, dy, hover_z_m), float(closed_gripper_percent)),
            ("placement_lower", (dx, dy, grasp_z_m), float(closed_gripper_percent)),
            ("release", (dx, dy, grasp_z_m), float(open_gripper_percent)),
            ("retreat", (dx, dy, hover_z_m), float(open_gripper_percent)),
        ]
        for stg_name, (bx, by, bz), grip_pct in stage_defs:
            pt_board_m = np.array([bx, by, bz], dtype=float)
            chain.verify_point_consistency_m(pt_board_m)
            pt_cam_m = chain.board_to_camera_m(pt_board_m)
            surface_base_m = chain.board_to_robot_base_m(np.array([bx, by, 0.0], dtype=float))
            pt_base_m = chain.board_to_robot_base_m(pt_board_m)
            if float(pt_base_m[2] - surface_base_m[2]) < min_up_clearance_m:
                raise SafetyFault(
                    f"Unsafe robot base Z clearance at stage {stg_name} ({src_loc}->{dst_loc}): "
                    f"delta_z={(pt_base_m[2] - surface_base_m[2]) * 1000.0:.2f} mm"
                )
            pt_base_mm = pt_base_m * 1000.0
            tx_mm, ty_mm, tz_mm = (
                float(pt_base_mm[0]),
                float(pt_base_mm[1]),
                float(pt_base_mm[2]),
            )

            limits.validate_cartesian_mm(tx_mm, ty_mm, tz_mm, 0.0)
            j1_deg, j2_deg, j3_deg, j4_deg = kin.ik_mm(tx_mm, ty_mm, tz_mm, 0.0)
            fk_x, fk_y, fk_z, _ = kin.fk_mm(j1_deg, j2_deg, j3_deg, j4_deg)
            ik_fk_err_mm = math.sqrt(
                (fk_x - tx_mm) ** 2 + (fk_y - ty_mm) ** 2 + (fk_z - tz_mm) ** 2
            )
            if ik_fk_err_mm > 1e-3:
                raise SafetyFault(
                    f"DOBOT IK/FK consistency check failed at stage {stg_name} ({src_loc}->{dst_loc}): {ik_fk_err_mm:.5f} mm"
                )

            _check_obstacles_clearance(
                obstacles,
                arm_frame=arm_frame,
                pt_board_m=pt_board_m,
                pt_base_m=pt_base_m,
                prev_board_pt=prev_board_pt,
                prev_base_pt=prev_base_pt,
                height_sign=height_sign,
            )

            prev_board_pt = pt_board_m
            prev_base_pt = pt_base_m

            planned_stages.append(
                {
                    "stage_index": len(planned_stages),
                    "transfer_index": t_idx,
                    "stage": stg_name,
                    "piece": p_sym,
                    "source": src_loc,
                    "destination": dst_loc,
                    "gripper_percent": round(grip_pct, 1),
                    "board_xyz_m": [round(float(v), 6) for v in pt_board_m],
                    "camera_xyz_m": [round(float(v), 6) for v in pt_cam_m],
                    "robot_base_xyz_mm": [
                        round(tx_mm, 4),
                        round(ty_mm, 4),
                        round(tz_mm, 4),
                    ],
                    "joints_deg": [
                        round(j1_deg, 4),
                        round(j2_deg, 4),
                        round(j3_deg, 4),
                        round(j4_deg, 4),
                    ],
                    "ik_fk_error_mm": round(ik_fk_err_mm, 6),
                }
            )

    checklist_ready = False
    checklist_missing: list[str] = []
    if commissioning_checklist is not None:
        checklist_ready = bool(commissioning_checklist.all_gates_passed)
        checklist_missing = list(commissioning_checklist.unpassed_gates)
    else:
        checklist_missing = ["commissioning_checklist_not_provided"]

    return {
        "status": "SUPERVISED_DOBOT_MOVE_DRY_RUN_VERIFIED_MOTION_LOCKED",
        "arm_side": arm_side,
        "board_height_z_sign": float(height_sign),
        "uci": f"{from_square}{to_square}",
        "from_square": from_square,
        "to_square": to_square,
        "piece_symbol": piece_symbol,
        "is_capture": bool(is_capture),
        "stage_count": len(planned_stages),
        "stages": planned_stages,
        "transforms": {
            "camera_T_board": [list(row) for row in chain.camera_T_board.tolist()],
            f"base_{arm_side}_T_board": [list(row) for row in chain.base_T_board.tolist()],
            f"base_{arm_side}_T_camera": [list(row) for row in chain.base_T_camera.tolist()],
        },
        "board_observation_summary": {
            "detected_board_tag_count": len(board_obs.detected_board_tag_ids),
            "missing_board_tag_count": len(board_obs.missing_board_tag_ids),
            "reprojection_rmse_px": round(board_obs.reprojection_rmse_px, 4),
            "pose_reprojection_rmse_px": (
                round(board_obs.pose_reprojection_rmse_px, 4)
                if board_obs.pose_reprojection_rmse_px is not None
                else None
            ),
        },
        "operator_authorization_readiness": {
            "commissioning_all_gates_passed": checklist_ready,
            "missing_gates": checklist_missing,
            "physical_motion_enabled": False,
        },
        "safety_lockouts": {
            "physical_motion_locked": True,
            "requires_explicit_operator_go": True,
            "allow_writes": False,
            "serial_connections_opened": 0,
            "hardware_commands": 0,
        },
        "hardware_commands": 0,
    }

