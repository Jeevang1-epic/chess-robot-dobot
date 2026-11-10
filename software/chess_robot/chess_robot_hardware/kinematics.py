"""Model-supplied URDF FK/IK. No assumed SO-101 dimensions or zero offsets."""

import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import vector
from .safety import SafetyFault


class URDFKinematics:
    """Serial fixed/revolute chain with position + tool-axis IK (five constraints).

    Joint inputs here are radians in URDF coordinates, NOT LeRobot degrees.
    Servo zero/direction calibration is a separate measured mapping.
    This solver provides no whole-robot collision certificate.
    """

    def __init__(self, xml, base, tip):
        self.sha256 = hashlib.sha256(xml.encode()).hexdigest()
        root = ET.fromstring(xml)
        links = {e.attrib["name"] for e in root.findall("link")}
        if base not in links or tip not in links or base == tip:
            raise ValueError("Unknown base/tool frame")
        by_child = {}
        for joint in root.findall("joint"):
            child = joint.find("child").attrib["link"]
            if child in by_child:
                raise ValueError("Multiple joint parents")
            by_child[child] = joint
        chain, seen, current = [], set(), tip
        while current != base:
            if current in seen or current not in by_child:
                raise ValueError("Disconnected/cyclic URDF chain")
            seen.add(current)
            joint = by_child[current]
            chain.append(joint)
            current = joint.find("parent").attrib["link"]
        self.chain, self.names, self.lower, self.upper = [], [], [], []
        self.velocity = []
        for joint in reversed(chain):
            kind = joint.attrib["type"]
            if kind not in ("revolute", "fixed") or joint.find("mimic") is not None:
                raise ValueError(
                    "Only explicit bounded revolute/fixed arm chains supported"
                )
            origin = joint.find("origin")
            attr = {} if origin is None else origin.attrib
            xyz = vector([float(x) for x in attr.get("xyz", "0 0 0").split()], 3)
            rpy = vector([float(x) for x in attr.get("rpy", "0 0 0").split()], 3)
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = Rotation.from_euler("xyz", rpy).as_matrix(), xyz
            axis = np.zeros(3)
            if kind == "revolute":
                element = joint.find("axis")
                axis = vector(
                    [
                        float(x)
                        for x in (
                            element.attrib.get("xyz", "1 0 0")
                            if element is not None
                            else "1 0 0"
                        ).split()
                    ],
                    3,
                )
                if abs(np.linalg.norm(axis) - 1) > 1e-9:
                    raise ValueError("Joint axis must be unit length")
                limit = joint.find("limit")
                if limit is None:
                    raise ValueError("Explicit joint bounds required")
                lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                speed = float(limit.attrib.get("velocity", "nan"))
                if not np.isfinite([lo, hi, speed]).all() or lo >= hi or speed <= 0:
                    raise ValueError("Invalid URDF joint limits")
                self.names.append(joint.attrib["name"])
                self.lower.append(lo)
                self.upper.append(hi)
                self.velocity.append(speed)
            self.chain.append((t, axis, kind))
        if not self.names:
            raise ValueError("No active arm joints")

    def fk(self, q):
        q = vector(q, len(self.names))
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise SafetyFault("URDF joint bounds")
        t, i = np.eye(4), 0
        for origin, axis, kind in self.chain:
            t = t @ origin
            if kind == "revolute":
                rot = np.eye(4)
                rot[:3, :3] = Rotation.from_rotvec(axis * q[i]).as_matrix()
                t, i = t @ rot, i + 1
        return t

    def ik(self, xyz, tool_axis, seed, *, position_tolerance, axis_tolerance):
        xyz, axis, seed = (
            vector(xyz, 3),
            vector(tool_axis, 3),
            vector(seed, len(self.names)),
        )
        if abs(np.linalg.norm(axis) - 1) > 1e-9:
            raise ValueError("Tool axis must be unit length")
        if (
            not np.isfinite([position_tolerance, axis_tolerance]).all()
            or min(position_tolerance, axis_tolerance) <= 0
        ):
            raise ValueError("Positive explicit IK tolerances required")
        self.fk(seed)

        def residual(q):
            t = self.fk(q)
            return np.r_[
                (t[:3, 3] - xyz) / position_tolerance,
                (t[:3, 2] - axis) / axis_tolerance,
            ]

        fit = least_squares(
            residual,
            seed,
            bounds=(self.lower, self.upper),
            max_nfev=300,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        t = self.fk(fit.x)
        angle = np.arccos(np.clip(t[:3, 2] @ axis, -1, 1))
        if (
            not fit.success
            or np.linalg.norm(t[:3, 3] - xyz) > position_tolerance
            or angle > axis_tolerance
        ):
            raise SafetyFault("IK endpoint unreachable within explicit tolerances")
        return fit.x


class ServoMapping:
    """q_urdf = direction * radians(lerobot_degrees - measured_zero_degrees)."""

    def __init__(self, zero_degrees, directions):
        self.zero, self.sign = vector(zero_degrees, 5), vector(directions, 5)
        if not np.isin(self.sign, [-1, 1]).all():
            raise ValueError("Servo directions must be +/-1")

    def to_model(self, degrees):
        return self.sign * np.deg2rad(vector(degrees, 5) - self.zero)

    def to_servo(self, radians):
        return self.zero + self.sign * np.rad2deg(vector(radians, 5))
