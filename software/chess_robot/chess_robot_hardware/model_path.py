"""Offline, supplied-model Cartesian path qualification; never commands motors."""

from dataclasses import dataclass
import numpy as np
from .geometry import vector
from .safety import SafetyFault


@dataclass(frozen=True)
class QualifiedPath:
    times_s: tuple
    positions: tuple
    model_sha256: str
    collision_checks: int
    execution_authorized: bool = False


def cartesian_segment(
    model,
    mapping,
    limits,
    start,
    target_xyz,
    tool_axis,
    *,
    collision_checker,
    joint_order,
    step_m,
    position_tolerance_m,
    axis_tolerance_rad,
):
    """Five-joint IK plus configured gripper, with rest-to-rest microsegments.

    collision_checker(q_degrees_percent) must check the entire robot, fingers,
    carried object and environment for this stage; absence/unknown fails closed.
    This deliberately conservative offline path is NOT a time-optimal planner.
    The caller supplies measured mapping and a reviewed collision implementation.
    """
    if collision_checker is None or not callable(collision_checker):
        raise SafetyFault("Independent whole-robot collision checker required")
    if len(model.names) != 5 or tuple(model.names) != tuple(joint_order):
        raise SafetyFault("Explicit five-joint URDF/servo ordering required")
    if np.any(np.deg2rad(limits.velocity[:5]) > model.velocity):
        raise SafetyFault("Configured speed exceeds the URDF velocity contract")
    if not np.isfinite(step_m) or step_m <= 0:
        raise ValueError("Positive Cartesian resolution required")
    q = limits.position(start)
    target, axis = vector(target_xyz, 3), vector(tool_axis, 3)
    if (
        not np.isfinite([position_tolerance_m, axis_tolerance_rad]).all()
        or min(position_tolerance_m, axis_tolerance_rad) <= 0
    ):
        raise ValueError("Explicit finite endpoint tolerances required")
    if abs(np.linalg.norm(axis) - 1) > 1e-9:
        raise ValueError("Unit tool axis required")
    start_pose = model.fk(mapping.to_model(q[:5]))
    origin = start_pose[:3, 3]
    if np.arccos(np.clip(start_pose[:3, 2] @ axis, -1, 1)) > axis_tolerance_rad:
        raise SafetyFault("Starting tool axis disagrees with Cartesian task")
    states, times, checks = [tuple(q)], [0.0], 0

    def validate(point):
        nonlocal checks
        limits.position(point)
        pose = model.fk(mapping.to_model(point[:5]))
        span = target - origin
        alpha = (
            0.0
            if np.linalg.norm(span) == 0
            else np.clip((pose[:3, 3] - origin) @ span / (span @ span), 0, 1)
        )
        if (
            np.linalg.norm(pose[:3, 3] - (origin + alpha * span)) > position_tolerance_m
            or np.arccos(np.clip(pose[:3, 2] @ axis, -1, 1)) > axis_tolerance_rad
        ):
            raise SafetyFault("Interpolated tool path deviates from Cartesian contract")
        checks += 1
        if collision_checker(tuple(point)) is not True:
            raise SafetyFault("Collision check rejected or returned unknown")

    validate(q)
    count = max(1, int(np.ceil(np.linalg.norm(target - origin) / step_m)))
    for i in range(1, count + 1):
        xyz = origin + (target - origin) * (i / count)
        solved = model.ik(
            xyz,
            axis,
            mapping.to_model(q[:5]),
            position_tolerance=position_tolerance_m,
            axis_tolerance=axis_tolerance_rad,
        )
        end = np.r_[mapping.to_servo(solved), q[5]]
        segment = limits.trajectory(q, end)
        offset = times[-1]
        for t, point in segment[1:]:
            validate(point)
            times.append(offset + t)
            states.append(tuple(point))
        q = end
    if (
        np.linalg.norm(model.fk(mapping.to_model(q[:5]))[:3, 3] - target)
        > position_tolerance_m
    ):
        raise SafetyFault("Final Cartesian endpoint mismatch")
    return QualifiedPath(tuple(times), tuple(states), model.sha256, checks)
