"""
poses.py -- the pilot's limb movements (config/telemetry.yaml pilot.poses, docs/specs/step4_mujoco_flight.md §6.2):
where each hinge servo points at a given time, how fast that moves and how it speeds up, all in closed form. A pose
naming a joint the skeleton lacks, or reaching past a joint's limits, is refused before anything flies.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, NamedTuple

from .. import skeleton
from .model import HINGE_AXES


class Reference(NamedTuple):
    """One hinge's planned motion at one time."""

    angle_rad: float
    rate_rad_s: float
    acceleration_rad_s2: float


Schedule = Callable[[float], dict[str, Reference]]   # time since it began (s) -> the moving hinges; the rest stay at 0


class PoseError(ValueError):
    """A pose that names an unknown joint, repeats one, or leaves a joint's limits."""


def joint_limits(spec: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Every hinge's limits (rad), by its name in the model."""
    return {f"{s.name}_{axis}": (float(low), float(high))
            for s in skeleton.segments(spec) if s.joint.startswith("hinge")
            for axis, (low, high) in zip(HINGE_AXES, s.limits_rad)}


def held_joints(spec: Mapping[str, Any]) -> set[str]:
    """The hinges the suit keeps at rest itself (skeleton.Hold), by name in the model."""
    return {f"{s.name}_{axis}" for s in skeleton.segments(spec) if s.hold is not None
            for axis, _ in zip(HINGE_AXES, s.limits_rad)}


def _grown(time_s: float, ramp_s: float) -> Reference:
    """0 to 1 over the ramp along the quintic with no speed and no acceleration at either end, so that the limbs' torque
    is continuous there too."""
    s = min(max(time_s / ramp_s, 0.0), 1.0)
    return Reference(s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s), 30.0 * (s * (1.0 - s)) ** 2 / ramp_s,
                     60.0 * s * (1.0 - s) * (1.0 - 2.0 * s) / ramp_s ** 2)


def _swung(time_s: float, turn: float) -> Reference:
    """sin(turn t); held at 1 when turn is 0 (a pose with no frequency)."""
    if turn == 0.0:
        return Reference(1.0, 0.0, 0.0)
    wave = math.sin(turn * time_s)
    return Reference(wave, turn * math.cos(turn * time_s), -turn * turn * wave)


def schedule(pose: Mapping[str, Any], spec: Mapping[str, Any]) -> Schedule:
    """A checked pose (backend/stream/config.py) over time: it grows from rest over ramp_in_s; with a frequency each
    joint swings between plus and minus its target, without one it holds it."""
    joints, targets, ramp_s = pose["joints"], pose["target_rad"], pose["ramp_in_s"]
    if len(joints) != len(targets) or len(set(joints)) != len(joints):
        raise PoseError(f"each joint needs one target and may be listed once: {joints}, {targets}")
    held = sorted(set(joints) & held_joints(spec))
    if held:
        raise PoseError(f"{held} are held by the suit itself: no pose may move them")
    limits, turn = joint_limits(spec), 2.0 * math.pi * (pose["frequency_hz"] or 0.0)
    for joint, target in zip(joints, targets):
        _within(joint, target, turn != 0.0, limits)

    def at(time_s: float) -> dict[str, Reference]:
        g, w = _grown(time_s, ramp_s), _swung(time_s, turn)
        share = Reference(g[0] * w[0], g[1] * w[0] + g[0] * w[1], g[2] * w[0] + 2.0 * g[1] * w[1] + g[0] * w[2])
        return {joint: Reference(*(part * target for part in share)) for joint, target in zip(joints, targets)}
    return at


def _within(joint: str, target: float, swings: bool, limits: Mapping[str, tuple[float, float]]) -> None:
    """Refuses a joint the skeleton lacks, and a reach (from rest, both ways when it swings) past its limits."""
    if joint not in limits:
        raise PoseError(f"{joint!r} is not a hinge of the skeleton")
    low, high = limits[joint]
    ends = (0.0, target, -target) if swings else (0.0, target)
    if not all(low <= end <= high for end in ends):   # written so that a NaN is refused too
        raise PoseError(f"{joint} would reach {ends} rad, outside its limits [{low}, {high}]")
