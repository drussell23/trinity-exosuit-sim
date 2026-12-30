"""
skeleton.py -- the suit's articulated body and thrusters from config/suit_spec.yaml, mirrored and checked.

The spec writes the left side once (names ending _l); this module makes the right side by mirroring across the
body's x = 0 plane, so the two sides cannot drift. Every reader of the body goes through here: the MuJoCo
model (backend/sim3d/model.py), its parity check, and the look's rig (assets/exosuit/design.py, decision D1).

Frame: this repo's Y-up body frame at the rest pose, origin at the soles' centre, x to the suit's left, +z front.
Mirroring negates x for points and polar vectors (positions, thrust axes). A hinge's angle range about x is
unchanged, and its ranges about y and z become [-high, -low]: a reflection reverses rotations about the axes
that lie in the mirror plane.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

import numpy as np

LEFT, RIGHT = "_l", "_r"
AXES = {"free": 0, "fixed": 0, "hinge": 1, "hinge3": 3}   # joint kind: hinge axes (x; x, y, z)
UNIT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Box:
    size: tuple[float, float, float]     # full extents along x, y, z
    centre: tuple[float, float, float]   # body frame, rest pose


@dataclass(frozen=True)
class Hold:
    """A joint the suit keeps at rest itself: a stiff servo that gives past its largest torque."""

    stiffness_nm_per_rad: float
    damping_nms_per_rad: float
    max_torque_nm: float
    inertia_kg_m2: float                 # its drive's own, felt only when the joint turns


@dataclass(frozen=True)
class Drive:
    """What moves a held joint while its hold is open."""

    max_torque_nm: float
    damping_nms_per_rad: float           # its gear's drag, inside that torque


@dataclass(frozen=True)
class Segment:
    name: str
    parent: Optional[str]
    head: str                            # joint the segment hangs from (its body's origin)
    tail: str
    mass_kg: float
    joint: str                           # free, fixed, hinge or hinge3
    limits_rad: tuple[tuple[float, float], ...]
    capsule_radius_m: Optional[float]
    box: Optional[Box]
    hold: Optional[Hold]                 # None: the pilot's muscles hold it (skeleton.servo)
    drive: Optional[Drive]               # None: its hold never opens


@dataclass(frozen=True)
class Thruster:
    name: str
    segment: str
    exit_m: tuple[float, float, float]
    axis: tuple[float, float, float]
    exit_diameter_m: float
    cone_half_angle_rad: float
    max_thrust_n: float
    min_thrust_n: float
    max_thrust_slew_n_per_s: float
    gimbal_rate_rad_s: float
    thrust_time_constant_s: float
    mass_kg: float


def mirrored(name: str) -> str:
    """The right side's name for a left-side name; any other name unchanged."""
    return name[: -len(LEFT)] + RIGHT if name.endswith(LEFT) else name


def _flip(point: Sequence[float]) -> tuple[float, float, float]:
    return (-float(point[0]), float(point[1]), float(point[2]))


def joints(spec: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Every joint's rest position, right side included."""
    found: dict[str, np.ndarray] = {}
    for row in spec["skeleton"]["joints"]:
        found[row["name"]] = np.array(row["at"], float)
        if row["name"].endswith(LEFT):
            found[mirrored(row["name"])] = np.array(_flip(row["at"]))
    return found


def _segment(row: Mapping[str, Any]) -> Segment:
    box = row["box_m"]
    return Segment(row["name"], row["parent"], row["from"], row["to"], row["mass_kg"], row["joint"],
                   tuple(tuple(pair) for pair in row["limits_rad"]), row["capsule_radius_m"],
                   Box(tuple(box["size"]), tuple(box["centre"])) if box else None,
                   Hold(**row["hold"]) if row["hold"] else None, Drive(**row["drive"]) if row["drive"] else None)


def _mirror_segment(segment: Segment) -> Segment:
    limits = tuple(pair if axis == 0 else (-pair[1], -pair[0]) for axis, pair in enumerate(segment.limits_rad))
    box = replace(segment.box, centre=_flip(segment.box.centre)) if segment.box else None
    parent = mirrored(segment.parent) if segment.parent is not None else None
    return replace(segment, name=mirrored(segment.name), parent=parent, head=mirrored(segment.head),
                   tail=mirrored(segment.tail), limits_rad=limits, box=box)


def segments(spec: Mapping[str, Any]) -> list[Segment]:
    """Every segment, right side included, each listed after its parent (the spec's order, then mirrors)."""
    found: list[Segment] = []
    for row in spec["skeleton"]["segments"]:
        found.append(_segment(row))
        if row["name"].endswith(LEFT):
            found.append(_mirror_segment(found[-1]))
    return found


def thrusters(spec: Mapping[str, Any]) -> list[Thruster]:
    """Every thruster, right side included."""
    found: list[Thruster] = []
    for row in spec["thrusters"]:
        made = Thruster(**{**row, "exit_m": tuple(row["exit_m"]), "axis": tuple(row["axis"])})
        found.append(made)
        if row["name"].endswith(LEFT):
            found.append(replace(made, name=mirrored(made.name), segment=mirrored(made.segment),
                                 exit_m=_flip(made.exit_m), axis=_flip(made.axis)))
    return found


def _duplicates(names: Sequence[str], what: str) -> list[str]:
    return [f"{what} {name!r} is defined twice" for name in sorted({n for n in names if names.count(n) > 1})]


def _segment_problems(segment: Segment, known_joints: set[str], known_segments: set[str]) -> list[str]:
    found = [f"segment {segment.name}: unknown joint {j!r}" for j in (segment.head, segment.tail) if j not in known_joints]
    if (segment.parent is None) != (segment.joint == "free"):
        found.append(f"segment {segment.name}: the free joint belongs to the one segment with no parent")
    if segment.parent is not None and segment.parent not in known_segments:
        found.append(f"segment {segment.name}: unknown parent {segment.parent!r}")
    if len(segment.limits_rad) != AXES[segment.joint]:
        found.append(f"segment {segment.name}: a {segment.joint} joint takes {AXES[segment.joint]} limit pairs")
    found += [f"segment {segment.name}: limit {pair} is not low < high" for pair in segment.limits_rad
              if not pair[0] < pair[1]]
    if segment.hold is not None and not segment.limits_rad:
        found.append(f"segment {segment.name}: a {segment.joint} joint has nothing to hold")
    if segment.drive is not None and segment.hold is None:
        found.append(f"segment {segment.name}: a drive needs a hold to take over when it has no power")
    if (segment.capsule_radius_m is None) == (segment.box is None):
        found.append(f"segment {segment.name}: give exactly one shape, capsule_radius_m or box_m")
    return found


def _order_problems(found: Sequence[Segment]) -> list[str]:
    seen: set[str] = set()
    problems = []
    for segment in found:
        if segment.parent is not None and segment.parent not in seen:
            problems.append(f"segment {segment.name} is listed before its parent {segment.parent}")
        seen.add(segment.name)
    return problems


def _thruster_problems(thruster: Thruster, known_segments: set[str]) -> list[str]:
    found = [] if thruster.segment in known_segments else [f"thruster {thruster.name}: unknown segment {thruster.segment!r}"]
    if abs(math.hypot(*thruster.axis) - 1.0) > UNIT_TOLERANCE:
        found.append(f"thruster {thruster.name}: axis {thruster.axis} is not a unit vector")
    if not 0.0 < thruster.cone_half_angle_rad < math.pi / 2:
        found.append(f"thruster {thruster.name}: cone_half_angle_rad must be in (0, pi/2)")
    if thruster.min_thrust_n > thruster.max_thrust_n:
        found.append(f"thruster {thruster.name}: min_thrust_n above max_thrust_n")
    return found


def rig(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The look's rig (decision D1): the suit's height, each segment as a bone from its head joint to its tail
    joint, and each thruster's exit, axis and keep-out radius (its exit radius plus thruster_keep_out's margin), in the
    look's frame (Z up, facing -Y: the MuJoCo frame, converted only by sim3d/frames.py). JSON-ready."""
    from .sim3d.frames import to_mujoco
    at = joints(spec)
    bones = [{"name": s.name, "parent": s.parent, "head": [float(v) for v in to_mujoco(at[s.head])],
              "tail": [float(v) for v in to_mujoco(at[s.tail])]} for s in segments(spec)]
    margin = spec["thruster_keep_out"]["keep_out_margin_m"]
    nozzles = [{"name": t.name, "segment": t.segment, "exit": [float(v) for v in to_mujoco(t.exit_m)],
                "axis": [float(v) for v in to_mujoco(t.axis)], "radius_m": t.exit_diameter_m / 2.0 + margin}
               for t in thrusters(spec)]
    return {"height_m": spec["body"]["height_m"], "bones": bones, "thrusters": nozzles}


def ground_points(spec: Mapping[str, Any]) -> list[tuple[str, Segment]]:
    """Each ground point's joint with the segment that ends at it (the segment carries its site)."""
    found = segments(spec)
    return [(joint, next(s for s in found if s.tail == joint)) for joint in spec["skeleton"]["ground_points"]]


def _ground_problems(spec: Mapping[str, Any], found: Sequence[Segment]) -> list[str]:
    tails = [s.tail for s in found]
    return [f"ground point {joint!r} is not the end of exactly one segment"
            for joint in spec["skeleton"]["ground_points"] if tails.count(joint) != 1]


def total_mass_kg(spec: Mapping[str, Any]) -> float:
    return math.fsum([s.mass_kg for s in segments(spec)] + [t.mass_kg for t in thrusters(spec)])


def problems(spec: Mapping[str, Any]) -> list[str]:
    """Every way the skeleton and thrusters contradict themselves or the spec's total mass (empty: none)."""
    found_segments, found_thrusters = segments(spec), thrusters(spec)
    names = [s.name for s in found_segments]
    rows = [row["name"] for row in spec["skeleton"]["joints"]]
    joint_names = rows + [mirrored(name) for name in rows if name.endswith(LEFT)]
    found = (_duplicates(joint_names, "joint") + _duplicates(names, "segment")
             + _duplicates([t.name for t in found_thrusters], "thruster"))
    for segment in found_segments:
        found += _segment_problems(segment, set(joints(spec)), set(names))
    found += _order_problems(found_segments) + _ground_problems(spec, found_segments)
    for thruster in found_thrusters:
        found += _thruster_problems(thruster, set(names))
    if not math.isclose(total_mass_kg(spec), spec["mass_kg"], rel_tol=0.0, abs_tol=1e-9):
        found.append(f"segments plus thrusters weigh {total_mass_kg(spec)!r} kg, not mass_kg {spec['mass_kg']!r}")
    return found
