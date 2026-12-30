"""
pilot.py -- flies high-level goals (hover, waypoint, land, abort) as thrust requests.

The pilot is a brain: what it returns goes to ClosedLoop.tick, so every request
passes the compiled safety limiter. It never touches the world.

- Vertical: AltitudeHold, the controller every runner uses (bumpless: a new goal
  moves its target, the reference keeps flowing from where it is).
- Lateral (the horizontal plane): the same idea in 2D. The speed goal points at
  the target, never faster than lets the suit stop there with the lateral
  acceleration it has, so it does not overshoot; that acceleration is capped so
  the thrust tilts at most tilt_fraction of the envelope's max_tilt_rad.
- Heading: the command turns the short way toward the goal's heading, never faster than turn_rate_fraction of the
  envelope's max_angular_rate_rad_s. A half turn asked in one tick spins past that rate into the failsafe.
- Land: the vertical target is the floor, and floor_penetration_m under it for the last wow_contact_gap_m once the suit is hardly
  drifting (max_drift_m_s), so that it arrives there and does not creep; once it is down, engines idle, and while the limiter's ground idle holds them (observe()) the altitude hold starts afresh.
- Abort: the pilot goes silent, so the limiter's watchdog flies its own failsafe descent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional

import numpy as np

from ..aerodynamics.control.altitude_hold import AltitudeHold
from ..safety.abi import Limit
from ..safety.limiter import SafetyStatus
from .world import BodyState

UP_INDEX = 1                      # Y is up
LATERAL = np.array([0, 2])        # x and z: the horizontal plane


class GoalKind(Enum):
    PARKED = "parked"
    HOVER = "hover"
    WAYPOINT = "waypoint"
    LAND = "land"
    ABORT = "abort"
    HOLD = "hold"


def heading_of(attitude: Any) -> float:
    """The turn about world up in a (w, x, y, z) attitude, rad in [-pi, pi]."""
    w, _, y, _ = attitude
    return math.remainder(2.0 * math.atan2(y, w), 2.0 * math.pi)


@dataclass(frozen=True)
class GoalRequest:
    """What was asked: altitude for HOVER, position for WAYPOINT, nothing for the others; any may ask for a heading."""

    kind: GoalKind
    sequence: int = 0
    altitude_m: Optional[float] = None
    position_m: Optional[tuple[float, float, float]] = None
    heading_rad: Optional[float] = None   # None: keep the one being flown


@dataclass(frozen=True)
class Goal:
    """What is being flown: the request resolved against the state it arrived in."""

    kind: GoalKind
    sequence: int
    target_m: Optional[np.ndarray]


class Pilot:
    def __init__(self, spec: Mapping[str, Any], envelope: Mapping[str, float], gains: Mapping[str, float]):
        self.mass, self.gravity = spec["mass_kg"], spec["gravity_m_s2"]
        self.floor_m, self.idle_n, self._landing = envelope["min_altitude_m"], envelope["min_thrust_n"], gains["landing"]
        self._near_m = envelope["min_altitude_m"] + envelope["wow_contact_gap_m"]
        w, zeta = gains["natural_frequency_rad_s"], gains["damping_ratio"]
        self._vertical = AltitudeHold.from_response(0.0, w, zeta, gains["integral_ratio"], envelope["max_thrust_n"])
        self._speed_per_m, self._rate_gain = w / (2.0 * zeta), 2.0 * zeta * w
        self._tan_tilt = math.tan(gains["tilt_fraction"] * envelope["max_tilt_rad"])
        self._turn_rate = gains["turn_rate_fraction"] * envelope["max_angular_rate_rad_s"]
        self.heading_rad = self._heading_goal = 0.0   # commanded now, and where it is turning to
        self.goal = Goal(GoalKind.PARKED, 0, None)

    def start(self, state: BodyState) -> None:
        """The goal before any intent: idle on the ground, or hold where the suit is if airborne."""
        self.heading_rad = self._heading_goal = heading_of(state.attitude)
        kind = GoalKind.PARKED if state.on_ground else GoalKind.HOLD
        self.set_goal(GoalRequest(kind), state)

    def set_goal(self, request: GoalRequest, state: BodyState) -> Goal:
        target = self._target(request, state)
        flying = self.goal.kind not in (GoalKind.PARKED, GoalKind.ABORT)
        if target is not None:
            if not flying:
                self._vertical.reset()  # bumpless start from the suit's state
            self._vertical.target_altitude = float(target[UP_INDEX])
        if request.heading_rad is not None:
            self._heading_goal = float(request.heading_rad)
        self.goal = Goal(request.kind, request.sequence, target)
        return self.goal

    def _target(self, request: GoalRequest, state: BodyState) -> Optional[np.ndarray]:
        here = np.array(state.position_m, dtype=float)
        if request.kind in (GoalKind.PARKED, GoalKind.ABORT):
            return None
        if request.kind is GoalKind.WAYPOINT:
            return np.array(request.position_m, dtype=float)
        altitude = {GoalKind.HOVER: request.altitude_m, GoalKind.LAND: self.floor_m}.get(request.kind)
        if altitude is not None:
            here[UP_INDEX] = altitude
        return here

    def observe(self, status: SafetyStatus) -> None:
        """What the limiter did with this tick's thrust. Landed and idled, the altitude hold forgets its integral and its
        reference: the target under the floor would wind them down, and the next takeoff would start late."""
        if self.goal.kind is GoalKind.LAND and Limit.LIMIT_GROUND_IDLE in status.limits:
            self._vertical.reset()

    def heading(self, dt: float) -> float:
        """The heading to command this tick (rad), turned toward the goal's. Call once per control tick."""
        left = math.remainder(self._heading_goal - self.heading_rad, 2.0 * math.pi)
        step = max(-self._turn_rate * dt, min(self._turn_rate * dt, left))
        self.heading_rad = math.remainder(self.heading_rad + step, 2.0 * math.pi)
        return self.heading_rad

    def thrust(self, state: BodyState, dt: float) -> Optional[np.ndarray]:
        """World-frame thrust request (N), or None: silent, so the limiter's failsafe takes over."""
        kind, target = self.goal.kind, self.goal.target_m
        if kind is GoalKind.ABORT:
            return None
        if target is None or kind is GoalKind.PARKED or (kind is GoalKind.LAND and state.on_ground):
            return self._idle()
        if kind is GoalKind.LAND:
            self._vertical.target_altitude = self._landing_target_m(state, target)
        vertical = self._vertical.thrust(state.as_array(), self.mass, self.gravity, dt)
        command = np.zeros(3)
        command[UP_INDEX] = vertical
        command[LATERAL] = self.mass * self._lateral_acceleration(state, target, max(vertical, 0.0) / self.mass)
        return command

    def _landing_target_m(self, state: BodyState, target: np.ndarray) -> float:
        speed = float(np.linalg.norm(state.velocity_mps[LATERAL]))
        coming = self._speed_per_m * float(np.linalg.norm(target[LATERAL] - state.position_m[LATERAL]))
        settled = float(state.position_m[UP_INDEX]) <= self._near_m and speed + coming <= self._landing["max_drift_m_s"]
        return float(target[UP_INDEX]) - (self._landing["floor_penetration_m"] if settled else 0.0)

    def _idle(self) -> np.ndarray:
        command = np.zeros(3)
        command[UP_INDEX] = self.idle_n
        return command

    def _lateral_acceleration(self, state: BodyState, target: np.ndarray, vertical_accel: float) -> np.ndarray:
        """Horizontal acceleration toward the target: no overshoot, tilt within the pilot's share."""
        limit = vertical_accel * self._tan_tilt
        offset = target[LATERAL] - state.position_m[LATERAL]
        distance = float(np.linalg.norm(offset))
        speed_goal = min(self._speed_per_m * distance, math.sqrt(limit * distance)) if distance > 0 else 0.0
        wanted_velocity = offset / distance * speed_goal if distance > 0 else np.zeros(2)
        acceleration = self._rate_gain * (wanted_velocity - state.velocity_mps[LATERAL])
        size = float(np.linalg.norm(acceleration))
        return acceleration if size <= limit or size == 0 else acceleration * (limit / size)
