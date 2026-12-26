# File: backend/aerodynamics/flight_models/flight_dynamics.py

"""
flight_dynamics.py

3-DOF point-mass flight model for the exosuit:
- Every input is a force in newtons and is divided by mass exactly once: F = m a
- Lift and drag come from the shared aerodynamic model (aerodynamic_forces.py)
- Thrust: a scalar acts along the world up axis; a 3-vector acts as given
- The ground is a rigid boundary with Coulomb friction. Contact events inside a
  step (touchdown; friction bringing a slide to rest) are located to float
  precision and resolved there, then the rest of the step continues, with the
  ground supporting the suit until thrust or lift carries it off
- State [x, y, z, vx, vy, vz] (Y up) is integrated with 4th-order Runge-Kutta
"""
import math
from typing import Callable, NamedTuple, Optional

import numpy as np

from ..environmental_effects.ground import Ground, along_plane
from ..utils.constants import UP_AXIS, g0
from .aerodynamic_forces import (
    DEFAULT_STALL_ANGLE,
    aerodynamic_forces as _aerodynamic_forces,
    compute_drag_coefficient,
    compute_lift_coefficient,
)

# Each bisection halving pins one more bit of the touchdown time, so this many
# reach the full precision of a float. The same bound caps touchdowns per step:
# bounces shrink geometrically, so more than this cannot be told apart in time.
_FLOAT_BITS = np.finfo(float).nmant + 1


class _Event(NamedTuple):
    """A contact event inside a step: has it happened by this state, and how to resolve it."""
    happened: Callable[[np.ndarray], bool]
    resolve: Callable[[np.ndarray, float], np.ndarray]  # (state at the event, time left in step)


def _thrust_force(thrust) -> np.ndarray:
    """Thrust in newtons: a scalar acts along the world up axis, a 3-vector as given."""
    force = np.asarray(thrust, dtype=float)
    if force.shape not in ((), (3,)) or not np.all(np.isfinite(force)):
        raise ValueError(f"thrust must be a finite scalar or 3-vector in newtons, got {thrust!r}")
    return float(force) * UP_AXIS if force.ndim == 0 else force


def _checked_duration(dt) -> float:
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be a positive finite number of seconds, got {dt!r}")
    return dt


class FlightDynamics:
    def __init__(
        self,
        mass: float,
        wing_area: float,
        Cl0: float,
        Cld_alpha: float,
        Cd0: float,
        k: float,
        gravity: float = g0,
        stall_angle: float = DEFAULT_STALL_ANGLE,
        ground: Optional[Ground] = None,
    ):
        """
        :param mass: suit mass (kg)
        :param wing_area: reference area for lift/drag (m^2)
        :param Cl0: lift coefficient at zero angle of attack
        :param Cld_alpha: lift slope per radian
        :param Cd0: drag coefficient at zero lift
        :param k: induced drag factor
        :param gravity: gravitational acceleration (m/s^2), standard gravity by default
        :param stall_angle: angle of attack where lift saturates (rad)
        :param ground: lower boundary; a flat inelastic plane at altitude 0 by default
        """
        if not (math.isfinite(mass) and mass > 0.0):
            raise ValueError(f"mass must be positive and finite, got {mass!r}")
        if not (math.isfinite(gravity) and gravity >= 0.0):
            raise ValueError(f"gravity must be non-negative and finite, got {gravity!r}")
        self.mass = mass
        self.S = wing_area
        self.Cl0 = Cl0
        self.Cld_alpha = Cld_alpha
        self.Cd0 = Cd0
        self.k = k
        self.g = gravity
        self.stall_angle = stall_angle
        self.ground = ground if ground is not None else Ground()

    def aerodynamic_coeffs(self, alpha: float) -> tuple[float, float]:
        """Lift (Cl) and drag (Cd) coefficients for an angle of attack, with stall."""
        Cl = compute_lift_coefficient(self.Cl0, self.Cld_alpha, alpha, self.stall_angle)
        return Cl, compute_drag_coefficient(self.Cd0, self.k, Cl)

    def aerodynamic_forces(
        self, velocity: np.ndarray, alpha: float, altitude: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Lift and drag force vectors (N) in world frame, from the shared model."""
        return _aerodynamic_forces(
            velocity, alpha, altitude, self.S, self.Cl0, self.Cld_alpha, self.Cd0, self.k,
            stall_angle=self.stall_angle,
        )

    def applied_force(self, state: np.ndarray, control: dict) -> np.ndarray:
        """Sum of lift, drag, thrust and gravity (N) before the ground reacts."""
        position, velocity = state[:3], state[3:]
        lift, drag = self.aerodynamic_forces(
            velocity, float(control.get("alpha", 0.0)), float(np.dot(position, UP_AXIS))
        )
        weight = -self.mass * self.g * UP_AXIS
        return lift + drag + weight + _thrust_force(control.get("thrust", 0.0))

    def derivatives(self, state: np.ndarray, control: dict) -> np.ndarray:
        """
        Time-derivatives [dx, dy, dz, dvx, dvy, dvz] of the state.
        :param state: [x, y, z, vx, vy, vz]
        :param control: {'thrust': N (scalar along up, or 3-vector), 'alpha': rad}
        """
        position, velocity = state[:3], state[3:]
        force = self.applied_force(state, control)
        force = force + self.ground.reaction(position, velocity, force)
        return np.concatenate([velocity, force / self.mass])

    def _rk4_path(self, state: np.ndarray, control: dict, dt: float) -> list[np.ndarray]:
        """
        One RK4 step as the states it visits: the three intermediate stage states,
        then the end state (last). Events are checked on all of them, because a force
        that switches inside the step (friction at zero slip) can make the stages
        cancel so the end state alone shows nothing happened.
        """
        k1 = self.derivatives(state, control)
        s2 = state + 0.5 * dt * k1
        k2 = self.derivatives(s2, control)
        s3 = state + 0.5 * dt * k2
        k3 = self.derivatives(s3, control)
        s4 = state + dt * k3
        k4 = self.derivatives(s4, control)
        return [s2, s3, s4, state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)]

    def _above_ground(self, state: np.ndarray) -> bool:
        return self.ground.clearance(state[:3]) >= 0.0

    def _touch_down(self, state: np.ndarray) -> np.ndarray:
        return np.concatenate(self.ground.touchdown(state[:3], state[3:]))

    def _bounces_finish_within(self, state: np.ndarray, control: dict, duration: float) -> bool:
        """
        True when the bounces that follow this touchdown all end within `duration`.
        Under constant downward acceleration a, a rebound at speed v starts bounces of
        flight time 2v/a shrinking by the restitution e each time; their sum is the
        exact limit (2v/a) / (1 - e). An elastic ground (e = 1) never finishes.
        """
        rebound = float(np.dot(state[3:], UP_AXIS))
        pull_down = -float(np.dot(self.applied_force(state, control), UP_AXIS)) / self.mass
        if rebound <= 0.0 or pull_down <= 0.0 or self.ground.restitution >= 1.0:
            return False
        return (2.0 * rebound / pull_down) / (1.0 - self.ground.restitution) <= duration

    def _land(self, state: np.ndarray, control: dict, remaining: float) -> np.ndarray:
        """Touchdown state; at rest on the ground if its bounces end within the step."""
        landed = self._touch_down(state)
        if self._bounces_finish_within(landed, control, remaining):
            landed[3:] -= float(np.dot(landed[3:], UP_AXIS)) * UP_AXIS
        return landed

    def _last_before(self, state: np.ndarray, control: dict, dt: float,
                     happened: Callable[[np.ndarray], bool]) -> tuple[float, np.ndarray]:
        """
        Latest time in [0, dt) before an event has happened, found by bisection to
        float precision, and the state at that time.
        """
        before_time, before_state, after_time = 0.0, state, dt
        for _ in range(_FLOAT_BITS):
            mid = 0.5 * (before_time + after_time)
            if mid in (before_time, after_time):
                break
            trial = self._rk4_path(state, control, mid)
            if any(happened(visited) for visited in trial):
                after_time = mid
            else:
                before_time, before_state = mid, trial[-1]
        return before_time, before_state

    def _sliding_on_ground(self, state: np.ndarray) -> bool:
        return self.ground.supports(state[:3], state[3:]) and bool(along_plane(state[3:]).any())

    def _stop_sliding(self, state: np.ndarray) -> np.ndarray:
        stopped = state.copy()
        stopped[3:] -= along_plane(stopped[3:])
        return stopped

    def _event_between(self, state: np.ndarray, path: list[np.ndarray], control: dict) -> Optional[_Event]:
        """
        The contact event a step from `state` crossed anywhere along its RK4 path, if any:
        touchdown (it went below ground), or friction stopping a slide (the in-plane
        velocity turned against where it started; friction can stop a slide, never reverse it).
        """
        below = lambda s: not self._above_ground(s)  # noqa: E731
        if any(below(visited) for visited in path):
            return _Event(below, lambda s, rest: self._land(s, control, rest))
        if self._sliding_on_ground(state):
            start = along_plane(state[3:])
            def reversed_(s: np.ndarray) -> bool:
                return self.ground.supports(s[:3], s[3:]) and float(np.dot(along_plane(s[3:]), start)) <= 0.0
            if any(reversed_(visited) for visited in path):
                return _Event(reversed_, lambda s, _rest: self._stop_sliding(s))
        return None

    def _checked_state(self, state) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError("state must be a finite 6-vector [x, y, z, vx, vy, vz]")
        if not self._above_ground(state):
            raise ValueError(
                f"state is {-self.ground.clearance(state[:3])!r} m below the ground at "
                f"altitude {self.ground.altitude!r} m"
            )
        return state

    def step(self, state: np.ndarray, control: dict, dt: float) -> np.ndarray:
        """
        Advance the state by dt with 4th-order Runge-Kutta, never through the ground
        and never with friction reversing a slide. A contact event inside the step is
        located, resolved there, and the remainder of the step integrated from it.
        :param state: current state vector [x, y, z, vx, vy, vz]; must not be below ground
        :param control: control dictionary ('thrust', 'alpha')
        :param dt: time-step (s)
        :returns: new state vector after dt
        """
        state, remaining = self._checked_state(state), _checked_duration(dt)
        path = self._rk4_path(state, control, remaining)
        for _ in range(_FLOAT_BITS):
            event = self._event_between(state, path, control)
            if event is None:
                return path[-1]
            elapsed, before = self._last_before(state, control, remaining, event.happened)
            if elapsed == 0.0:
                break  # the event is already under way at the start: no time left to locate
            remaining -= elapsed
            state = event.resolve(before, remaining)
            path = self._rk4_path(state, control, remaining)
        # An event can no longer be resolved in time (driven in from rest, or events
        # finer than float time): apply its constraint to the end state directly.
        pending = self._event_between(state, path, control)
        return path[-1] if pending is None else pending.resolve(path[-1], 0.0)
