"""
altitude_hold.py

Altitude hold for the flight model: the one altitude controller every runner uses.

Two degrees of freedom:
- A reference trajectory r(t) moves from where the suit is to the target using only
  the acceleration the suit actually has: at most (max_thrust/m - g) upward and g
  downward (thrust cannot pull). Its climb rate is capped so it can always brake in
  time, so the reference never overshoots, however far the target is.
- A PID tracks that reference, with the reference acceleration and the weight (m g)
  as feedforward via compute_thrust. The tracking error stays small, so the loop
  never saturates on a big step and the integral never winds up; the integral only
  trims steady disturbances (a mass error, unmodelled forces).

Gains are mass-normalised (they set acceleration, not force), so the same gains
fly any suit mass. Derivative acts on rates, never on a target jump.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from ..flight_models.thrust_and_propulsion import compute_thrust
from ..utils.constants import UP_AXIS


@dataclass
class AltitudeHold:
    """
    :param target_altitude: altitude to hold (m, along the world up axis)
    :param kp: (m/s^2) per m of altitude error
    :param ki: (m/s^2) per m*s of accumulated error
    :param kd: (m/s^2) per m/s of climb rate (acts against climbing past target)
    :param max_thrust: thrust ceiling (N); None means unlimited
    """

    target_altitude: float
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    max_thrust: Optional[float] = None
    _integral: float = field(default=0.0, init=False, repr=False)
    _reference: Optional[Tuple[float, float]] = field(default=None, init=False, repr=False)  # (altitude, climb rate)

    def __post_init__(self):
        for name in ("target_altitude", "kp", "ki", "kd"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}")
        if min(self.kp, self.ki, self.kd) < 0:
            raise ValueError("gains must be non-negative")
        if self.max_thrust is not None and not self.max_thrust > 0:
            raise ValueError(f"max_thrust must be positive, got {self.max_thrust!r}")

    @classmethod
    def from_response(cls, target_altitude: float, natural_frequency: float, damping_ratio: float,
                      integral_ratio: float = 0.0, max_thrust: Optional[float] = None) -> "AltitudeHold":
        """
        Gains by pole placement: the tracking error obeys
        (s^2 + 2 zeta w s + w^2)(s + p) = 0 with the integral pole p = integral_ratio * w,
        so kd = 2 zeta w + p, kp = w^2 + 2 zeta w p, ki = w^2 p (p = 0 gives a plain PD).
        """
        w, zeta = natural_frequency, damping_ratio
        p = integral_ratio * w
        return cls(target_altitude, kp=w * w + 2.0 * zeta * w * p, ki=w * w * p, kd=2.0 * zeta * w + p,
                   max_thrust=max_thrust)

    @classmethod
    def from_config(cls, control: Mapping[str, Any]) -> "AltitudeHold":
        """
        Build from a config's control section: target_altitude and optional max_thrust,
        plus either natural_frequency + damping_ratio (+ integral_ratio) or kp (+ ki, kd).
        """
        common = {"target_altitude": control["target_altitude"], "max_thrust": control.get("max_thrust")}
        if "natural_frequency" in control:
            return cls.from_response(natural_frequency=control["natural_frequency"],
                                     damping_ratio=control["damping_ratio"],
                                     integral_ratio=control.get("integral_ratio", 0.0), **common)
        return cls(kp=control["kp"], ki=control.get("ki", 0.0), kd=control.get("kd", 0.0), **common)

    def reset(self) -> None:
        """Forget the integral and the reference: the next call starts from the suit's state."""
        self._integral = 0.0
        self._reference = None

    def _authority(self, mass: float, gravity: float) -> Tuple[float, float]:
        """Largest (upward, downward) accelerations the suit can produce: thrust is 0..max."""
        up = math.inf if self.max_thrust is None else max(self.max_thrust / mass - gravity, 0.0)
        return up, gravity

    def reference_acceleration(self, mass: float, gravity: float) -> float:
        """
        Acceleration of the reference toward the target. Its climb rate aims at
        kp/kd * error (the linear PD response) but never faster than lets it stop
        on target, braking at half the available deceleration: the other half
        absorbs the reference's own first-order lag, so it stops without overshoot.
        """
        r, rate = self._reference
        error = self.target_altitude - r
        up, down = self._authority(mass, gravity)
        if self.kd == 0.0:
            return float(np.clip(self.kp * error, -down, up))
        braking = down if error > 0 else up  # stopping a climb needs downward acceleration
        rate_goal = math.copysign(min(self.kp / self.kd * abs(error), math.sqrt(braking * abs(error))), error)
        return float(np.clip(self.kd * (rate_goal - rate), -down, up))

    def thrust(self, state: np.ndarray, mass: float, gravity: float, dt: float) -> float:
        """Thrust (N, along the up axis) for this state; advances the reference and integral by dt."""
        altitude, climb = float(np.dot(state[:3], UP_AXIS)), float(np.dot(state[3:6], UP_AXIS))
        if self._reference is None:
            self._reference = (altitude, climb)  # bumpless start: begin where the suit is
        r, rate = self._reference
        r_accel = self.reference_acceleration(mass, gravity)
        error = r - altitude
        acceleration = r_accel + self.kp * error + self.kd * (rate - climb) + self.ki * self._integral
        requested = mass * (acceleration + gravity)
        pinned_high = self.max_thrust is not None and requested > self.max_thrust and error > 0
        pinned_low = requested < 0 and error < 0
        if dt > 0:
            if not (pinned_high or pinned_low):
                self._integral += error * dt
            self._reference = (r + rate * dt + 0.5 * r_accel * dt * dt, rate + r_accel * dt)
        return compute_thrust(mass, acceleration, gravity=gravity, max_thrust=self.max_thrust)
