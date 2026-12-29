"""An independent judge of the thrusters (docs/specs/step5_thruster_faults.md P-1, P-2, lock 2), written from the spec with
SciPy's rotations, not from the C++: the tests ask it what the limiter should have reported and masked."""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from backend.safety.allocator import SLOTS


def _xyz(v: Any) -> np.ndarray:
    return np.array([v.x, v.y, v.z])


def _turn(start: np.ndarray, goal: np.ndarray, most: float = math.inf) -> Rotation:
    """The shortest rotation from `start` toward `goal` (unit vectors), by at most `most` radians."""
    across = np.cross(start, goal)
    size = float(np.linalg.norm(across))
    angle = math.atan2(size, float(start @ goal))
    return Rotation.from_rotvec(across / size * min(angle, most)) if size > 0.0 else Rotation.identity()


class FaultOracle:
    """Shown each tick's telemetry (see) and then what the thrusters were told (told), as the limiter is."""

    def __init__(self, envelope: Mapping[str, float], control_dt_s: float):
        self.limit_n, self.tolerance = envelope["thruster_fault_residual_n"], envelope["thruster_fault_lag_tolerance"]
        self.window = max(1, math.ceil(envelope["thruster_fault_window_s"] / control_dt_s - 1e-12))
        self.longest_s = envelope["watchdog_timeout_ms"] / 1e3     # a clock gap counts as at most this
        self.now_ns: Optional[int] = None
        self.axes: dict[str, np.ndarray] = {}
        self.nozzle: dict[str, np.ndarray] = {}
        self.doubt: dict[str, float] = {}              # the nozzle may point this far (rad) from where it is taken to
        self.thrusts: dict[str, list[float]] = {}      # every thrust that is an end of the band
        self.over = dict.fromkeys(SLOTS, 0)
        self.masked: set[str] = set()

    def see(self, telemetry: Any, attitude: Any, now_ns: int) -> float:
        """Judge one tick's readings; the largest residual among the thrusters not masked before it. A clock that has not
        moved since the last tick moves no band on and counts nothing; the nozzles still ride the body."""
        past = self.now_ns if self.now_ns is not None else now_ns
        dt_s = min((now_ns - past) / 1e9, self.longest_s)
        self.now_ns = now_ns
        torso = Rotation.from_quat([attitude.x, attitude.y, attitude.z, attitude.w])
        first, worst = not self.nozzle, 0.0
        for name in SLOTS:
            reading, axis = getattr(telemetry, name), _xyz(getattr(telemetry, name).neutral_axis)
            measured = _xyz(reading.measured_thrust_n)
            if first:
                self._start(name, measured, axis, reading.cone_half_angle_rad)
            else:
                self._advance(name, reading, dt_s)
                self._carry(name, torso * self.torso.inv(), axis)
            self.axes[name] = axis
            if name not in self.masked:
                worst = max(worst, self._judge(name, measured, counts=dt_s > 0.0))
        self.torso = torso
        return worst

    def told(self, applied: Any) -> None:
        self.orders = {name: (getattr(applied, name).thrust_n, _xyz(getattr(applied, name).direction)) for name in SLOTS}

    def _start(self, name: str, measured: np.ndarray, axis: np.ndarray, cone: float) -> None:
        assert np.linalg.norm(measured) <= self.limit_n, "the oracle only starts from thrusters at rest"
        self.doubt[name] = cone      # at rest its reading says nothing of its nozzle
        self.nozzle[name], self.thrusts[name] = axis, [max(0.0, float(measured @ axis))]

    def _advance(self, name: str, rated: Any, dt_s: float) -> None:
        if dt_s <= 0.0:
            return
        thrust, direction = self.orders[name]
        decays = [math.exp(-dt_s / (rated.time_constant_s * (1.0 + s * self.tolerance))) for s in (-1.0, 1.0)]
        reached = [thrust + (made - thrust) * decay for made in self.thrusts[name] for decay in decays]
        self.thrusts[name] = [min(reached), max(reached)]
        reach = rated.gimbal_rate_rad_s * dt_s
        to_go = _turn(self.nozzle[name], direction).magnitude()
        if to_go <= reach:      # it arrives with this much turning to spare: the real nozzle gains that
            self.doubt[name] = max(0.0, self.doubt[name] - (reach - to_go))
        self.nozzle[name] = _turn(self.nozzle[name], direction, reach).apply(self.nozzle[name])

    def _carry(self, name: str, torso_turn: Rotation, axis: np.ndarray) -> None:
        segment_turn = _turn(torso_turn.apply(self.axes[name]), axis) * torso_turn
        self.nozzle[name] = segment_turn.apply(self.nozzle[name])

    def _judge(self, name: str, measured: np.ndarray, counts: bool) -> float:
        size = float(np.linalg.norm(measured))
        aim = _turn(self.nozzle[name], measured / size, self.doubt[name]).apply(self.nozzle[name]) if size > 0.0 else self.nozzle[name]
        nearest = np.clip(measured @ aim, min(self.thrusts[name]), max(self.thrusts[name]))
        residual = float(np.linalg.norm(measured - nearest * aim))
        if counts:
            self.over[name] = self.over[name] + 1 if residual > self.limit_n else 0
        if self.over[name] >= self.window:
            self.masked.add(name)
        return residual
