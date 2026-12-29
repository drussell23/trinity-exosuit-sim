"""
actuators.py -- N-120's four thrusters as MuJoCo makes them (docs/specs/step4_mujoco_flight.md §5.1).

Each control tick the limiter's applied setpoints (thrust and world direction per slot) are taken into each
thruster's site frame once, at the tick's start: the gimbal holds an angle on its segment for the whole tick, as
the native reference plant holds it on the body. The target is clamped into the thruster's cone about its neutral
axis (the site's z), rotated onto the edge along the great circle through the axis; that only ever removes
frame-transform rounding, and `clamps` keeps every clamp's size so a test can prove it. Per physics substep:

- thrust: T <- T_cmd + (T - T_cmd) exp(-dt / tau), advanced before the substep and held over it;
- direction: along the great circle toward the target by at most gimbal_rate * dt (exact slerp);
- the force, in the site frame, goes to the site's three general actuators (model.THRUST_AXES), so MuJoCo
  applies it at the exit and the limbs and joints feel it where it acts.

Step 5 (docs/specs/step5_thruster_faults.md): a thruster can be broken in flight (`break_thruster`) without its health flag
saying so. Each has a cut-off valve of its own (Q-3), closed while the limiter masks it: its thrust then dies away
through its lag, whatever is broken.

Ideal actuators make each setpoint at once. Nothing here touches the limiter: it reads what the thrusters' sensors
say (`reported_world`: what they made, plus seeded noise when a flight asks for it) as their telemetry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .. import skeleton
from ..safety.allocator import SLOTS
from .frames import from_mujoco, to_mujoco
from .model import THRUST_AXES, thrust_actuator, thruster_site

AXIS = np.array([0.0, 0.0, 1.0])   # a thruster site's z: its neutral axis, in the site frame


def _slerp_toward(start: np.ndarray, target: np.ndarray, max_angle: float) -> np.ndarray:
    """From `start` toward `target` (unit vectors) along the great circle, by at most `max_angle`."""
    angle = math.acos(float(np.clip(start @ target, -1.0, 1.0)))
    if angle <= max_angle:
        return target
    s = math.sin(angle)
    mixed = start * (math.sin(angle - max_angle) / s) + target * (math.sin(max_angle) / s)
    return mixed / np.linalg.norm(mixed)


def into_cone(direction: np.ndarray, half_angle: float) -> tuple[np.ndarray, float]:
    """`direction` (site frame, unit) clamped into the cone of `half_angle` about AXIS, and how far it moved."""
    off = math.acos(float(np.clip(direction @ AXIS, -1.0, 1.0)))
    if off <= half_angle:
        return direction, 0.0
    across = direction - (direction @ AXIS) * AXIS
    edge = AXIS * math.cos(half_angle) + across / np.linalg.norm(across) * math.sin(half_angle)
    return edge, off - half_angle


@dataclass(frozen=True)
class Imperfections:
    """How the thrusters differ from what the suit is told of them; its telemetry still gives the rated numbers."""

    noise_n: float = 0.0     # thrust sensor noise: Gaussian, one sigma on each world axis...
    seed: int = 0            # ...drawn from this seed
    lag_scale: float = 1.0   # the true time constant over the rated one


AS_RATED = Imperfections()


class FaultKind(Enum):
    """How a thruster breaks while it still reports itself healthy."""

    DEAD = "makes nothing, at once"
    WEAK = "makes only a share of what it is told"
    FROZEN = "keeps making what it made"
    FULL = "stuck fully open"
    GIMBAL = "its nozzle no longer turns"
    SENSOR = "flies as told, but its sensor reads zero"


@dataclass(frozen=True)
class Fault:
    kind: FaultKind
    share: float = 1.0       # WEAK: of its setpoint


class ThrusterPlant:
    """The four thrusters' lag and gimbal state, in slot order, and their actuators in the model."""

    def __init__(self, model: mujoco.MjModel, spec: Mapping[str, Any], ideal: bool = False,
                 imperfections: Imperfections = AS_RATED):
        rows = {t.name: t for t in skeleton.thrusters(spec)}
        self.ratings = [rows[name] for name in SLOTS]
        self.ideal = ideal
        self.sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, thruster_site(n)) for n in SLOTS]
        self.actuators = [[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, thrust_actuator(n, axis))
                           for axis in THRUST_AXES] for n in SLOTS]
        self.thrust = np.zeros(len(SLOTS))
        self.direction = np.tile(AXIS, (len(SLOTS), 1))     # site frame
        self._target_thrust = np.zeros(len(SLOTS))
        self._target_direction = self.direction.copy()
        self.clamps: list[float] = []
        self.faults: dict[int, Fault] = {}
        self.shut: frozenset = frozenset()                  # slots whose cut-off valve is closed
        self._off, self._random = imperfections, np.random.default_rng(imperfections.seed)

    def command(self, data: mujoco.MjData, applied: Sequence[tuple[float, Sequence[float]]]) -> None:
        """The tick's setpoints (thrust N, world direction Y-up), taken into each site's frame now."""
        for i, (thrust, world) in enumerate(applied):
            frame = data.site_xmat[self.sites[i]].reshape(3, 3)
            local = frame.T @ to_mujoco(np.asarray(world, float))
            local = local / np.linalg.norm(local) if np.linalg.norm(local) > 0.0 else AXIS
            self._target_direction[i], moved = into_cone(local, self.ratings[i].cone_half_angle_rad)
            if moved > 0.0:
                self.clamps.append(moved)
            self._target_thrust[i] = float(thrust)

    def break_thruster(self, name: str, fault: Fault) -> None:
        """Break this thruster now, until the next reset."""
        self.faults[SLOTS.index(name)] = fault

    def _demand(self, i: int) -> float:
        """The thrust thruster i is heading for: its setpoint, unless a fault or its closed valve says otherwise."""
        if i in self.shut:
            return 0.0
        fault = self.faults.get(i)
        if fault is None:
            return self._target_thrust[i]
        return {FaultKind.WEAK: fault.share * self._target_thrust[i], FaultKind.FROZEN: self.thrust[i],
                FaultKind.FULL: self.ratings[i].max_thrust_n}.get(fault.kind, self._target_thrust[i])

    def _broken(self, i: int, kind: FaultKind) -> bool:
        return i in self.faults and self.faults[i].kind is kind

    def substep(self, data: mujoco.MjData, dt: float) -> None:
        """Advance the lag and gimbal by `dt` and set each site's force (its frame) on its actuators."""
        for i, rating in enumerate(self.ratings):
            if self.ideal:
                self.thrust[i], self.direction[i] = self._demand(i), self._target_direction[i]
            else:
                decay = math.exp(-dt / (rating.thrust_time_constant_s * self._off.lag_scale))
                demand = self._demand(i)
                self.thrust[i] = demand + (self.thrust[i] - demand) * decay
                if not self._broken(i, FaultKind.GIMBAL):
                    self.direction[i] = _slerp_toward(self.direction[i], self._target_direction[i],
                                                      rating.gimbal_rate_rad_s * dt)
            if self._broken(i, FaultKind.DEAD):
                self.thrust[i] = 0.0
            data.ctrl[self.actuators[i]] = self.direction[i] * self.thrust[i]

    def measured_world(self, data: mujoco.MjData) -> list[np.ndarray]:
        """What each thruster makes now, world frame Y-up."""
        return [from_mujoco(data.site_xmat[s].reshape(3, 3) @ (self.direction[i] * self.thrust[i]))
                for i, s in enumerate(self.sites)]

    def reported_world(self, data: mujoco.MjData) -> list[np.ndarray]:
        """What each thruster's sensor says it makes: measured_world (zero from a dead sensor), with a fresh draw of noise
        on every axis."""
        noise = self._random.normal(0.0, self._off.noise_n, (len(SLOTS), 3))
        return [drawn if self._broken(i, FaultKind.SENSOR) else made + drawn
                for i, (made, drawn) in enumerate(zip(self.measured_world(data), noise))]

    def reset(self, data: mujoco.MjData, made_world: Sequence[Sequence[float]]) -> None:
        """Start each thruster making `made_world` (world, Y-up); one making nothing points along its axis. Nothing is broken
        and every valve is open."""
        self.faults.clear()
        self.shut = frozenset()
        for i, made in enumerate(made_world):
            local = data.site_xmat[self.sites[i]].reshape(3, 3).T @ to_mujoco(np.asarray(made, float))
            size = float(np.linalg.norm(local))
            self.thrust[i] = size
            self.direction[i] = local / size if size > 0.0 else AXIS
            self._target_thrust[i], self._target_direction[i] = self.thrust[i], self.direction[i].copy()
            data.ctrl[self.actuators[i]] = self.direction[i] * self.thrust[i]
