"""Closed-loop harness: the real flight model, flown through the compiled limiter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from backend.aerodynamics.simulations.run_simulation import SuitSimulation
from backend.safety.allocator import point_mass_thrusters
from backend.safety.envelope import vehicle_from_model
from backend.safety.limiter import SafetyLimiter, SafetyStatus, Telemetry, ThrusterEcho, suit_state
from backend.suit_spec import load_suit_spec

NOMINAL = Telemetry(battery_soc=0.9, max_temp_c=40.0)

# brain(tick, time_s, state) -> thrust vector to command, or None to stay silent this tick
Brain = Callable[[int, float, np.ndarray], Optional[np.ndarray]]


@dataclass
class Flight:
    times: np.ndarray
    states: np.ndarray
    statuses: list[SafetyStatus] = field(default_factory=list)

    @property
    def altitude(self) -> np.ndarray:
        return self.states[:, 1]

    @property
    def climb(self) -> np.ndarray:
        return self.states[:, 4]

    def thrust(self) -> np.ndarray:
        return np.array([s.thrust_n for s in self.statuses])


def fly(sim: SuitSimulation, limiter: SafetyLimiter, brain: Brain, start: np.ndarray, seconds: float,
        telemetry: Callable[[float], Telemetry] = lambda t: NOMINAL) -> Flight:
    """Closed loop at the simulation's dt: brain -> limiter -> flight model."""
    model, dt = sim.flight_dynamics, sim.dt
    dt_ns = round(dt * 1e9)
    state, sequence = np.asarray(start, float), 0
    thrusters = ThrusterEcho(limiter.thrusters)
    times, states, statuses = [0.0], [state], []
    for tick in range(1, round(seconds / dt) + 1):
        wanted = brain(tick, tick * dt, state)
        command = None
        if wanted is not None:
            sequence += 1
            command = (sequence, wanted)
        on_ground = model.ground.supports(state[:3], state[3:])
        native = suit_state(state, on_ground, telemetry(tick * dt), tick * dt, thrusters.telemetry())
        status = limiter.evaluate(native, command, tick * dt_ns)
        thrusters.observe(status)
        state = model.step(state, {"thrust": status.thrust_n, "alpha": 0.0}, dt)
        times.append(tick * dt), states.append(state), statuses.append(status)
    return Flight(np.array(times), np.array(states), statuses)


def armed(sim: SuitSimulation, envelope: dict) -> SafetyLimiter:
    return SafetyLimiter(envelope, vehicle_from_model(sim.flight_dynamics), point_mass_thrusters(load_suit_spec()), sim.dt)


def altitude_hold_brain(sim: SuitSimulation, target: float) -> Brain:
    hold = sim.altitude_hold
    hold.target_altitude = target
    hold.reset()
    model = sim.flight_dynamics
    up = np.array([0.0, 1.0, 0.0])
    return lambda tick, t, state: up * hold.thrust(state, model.mass, model.g, sim.dt)
