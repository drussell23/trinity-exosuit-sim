"""Step 5a (docs/specs/step5_thruster_faults.md, lock 1): noise on the thrust sensors costs the suit nothing. The same flight
is flown with quiet and with noisy sensors, the thrusters' true lag at both ends of its tolerance: no healthy thruster is
masked and the allocator does not chase the noise. Bounds: config/flight_tests.yaml sensor_noise."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.allocator import SLOTS
from backend.safety.envelope import load_envelope
from backend.safety.limiter import Mode
from backend.sim3d.actuators import Imperfections
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config
from backend.suit_spec import load_suit_spec

GATE = load_flight_tests()["sensor_noise"]
SKEW = (0.48, 0.6, 0.64)        # the flip's axis
NEAR_PI = math.pi + 2.0e-3      # exactly pi is a knife edge (step 4c)
SECONDS = GATE["seconds"]


@dataclass
class Record:
    setpoints_n: list = field(default_factory=list)
    path_m: list = field(default_factory=list)
    modes: set = field(default_factory=set)
    mask: int = 0
    marks: list = field(default_factory=lambda: [0])     # the tick each leg ends at

    def leg(self, i: int) -> np.ndarray:
        return np.array(self.setpoints_n[self.marks[i]:self.marks[i + 1]])


class Flight:
    def __init__(self, noise_n: float, lag_scale: float):
        self.spec, self.envelope = load_suit_spec(), load_envelope()
        self.world = SuitWorld(self.spec, imperfections=Imperfections(noise_n, int(GATE["seed"]), lag_scale))
        self.record = Record()

    def begin(self) -> None:
        self.loop = LiveLoop(self.world, arm_live(self.world, self.envelope))
        self.pilot = Pilot(self.spec, self.envelope, load_stream_config()["pilot"])
        self.pilot.start(self.world.state())

    def fly(self, seconds: float) -> None:
        dt, out = self.world.control_dt_s, self.record
        for _ in range(round(seconds / dt)):
            tick = self.loop.tick(self.pilot.thrust(self.world.state(), dt), self.pilot.heading(dt))
            self.pilot.observe(tick.status)
            out.setpoints_n.append([getattr(tick.status.applied, name).thrust_n for name in SLOTS])
            out.path_m.append(tick.state.position_m)
            out.modes.add(tick.status.mode)
            out.mask |= tick.status.thruster_fault_mask
        out.marks.append(len(out.setpoints_n))


@lru_cache(maxsize=None)
def tour(noise_n: float, lag_scale: float) -> Record:
    flight = Flight(noise_n, lag_scale)
    flight.world.reset([0.0, 0.0, 0.0])
    flight.begin()
    flight.fly(SECONDS["idle"])
    for goal, seconds in ((GoalRequest(GoalKind.HOVER, altitude_m=GATE["altitude_m"]), SECONDS["hover"]),
                          (GoalRequest(GoalKind.WAYPOINT, position_m=tuple(GATE["waypoint_m"]), heading_rad=math.pi), SECONDS["tour"]),
                          (GoalRequest(GoalKind.LAND), SECONDS["land"])):
        flight.pilot.set_goal(goal, flight.world.state())
        flight.fly(seconds)
    return flight.record


@lru_cache(maxsize=None)
def flip(noise_n: float, lag_scale: float) -> Record:
    flight = Flight(noise_n, lag_scale)
    attitude = [math.cos(NEAR_PI / 2.0), *(math.sin(NEAR_PI / 2.0) * a for a in SKEW)]
    flight.world.reset_centre([0.0, GATE["flip_altitude_m"], 0.0], np.zeros(3), attitude, np.zeros(3))
    flight.begin()
    flight.fly(GATE["flip_seconds"])
    return flight.record


def rms_step(setpoints_n: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.diff(setpoints_n, axis=0) ** 2)))


CASES = [(noise, lag) for noise in GATE["noise_n"] for lag in GATE["lag_scales"]]


@pytest.mark.parametrize("noise_n, lag_scale", CASES)
def test_a_noisy_flight_is_the_quiet_one(noise_n, lag_scale):
    quiet, noisy = tour(0.0, lag_scale), tour(noise_n, lag_scale)
    assert noisy.mask == 0 and quiet.modes == noisy.modes == {Mode.MODE_NOMINAL}
    for name, leg in (("idle", 0), ("takeoff and hover", 1), ("landing", 3)):
        assert np.abs(noisy.leg(leg) - quiet.leg(leg)).max() < GATE["calm_setpoint_n"], name
    assert rms_step(noisy.leg(2)) < GATE["max_step_ratio"] * rms_step(quiet.leg(2))


@pytest.mark.parametrize("noise_n, lag_scale", CASES)
def test_a_noisy_flip_is_as_smooth(noise_n, lag_scale):
    quiet, noisy = flip(0.0, lag_scale), flip(noise_n, lag_scale)
    assert noisy.mask == 0 and Mode.MODE_NOMINAL in noisy.modes and noisy.modes == quiet.modes
    assert rms_step(noisy.leg(0)) < GATE["max_step_ratio"] * rms_step(quiet.leg(0))
    assert np.linalg.norm(np.array(noisy.path_m) - np.array(quiet.path_m), axis=1).max() < GATE["max_flip_path_m"]


def test_the_noise_is_seeded_and_only_on_the_sensor():
    def readings(seed: int) -> tuple[np.ndarray, np.ndarray]:
        world = SuitWorld(load_suit_spec(), imperfections=Imperfections(noise_n=5.0, seed=seed))
        world.reset([0.0, 0.0, 0.0])
        drawn = np.array([world.thrusters.reported_world(world.data) for _ in range(500)])
        return drawn, np.array(world.thrusters.measured_world(world.data))
    (first, made), (again, _), (other, _) = readings(1), readings(1), readings(2)
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    assert not made.any() and abs(first.std() - 5.0) < 0.2 and abs(first.mean()) < 0.3
