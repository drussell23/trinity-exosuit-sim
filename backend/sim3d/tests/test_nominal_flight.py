"""Step 4f, group 1 (docs/specs/step4_mujoco_flight.md §8): the articulated suit takes off, hovers, flies three waypoints
with a half turn and lands, on the LIVE path. Bounds: config/flight_tests.yaml nominal_flight."""
from __future__ import annotations

import math

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.limiter import Mode
from backend.sim3d.loop import LiveLoop, Tick, arm_live
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot, heading_of
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config

GATE = load_flight_tests()["nominal_flight"]
HOME = (0.0, GATE["hover_altitude_m"], 0.0)
WAYPOINTS = [((8.0, 12.0, 0.0), 0.0), ((8.0, 12.0, 8.0), math.pi), (HOME, math.pi)]   # position, heading


class Flight:
    def __init__(self, spec: dict, envelope: dict, ideal: bool):
        self.world = SuitWorld(spec, ideal_actuators=ideal)
        self.world.reset([0.0, 0.0, 0.0])
        self.loop = LiveLoop(self.world, arm_live(self.world, envelope))
        self.pilot = Pilot(spec, envelope, load_stream_config()["pilot"])
        self.pilot.start(self.world.state())

    def go(self, goal: GoalRequest) -> None:
        self.pilot.set_goal(goal, self.world.state())

    def fly(self, seconds: float) -> list[Tick]:
        dt = self.world.control_dt_s
        ticks = []
        for _ in range(round(seconds / dt)):
            ticks.append(self.loop.tick(self.pilot.thrust(self.world.state(), dt), self.pilot.heading(dt)))
            self.pilot.observe(ticks[-1].status)
        assert all(t.status.mode is Mode.MODE_NOMINAL for t in ticks)   # the failsafe has no part in a nominal flight
        return ticks

    def off_m(self, target) -> float:
        return float(np.linalg.norm(self.world.state().position_m - target))

    def heading_error(self, wanted_rad: float) -> float:
        return abs(math.remainder(heading_of(self.world.state().attitude) - wanted_rad, 2.0 * math.pi))


def _tour(flight: Flight) -> None:
    for target, heading in WAYPOINTS:
        flight.go(GoalRequest(GoalKind.WAYPOINT, position_m=target, heading_rad=heading))
        flight.fly(GATE["heading_after_s"])
        assert flight.heading_error(heading) < GATE["heading_tolerance_rad"]
        flight.fly(GATE["waypoint_s"] - GATE["heading_after_s"])
        assert flight.off_m(target) < GATE["waypoint_tolerance_m"]


def _land(flight: Flight, envelope: dict) -> None:
    flight.go(GoalRequest(GoalKind.LAND))
    ticks = flight.fly(GATE["land_s"])
    ground = [t.state.on_ground for t in ticks]
    assert True in ground
    down = ground.index(True)
    assert -ticks[down - 1].state.velocity_mps[1] <= envelope["max_touchdown_speed_m_s"] and all(ground[down:])
    _, x, _, z = ticks[-1].state.attitude
    assert math.degrees(math.acos(1.0 - 2.0 * (x * x + z * z))) < GATE["upright_tolerance_deg"]


@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "lagged"])
def test_takes_off_hovers_tours_and_lands(spec, envelope, ideal):
    flight = Flight(spec, envelope, ideal)
    flight.go(GoalRequest(GoalKind.HOVER, altitude_m=GATE["hover_altitude_m"]))
    flight.fly(GATE["settle_s"])
    held = flight.fly(GATE["judge_s"])
    assert max(float(np.linalg.norm(t.state.position_m - HOME)) for t in held) < GATE["hover_tolerance_m"]
    _tour(flight)
    _land(flight, envelope)
