"""The pilot flies intents through the real limiter: it arrives, holds, lands softly, and aborts into the failsafe."""
import dataclasses
import math

import numpy as np
import pytest

from backend.safety.limiter import Limit, Mode
from backend.sim3d.loop import ClosedLoop, arm
from backend.sim3d.pilot import Goal, GoalKind, GoalRequest, Pilot, heading_of
from backend.stream.config import load_stream_config

GAINS = load_stream_config()["pilot"]


class Flight:
    def __init__(self, world, envelope, spec, start=(0.0, 0.0, 0.0)):
        world.reset(list(start))
        self.world, self.envelope = world, envelope
        self.loop = ClosedLoop(world, arm(world, envelope))
        self.pilot = Pilot(spec, envelope, GAINS)
        self.pilot.start(world.state())

    def fly(self, request, seconds):
        if request is not None:
            self.pilot.set_goal(request, self.world.state())
        ticks = []
        for _ in range(round(seconds / self.world.control_dt_s)):
            ticks.append(self.loop.tick(self.pilot.thrust(self.world.state(), self.world.control_dt_s)))
            self.pilot.observe(ticks[-1].status)
        return ticks


def tilt_deg(thrust):
    return math.degrees(math.atan2(math.hypot(thrust[0], thrust[2]), thrust[1])) if thrust[1] > 1.0 else 0.0


def test_on_the_ground_with_no_intent_the_engines_idle(world, envelope, spec):
    flight = Flight(world, envelope, spec)
    assert flight.pilot.goal.kind is GoalKind.PARKED
    ticks = flight.fly(None, 1.0)
    assert all(t.state.on_ground and np.allclose(t.status.thrust_n, [0, envelope["min_thrust_n"], 0]) for t in ticks)


def test_airborne_with_no_intent_it_holds_where_it_is(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(3.0, 20.0, -4.0))
    assert flight.pilot.goal.kind is GoalKind.HOLD
    ticks = flight.fly(None, 15.0)
    assert np.allclose(ticks[-1].state.position_m, [3.0, 20.0, -4.0], atol=0.15)


def test_hover_climbs_to_the_altitude_and_holds_it(world, envelope, spec):
    flight = Flight(world, envelope, spec)
    ticks = flight.fly(GoalRequest(GoalKind.HOVER, 1, altitude_m=10.0), 20.0)
    heights = np.array([t.state.position_m[1] for t in ticks])
    assert heights.max() < 10.0 + 0.3                       # no meaningful overshoot
    # The limbs hang on their servos; their sag tips the torso a little, so the soles drift sideways by less than
    # a millimetre (a point mass would hold the line exactly).
    assert abs(heights[-1] - 10.0) < 0.1 and np.allclose(ticks[-1].state.position_m[[0, 2]], 0.0, atol=1e-3)


def test_a_waypoint_is_reached_without_overshoot_and_within_the_pilots_tilt(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(0.0, 12.0, 0.0))
    target = np.array([30.0, 12.0, -20.0])
    ticks = flight.fly(GoalRequest(GoalKind.WAYPOINT, 1, position_m=tuple(target)), 30.0)
    assert np.linalg.norm(ticks[-1].state.position_m - target) < 0.2
    along = np.array([np.dot(t.state.position_m[[0, 2]], target[[0, 2]]) / np.dot(target[[0, 2]], target[[0, 2]])
                      for t in ticks])
    assert along.max() < 1.01                               # never past the target
    allowed = math.degrees(GAINS["tilt_fraction"] * envelope["max_tilt_rad"])
    assert max(tilt_deg(t.status.thrust_n) for t in ticks) <= allowed + 1e-6
    assert not any(Limit.LIMIT_TILT in t.status.limits for t in ticks)


def test_land_touches_down_softly_then_idles(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(0.0, 15.0, 0.0))
    ticks = flight.fly(GoalRequest(GoalKind.LAND, 1), 40.0)
    landed = [i for i, t in enumerate(ticks) if t.state.on_ground]
    assert landed, "never touched down"
    touchdown = -ticks[landed[0] - 1].state.velocity_mps[1]
    assert touchdown <= envelope["max_touchdown_speed_m_s"] + 1e-9
    assert ticks[-1].state.on_ground and np.allclose(ticks[-1].status.thrust_n, [0, envelope["min_thrust_n"], 0])


def test_while_ground_idle_holds_a_landed_suit_the_altitude_hold_starts_afresh(world, envelope, spec):
    """What it learned on the way down would otherwise meet the next takeoff."""
    flight = Flight(world, envelope, spec, start=(0.0, 1.0, 0.0))
    ticks = flight.fly(GoalRequest(GoalKind.LAND, 1), 15.0)
    assert Limit.LIMIT_GROUND_IDLE in ticks[-1].status.limits
    assert flight.pilot._vertical._integral == 0.0 and flight.pilot._vertical._reference is None


def test_abort_goes_silent_and_the_limiter_flies_its_failsafe_down(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(0.0, 8.0, 0.0))
    flight.fly(None, 1.0)
    ticks = flight.fly(GoalRequest(GoalKind.ABORT, 1), 15.0)
    assert flight.pilot.thrust(world.state(), world.control_dt_s) is None
    assert any(t.status.mode is Mode.MODE_FAILSAFE for t in ticks)
    assert ticks[-1].state.on_ground


def test_a_new_goal_after_abort_starts_from_the_suits_state_not_a_stale_reference(world, envelope, spec):
    """After the failsafe has put the suit down, a climb back must not lurch from the old 8 m reference."""
    flight = Flight(world, envelope, spec, start=(0.0, 8.0, 0.0))
    flight.fly(None, 2.0)
    assert flight.fly(GoalRequest(GoalKind.ABORT, 1), 15.0)[-1].state.on_ground
    ticks = flight.fly(GoalRequest(GoalKind.HOVER, 2, altitude_m=8.0), 20.0)
    heights = np.array([t.state.position_m[1] for t in ticks])
    assert heights.max() < 8.0 + 0.3 and abs(heights[-1] - 8.0) < 0.1


def test_a_far_waypoint_brakes_in_time(world, envelope, spec):
    """Far away the speed goal is capped by the stopping distance the lateral authority allows."""
    flight = Flight(world, envelope, spec, start=(0.0, 12.0, 0.0))
    ticks = flight.fly(GoalRequest(GoalKind.WAYPOINT, 1, position_m=(150.0, 12.0, 0.0)), 45.0)
    xs = np.array([t.state.position_m[0] for t in ticks])
    assert xs.max() < 150.0 + 1.0 and abs(xs[-1] - 150.0) < 0.3


@pytest.mark.parametrize("height_m, off_m, speed_m_s, deeper", [
    (0.01, 0.0, 0.0, True), (0.01, 0.9, 0.0, False), (0.01, 0.0, 0.3, False), (0.01, 0.1, 0.04, True), (0.5, 0.0, 0.0, False)])
def test_a_landing_aims_under_the_floor_only_for_the_last_bit_and_not_drifting(world, envelope, spec, height_m, off_m, speed_m_s, deeper):
    """Set down while still flying back to its spot, the suit trips over its feet; aimed deeper from higher up, one that loses a boot lands harder. off_m also counts at its turning point, where
    it is still for a moment."""
    flight = Flight(world, envelope, spec, start=(0.0, 5.0, 0.0))
    flight.pilot.set_goal(GoalRequest(GoalKind.LAND, 1), world.state())
    here = world.state()
    drifting = dataclasses.replace(here, position_m=np.array([off_m, height_m, 0.0]), velocity_mps=np.array([0.0, 0.0, speed_m_s]))
    flight.pilot.thrust(drifting, world.control_dt_s)
    aimed = envelope["min_altitude_m"] - flight.pilot._vertical.target_altitude
    assert aimed == pytest.approx(GAINS["landing"]["floor_penetration_m"] if deeper else 0.0)


@pytest.mark.parametrize("kind", [GoalKind.HOVER, GoalKind.LAND, GoalKind.HOLD])
def test_goals_keep_the_ground_position_they_were_given_in(world, envelope, spec, kind):
    flight = Flight(world, envelope, spec, start=(5.0, 6.0, -7.0))
    goal = flight.pilot.set_goal(GoalRequest(kind, 1, altitude_m=9.0 if kind is GoalKind.HOVER else None),
                                 world.state())
    assert isinstance(goal, Goal) and np.allclose(goal.target_m[[0, 2]], [5.0, -7.0])


def _turn(flight, to_rad, seconds):
    """The headings commanded each tick after the pilot is asked to face `to_rad`."""
    flight.pilot.set_goal(GoalRequest(GoalKind.HOLD, heading_rad=to_rad), flight.world.state())
    dt = flight.world.control_dt_s
    return [flight.pilot.heading(dt) for _ in range(round(seconds / dt))]


def test_a_turn_goes_the_short_way_at_the_pilots_rate_and_stops_there(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(0.0, 10.0, 0.0))
    step = GAINS["turn_rate_fraction"] * envelope["max_angular_rate_rad_s"] * world.control_dt_s
    assert np.allclose(_turn(flight, 3.0, 5.0)[-1], 3.0)
    path = np.array([3.0, *_turn(flight, -3.0, 5.0)])           # 0.28 rad across pi, not 6 back through zero
    turned = np.array([math.remainder(d, 2.0 * math.pi) for d in np.diff(path)])
    assert np.isclose(turned.sum(), 2.0 * math.pi - 6.0) and np.isclose(path[-1], -3.0)
    assert turned.min() > -1e-12 and np.isclose(turned.max(), step) and np.abs(path).max() <= math.pi


def test_the_heading_starts_where_the_suit_faces_and_stays_without_a_new_one(world, envelope, spec):
    flight = Flight(world, envelope, spec, start=(0.0, 10.0, 0.0))
    faces = dataclasses.replace(world.state(), attitude=np.array([math.cos(0.5), 0.0, math.sin(0.5), 0.0]))
    flight.pilot.start(faces)
    assert np.isclose(heading_of(faces.attitude), 1.0) and np.isclose(flight.pilot.heading(world.control_dt_s), 1.0)
    flight.pilot.set_goal(GoalRequest(GoalKind.HOVER, altitude_m=12.0), faces)
    assert np.isclose(flight.pilot.heading(world.control_dt_s), 1.0)
