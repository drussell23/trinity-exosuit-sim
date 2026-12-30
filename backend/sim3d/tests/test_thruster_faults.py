"""Step 5b (docs/specs/step5_thruster_faults.md, lock 2 and Q-3): a thruster that breaks while its health flag still reads
true. In each flight an independent judge (fault_oracle.py) sees what the limiter saw: every tick, the two agree on the
residual and on who is masked. Bounds: config/flight_tests.yaml thruster_faults."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.allocator import SLOTS
from backend.safety.envelope import load_envelope
from backend.safety.limiter import Limit, Mode
from backend.sim3d.actuators import Fault, FaultKind, Imperfections
from backend.sim3d.feedforward import LimbMovement
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.wind import Gust
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config
from backend.suit_spec import load_suit_spec

from backend.sim3d.tests.fault_oracle import FaultOracle

GATE = load_flight_tests()["thruster_faults"]
GUST, CALM_N = load_flight_tests()["gust"], load_flight_tests()["sensor_noise"]["calm_setpoint_n"]
LIMIT_N = load_envelope()["thruster_fault_residual_n"]
SKEW = (0.48, 0.6, 0.64)        # the flip's axis
NEAR_PI = math.pi + 2.0e-3      # exactly pi is a knife edge (step 4c)
PILOT = load_stream_config()["pilot"]


class Witness:
    """The limiter, with the oracle shown everything it is shown. `stalling`: the clock they read sticks for one tick now and
    then, while the suit flies on."""

    def __init__(self, limiter, envelope, dt_s: float, stalling: bool):
        self.limiter, self.oracle = limiter, FaultOracle(envelope, dt_s)
        self.stalling, self.ticks, self.last_ns, self.stalled = stalling, 0, 0, 0
        self.disagreement_n, self.same_mask, self.peak_n = 0.0, True, 0.0

    def __getattr__(self, name):
        return getattr(self.limiter, name)   # all else is the limiter's own

    def evaluate(self, state, command, now_ns):
        self.ticks += 1
        if self.stalling and self.ticks % GATE["stall_every"] == 0:
            now_ns = self.last_ns
        self.last_ns = now_ns
        expected = self.oracle.see(state.thrusters, state.attitude, now_ns)
        status = self.limiter.evaluate(state, command, now_ns)
        self.stalled += Limit.LIMIT_CLOCK in status.limits
        self.oracle.told(status.applied)
        self.disagreement_n = max(self.disagreement_n, abs(status.thruster_residual_n - expected))
        self.same_mask &= status.thruster_fault_mask == sum(1 << SLOTS.index(name) for name in self.oracle.masked)
        self.peak_n = max(self.peak_n, status.thruster_residual_n)
        return status


@dataclass
class Flight:
    lag_scale: float = 1.0
    start_m: float = GATE["altitude_m"]
    attitude: tuple = (1.0, 0.0, 0.0, 0.0)
    stalling: bool = False
    mask: int = 0
    noticed_s: Optional[float] = None
    modes: set = field(default_factory=set)
    heights_m: list = field(default_factory=list)
    limits: list = field(default_factory=list)
    made_n: list = field(default_factory=list)        # what every thruster really made after each tick

    def __post_init__(self):
        spec, envelope = load_suit_spec(), load_envelope()
        self.world = SuitWorld(spec, imperfections=Imperfections(GATE["noise_n"], int(GATE["seed"]), self.lag_scale))
        self.world.reset([0.0, self.start_m, 0.0], attitude=self.attitude)
        self.dt = self.world.control_dt_s
        self.limiter = Witness(arm_live(self.world, envelope), envelope, self.dt, self.stalling)
        self.loop = LiveLoop(self.world, self.limiter)
        self.pilot = Pilot(spec, envelope, PILOT)
        self.pilot.start(self.world.state())

    def fly(self, seconds: float, force_n=None) -> None:
        for _ in range(round(seconds / self.dt)):
            wanted = self.pilot.thrust(self.world.state(), self.dt) if force_n is None else force_n
            tick = self.loop.tick(wanted, self.pilot.heading(self.dt))
            self.pilot.observe(tick.status)
            self.heights_m.append(float(tick.state.position_m[1]))
            self.made_n.append(self.world.thrusters.thrust.copy())
            self.modes.add(tick.status.mode)
            self.limits.append(tick.status.limits)
            self.mask |= tick.status.thruster_fault_mask

    def breaks(self, slot: str, fault: Fault) -> None:
        self.broke = len(self.heights_m)
        self.world.thrusters.break_thruster(slot, fault)

    def goes(self, seconds: float, kind: GoalKind, **goal) -> None:
        self.pilot.set_goal(GoalRequest(kind, **goal), self.world.state())
        self.fly(seconds)

    def tour(self) -> None:
        self.goes(GATE["tour_s"], GoalKind.WAYPOINT, position_m=tuple(GATE["waypoint_m"]), heading_rad=math.pi)

    def fill(self) -> None:
        """On as it is, to the healthy flights' length."""
        self.fly((GATE["healthy_ticks"] - len(self.heights_m)) * self.dt)

    def agrees(self) -> bool:
        return self.limiter.same_mask and self.limiter.disagreement_n <= GATE["oracle_residual_n"]


@lru_cache(maxsize=None)
def broken(slot: str, kind: FaultKind, lag_scale: float) -> tuple[Flight, int]:
    """A hover, the fault, more hover, then a waypoint; and the mask by the end of the hover."""
    flight = Flight(lag_scale)
    flight.fly(GATE["settle_s"])
    flight.breaks(slot, Fault(kind, share=GATE["weak_share"]))
    for _ in range(round(GATE["hover_s"] / flight.dt)):
        flight.fly(flight.dt)
        if flight.mask and flight.noticed_s is None:
            flight.noticed_s = (len(flight.heights_m) - flight.broke) * flight.dt
    hovering = flight.mask
    flight.tour()
    return flight, hovering


# In a hover a thruster frozen at the thrust it needs, or whose nozzle is stuck where it should point, does nothing wrong
# yet; half a palm's hover thrust is under the limit (spec §4).
NOTICED = [("boot_l", FaultKind.DEAD), ("palm_l", FaultKind.DEAD), ("boot_r", FaultKind.WEAK), ("boot_l", FaultKind.FULL),
           ("palm_r", FaultKind.FULL), ("boot_l", FaultKind.SENSOR), ("palm_l", FaultKind.SENSOR)]
QUIET = [("boot_l", FaultKind.FROZEN), ("palm_l", FaultKind.FROZEN), ("palm_r", FaultKind.WEAK), ("boot_r", FaultKind.GIMBAL),
         ("palm_l", FaultKind.GIMBAL)]


@pytest.mark.parametrize("lag_scale", GATE["lag_scales"])
@pytest.mark.parametrize("slot, kind", NOTICED, ids=lambda v: getattr(v, "name", v))
def test_a_broken_thruster_is_noticed_and_flown_without(slot, kind, lag_scale):
    flight, hovering = broken(slot, kind, lag_scale)
    assert flight.agrees() and hovering == flight.mask == 1 << SLOTS.index(slot)
    assert flight.noticed_s <= GATE["max_notice_s"]
    hover = np.array(flight.heights_m[flight.broke:flight.broke + round(GATE["hover_s"] / flight.dt)]) - flight.heights_m[flight.broke - 1]
    assert -hover.min() < GATE["max_height_lost_m"] and hover.max() < GATE["max_height_gained_m"]
    assert flight.modes == {Mode.MODE_NOMINAL}


@pytest.mark.parametrize("lag_scale", GATE["lag_scales"])
@pytest.mark.parametrize("slot, kind", QUIET, ids=lambda v: getattr(v, "name", v))
def test_a_fault_that_does_no_harm_yet_accuses_nobody_else(slot, kind, lag_scale):
    flight, hovering = broken(slot, kind, lag_scale)
    assert flight.agrees() and hovering == 0 and flight.mask in (0, 1 << SLOTS.index(slot))
    assert flight.modes == {Mode.MODE_NOMINAL}


def test_a_thruster_stuck_open_dies_away_through_its_lag():
    """Q-3: masking closes the valve, and the thrust left then falls as exp(-t/tau): never at once."""
    flight, _ = broken("boot_l", FaultKind.FULL, 1.0)
    slot, tau = SLOTS.index("boot_l"), flight.world.thrusters.ratings[0].thrust_time_constant_s
    made = np.array(flight.made_n)[:, slot]
    shut = flight.broke + round(flight.noticed_s / flight.dt) - 1      # the tick it was masked in
    ticks = np.arange(20)
    assert made[shut - 1] > made[flight.broke - 1] + LIMIT_N
    assert np.allclose(made[shut + ticks], made[shut - 1] * np.exp(-(ticks + 1) * flight.dt / tau), rtol=1e-9)


PAIRS = [("boot_l", "boot_r"), ("palm_l", "palm_r"), ("boot_l", "palm_l"), ("boot_l", "palm_r")]


@pytest.mark.parametrize("after_s", [0.0, GATE["second_after_s"]], ids=["at once", "staggered"])
@pytest.mark.parametrize("first, second", PAIRS)
def test_two_broken_thrusters_are_each_noticed(first, second, after_s):
    """What the suit can still do with two is 5d's; here each is found, and no other is accused. With boot_l out the limiter may
    ask the far palm for nothing for a while: dead, it then does just that, and is found once it is asked for thrust."""
    flight = Flight()
    flight.fly(GATE["settle_s"])
    flight.breaks(first, Fault(FaultKind.DEAD))
    flight.fly(after_s)
    flight.breaks(second, Fault(FaultKind.DEAD))
    flight.fly(GATE["hover_s"])
    assert flight.agrees() and flight.mask == 1 << SLOTS.index(first) | 1 << SLOTS.index(second)


@pytest.mark.parametrize("lag_scale", GATE["lag_scales"])
@pytest.mark.parametrize("slot, kind", [("boot_l", FaultKind.DEAD), ("palm_r", FaultKind.FULL), ("boot_l", FaultKind.FROZEN)],
                         ids=lambda v: getattr(v, "name", v))
def test_a_stalling_clock_hides_no_fault(slot, kind, lag_scale):
    flight = Flight(lag_scale, stalling=True)
    flight.fly(GATE["settle_s"])
    assert flight.mask == 0
    flight.breaks(slot, Fault(kind))
    flight.tour()
    assert flight.limiter.stalled > GATE["tour_s"] / flight.dt / GATE["stall_every"]
    assert flight.agrees() and flight.mask == 1 << SLOTS.index(slot)


def climb_turn_land(lag_scale: float, stalling: bool) -> Flight:
    flight = Flight(lag_scale, 0.0, stalling=stalling)
    flight.goes(GATE["climb_s"], GoalKind.HOVER, altitude_m=GATE["altitude_m"])
    flight.tour()
    flight.goes(GATE["land_s"], GoalKind.LAND)
    return flight


def arm_swing(lag_scale: float, stalling: bool) -> Flight:
    flight = Flight(lag_scale, stalling=stalling)
    flight.fly(GATE["settle_s"])
    flight.loop.move(LimbMovement(flight.world.model, flight.world.spec, PILOT["poses"]["arm_swing_opposed"]))
    return flight


def flip(lag_scale: float, stalling: bool) -> Flight:
    turned = (math.cos(NEAR_PI / 2.0), *(math.sin(NEAR_PI / 2.0) * a for a in SKEW))
    return Flight(lag_scale, GATE["flip_altitude_m"], turned, stalling)


def barrier_drop(lag_scale: float, stalling: bool) -> Flight:
    flight = Flight(lag_scale, GATE["drop_altitude_m"], stalling=stalling)
    flight.fly(GATE["healthy_ticks"] * flight.dt, force_n=np.zeros(3))
    assert any(Limit.LIMIT_FLOOR in limits for limits in flight.limits)
    return flight


def side_gust(lag_scale: float, stalling: bool) -> Flight:
    flight = Flight(lag_scale, stalling=stalling)
    flight.fly(GATE["settle_s"])
    flight.world.wind = Gust(GUST["peak_mps"] * np.array([1.0, 0.0, 0.0]), float(flight.world.data.time), 0.0, GUST["hold_s"])
    return flight


def ground_idle(lag_scale: float, stalling: bool) -> Flight:
    flight = Flight(lag_scale, 0.0, stalling=stalling)
    flight.fill()
    assert sum(Limit.LIMIT_GROUND_IDLE in limits for limits in flight.limits) >= 0.9 * len(flight.limits)
    assert np.max(flight.made_n) < CALM_N      # what the first ticks asked, before the contact window filled
    return flight


def leaning_start(lag_scale: float, stalling: bool) -> Flight:
    """Off at full lift with every nozzle leaning the furthest it can, each its own way, and no reading to tell it by."""
    flight = Flight(lag_scale, stalling=stalling)
    plant = flight.world.thrusters
    for i, (rating, way) in enumerate(zip(plant.ratings, (0.0, 2.0, 4.0, 5.5))):
        lean = rating.cone_half_angle_rad
        plant.direction[i] = [math.sin(lean) * math.cos(way), math.sin(lean) * math.sin(way), math.cos(lean)]
    return flight


HEALTHY = [leaning_start, climb_turn_land, arm_swing, flip, barrier_drop, side_gust, ground_idle]


@pytest.mark.parametrize("stalling", [False, True], ids=["steady clock", "stalling clock"])
@pytest.mark.parametrize("lag_scale", GATE["lag_scales"])
@pytest.mark.parametrize("case", HEALTHY, ids=lambda case: case.__name__)
def test_a_healthy_suit_accuses_nobody(case, lag_scale, stalling):
    """multi_thruster_flight.md §7, no false faults, with noise and the lag at each end of its tolerance together."""
    flight = case(lag_scale, stalling)
    flight.fill()
    print(f"{case.__name__:16s} lag x{lag_scale} {'stalling' if stalling else 'steady':8s}: {len(flight.heights_m)} ticks, "
          f"peak residual {flight.limiter.peak_n:.1f} N of {LIMIT_N:.0f}, oracle within {flight.limiter.disagreement_n:.1e} N")
    assert flight.agrees() and flight.mask == 0 and len(flight.heights_m) >= GATE["healthy_ticks"]
    assert flight.limiter.peak_n < LIMIT_N or stalling


def test_a_reset_mends_the_thrusters():
    flight = Flight()
    flight.breaks("boot_l", Fault(FaultKind.DEAD))
    flight.fly(1.0)
    assert flight.mask == 1 and flight.world.thrusters.shut == {0}
    flight.world.reset([0.0, 0.0, 0.0])
    assert not flight.world.thrusters.faults and not flight.world.thrusters.shut
