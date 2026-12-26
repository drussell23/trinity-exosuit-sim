"""
The compiled safety limiter, flown closed-loop with the Python flight physics.

Every flight is: brain (the real AltitudeHold, or a scripted fault) -> native
SafetyLimiter -> FlightDynamics with aerodynamics, gravity and the ground.
"""
import threading

import numpy as np
import pytest

from backend.safety.abi import Limit, Mode, Verdict
from backend.safety.limiter import Telemetry

from flight_harness import NOMINAL, altitude_hold_brain, armed, fly

AT_100M = np.array([0.0, 100.0, 0.0, 0.0, 0.0, 0.0])


def test_brain_asking_past_the_ceiling_stops_below_it(simulation, envelope):
    ceiling = envelope["max_altitude_m"]
    brain = altitude_hold_brain(simulation, target=ceiling + 200.0)
    flight = fly(simulation, armed(simulation, envelope), brain, AT_100M, seconds=60.0)
    assert flight.altitude.max() <= ceiling  # zero overshoot, against real drag and gravity
    assert flight.altitude[-1] == pytest.approx(ceiling, abs=2.0)  # and it does use the room it has
    assert any(Limit.LIMIT_CEILING in s.limits for s in flight.statuses)


def test_cutting_thrust_high_up_is_held_to_the_descent_rate_and_lands_softly(simulation, envelope):
    start = np.array([0.0, 400.0, 0.0, 0.0, 0.0, 0.0])
    flight = fly(simulation, armed(simulation, envelope), lambda *_: np.zeros(3), start, seconds=90.0)
    sink = -flight.climb
    assert sink.max() <= envelope["max_descent_rate_m_s"] * 1.01
    assert flight.altitude.min() >= envelope["min_altitude_m"]
    touchdown = int(np.argmax(flight.altitude <= envelope["min_altitude_m"]))
    assert touchdown > 0, "the suit should reach the ground"
    assert sink[touchdown - 1] <= envelope["max_touchdown_speed_m_s"] * 1.01  # landed, not dropped


def test_silent_brain_triggers_a_controlled_descent_to_the_ground(simulation, envelope):
    hold = altitude_hold_brain(simulation, target=100.0)
    def brain(tick, t, state):
        return hold(tick, t, state) if t < 5.0 else None  # the brain stalls at t = 5 s
    flight = fly(simulation, armed(simulation, envelope), brain, AT_100M, seconds=75.0)
    mid = (flight.times > 20.0) & (flight.altitude > 10.0)
    assert -flight.climb[mid] == pytest.approx(envelope["failsafe_descent_rate_m_s"], abs=0.05)
    assert flight.altitude[-1] == 0.0
    assert flight.statuses[-1].mode == Mode.MODE_FAILSAFE
    assert Limit.LIMIT_WATCHDOG in flight.statuses[-1].limits
    assert np.linalg.norm(flight.statuses[-1].thrust_n) == envelope["min_thrust_n"]  # idle on the ground


def test_nan_telemetry_cuts_thrust_and_stays_latched(simulation, envelope):
    brain = altitude_hold_brain(simulation, target=100.0)
    def telemetry(t):
        return Telemetry(battery_soc=float("nan"), max_temp_c=40.0) if 3.0 <= t < 3.5 else NOMINAL
    flight = fly(simulation, armed(simulation, envelope), brain, AT_100M, seconds=6.0, telemetry=telemetry)
    after = [s for t, s in zip(flight.times[1:], flight.statuses) if t >= 3.0]
    assert all(s.verdict == Verdict.VERDICT_STOPPED for s in after)  # telemetry recovered, latch held
    assert all(np.linalg.norm(s.thrust_n) == 0.0 for s in after)


def test_low_battery_latches_a_descent_the_brain_cannot_override(simulation, envelope):
    brain = altitude_hold_brain(simulation, target=300.0)  # keeps asking to climb
    low = Telemetry(battery_soc=envelope["min_battery_soc"] / 2, max_temp_c=40.0)
    def telemetry(t):
        return low if t >= 2.0 else NOMINAL
    flight = fly(simulation, armed(simulation, envelope), brain, AT_100M, seconds=30.0, telemetry=telemetry)
    late = flight.times > 15.0
    assert np.all(flight.climb[late] < 0.0)
    assert flight.statuses[-1].mode == Mode.MODE_FAILSAFE_LATCHED


def test_slew_limit_holds_on_every_tick(simulation, envelope):
    def brain(tick, t, state):
        return np.array([0.0, 1900.0 if (tick // 50) % 2 else 200.0, 0.0])  # bang-bang every 0.5 s
    flight = fly(simulation, armed(simulation, envelope), brain, AT_100M, seconds=5.0)
    steps = np.linalg.norm(np.diff(flight.thrust(), axis=0), axis=1)
    assert steps.max() <= envelope["max_thrust_slew_n_per_s"] * simulation.dt * (1 + 1e-9)


def test_emergency_stop_from_another_thread(simulation, envelope):
    limiter = armed(simulation, envelope)
    brain = altitude_hold_brain(simulation, target=100.0)
    def press_stop(tick, t, state):
        if tick == 200:
            stopper = threading.Thread(target=limiter.request_estop)
            stopper.start()
            stopper.join()
        return brain(tick, t, state)
    flight = fly(simulation, limiter, press_stop, AT_100M, seconds=3.0)
    assert flight.statuses[150].mode == Mode.MODE_NOMINAL
    assert flight.statuses[-1].verdict == Verdict.VERDICT_STOPPED
    assert Limit.LIMIT_ESTOP in flight.statuses[-1].limits


def test_reset_needs_nominal_telemetry_and_a_fresh_command(simulation, envelope):
    from backend.safety.limiter import suit_state
    limiter = armed(simulation, envelope)
    limiter.request_estop()
    ok = suit_state(AT_100M, False, NOMINAL, 0.0, limiter.thrusters)
    assert limiter.evaluate(ok, (1, [0, 981, 0]), 10_000_000).mode == Mode.MODE_STOPPED
    hot = suit_state(AT_100M, False, Telemetry(0.9, envelope["max_temp_c"] + 1), 0.0, limiter.thrusters)
    assert not limiter.reset_estop(hot)
    assert limiter.reset_estop(ok)
    assert limiter.evaluate(ok, None, 20_000_000).mode == Mode.MODE_FAILSAFE  # waits for the brain
    assert limiter.evaluate(ok, (2, [0, 981, 0]), 30_000_000).mode == Mode.MODE_NOMINAL


def test_floor_lets_a_slow_suit_touch_down_instead_of_pushing_it_back(simulation, envelope):
    from backend.safety.limiter import ThrusterEcho, suit_state
    limiter = armed(simulation, envelope)
    echo = ThrusterEcho(limiter.thrusters)
    model = simulation.flight_dynamics
    hover = [0.0, model.mass * model.g, 0.0]
    tick_ns = round(simulation.dt * 1e9)
    still = np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
    for tick in range(1, 200):  # let the output slew up to hover
        echo.observe(limiter.evaluate(suit_state(still, False, NOMINAL, 0.0, echo.telemetry()), (tick, hover),
                                      tick * tick_ns))
    sink = 0.8 * envelope["max_touchdown_speed_m_s"]
    last_tick = np.array([0.0, 0.5 * sink * simulation.dt, 0.0, 0.0, -sink, 0.0])  # contact within this tick
    status = limiter.evaluate(suit_state(last_tick, False, NOMINAL, 0.0, echo.telemetry()),
                              (200, [0.0, 0.9 * hover[1], 0.0]), 200 * tick_ns)
    assert Limit.LIMIT_FLOOR not in status.limits
    assert Limit.LIMIT_DESCENT_RATE not in status.limits


LANDINGS = [(fraction, slew_scale, 30.0) for slew_scale in (1.0, 0.5) for fraction in (0.0, 0.5, 0.9, 0.97, 0.99, 0.995)]
LANDINGS.append((0.5, 0.5, 120.0))  # long fall, slow slew: needs the shed's coasting ticks


@pytest.mark.parametrize("hover_fraction, slew_scale, height", LANDINGS)
def test_landing_does_not_hop(simulation, envelope, hover_fraction, slew_scale, height):
    """A descent from rest only ever goes down: braking thrust is shed before the suit
    stops short of the floor, so it never reverses upward, before or after contact."""
    envelope = {**envelope, "max_thrust_slew_n_per_s": envelope["max_thrust_slew_n_per_s"] * slew_scale}
    model = simulation.flight_dynamics
    thrust = np.array([0.0, hover_fraction * model.mass * model.g, 0.0])
    start = np.array([0.0, height, 0.0, 0.0, 0.0, 0.0])
    flight = fly(simulation, armed(simulation, envelope), lambda *_: thrust, start, seconds=40.0)
    touchdown = int(np.argmax(flight.altitude <= envelope["min_altitude_m"]))
    assert touchdown > 0, "the suit should reach the ground"
    assert -flight.climb[touchdown - 1] <= envelope["max_touchdown_speed_m_s"] * 1.01
    # The output moves one slew step per tick, so the finest upward push it can
    # leave is one step of surplus for one tick; anything more is a real bounce.
    quantum = envelope["max_thrust_slew_n_per_s"] * simulation.dt ** 2 / model.mass
    assert flight.climb.max() <= quantum, "the suit moved upward: braking bounced it before or after contact"
    assert flight.altitude[touchdown:].max() <= envelope["min_altitude_m"] + quantum * simulation.dt
