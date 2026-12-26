"""Altitude hold: hover feedforward, response from gains, anti-windup, any mass, config forms."""
import math

import numpy as np
import pytest

from backend.aerodynamics.control.altitude_hold import AltitudeHold
from backend.aerodynamics.environmental_effects.ground import Ground
from backend.aerodynamics.flight_models.flight_dynamics import FlightDynamics
from backend.aerodynamics.utils.constants import g0

NO_AIR = dict(wing_area=2.0, Cl0=0.0, Cld_alpha=0.0, Cd0=0.0, k=0.0)
SUIT = dict(mass=100.0, wing_area=2.0, Cl0=0.1, Cld_alpha=5.0, Cd0=0.02, k=0.1)
DT = 0.01


def at(altitude, climb=0.0):
    return np.array([0.0, altitude, 0.0, 0.0, climb, 0.0])


def fly(model, hold, state, seconds):
    trace = [state]
    for _ in range(round(seconds / DT)):
        state = model.step(state, {"thrust": hold.thrust(state, model.mass, model.g, DT)}, DT)
        trace.append(state)
    return np.array(trace)


def test_on_target_and_still_commands_exactly_hover_thrust():
    hold = AltitudeHold(target_altitude=50.0, kp=1.0, ki=0.1, kd=2.0)
    assert hold.thrust(at(50.0), mass=80.0, gravity=g0, dt=DT) == pytest.approx(80.0 * g0)


def test_gains_from_response_place_the_poles_exactly():
    w, zeta, ratio = 2.0, 0.7, 0.5
    hold = AltitudeHold.from_response(10.0, natural_frequency=w, damping_ratio=zeta, integral_ratio=ratio)
    # Error dynamics s^3 + kd s^2 + kp s + ki must equal (s^2 + 2 zeta w s + w^2)(s + ratio w)
    expected = np.polymul([1.0, 2 * zeta * w, w * w], [1.0, ratio * w])
    np.testing.assert_allclose([1.0, hold.kd, hold.kp, hold.ki], expected)


def test_large_step_with_limited_thrust_never_overshoots():
    """Climb authority 0.5 g, braking authority g: a plain PID would overshoot this 300 m climb."""
    model = FlightDynamics(mass=100.0, **NO_AIR)
    hold = AltitudeHold.from_response(300.0, 1.0, 1.0, integral_ratio=0.1, max_thrust=1.5 * 100.0 * g0)
    trace = fly(model, hold, at(0.0), seconds=40.0)
    assert trace[:, 1].max() <= 300.0 + 0.05
    assert trace[-1, 1] == pytest.approx(300.0, abs=0.01)


def test_large_descent_brakes_in_time():
    model = FlightDynamics(mass=100.0, **NO_AIR)
    hold = AltitudeHold.from_response(20.0, 1.0, 1.0, max_thrust=1.3 * 100.0 * g0)
    trace = fly(model, hold, at(400.0), seconds=60.0)
    assert trace[:, 1].min() >= 20.0 - 0.05
    assert trace[-1, 1] == pytest.approx(20.0, abs=0.01)


def test_climbs_from_the_ground_to_target_and_holds():
    model = FlightDynamics(**SUIT)
    hold = AltitudeHold.from_response(150.0, natural_frequency=1.0, damping_ratio=1.0, integral_ratio=0.1,
                                      max_thrust=2000.0)
    trace = fly(model, hold, at(0.0), seconds=20.0)
    assert trace[:, 1].min() >= 0.0
    assert trace[-1, 1] == pytest.approx(150.0, abs=0.05)
    assert abs(trace[-1, 4]) < 0.05


def test_critically_damped_pd_does_not_overshoot():
    model = FlightDynamics(mass=100.0, **NO_AIR)
    hold = AltitudeHold.from_response(30.0, natural_frequency=1.5, damping_ratio=1.0)
    trace = fly(model, hold, at(10.0), seconds=10.0)
    assert trace[:, 1].max() <= 30.0 + 1e-6
    assert trace[-1, 1] == pytest.approx(30.0, abs=1e-3)


@pytest.mark.parametrize("mass", [50.0, 100.0, 220.0])
def test_same_gains_give_the_same_flight_for_any_mass(mass):
    reference = fly(FlightDynamics(mass=100.0, **NO_AIR), AltitudeHold(40.0, kp=1.0, kd=2.0), at(5.0), 6.0)
    trace = fly(FlightDynamics(mass=mass, **NO_AIR), AltitudeHold(40.0, kp=1.0, kd=2.0), at(5.0), 6.0)
    np.testing.assert_allclose(trace, reference, atol=1e-9)


def test_integral_does_not_wind_up_while_thrust_is_pinned():
    mass, ceiling = 100.0, 1.2 * 100.0 * g0  # can only climb at 0.2 g
    hold = AltitudeHold(target_altitude=200.0, kp=1.0, ki=0.5, kd=2.0, max_thrust=ceiling)
    state = at(0.0)
    for _ in range(100):
        assert hold.thrust(state, mass, g0, DT) == pytest.approx(ceiling)
    assert hold._integral == 0.0


def _settle_with_wrong_mass(hold, seconds=40.0):
    """The suit weighs 120 kg but the controller believes 100 kg: a steady 0.2 g shortfall."""
    model = FlightDynamics(mass=120.0, **NO_AIR, ground=Ground())
    state = at(60.0)
    for _ in range(round(seconds / DT)):
        state = model.step(state, {"thrust": hold.thrust(state, 100.0, g0, DT)}, DT)
    return state


def test_pd_alone_settles_below_target_by_the_shortfall():
    state = _settle_with_wrong_mass(AltitudeHold(target_altitude=60.0, kp=1.0, kd=2.0))
    # Equilibrium: 100 (kp e + g) = 120 g  ->  e = 0.2 g / kp
    assert 60.0 - state[1] == pytest.approx(0.2 * g0 / 1.0, rel=1e-3)


def test_integral_trims_out_the_steady_shortfall():
    state = _settle_with_wrong_mass(AltitudeHold.from_response(60.0, 1.0, 1.0, integral_ratio=0.3))
    assert state[1] == pytest.approx(60.0, abs=0.01)


def test_reset_forgets_the_integral():
    hold = AltitudeHold(target_altitude=10.0, kp=1.0, ki=1.0)
    hold.thrust(at(0.0), 100.0, g0, 1.0)
    hold.reset()
    assert hold.thrust(at(10.0), 100.0, g0, DT) == pytest.approx(100.0 * g0)


def test_thrust_never_negative():
    hold = AltitudeHold(target_altitude=0.0, kp=5.0, kd=5.0)
    assert hold.thrust(at(500.0, climb=50.0), 100.0, g0, DT) == 0.0


def test_from_config_with_gains_and_with_response():
    gains = AltitudeHold.from_config({"target_altitude": 5.0, "kp": 2.0, "ki": 0.1, "kd": 1.0, "max_thrust": 900.0})
    assert (gains.kp, gains.ki, gains.kd, gains.max_thrust) == (2.0, 0.1, 1.0, 900.0)
    response = AltitudeHold.from_config({"target_altitude": 5.0, "natural_frequency": 1.0, "damping_ratio": 0.5})
    assert (response.kp, response.kd, response.ki, response.max_thrust) == pytest.approx((1.0, 1.0, 0.0, None))


@pytest.mark.parametrize("kwargs", [
    dict(target_altitude=math.nan, kp=1.0), dict(target_altitude=1.0, kp=-1.0),
    dict(target_altitude=1.0, kp=1.0, kd=math.inf), dict(target_altitude=1.0, kp=1.0, max_thrust=0.0),
])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AltitudeHold(**kwargs)
