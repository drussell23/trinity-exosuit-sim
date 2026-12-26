"""Flight model: force bookkeeping (F = m a), shared aerodynamics, and the ground boundary."""
import math

import numpy as np
import pytest

from backend.aerodynamics.environmental_effects.ground import Ground
from backend.aerodynamics.flight_models import aerodynamic_forces as aero
from backend.aerodynamics.flight_models.flight_dynamics import FlightDynamics
from backend.aerodynamics.utils.constants import UP_AXIS, g0

MASS = 100.0
SUIT = dict(mass=MASS, wing_area=2.0, Cl0=0.1, Cld_alpha=5.0, Cd0=0.02, k=0.1)
NO_AIR = dict(mass=MASS, wing_area=2.0, Cl0=0.0, Cld_alpha=0.0, Cd0=0.0, k=0.0)
DT = 0.01


def at(altitude, velocity=(0.0, 0.0, 0.0)):
    return np.array([0.0, altitude, 0.0, *velocity])


def fly(model, state, control, seconds, dt=DT):
    trace = [state]
    for _ in range(round(seconds / dt)):
        state = model.step(state, control, dt)
        trace.append(state)
    return np.array(trace)


# --- Bug 1: thrust is a force, divided by mass once ---------------------------

def test_thrust_equal_to_weight_hovers():
    model = FlightDynamics(**SUIT)
    trace = fly(model, at(100.0), {"thrust": MASS * g0}, seconds=2.0)
    assert np.allclose(trace[:, 3:], 0.0, atol=1e-12)
    assert np.allclose(trace[:, 1], 100.0, atol=1e-12)


@pytest.mark.parametrize("mass", [1.0, 80.0, 250.0])
def test_twice_weight_accelerates_up_at_g_for_any_mass(mass):
    model = FlightDynamics(**{**SUIT, "mass": mass})
    accel = model.derivatives(at(100.0), {"thrust": 2 * mass * g0})[3:]
    assert np.allclose(accel, g0 * UP_AXIS)


def test_vector_thrust_acts_in_its_direction():
    model = FlightDynamics(**SUIT)
    push = np.array([300.0, MASS * g0, -50.0])
    accel = model.derivatives(at(100.0), {"thrust": push})[3:]
    assert np.allclose(accel, [3.0, 0.0, -0.5])


@pytest.mark.parametrize("thrust", [float("nan"), float("inf"), [1.0, 2.0], [[1.0, 2.0, 3.0]]])
def test_malformed_thrust_is_rejected(thrust):
    with pytest.raises(ValueError):
        FlightDynamics(**SUIT).derivatives(at(100.0), {"thrust": thrust})


# --- Bug 2: lift is perpendicular to the airflow --------------------------------

def test_lift_from_the_flight_model_is_the_shared_model():
    model = FlightDynamics(**SUIT)
    velocity, alpha, altitude = np.array([30.0, -4.0, 7.0]), 0.3, 250.0
    expected = aero.aerodynamic_forces(velocity, alpha, altitude, 2.0, 0.1, 5.0, 0.02, 0.1)
    for got, want in zip(model.aerodynamic_forces(velocity, alpha, altitude), expected):
        assert np.allclose(got, want)


def test_falling_straight_down_gets_no_lift_brake():
    lift, drag = FlightDynamics(**SUIT).aerodynamic_forces(np.array([0.0, -20.0, 0.0]), 0.0, 100.0)
    assert np.allclose(lift, 0.0)
    assert drag[1] > 0.0  # drag alone opposes the fall


def test_stall_applies_inside_the_flight_model():
    model = FlightDynamics(**SUIT)
    assert model.aerodynamic_coeffs(math.radians(40))[0] == pytest.approx(model.aerodynamic_coeffs(model.stall_angle)[0])


# --- Bug 3: the ground is a boundary --------------------------------------------

def test_free_fall_lands_and_rests_on_the_ground():
    trace = fly(FlightDynamics(**SUIT), at(20.0), {"thrust": 0.0}, seconds=5.0)
    assert trace[:, 1].min() >= 0.0
    assert trace[-1, 1] == 0.0 and np.allclose(trace[-1, 3:], 0.0)


def test_ground_at_any_altitude_is_respected():
    model = FlightDynamics(**SUIT, ground=Ground(altitude=1500.0))
    trace = fly(model, at(1520.0), {"thrust": 0.0}, seconds=5.0)
    assert trace[:, 1].min() >= 1500.0


def test_touchdown_is_located_inside_the_step():
    """Elastic bounce in a vacuum returns to the drop height: only true if the impact
    happens at the real touchdown time, not at the end of the step that crossed it."""
    model = FlightDynamics(**NO_AIR, ground=Ground(restitution=1.0))
    height = 10.0
    period = 2.0 * math.sqrt(2.0 * height / g0)
    dt = period / 37.3  # touchdown falls mid-step, never on a step boundary
    trace = fly(model, at(height), {"thrust": 0.0}, seconds=period, dt=dt)
    assert trace[:, 1].max() == pytest.approx(height, rel=1e-6)
    assert trace[:, 1].min() >= 0.0


def test_partial_restitution_bounces_lower_and_settles():
    model = FlightDynamics(**NO_AIR, ground=Ground(restitution=0.5))
    trace = fly(model, at(10.0), {"thrust": 0.0}, seconds=8.0)
    assert trace[:, 1].min() >= 0.0
    assert trace[-1, 1] == 0.0 and abs(trace[-1, 4]) < 1e-9


def test_resting_suit_stays_until_thrust_exceeds_weight():
    model = FlightDynamics(**SUIT)
    rest = fly(model, at(0.0), {"thrust": 0.5 * MASS * g0}, seconds=1.0)
    assert np.allclose(rest[:, 1], 0.0) and np.allclose(rest[:, 3:], 0.0)
    takeoff = fly(model, at(0.0), {"thrust": 1.5 * MASS * g0}, seconds=1.0)
    assert takeoff[-1, 1] > 0.0


def test_sliding_on_the_ground_keeps_horizontal_motion_and_stays_on_it():
    model = FlightDynamics(**SUIT)
    trace = fly(model, at(0.0, velocity=(15.0, 0.0, 0.0)), {"thrust": 0.0, "alpha": -0.2}, seconds=1.0)
    assert np.allclose(trace[:, 1], 0.0)
    assert trace[-1, 0] > 0.0


@pytest.mark.parametrize("mu", [0.2, 0.6, 1.0])
def test_friction_stops_a_slide_at_the_exact_distance_and_holds(mu):
    """Constant deceleration mu g: stops after v0^2 / (2 mu g), then stays put, never reversing."""
    v0 = 12.0
    model = FlightDynamics(**NO_AIR, ground=Ground(friction=mu))
    stop_time = v0 / (mu * g0)
    trace = fly(model, at(0.0, velocity=(v0 * 0.6, 0.0, v0 * 0.8)), {"thrust": 0.0},
                seconds=stop_time * 1.5, dt=stop_time / 23.7)
    travelled = np.linalg.norm(trace[-1, [0, 2]])
    assert travelled == pytest.approx(v0 ** 2 / (2 * mu * g0), rel=1e-9)
    assert np.allclose(trace[-1, 3:], 0.0)
    assert np.all(np.diff(trace[:, 0]) >= 0.0)  # never slides back


def test_static_friction_holds_a_suit_pushed_sideways_below_the_limit():
    model = FlightDynamics(**NO_AIR, ground=Ground(friction=0.5))
    push = np.array([0.3 * MASS * g0, 0.0, 0.0])  # 0.3 mg < 0.5 mg
    trace = fly(model, at(0.0), {"thrust": push}, seconds=1.0)
    assert np.allclose(trace[:, :3], 0.0) and np.allclose(trace[:, 3:], 0.0)


def test_push_above_the_limit_slides_at_the_net_acceleration():
    model = FlightDynamics(**NO_AIR, ground=Ground(friction=0.2))
    push = np.array([0.5 * MASS * g0, 0.0, 0.0])
    end = fly(model, at(0.0), {"thrust": push}, seconds=1.0)[-1]
    assert end[3] == pytest.approx((0.5 - 0.2) * g0, rel=1e-9)


def test_starting_on_the_ground_moving_down_does_not_sink():
    trace = fly(FlightDynamics(**SUIT), at(0.0, velocity=(0.0, -5.0, 0.0)), {"thrust": 0.0}, seconds=0.5)
    assert trace[:, 1].min() >= 0.0


def test_state_below_ground_is_rejected():
    with pytest.raises(ValueError, match="below the ground"):
        FlightDynamics(**SUIT).step(at(-0.5), {"thrust": 0.0}, DT)


@pytest.mark.parametrize("dt", [0.0, -0.01, float("nan"), float("inf")])
def test_invalid_time_step_is_rejected(dt):
    with pytest.raises(ValueError):
        FlightDynamics(**SUIT).step(at(10.0), {"thrust": 0.0}, dt)


@pytest.mark.parametrize("state", [np.zeros(5), [0, float("nan"), 0, 0, 0, 0]])
def test_malformed_state_is_rejected(state):
    with pytest.raises(ValueError):
        FlightDynamics(**SUIT).step(state, {"thrust": 0.0}, DT)


@pytest.mark.parametrize("kwargs", [dict(mass=0.0), dict(mass=-1.0), dict(mass=float("nan")), dict(gravity=-9.8)])
def test_invalid_model_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        FlightDynamics(**{**SUIT, **kwargs})


def test_rk4_unchanged_for_free_flight():
    """Away from the ground the step is plain RK4: a vacuum ballistic arc is exact."""
    model = FlightDynamics(**NO_AIR)
    start = at(500.0, velocity=(12.0, 30.0, -3.0))
    end = model.step(start, {"thrust": 0.0}, 1.0)
    expected_y = 500.0 + 30.0 - 0.5 * g0
    assert end[1] == pytest.approx(expected_y) and end[4] == pytest.approx(30.0 - g0)
    assert end[0] == pytest.approx(12.0) and end[2] == pytest.approx(-3.0)
