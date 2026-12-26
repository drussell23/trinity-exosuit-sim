"""Shared aerodynamic model: lift direction, magnitude, stall, compressibility, validation."""
import math

import numpy as np
import pytest

from backend.aerodynamics.environmental_effects.atmospheric_density import density_at_altitude
from backend.aerodynamics.flight_models.aerodynamic_forces import (
    DEFAULT_STALL_ANGLE,
    aerodynamic_forces,
    compute_lift_coefficient,
    lift_direction,
)
from backend.aerodynamics.utils.constants import UP_AXIS

POLAR = dict(wing_area=2.0, Cl0=0.1, Cld_alpha=5.0, Cd0=0.02, k=0.1)


def forces(velocity, alpha=0.1, altitude=100.0, **extra):
    return aerodynamic_forces(np.asarray(velocity, float), alpha, altitude, **POLAR, **extra)


DIRECTIONS = [(25, 0, 0), (20, 10, 0), (0, -20, 5), (-7, 3, 11), (3, 40, -2), (0, 0, -30)]


@pytest.mark.parametrize("velocity", DIRECTIONS)
def test_lift_is_perpendicular_to_the_airflow(velocity):
    lift, _ = forces(velocity)
    assert abs(np.dot(lift, velocity)) <= 1e-9 * np.linalg.norm(lift) * np.linalg.norm(velocity) + 1e-12


@pytest.mark.parametrize("velocity", DIRECTIONS)
def test_lift_lies_in_the_plane_of_airflow_and_lift_axis(velocity):
    lift, _ = forces(velocity)
    assert abs(np.dot(lift, np.cross(velocity, UP_AXIS))) <= 1e-9 * (np.linalg.norm(lift) + 1.0) * np.linalg.norm(velocity)


@pytest.mark.parametrize("velocity", DIRECTIONS)
def test_positive_lift_points_to_the_lift_axis_side(velocity):
    lift, _ = forces(velocity, alpha=0.2)
    assert np.dot(lift, UP_AXIS) >= 0.0


def test_level_flight_lift_has_the_classic_magnitude():
    V, alpha, altitude = 40.0, 0.1, 300.0
    lift, _ = forces([V, 0, 0], alpha=alpha, altitude=altitude)
    q = 0.5 * density_at_altitude(altitude) * V ** 2
    Cl = POLAR["Cl0"] + POLAR["Cld_alpha"] * alpha
    assert np.allclose(lift, q * POLAR["wing_area"] * Cl * UP_AXIS)


@pytest.mark.parametrize("vertical_speed", [20.0, -20.0])
def test_flow_along_the_lift_axis_makes_no_lift(vertical_speed):
    lift, drag = forces([0, vertical_speed, 0])
    assert np.allclose(lift, 0.0)
    assert np.dot(drag, [0, vertical_speed, 0]) < 0.0


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-3, 0.3, 1.0, math.pi / 2])
def test_lift_fades_continuously_as_flow_turns_vertical(angle):
    """Lift = level-flight lift x sin(angle off the lift axis): no jump near vertical."""
    level = np.linalg.norm(forces([20.0, 0, 0])[0])
    tilted = np.linalg.norm(forces([20 * math.sin(angle), -20 * math.cos(angle), 0])[0])
    assert tilted == pytest.approx(level * math.sin(angle), rel=1e-9, abs=1e-12)


def test_tilted_lift_axis_turns_the_lift():
    banked = np.array([0.0, math.cos(0.5), math.sin(0.5)])
    lift, _ = forces([30, 0, 0], lift_axis=banked)
    assert np.allclose(lift / np.linalg.norm(lift), banked)


def test_lift_direction_helper_matches_its_definition():
    flow = np.array([1.0, 0.0, 0.0])
    assert np.allclose(lift_direction(flow), UP_AXIS)
    assert np.allclose(lift_direction(UP_AXIS.copy()), 0.0)


def test_drag_opposes_motion():
    velocity = np.array([10.0, -3.0, 4.0])
    _, drag = forces(velocity)
    assert np.allclose(np.cross(drag, velocity), 0.0) and np.dot(drag, velocity) < 0.0


def test_zero_velocity_means_no_force():
    lift, drag = forces([0, 0, 0])
    assert not lift.any() and not drag.any()


def test_lift_saturates_at_stall():
    beyond = compute_lift_coefficient(0.1, 5.0, DEFAULT_STALL_ANGLE * 3)
    assert beyond == pytest.approx(0.1 + 5.0 * DEFAULT_STALL_ANGLE)
    assert compute_lift_coefficient(0.1, 5.0, -DEFAULT_STALL_ANGLE * 3) == pytest.approx(0.1 - 5.0 * DEFAULT_STALL_ANGLE)


def test_compressibility_raises_subsonic_lift():
    plain, _ = forces([200, 0, 0])
    corrected, _ = forces([200, 0, 0], compressibility=True)
    assert np.linalg.norm(corrected) > np.linalg.norm(plain)


@pytest.mark.parametrize("bad", [
    dict(velocity=[1.0, 2.0]),
    dict(velocity=[float("nan"), 0, 0]),
    dict(alpha=float("inf")),
    dict(lift_axis=[0.0, 0.0, 0.0]),
    dict(wing_area=0.0),
])
def test_invalid_inputs_are_rejected(bad):
    args = dict(velocity=[10.0, 0.0, 0.0], alpha=0.1, altitude=100.0, **POLAR)
    args.update(bad)
    with pytest.raises(ValueError):
        aerodynamic_forces(**args)


def test_non_numeric_coefficient_is_rejected():
    with pytest.raises(TypeError):
        aerodynamic_forces([10.0, 0, 0], 0.1, 100.0, 2.0, "0.1", 5.0, 0.02, 0.1)
