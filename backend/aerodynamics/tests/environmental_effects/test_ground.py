"""Ground plane: clearance, support force, touchdown impact, validation."""
import numpy as np
import pytest

from backend.aerodynamics.environmental_effects.ground import Ground
from backend.aerodynamics.utils.constants import UP_AXIS


def test_clearance_is_height_above_the_plane():
    ground = Ground(altitude=12.0)
    assert ground.clearance(np.array([3.0, 20.0, -1.0])) == pytest.approx(8.0)
    assert ground.clearance(np.array([0.0, 10.0, 0.0])) == pytest.approx(-2.0)


def test_frictionless_reaction_cancels_only_the_push_into_the_plane():
    ground = Ground(friction=0.0)
    on_plane, still = np.zeros(3), np.zeros(3)
    force = np.array([40.0, -900.0, 5.0])
    assert np.allclose(ground.reaction(on_plane, still, force), 900.0 * UP_AXIS)


def test_static_friction_holds_a_push_below_the_limit():
    ground = Ground(friction=0.5)
    force = np.array([40.0, -900.0, 5.0])  # in-plane push 40.3 N < 0.5 * 900 N
    assert np.allclose(ground.reaction(np.zeros(3), np.zeros(3), force), [-40.0, 900.0, -5.0])


def test_static_friction_caps_at_mu_n_against_a_larger_push():
    ground = Ground(friction=0.1)
    force = np.array([300.0, -900.0, 400.0])  # push 500 N > 0.1 * 900 N
    reaction = ground.reaction(np.zeros(3), np.zeros(3), force)
    assert np.allclose(reaction, [-54.0, 900.0, -72.0])  # 90 N against the push


def test_kinetic_friction_opposes_sliding_at_mu_n():
    ground = Ground(friction=0.4)
    sliding = np.array([3.0, 0.0, -4.0])
    reaction = ground.reaction(np.zeros(3), sliding, np.array([100.0, -1000.0, 0.0]))
    assert np.allclose(reaction, [-240.0, 1000.0, 320.0])  # 400 N along -(0.6, 0, -0.8)


def test_no_friction_without_normal_force():
    ground = Ground(friction=0.9)
    lifting = np.array([50.0, 10.0, 0.0])
    assert not ground.reaction(np.zeros(3), np.array([5.0, 0.0, 0.0]), lifting).any()


def test_reaction_never_pulls():
    ground = Ground()
    assert not ground.reaction(np.zeros(3), np.zeros(3), np.array([0.0, 50.0, 0.0])).any()


def test_no_reaction_in_the_air_or_when_leaving():
    ground = Ground()
    down = np.array([0.0, -500.0, 0.0])
    assert not ground.reaction(np.array([0.0, 1.0, 0.0]), np.zeros(3), down).any()
    assert not ground.reaction(np.zeros(3), np.array([0.0, 2.0, 0.0]), down).any()


@pytest.mark.parametrize("restitution", [0.0, 0.3, 1.0])
def test_touchdown_places_on_plane_and_reflects_by_restitution(restitution):
    ground = Ground(altitude=5.0, restitution=restitution)
    position, velocity = ground.touchdown(np.array([1.0, 4.9, 2.0]), np.array([3.0, -10.0, -1.0]))
    assert np.allclose(position, [1.0, 5.0, 2.0])
    assert np.allclose(velocity, [3.0, 10.0 * restitution, -1.0])


def test_touchdown_leaves_an_upward_velocity_alone():
    _, velocity = Ground().touchdown(np.zeros(3), np.array([0.0, 4.0, 0.0]))
    assert np.allclose(velocity, [0.0, 4.0, 0.0])


@pytest.mark.parametrize("kwargs", [
    dict(altitude=float("nan")), dict(altitude=float("inf")),
    dict(restitution=-0.1), dict(restitution=1.5), dict(restitution=float("nan")),
    dict(friction=-0.1), dict(friction=float("nan")), dict(friction=float("inf")),
])
def test_invalid_ground_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Ground(**kwargs)


def test_ground_is_immutable():
    with pytest.raises(AttributeError):
        Ground().altitude = 3.0
