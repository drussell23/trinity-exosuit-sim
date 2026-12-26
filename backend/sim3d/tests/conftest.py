"""Fixtures for the 3D tests: the shipped suit spec and envelope, and a fresh world."""
import pytest

from backend.safety.envelope import load_envelope
from backend.sim3d.world import SuitWorld
from backend.suit_spec import load_suit_spec


@pytest.fixture
def spec() -> dict:
    return load_suit_spec()


@pytest.fixture
def envelope() -> dict:
    return load_envelope()


@pytest.fixture
def world(spec) -> SuitWorld:
    return SuitWorld(spec)
