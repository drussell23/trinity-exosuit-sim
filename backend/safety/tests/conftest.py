"""Fixtures for the safety tests: the shipped envelope and a fresh default simulation."""
import copy

import pytest

from backend.aerodynamics.simulations.run_simulation import DEFAULT_CONFIG, SuitSimulation
from backend.safety.envelope import load_envelope


@pytest.fixture
def envelope() -> dict:
    return load_envelope()


@pytest.fixture
def simulation() -> SuitSimulation:
    return SuitSimulation(config=copy.deepcopy(DEFAULT_CONFIG))
