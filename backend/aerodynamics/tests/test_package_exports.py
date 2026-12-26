"""Package entry points: lazy exports, one canonical import name, no import cycles."""
import subprocess
import sys
from pathlib import Path

import pytest

import backend.aerodynamics as aerodynamics
from backend.lazy_exports import lazy_exports

REPO_ROOT = Path(__file__).resolve().parents[3]  # tests -> aerodynamics -> backend -> repo


def _fresh_python(code: str) -> subprocess.CompletedProcess:
    """Run code in a new interpreter from the repo root, so earlier imports cannot hide a failure."""
    return subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)


def test_all_matches_the_lazy_tables():
    assert sorted(aerodynamics.__all__) == sorted([*aerodynamics._SUBPACKAGES, *aerodynamics._EXPORTS])


def test_every_exported_name_resolves():
    for name in aerodynamics.__all__:
        assert getattr(aerodynamics, name) is not None


def test_flight_names_resolve_to_their_definitions():
    from backend.aerodynamics.environmental_effects.ground import Ground
    from backend.aerodynamics.flight_models.flight_dynamics import FlightDynamics
    assert aerodynamics.FlightDynamics is FlightDynamics
    assert aerodynamics.Ground is Ground


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="not_a_real_name"):
        aerodynamics.not_a_real_name


def test_name_both_exported_and_subpackage_is_rejected():
    with pytest.raises(ValueError, match="both exported and a subpackage"):
        lazy_exports("pkg", {}, {"thing": ".mod"}, ("thing",))


def test_flight_model_imports_without_loading_control():
    result = _fresh_python(
        "import sys, backend.aerodynamics.flight_models.flight_dynamics;"
        "assert 'backend.aerodynamics.control' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", ["autopilot", "sensor", "guidance", "controller", "actuator", "run_control"])
def test_each_control_module_imports_first_without_a_cycle(module):
    result = _fresh_python(f"import backend.aerodynamics.control.{module}")
    assert result.returncode == 0, result.stderr


def test_waypoint_planner_does_not_load_torch():
    result = _fresh_python(
        "import sys; from backend.autopilot import WaypointPlanner; assert 'torch' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr
