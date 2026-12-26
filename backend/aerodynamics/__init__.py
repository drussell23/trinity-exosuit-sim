"""
Aerodynamics package for Trinity Exosuit simulation.

This package provides comprehensive aerodynamic modeling including:
- Environmental effects (atmosphere, wind, turbulence)
- Flight dynamics and control
- Simulation runner and utilities

Subpackages and the names below load on first use (PEP 562), so importing one
part (for example the flight model) never depends on every other part importing.
"""
from typing import TYPE_CHECKING

from ..lazy_exports import lazy_exports

if TYPE_CHECKING:  # static view for editors and type checkers; nothing loads at runtime
    from . import control, environmental_effects, flight_models, utils
    from .control.autopilot import Autopilot
    from .control.controller import Controller
    from .environmental_effects import Ground, density_at_altitude, wind_at_position
    from .flight_models import FlightDynamics, StabilityControl, compute_thrust

# Public name -> module (relative to this package) that defines it.
_EXPORTS = {
    "FlightDynamics": ".flight_models",
    "StabilityControl": ".flight_models",
    "compute_thrust": ".flight_models",
    "Ground": ".environmental_effects",
    "density_at_altitude": ".environmental_effects",
    "wind_at_position": ".environmental_effects",
    "Controller": ".control.controller",
    "Autopilot": ".control.autopilot",
}
_SUBPACKAGES = ("environmental_effects", "flight_models", "control", "utils")

# Literal so static tools can read it; a test keeps it equal to the two tables above.
__all__ = [
    "environmental_effects", "flight_models", "control", "utils",
    "FlightDynamics", "StabilityControl", "compute_thrust", "Ground",
    "density_at_altitude", "wind_at_position", "Controller", "Autopilot",
]

__getattr__, __dir__ = lazy_exports(__name__, globals(), _EXPORTS, _SUBPACKAGES)
