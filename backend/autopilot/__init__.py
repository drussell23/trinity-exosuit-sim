"""Autopilot package: waypoint planning. Names load on first use."""
from typing import TYPE_CHECKING

from ..lazy_exports import lazy_exports

if TYPE_CHECKING:  # static view for editors and type checkers; nothing loads at runtime
    from .waypoint_planner import WaypointPlanner

_EXPORTS = {
    "WaypointPlanner": ".waypoint_planner",
}

__all__ = [
    "WaypointPlanner",
]

__getattr__, __dir__ = lazy_exports(__name__, globals(), _EXPORTS)
