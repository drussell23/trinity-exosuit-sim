"""
bluff_body.py -- the suit's drag as a bluff body: how much area it shows the airflow and where the air pushes
(docs/specs/step4_mujoco_flight.md §7.2). Areas and centroids come from config/suit_spec.yaml aerodynamics.bluff_body,
measured on the built look by scripts/measure_centre_of_pressure.py. Suit frame (x left, y up, z forward), rest pose.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

# view: (the suit axis its flow runs along, the two axes its centroid gives)
VIEW_AXES = {"front": (2, (0, 1)), "side": (0, (2, 1)), "top": (1, (0, 2))}


class BluffBody:
    def __init__(self, block: Mapping[str, Any]):
        self.drag_coefficient = float(block["drag_coefficient"])
        self._area, self._centre = np.zeros(3), np.full((3, 3), np.nan)   # one row per flow axis
        for view, (flow, seen) in VIEW_AXES.items():
            self._area[flow] = block["projected_area_m2"][view]
            self._centre[flow, list(seen)] = block["centre_of_pressure_m"][view]
        # A view does not see where its centroid lies along its own flow, and no torque depends on it there: the other
        # two views' mean, so the blend below is continuous.
        self._centre = np.where(np.isnan(self._centre), np.nanmean(self._centre, axis=0), self._centre)
        self.middle_m = self._centre.mean(axis=0)

    def area_m2(self, flow: np.ndarray) -> float:
        """The area shown to flow along the unit `flow` (suit frame): Σ A_view |d · n_view|."""
        return float(self._area @ np.abs(flow))

    def centre_m(self, flow: np.ndarray) -> np.ndarray:
        """The centre of pressure for that flow: the views' centroids, weighted by |d|."""
        weight = np.abs(flow)
        return weight @ self._centre / weight.sum()

    def drag_n(self, airspeed: np.ndarray, flow: np.ndarray, density: float) -> np.ndarray:
        """-½ ρ C_D A(d) |v| v, in the frame of `airspeed` (m/s, through the air)."""
        return -0.5 * density * self.drag_coefficient * self.area_m2(flow) * float(np.linalg.norm(airspeed)) * airspeed
