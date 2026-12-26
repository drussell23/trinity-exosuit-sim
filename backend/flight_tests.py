"""
flight_tests.py -- loads config/flight_tests.yaml, the step 4 flight test gates, and fails closed.

Each test reads its tolerances and pass bounds from here (docs/specs/step4_mujoco_flight.md), never from
a constant of its own.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from .config_schema import FRACTION, POSITIVE, choice, list_of, number, validate
from .stream.config import POSES

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "flight_tests.yaml"

SCHEMA = {
    "boot_box": {"floor_band_m": POSITIVE, "tolerance_m": POSITIVE},
    "locked_parity": {
        "integrator": choice(["euler", "implicitfast", "implicit", "rk4"]), "seed": POSITIVE,
        "one_tick": {"samples": POSITIVE, "relative": POSITIVE, "spin_rad_s": POSITIVE, "cone_use": FRACTION},
        "manoeuvre_s": POSITIVE,
        "manoeuvre": {"position_m": POSITIVE, "attitude_rad": POSITIVE, "rate_rad_s": POSITIVE},
        "centre_of_mass_m": POSITIVE, "inertia_relative": POSITIVE, "torque_n_m": POSITIVE,
        "locked_inertia_relative": POSITIVE, "clamp_rad": POSITIVE},
    "live_hover": {"seconds": POSITIVE, "altitude_m": POSITIVE, "altitude_tolerance_m": POSITIVE, "tilt_rad": POSITIVE},
    "articulation": {
        "altitude_m": POSITIVE, "settle_s": POSITIVE, "seconds": {name: POSITIVE for name in POSES},
        "max_attitude_error_rad": POSITIVE, "max_position_drift_m": POSITIVE, "min_joint_room_rad": POSITIVE,
        "max_rest_stop_press_rad": POSITIVE, "max_palm_push_n": POSITIVE, "max_exact_authority_share": FRACTION},
    "thruster_out": {"seconds": POSITIVE, "max_height_lost_m": POSITIVE},
    "gust": {
        "altitude_m": POSITIVE, "settle_s": POSITIVE, "start_within_m": POSITIVE, "peak_mps": POSITIVE, "rise_s": POSITIVE, "hold_s": POSITIVE,
        "high_drag_coefficient": POSITIVE, "max_attitude_error_rad": POSITIVE, "max_drift_m": POSITIVE,
        "recover_s": POSITIVE, "recovered_m": POSITIVE},
    "nominal_flight": {
        "hover_altitude_m": POSITIVE, "settle_s": POSITIVE, "judge_s": POSITIVE, "hover_tolerance_m": POSITIVE,
        "waypoint_s": POSITIVE, "waypoint_tolerance_m": POSITIVE, "heading_after_s": POSITIVE,
        "heading_tolerance_rad": POSITIVE, "land_s": POSITIVE, "upright_tolerance_deg": POSITIVE},
    "recovery": {
        "altitude_m": POSITIVE, "seconds": POSITIVE,
        "start_offsets_rad": list_of(number("within 0.01 of 0", lambda v: abs(v) <= 0.01), 1), "settled_rad": POSITIVE,
        "max_time_ratio": POSITIVE, "max_height_ratio": POSITIVE, "max_overshoot_rad": POSITIVE, "final_lean_rad": POSITIVE},
    "flips": {"max_flip_overshoot_rad": POSITIVE},
}


class FlightTestsError(ValueError):
    """config/flight_tests.yaml is missing a key, has an unknown one, or a value fails its check."""


def load_flight_tests(path: Optional[Path] = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        return validate(yaml.safe_load(handle), SCHEMA, FlightTestsError, what=str(path or CONFIG_PATH))
