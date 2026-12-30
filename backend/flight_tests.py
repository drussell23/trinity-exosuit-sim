"""
flight_tests.py -- loads config/flight_tests.yaml, the step 4 flight test gates, and fails closed.

Each test reads its tolerances and pass bounds from here (docs/specs/step4_mujoco_flight.md), never from
a constant of its own.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import yaml

from .config_schema import FINITE, FRACTION, POSITIVE, boolean, choice, integer, list_of, number, validate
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
    "sensor_noise": {
        "noise_n": list_of(POSITIVE, 1), "lag_scales": list_of(POSITIVE, 1), "seed": POSITIVE, "altitude_m": POSITIVE,
        "waypoint_m": list_of(number("finite", math.isfinite), 3),
        "seconds": {"idle": POSITIVE, "hover": POSITIVE, "tour": POSITIVE, "land": POSITIVE},
        "calm_setpoint_n": POSITIVE, "max_step_ratio": number(">= 1", lambda v: v >= 1.0), "flip_altitude_m": POSITIVE,
        "flip_seconds": POSITIVE, "max_flip_path_m": POSITIVE},
    "thruster_faults": {
        "noise_n": POSITIVE, "seed": POSITIVE, "lag_scales": list_of(POSITIVE, 1), "altitude_m": POSITIVE, "settle_s": POSITIVE,
        "hover_s": POSITIVE, "waypoint_m": list_of(number("finite", math.isfinite), 3), "tour_s": POSITIVE, "weak_share": FRACTION,
        "max_notice_s": POSITIVE, "max_height_lost_m": POSITIVE, "max_height_gained_m": POSITIVE, "second_after_s": POSITIVE,
        "stall_every": number(">= 2", lambda v: v >= 2), "healthy_ticks": POSITIVE, "climb_s": POSITIVE, "land_s": POSITIVE,
        "flip_altitude_m": POSITIVE, "drop_altitude_m": POSITIVE, "oracle_residual_n": POSITIVE},
    "fault_landings": {
        "masses_kg": list_of(POSITIVE, 1), "heights_m": list_of(POSITIVE, 1), "max_touchdown_m_s": POSITIVE,
        "unprotected_height_m": POSITIVE, "min_unprotected_m_s": POSITIVE, "pilot_heights_m": list_of(POSITIVE, 1),
        "swing_back": {"mass_kg": POSITIVE, "start_m": POSITIVE, "height_m": POSITIVE},
        "max_healthy_pilot_touchdown_m_s": POSITIVE, "max_faulted_pilot_touchdown_m_s": POSITIVE, "time_limit_s": POSITIVE},
    "touchdowns": {
        "settle_s": POSITIVE, "hover_altitude_m": POSITIVE, "gap_m": POSITIVE, "sink_m_s": POSITIVE, "after_s": POSITIVE,
        "hover_fractions": list_of(FRACTION, 1), "fore_aft_lean_rad": POSITIVE, "side_lean_rad": POSITIVE,
        "max_rock_gap_m": POSITIVE, "max_rock_ticks": POSITIVE,
        "hop": {"sink_m_s": POSITIVE, "starts_m": list_of(POSITIVE, 1), "hover_fractions": list_of(POSITIVE, 1),
                "slew_n_per_s": POSITIVE},
        "takeoff_fractions": list_of(POSITIVE, 1), "takeoff_s": POSITIVE, "min_climb_m": POSITIVE,
        "max_takeoff_lean_rad": POSITIVE},
    "fallen": {
        "lean_rad": POSITIVE, "hover_fractions": list_of(FRACTION, 1), "fall_s": POSITIVE, "max_latch_s": POSITIVE,
        "max_rise_m": POSITIVE, "laid_gap_m": POSITIVE, "off_s": POSITIVE, "lift_m": POSITIVE,
        "clip": {"gap_m": POSITIVE, "sinks_m_s": list_of(POSITIVE, 1), "leans_rad": list_of(POSITIVE, 1),
                 "slides_m_s": list_of(number("finite", math.isfinite), 1), "after_s": POSITIVE, "max_rise_m": POSITIVE,
                 "max_extra_sink_m_s": POSITIVE},
        "bank": {"altitude_m": POSITIVE, "leans_rad": list_of(POSITIVE, 1), "after_s": POSITIVE}},
    "flips": {"max_flip_overshoot_rad": POSITIVE},
    "ankle_hold": {"altitude_m": POSITIVE, "seconds": POSITIVE, "max_bend_rad": POSITIVE,
                   "settle_s": POSITIVE, "rest_speed_m_s": POSITIVE, "damping_margin": FRACTION},
    "standing_balance": {
        "gap_m": POSITIVE, "sink_m_s": POSITIVE, "settle_s": POSITIVE, "after_s": POSITIVE, "max_lean_rad": POSITIVE,
        "rest_speed_m_s": POSITIVE, "late_ticks": integer(0, 100),
        "noise": {"centre_m": POSITIVE, "speed_m_s": POSITIVE, "ankle_rad": POSITIVE},
        "shoves": list_of({"way": choice(("back", "forward", "left")), "speed_m_s": POSITIVE,
                           "centre_back_m": FINITE, "stands": boolean}, 1),
        "tipped": {"leans_rad": list_of(POSITIVE, 1), "max_latch_s": POSITIVE, "pilot_s": POSITIVE, "max_hop_m": POSITIVE,
                   "max_rise_m": POSITIVE},
        "stuck_contact": {"altitude_m": POSITIVE, "sound_below_m": POSITIVE, "max_sink_m_s": POSITIVE},
        "retakeoff": {"idle_s": POSITIVE, "altitude_m": POSITIVE, "within_s": POSITIVE, "max_later_s": POSITIVE}},
}


class FlightTestsError(ValueError):
    """config/flight_tests.yaml is missing a key, has an unknown one, or a value fails its check."""


def load_flight_tests(path: Optional[Path] = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        return validate(yaml.safe_load(handle), SCHEMA, FlightTestsError, what=str(path or CONFIG_PATH))
