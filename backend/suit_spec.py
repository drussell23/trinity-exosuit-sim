"""
suit_spec.py -- the suit's physical description (config/suit_spec.yaml), failed closed.

Every model of the suit reads this one file: the point-mass flight model through
DEFAULT_CONFIG, the MuJoCo model through backend/sim3d/model.py. A missing or
unknown key, a non-number, a value out of range, or rates that do not fit
together raise SuitSpecError before any simulation is built.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from . import skeleton
from .config_schema import FINITE, FRACTION, NON_NEGATIVE, POSITIVE, choice, list_of, optional, text, validate, vector

SPEC_PATH = Path(__file__).resolve().parents[1] / "config" / "suit_spec.yaml"

NAME = text("a non-empty name", lambda v: bool(v.strip()))
HOLD = {"stiffness_nm_per_rad": POSITIVE, "damping_nms_per_rad": POSITIVE, "max_torque_nm": POSITIVE,
        "inertia_kg_m2": POSITIVE}
DRIVE = {"max_torque_nm": POSITIVE, "damping_nms_per_rad": POSITIVE}
SEGMENT = {"name": NAME, "parent": optional(NAME, None), "from": NAME, "to": NAME, "mass_kg": POSITIVE,
           "joint": choice(sorted(skeleton.AXES)), "capsule_radius_m": optional(POSITIVE, None),
           "box_m": optional({"size": vector(3, POSITIVE), "centre": vector(3)}, None),
           "limits_rad": optional(list_of(vector(2), 0, 3), []), "hold": optional(HOLD, None),
           "drive": optional(DRIVE, None)}
THRUSTER = {"name": NAME, "segment": NAME, "exit_m": vector(3), "axis": vector(3), "exit_diameter_m": POSITIVE,
            "cone_half_angle_rad": POSITIVE, "max_thrust_n": POSITIVE, "min_thrust_n": NON_NEGATIVE,
            "max_thrust_slew_n_per_s": POSITIVE, "gimbal_rate_rad_s": POSITIVE, "thrust_time_constant_s": POSITIVE,
            "mass_kg": POSITIVE}

SCHEMA: dict[str, Any] = {
    "mass_kg": POSITIVE,
    "gravity_m_s2": POSITIVE,
    "body": {"height_m": POSITIVE},
    "skeleton": {"joints": list_of({"name": NAME, "at": vector(3)}, 1), "segments": list_of(SEGMENT, 1),
                 "servo": {"stiffness_nm_per_rad": POSITIVE, "damping_nms_per_rad": POSITIVE},
                 "ground_points": list_of(NAME, 1)},
    "thrusters": list_of(THRUSTER, 1),
    "thruster_keep_out": {"keep_out_margin_m": POSITIVE, "plume_length_m": POSITIVE},
    "aerodynamics": {"wing_area_m2": NON_NEGATIVE, "Cl0": FINITE, "Cld_alpha": FINITE,
                     "Cd0": NON_NEGATIVE, "k": NON_NEGATIVE,
                     "bluff_body": {"drag_coefficient": POSITIVE,
                                    "projected_area_m2": {view: POSITIVE for view in ("front", "side", "top")},
                                    "centre_of_pressure_m": {view: vector(2) for view in ("front", "side", "top")},
                                    "cop_uncertainty_m": POSITIVE}},
    "ground": {"altitude_m": FINITE, "restitution": FRACTION, "friction": NON_NEGATIVE},
    "contact": {"time_constant_s": POSITIVE, "damping_ratio": POSITIVE},
    "stance": {"min_tipping_margin_m": POSITIVE},
    "simulation_3d": {"physics_dt_s": POSITIVE, "control_dt_s": POSITIVE,
                      "integrator": choice(["euler", "implicitfast", "implicit", "rk4"])},
}


class SuitSpecError(ValueError):
    """The suit description is incomplete or inconsistent: build nothing from it."""


def _check_rates(spec: Mapping[str, Any]) -> None:
    physics = spec["simulation_3d"]["physics_dt_s"]
    steps = spec["simulation_3d"]["control_dt_s"] / physics
    if round(steps) < 1 or not math.isclose(steps, round(steps), rel_tol=1e-9):
        raise SuitSpecError(f"simulation_3d.control_dt_s must be a whole number (>= 1) of physics steps, got {steps:g}")
    # MuJoCo silently stiffens a time constant below two steps; refuse instead of drifting.
    if spec["contact"]["time_constant_s"] < 2.0 * physics:
        raise SuitSpecError("contact.time_constant_s must be at least 2 * simulation_3d.physics_dt_s")


def validate_suit_spec(values: Any) -> dict[str, Any]:
    """The spec as nested {key: float}, or SuitSpecError naming what is wrong."""
    spec = validate(values, SCHEMA, SuitSpecError, what="the suit spec")
    _check_rates(spec)
    wrong = skeleton.problems(spec)
    if wrong:
        raise SuitSpecError("the suit spec's skeleton: " + "; ".join(wrong))
    return spec


def load_suit_spec(path: Optional[Path] = None) -> dict[str, Any]:
    """Read and validate the suit spec (default config/suit_spec.yaml)."""
    source = Path(path) if path is not None else SPEC_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise SuitSpecError(f"cannot read {source}: {error}") from error
    return validate_suit_spec(values)


def point_mass_sections(spec: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The spec as the point-mass model's config sections (FlightDynamics and Ground arguments)."""
    aero, ground = spec["aerodynamics"], spec["ground"]
    return {
        "suit": {"mass": spec["mass_kg"], "gravity": spec["gravity_m_s2"], "wing_area": aero["wing_area_m2"],
                 "Cl0": aero["Cl0"], "Cld_alpha": aero["Cld_alpha"], "Cd0": aero["Cd0"], "k": aero["k"]},
        "ground": {"altitude": ground["altitude_m"], "restitution": ground["restitution"],
                   "friction": ground["friction"]},
    }
