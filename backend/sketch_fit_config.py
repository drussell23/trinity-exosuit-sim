"""
sketch_fit_config.py -- loads config/sketch_fit.yaml (how the suit is scored against the reference line art),
fails closed with the dotted key, and gives each landmark's height on the generated suit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from . import skeleton
from .visual_profile import SPACING
from .config_schema import FRACTION, NON_NEGATIVE, POSITIVE, boolean, choice, integer, list_of, number, optional, text, validate, vector
from .safety.abi import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "config" / "sketch_fit.yaml"
NAME = text("a name", lambda v: bool(v.strip()))
HEIGHT = optional(number("a height in [-1, 3] m", lambda v: -1.0 <= v <= 3.0), None)
PLUMB = {"column_px": NON_NEGATIVE, "bone": NAME, "end": choice(["head", "tail"])}
VIEW = {"sheet": NAME, "camera": choice(["front", "back", "left"]), "columns_px": vector(2, NON_NEGATIVE),
        "plumb": optional(PLUMB, None)}
FREE = choice(["half_width", "front", "back", "b1"])
FIT_CHAIN = {"chain": NAME, "free": list_of(FREE, 1), "shell_m": optional(NON_NEGATIVE, 0.0), "search_mm": optional(POSITIVE, None), "own_drawing": optional(boolean, False), "spacing_m": optional(POSITIVE, None), "lid": optional(boolean, False),
             "edge_spans": optional(lambda v: {k: {side: vector(2)(span) for side, span in _mapping(sides).items()} for k, sides in _mapping(v).items()}, {}),
             "straighten": optional(boolean, False), "along_axis": optional(boolean, False), "solve_z": optional(vector(2), None),
             "views": lambda v: {k: vector(2)(span) for k, span in _mapping(v).items()}}
LEG_SEGMENT = {"pivot": NAME, "bones": list_of(NAME, 1)}
LIMB = {"bone": NAME, "side": choice(["image_left", "image_right"])}
REGION = {"name": NAME, "bones": list_of(NAME, 1), "above_m": optional(number("finite", lambda v: True), -1e9)}
SEED_PLATE = {"standoff_m": NON_NEGATIVE, "thickness_m": POSITIVE, "material": NAME, "crown_m": optional(NON_NEGATIVE, 0.0), "edge_ratio": optional(FRACTION, None),
              "undercut_m": optional(NON_NEGATIVE, 0.0), "pocket_z": optional(vector(2), None), "tangent_from": optional(NAME, None),
              "tangent_shape": optional(NAME, "plane"), "tangent_axis_deg": optional(number("finite", lambda v: True), None),
              "spacing": optional(SPACING, None), "silhouette_guard_views": optional(list_of(NAME), []),
              "clear_of": optional({"plates": list_of(NAME, 1), "seam_m": POSITIVE}, None)}
PLATE_SEED = {"name": NAME, "view": NAME, "chain": NAME, "segment": NAME, "seed": vector(2), **SEED_PLATE,
              "also": optional({"view": NAME, "seed": vector(2)}, None), "cut": optional({"view": NAME, "seed": vector(2)}, None),
              "split": optional({"view": NAME, "line": list_of(vector(2), 2), "keep": vector(2)}, None),
              "trace": optional({"seal_px": optional(integer(0, 8), None), "rdp_epsilon_mm": optional(POSITIVE, None),
                                 "refine_passes": optional(integer(0, 32), None), "min_region_px": optional(integer(1, 10_000_000), None)}, None),
              "recessed_under": optional({"plates": list_of(NAME, 1), "clearance_m": POSITIVE}, None)}
LANDMARK = {"name": NAME, "front_m": HEIGHT, "back_m": HEIGHT, "side_m": HEIGHT,
            "suit": lambda v: _suit_reference(v)}
SCHEMA = {
    "sheets": lambda v: {k: NAME(p) for k, p in _mapping(v).items()},
    "ruler": {"step_m": POSITIVE, "ticks": integer(2, 1000), "ink_max": number("in [0, 255]", lambda v: 0 <= v <= 255),
              "tick_reach_px": vector(2, NON_NEGATIVE), "tick_fill": number("in (0, 1]", lambda v: 0 < v <= 1),
              "max_residual_m": POSITIVE},
    "views": lambda v: {k: validate(spec, VIEW, ValueError, f"[{k}]") for k, spec in _mapping(v).items()},
    "sketch": {"ink_max": number("in [0, 255]", lambda v: 0 <= v <= 255), "seal_px": integer(0, 50),
               "margin_m": NON_NEGATIVE, "min_island_px": integer(0, 100_000)},
    "render": {"shift_search_m": NON_NEGATIVE, "symmetry_search_m": POSITIVE},
    "edges": {"orientation_weight_mm": NON_NEGATIVE, "orientation_sigma_px": POSITIVE},
    "pose": {"view": NAME, "rows_m": vector(2), "max_turn_deg": POSITIVE,
             "limbs": list_of(LIMB, 1)},
    "regions": list_of(REGION, 1),
    "overlay": {"near_mm": NON_NEGATIVE, "far_mm": POSITIVE},
    "landmark_tolerance_m": POSITIVE,
    "body_fit": {"spacing_m": POSITIVE, "axis_reach_m": POSITIVE, "thetas": integer(8, 720), "search_mm": POSITIVE, "attach_mm": POSITIVE,
                 "smooth_weight": NON_NEGATIVE, "prior_weight": NON_NEGATIVE, "max_change_m": POSITIVE,
                 "max_harmonic": POSITIVE, "min_size_m": POSITIVE, "max_evaluations": integer(1, 100_000), "min_targets": integer(1, 100_000),
                 "chains": list_of(FIT_CHAIN, 1)},
    "extract": {"seal_px": integer(0, 20), "grow_px": integer(0, 20), "min_region_px": integer(1, 10_000_000),
                "rdp_epsilon_mm": POSITIVE, "max_grazing_deg": number("in (0, 90)", lambda v: 0 < v < 90),
                "theta_step_deg": POSITIVE, "round_trip": {"iou_floor": number("in (0, 1]", lambda v: 0 < v <= 1), "boundary_tol_px": NON_NEGATIVE,
                               "max_p95_edge_px": POSITIVE, "max_edge_px": POSITIVE, "edge_sigma_px": NON_NEGATIVE,
                               "edge_step_px": POSITIVE, "min_view_coverage": FRACTION},
                "refine_passes": integer(0, 8), "refine_backtracks": integer(0, 16), "fuse_step_mm": POSITIVE, "fuse_refine_rounds": integer(1, 8), "zone_margin_mm": POSITIVE,
                "dome_offset_passes": integer(1, 16), "dome_towards_step_deg": POSITIVE, "dome_outline_stroke_px": POSITIVE,
                "trace_step_mm": POSITIVE,
                "seed_plate": SEED_PLATE},
    "plate_blocks": lambda v: {k: list_of(PLATE_SEED, 1)(seeds) for k, seeds in _mapping(v).items()},
    "leg_pose": {"view": NAME, "axis_px": list_of(vector(2), 2), "segments": list_of(LEG_SEGMENT, 1),
                 "carried": {"bones": list_of(NAME, 1), "with": NAME}},
    "landmarks": list_of(LANDMARK, 1),
}


class SketchFitConfigError(ValueError):
    """config/sketch_fit.yaml is missing a key, has an unknown one, or a value out of range."""


def _mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"must be a non-empty mapping, got {value!r:.80}")
    return value


def _suit_reference(value: Any) -> dict[str, Any]:
    """Exactly one of {joint: name}, {profile: [path...]}, {along: {chain, from, joint, to, side}}."""
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in ("joint", "profile", "along"):
        raise ValueError(f"must be one of {{joint}}, {{profile}} or {{along}}, got {value!r:.80}")
    if "along" in value:
        along = validate(value["along"], {k: NAME for k in ("chain", "from", "joint", "to", "side")}, ValueError, "along")
        return {"along": along}
    return dict(value)


def load_sketch_fit(path: Optional[Path] = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return validate(raw, SCHEMA, SketchFitConfigError, what="sketch_fit")


def _profile_value(profile: Mapping[str, Any], path: list) -> float:
    """Walk a profile path: keys, list indexes, and {name: x} picking the list item named x."""
    node: Any = profile
    for step in path:
        node = next(item for item in node if item.get("name") == step["name"]) if isinstance(step, Mapping) else node[step]
    return float(node)


def suit_height(reference: Mapping[str, Any], spec: Mapping[str, Any], profile: Mapping[str, Any]) -> float:
    """Where the generated suit has a landmark (m above the soles): rig joints at the skeleton's height,
    profile values scaled from the profile's nominal height to it."""
    joints = skeleton.joints(spec)
    scale = spec["body"]["height_m"] / profile["nominal_height_m"]
    if "joint" in reference:
        return float(joints[reference["joint"]][1])
    if "profile" in reference:
        return _profile_value(profile, reference["profile"]) * scale
    along = reference["along"]
    marks = next(c for c in profile["chains"] if c["name"] == along["chain"])["joints"]
    t = (marks[along["joint"]] - marks[along["from"]]) / (marks[along["to"]] - marks[along["from"]])
    start, end = (joints[along[k] + along["side"]][1] for k in ("from", "to"))
    return float(start + t * (end - start))
