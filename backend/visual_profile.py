"""
visual_profile.py -- config/suit_visual_profile.yaml (the suit's look), checked before Blender runs.

Shapes and types are checked here with the shared validator; the cross-references
(chains named by plates, joints named by segments and bones, materials named by
parts, one bone per body segment) are checked by assets/exosuit/design.py when it
generates the suit, so the same rules hold inside Blender, which has no PyYAML.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from .config_schema import (FRACTION, NON_NEGATIVE, POSITIVE, boolean, choice, integer, list_of, number, optional,
                            text, validate, vector)
from .safety.abi import REPO_ROOT, Verdict

PROFILE_PATH = REPO_ROOT / "config" / "suit_visual_profile.yaml"
PATTERNS = ("none", "weave", "brushed", "knurl", "tiles")
NAME = text("a non-empty name", lambda v: bool(v.strip()))
HARMONIC_LIMIT = 4                 # polar harmonics a station may carry: k = 1..4 (geometry.HARMONICS)


def _section_row(value: Any) -> list:
    """[z, half_width, front, back, cx, cy, n], optionally ending in its harmonics [[a1, b1], ...] (k = 1..4,
    each a share of the radius, together under 0.5 so the outline never folds in on itself)."""
    if not isinstance(value, list) or len(value) not in (7, 8):
        raise ValueError(f"must be [z, half_width, front, back, cx, cy, n] and optional [[a1, b1], ...], got {value!r:.80}")
    row = vector(7)(value[:7])
    if len(value) == 7:
        return row
    pairs = list_of(vector(2), 1, HARMONIC_LIMIT)(value[7])
    if sum(abs(c) for pair in pairs for c in pair) >= 0.5:
        raise ValueError(f"harmonics {pairs} sum to 0.5 or more of the radius: the outline would fold")
    return row + [pairs]


SECTION_ROW = _section_row         # z, half_width, front, back, cx, cy, n [, harmonics]
RING_ROW = vector(5)               # z, half_width, half_depth, cx, cy
EXPONENT = number("in [1, 12]", lambda v: 1.0 <= v <= 12.0)
HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def srgb_to_linear(value: float) -> float:
    """One display (sRGB) channel in 0..1 as the linear value Blender's colours are in."""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _color(value: Any) -> list[float]:
    """A linear RGB triple in [0, 1], or "#RRGGBB" display (sRGB) hex, converted to linear."""
    if isinstance(value, str):
        if len(value) != 7 or value[0] != "#" or not set(value[1:]) <= HEX_DIGITS:
            raise ValueError(f"must be #RRGGBB, got {value!r}")
        return [srgb_to_linear(int(value[i:i + 2], 16) / 255.0) for i in (1, 3, 5)]
    return vector(3, FRACTION)(value)


COLOR = _color
RGBA = vector(4, FRACTION)
KEY = text("one character, A-Z or 0-9", lambda v: len(v) == 1 and (v.isdigit() or "A" <= v <= "Z"))
SPAN = vector(2)
ACCENT = "accent"                  # the material the accent mode fills

CHAIN = {"name": NAME, "material": NAME, "sections": list_of(SECTION_ROW, 2), "joints": lambda v: _joints(v),
         "segments": list_of({"segment": NAME, "from": NAME, "to": NAME}, 1),
         "mirror": optional(boolean, False), "facets": optional(integer(3, 512), None),
         "origin": optional(vector(3), [0.0, 0.0, 0.0]), "pose_deg": optional(number("in [-180, 180]",
                                                                                        lambda v: abs(v) <= 180), 0.0)}
PLATE = {"name": NAME, "chain": NAME, "segment": NAME, "z": SPAN, "deg": SPAN, "gap": NON_NEGATIVE,
         "thickness": POSITIVE, "material": NAME, "mirror": optional(boolean, False),
         "deg_top": optional(SPAN, None), "gap_top": optional(NON_NEGATIVE, None),
         "edge_m": optional(NON_NEGATIVE, None), "edge_ratio": optional(FRACTION, None),
         "chevron": optional(number("finite", lambda v: True), 0.0),
         "skew": optional(number("finite", lambda v: True), 0.0),
         "outline_n": optional(EXPONENT, None), "crown": optional(NON_NEGATIVE, 0.0),
         "facets": optional(integer(1, 64), None), "facet_softness": optional(FRACTION, 0.0),
         "rests_on": optional(NAME, None),
         # assets/exosuit/collar.py: the top edge cut clear of what `bone` turns through its fit pose boxes
         "collar": optional({"bone": NAME, "collar_clearance_m": POSITIVE, "gorget_min_height_m": number("finite", lambda v: True),
                             "sample_m": POSITIVE, "rim_step_deg": POSITIVE, "smooth_deg": POSITIVE}, None)}
GROOVE = {"path": list_of(vector(2), 2), "width_m": POSITIVE, "depth_m": POSITIVE}
SPACING = {"interior_m": optional(POSITIVE, None), "boundary_m": optional(POSITIVE, None), "groove_m": optional(POSITIVE, None)}   # unset: geometry's
# assets/exosuit/polygon_plate.py: a closed contour in the chain's (theta deg, z m), standing standoff_m off the body,
# or with rests_on, gap_m off the highest face, under its own contour, of that polygon plate (listed before it).
# A hairline gives `along` instead of a contour: width_m wide, inset_m inside its host's outline, between the
# outline corners nearest from and to (the shorter way round).
ALONG = {"from": vector(2), "to": vector(2), "inset_m": NON_NEGATIVE, "width_m": POSITIVE}
# assets/exosuit/dome_chart.py: with `tangent`, the contour (and grooves, along's ends) are (u, v) metres on the plane
# touching the chain toward (azimuth deg, elevation deg) from its axis at the height of the joint `from`.
TANGENT_SHAPES = ("plane", "ring")   # dome_chart: a plane tangent there, or a ring round a level axis
TANGENT = {"from": NAME, "towards": vector(2), "shape": optional(choice(TANGENT_SHAPES), "plane"),
           "axis_deg": optional(number("finite", lambda v: True), None)}
POLYGON_PLATE = {"name": NAME, "chain": NAME, "segment": NAME, "material": NAME, "mirror": optional(boolean, True),
                 "contour": optional(list_of(vector(2), 3), None), "along": optional(ALONG, None),
                 "standoff_m": optional(NON_NEGATIVE, None), "rests_on": optional(NAME, None),
                 "gap_m": optional(NON_NEGATIVE, 0.0), "thickness_m": POSITIVE, "crown_m": optional(NON_NEGATIVE, 0.0),
                 "crown_reach_m": optional(NON_NEGATIVE, None), "edge_m": optional(NON_NEGATIVE, None),
                 "edge_ratio": optional(FRACTION, None), "undercut_m": optional(NON_NEGATIVE, 0.0), "pocket_z": optional(vector(2), None), "grooves": optional(list_of(GROOVE), []),
                 "spacing": optional(SPACING, None), "tangent": optional(TANGENT, None),
                 # its outer face at least clearance_m under the underside of each plate named (a recessed visor)
                 "recessed_under": optional({"plates": list_of(NAME, 1), "clearance_m": POSITIVE}, None)}
DOME_TUNING = {"table_step_m": POSITIVE, "reach_m": POSITIVE, "march_step_m": POSITIVE, "bisect": integer(1, 64),
               "stencil_m": POSITIVE, "max_tilt_deg": number("in (0, 90)", lambda v: 0 < v < 90)}
POLYGON_TUNING = {"interior_spacing_m": POSITIVE, "boundary_spacing_m": POSITIVE, "groove_spacing_m": POSITIVE,
                  "edge_m": NON_NEGATIVE, "edge_ratio": FRACTION, "crown_reach_m": NON_NEGATIVE, "min_wall_ratio": FRACTION,
                  "max_offset_to_radius": FRACTION, "max_span_deg": number("in (0, 360)", lambda v: 0 < v < 360),
                  "conform_passes": integer(1, 64), "lift_passes": integer(1, 16), "sliver_area_ratio": FRACTION,
                  "ring_first_m": POSITIVE, "ring_growth": number(">= 1", lambda x: x >= 1.0),
                  "max_chord_error_m": POSITIVE, "max_straight_step_m": POSITIVE, "max_surface_gap_m": POSITIVE, "undercut_reach_m": POSITIVE,
                  "tangent": DOME_TUNING}
PANEL = {"name": NAME, "chain": NAME, "segment": NAME, "view": choice(["front", "back", "side", "top"]),
         "u": SPAN, "v": SPAN, "gap": NON_NEGATIVE, "thickness": POSITIVE, "material": NAME,
         "mirror": optional(boolean, False), "taper": optional(vector(2, POSITIVE), [1.0, 1.0]),
         "chevron": optional(number("finite", lambda v: True), 0.0), "arch": optional(number("finite", lambda v: True), 0.0),
         "skew": optional(number("finite", lambda v: True), 0.0), "crown": optional(NON_NEGATIVE, 0.0),
         "outline_n": optional(EXPONENT, None), "lean": optional(number("finite", lambda v: True), 0.0)}
FINITE = number("finite", lambda v: True)
HARDWARE_ROW = vector(7)            # sides, rx, ry, cx, cy, z0, z1: one prism of a stacked part
SEAT = {"chain": NAME, "deg": FINITE, "lift": FINITE,   # design.seated: on a body chain's surface, lift out
        "reach": optional(NON_NEGATIVE, 0.0)}
PLACEMENT = {"name": NAME, "kind": NAME, "segment": NAME, "material": NAME, "mirror": optional(boolean, False),
             "chain": optional(NAME, None), "view": optional(choice(["front", "back", "side", "top"]), None),
             "at": optional(list_of(vector(2), 1), None), "lift": optional(NON_NEGATIVE, 0.0), "sits_on": optional(NAME, None),
             "spin_deg": optional(FINITE, 0.0),
             "ring": optional({"at": vector(3), "tilt": vector(3), "radius": NON_NEGATIVE, "count": integer(1, 64),
                               "phase_deg": optional(FINITE, 0.0), "seat": optional(SEAT, None)}, None),
             "spots": optional({"tilt": vector(3), "at": list_of(vector(3), 1)}, None),
             "calm": optional(boolean, False)}
TUBE = {"name": NAME, "segment": NAME, "material": NAME, "radius": POSITIVE, "points": list_of(vector(3), 2),
        "facets": optional(integer(3, 64), 12), "chain": optional(NAME, None), "mirror": optional(boolean, False)}
DECAL_SHAPES = ("text", "rect", "frame", "stripes", "chevrons", "triangle", "warning", "bars")
DECAL_ELEMENT = {"shape": choice(DECAL_SHAPES), "material": NAME, "at": optional(vector(2), [0.0, 0.0]),
                 "size": optional(vector(2, POSITIVE), None), "layer": optional(integer(0, 8), 0),
                 "text": optional(NAME, None), "height": optional(POSITIVE, None),
                 "align": optional(choice(["left", "center", "right"]), "center"),
                 "spacing": optional(POSITIVE, 1.0), "stroke": optional(POSITIVE, None), "chamfer": optional(NON_NEGATIVE, 0.0),
                 "count": optional(integer(1, 64), None), "angle_deg": optional(FINITE, 0.0),
                 "pointing": optional(choice(["right", "left"]), "right")}
DECAL_PLACEMENT = {"name": NAME, "design": NAME, "target": NAME, "view": choice(["front", "back", "side", "top"]),
                   "at": vector(2), "spin_deg": optional(FINITE, 0.0), "scale": optional(POSITIVE, 1.0),
                   "sides": optional(list_of(choice(["right", "left"]), 1, 2), ["right"]),
                   "calm": optional(boolean, False)}
SEAM = {"chain": NAME, "segment": NAME, "z": SPAN, "deg": SPAN, "mirror": optional(boolean, False),
        "material": optional(NAME, None),
        "deg_top": optional(SPAN, None), "chevron": optional(number("finite", lambda v: True), 0.0),
         "skew": optional(number("finite", lambda v: True), 0.0)}
PIECE = {"name": NAME, "segment": NAME, "material": NAME, "n": EXPONENT, "facets": integer(3, 512),
         "rings": list_of(RING_ROW, 2), "mirror": optional(boolean, False), "chain": optional(NAME, None),
         "tilt": optional(vector(3), None), "at": optional(vector(3), None), "seat": optional(SEAT, None)}
MATERIAL = {"color": COLOR, "metallic": FRACTION, "roughness": FRACTION, "coat": FRACTION, "specular": FRACTION,
            "pattern": choice(PATTERNS), "pattern_period_m": POSITIVE, "pattern_depth": FRACTION,
            "smudge": optional(FRACTION, 0.0), "anisotropic": optional(FRACTION, 0.0), "ior": optional(POSITIVE, None),
            "roughness_range": optional(vector(2, FRACTION), None),
            "emission": optional({"color": COLOR, "strength": POSITIVE, "edge_share": optional(FRACTION, 1.0)}, None),
            "wear": optional({"amount": FRACTION, "color": COLOR, "roughness": FRACTION, "metallic": FRACTION,
                              "scratches": optional(FRACTION, 0.0), "scratch_bump": optional(FRACTION, 0.0),
                              "edge_m": optional(POSITIVE, None)}, None)}
RENDER_ENGINES = ("CYCLES", "BLENDER_EEVEE")
DIGIT = {"name": NAME, "material": NAME, "base": vector(3), "splay_deg": number("in [-90, 90]", lambda v: abs(v) <= 90),
         "bones": list_of(lambda v: _digit_bone(v), 1)}
HAND = {"name": NAME, "chain": NAME, "segment": NAME, "mirror": optional(boolean, False), "facets": integer(6, 128),
        "n": EXPONENT, "end_share": number("in (0, 0.5)", lambda v: 0 < v < 0.5), "end_scale": FRACTION,
        "joint_scale": POSITIVE, "joint_material": NAME, "digits": list_of(DIGIT, 1),
        "plate": optional({"material": NAME, "length_share": FRACTION, "width_scale": POSITIVE, "thickness": POSITIVE,
                           "embed": NON_NEGATIVE}, None)}
BONE = {"bone": NAME, "chain": NAME, "head": NAME, "tail": NAME, "mirror": optional(boolean, False)}

BAKE_PASS = {"samples": integer(1, 4096), "max_bounces": integer(0, 1024), "denoise": boolean,
             "filter": choice(("BOX", "GAUSSIAN", "BLACKMAN_HARRIS"))}

SCHEMA: dict[str, Any] = {
    "nominal_height_m": POSITIVE,
    "geometry": {"station_spacing_m": POSITIVE, "loft_tolerance_m": POSITIVE, "body_facets": integer(8, 512), "plate_row_spacing_m": POSITIVE,
                 "plate_column_spacing_m": POSITIVE, "plate_edge_m": NON_NEGATIVE, "plate_edge_ratio": FRACTION,
                 "bevel_m": NON_NEGATIVE, "bevel_segments": integer(1, 16), "bevel_shape": FRACTION, "weld_m": POSITIVE, "mend_m": POSITIVE, "bevel_share": FRACTION,
                 "small_part_m": POSITIVE, "small_part_bevel_segments": integer(1, 16), "weighted_normals": boolean, "smooth_angle_deg": number("in (0, 180)", lambda v: 0 < v < 180),
                 "plate_outline_n": optional(EXPONENT, None), "polygon_plate": POLYGON_TUNING},
    "chains": list_of(CHAIN, 1),
    "plates": list_of(PLATE),
    "panels": optional(list_of(PANEL), []),
    "polygon_plates": optional(list_of(POLYGON_PLATE), []),
    "decals": optional({"ink_m": POSITIVE, "lift_m": POSITIVE, "font_weight": NON_NEGATIVE, "max_edge_m": POSITIVE,
                        "cap_min_cos": number("in (0, 1)", lambda v: 0 < v < 1),
                        "designs": lambda v: _designs(v), "placements": list_of(DECAL_PLACEMENT)},
                       {"ink_m": 0.0003, "lift_m": 0.0002, "font_weight": 0.0, "max_edge_m": 0.002, "cap_min_cos": 0.5,
                        "designs": {}, "placements": []}),
    "hardware": optional({"kinds": lambda v: _kinds(v), "placements": list_of(PLACEMENT),
                          "tubes": list_of(TUBE)}, {"kinds": {}, "placements": [], "tubes": []}),
    "seams": {"gap": NON_NEGATIVE, "thickness": POSITIVE, "material": NAME, "lines": list_of(SEAM)},
    "delta": {"segment": NAME, "centre": vector(2), "flush_with": {"part": NAME, "rim_samples": integer(1, 256)}, "sides": integer(3, 64), "phase_deg": number("finite", lambda v: True),
              "steps": list_of(lambda v: _step(v), 1), "core": lambda v: _core(v), "core_clearance_m": NON_NEGATIVE},
    "pieces": list_of(PIECE),
    # design.calm: what a decal or a seated fastener lies on is a calm face (no rim, chamfer or groove under it)
    "calm_faces": {"grid": vector(2, POSITIVE), "max_relief_m": POSITIVE, "text_em": POSITIVE,
                   "required_segments": list_of(NAME)},
    # design._check_nozzles: a thruster's keep-out cylinder (suit spec) kept clear of all but its housing's parts
    "nozzle_zones": optional({"thrusters": list_of(NAME, 1), "housing": list_of(NAME, 1)}, None),
    "hands": optional(list_of(HAND), []),
    "rig": list_of(BONE, 1),
    "rig_fit_m": POSITIVE,
    "materials": lambda v: _materials(v),
    "trim_accent_mode": NAME,
    "accent_modes": lambda v: _materials(v),
    "surface": {"bump_distance_m": POSITIVE, "roughness_spread": FRACTION, "brush_stretch": POSITIVE,
                "brush_detail": number("in [0, 15]", lambda v: 0 <= v <= 15), "smudge_period_m": POSITIVE,
                "edge_wear_width_m": POSITIVE, "edge_wear_span": number("in (0, 1]", lambda v: 0 < v <= 1),
                "wear_breakup": number("in (0, 0.5]", lambda v: 0 < v <= 0.5), "wear_breakup_period_m": POSITIVE,
                "tile_seam_m": POSITIVE,
                "scratch_spacing_m": POSITIVE, "scratch_stretch": POSITIVE, "scratch_width": number("in (0, 0.5)", lambda v: 0 < v < 0.5),
                "scratch_patch_m": POSITIVE, "scratch_cover": FRACTION, "scratch_turns_deg": list_of(vector(3), 1),
                "breakup_broad_m": POSITIVE, "breakup_fine_m": POSITIVE, "breakup_fine_share": FRACTION,
                "breakup_band": vector(2, FRACTION)},
    "fit": optional({"hard_materials": list_of(NAME, 1), "soft_materials": list_of(NAME, 1),
                     "seated": list_of({"part": NAME, "into": NAME, "why": NAME}),
                     "sample_every": integer(1, 100), "ignore": list_of(NAME),
                     "sweeps": list_of({"bone": NAME, "axis": vector(3), "deg": number("in [-180, 180]", lambda v: abs(v) <= 180),
                                        "why": NAME}, 1),
                     "pose_boxes": optional(list_of({"bone": NAME, "deg": list_of(vector(2), 3), "step_deg": POSITIVE,
                                                     "why": NAME}), [])}, None),
    "mujoco_look": {"specular_base": FRACTION, "specular_per_metallic": FRACTION, "glow_emission": FRACTION},
    "studio": {"environment": {"ground_color": COLOR, "horizon_color": COLOR, "zenith_color": COLOR,
                               "horizon_height": number("in [0, 1)", lambda v: 0 <= v < 1), "strength": NON_NEGATIVE},
               "render": {"engine": choice(RENDER_ENGINES), "samples": integer(1, 65536), "denoise": boolean,
                          "exposure": number("in [-10, 10]", lambda v: abs(v) <= 10),
                          "view_transform": NAME, "look": NAME,
                          "glare": optional({"threshold": NON_NEGATIVE, "strength": FRACTION, "size": FRACTION,
                                             "saturation": FRACTION}, None)},
               "viewport": {"engine": choice(RENDER_ENGINES), "raytracing": boolean, "scene_lighting": boolean},
               "floor_half_size_m": POSITIVE, "camera_lens_mm": POSITIVE,
               "aim_height": FRACTION, "preview_aspect": POSITIVE, "floor_material": NAME,
               "lights": list_of({"name": NAME, "position": vector(3), "energy_w": NON_NEGATIVE, "color": COLOR,
                                  "size_m": POSITIVE, "size_y_m": optional(POSITIVE, None)}, 1),
               "views": list_of({"name": NAME, "azimuth_deg": number("finite", lambda v: True),
                                 "elevation_deg": number("in [-90, 90]", lambda v: abs(v) <= 90),
                                 "distance": POSITIVE, "focus": FRACTION}, 1)},
    # Every limiter verdict gets a tint, so a new verdict in suit.proto fails here until it has one.
    "viewer": {"keys": {"braking_halo": KEY, "thrust": KEY, "verdict_tint": KEY, "wiring": KEY},
               "wiring": {"shown_at_start": boolean, "cable_width_m": POSITIVE,
                          "cable_color": {name: RGBA for name in ("power", "estop", "data", "holdup")},
                          "part_color": {name: RGBA for name in ("power", "safety", "compute", "sensor", "radio",
                                                                  "estop", "node", "pack")}},
               "braking_halo": {"radius_m": POSITIVE, "thickness_m": POSITIVE, "warn_margin_m": POSITIVE,
                                "safe_color": RGBA, "alert_color": RGBA},
               "thrust_arrows": {"width_m": POSITIVE, "metres_per_weight": POSITIVE,
                                 "applied_color": RGBA, "requested_color": RGBA},
               "verdict_tint": {verdict.name: RGBA for verdict in Verdict}},
    "export": {"lods": list_of({"name": NAME, "ratio": number("in (0, 1]", lambda v: 0 < v <= 1),
                                "max_triangles": integer(1, 10_000_000)}, 1),
               "texture_px": integer(64, 16384), "bake_margin_px": integer(16, 256),
               "bake_passes": {name: BAKE_PASS for name in ("surface", "identity", "ao")},
               "bleed_check": {"mip": integer(0, 6), "max_excess": FRACTION}, "glow_dilation_px": integer(0, 256),
               "ao_distance_m": number("in (0, 1]", lambda v: 0 < v <= 1),
               "uv_island_gap_px": integer(1, 64), "uv_min_fill": FRACTION,
               "uv_texel_weights": {"materials": lambda v: _weights(v), "segments": lambda v: _weights(v),
                                    "inward": POSITIVE,
                                    "floor": {"materials": list_of(NAME, 1), "max_mm_per_texel": POSITIVE, "min_island_width_px": POSITIVE,
                                              "aim": number("in (0, 1]", lambda v: 0 < v <= 1), "passes": integer(1, 8)}}},
    "floaters": {"max_height_m": POSITIVE, "ray_margin_m": POSITIVE, "plain_cage_m": POSITIVE, "hole_fill_px": integer(1, 16), "hole_fill_m": POSITIVE, "max_surface_fallback_texels": integer(0, 1_000_000), "min_texels": integer(1, 1_000_000),
                 "identity_mismatch_texels": integer(0, 1_000_000), "identity_missed_share": FRACTION,
                 "parity_tolerance": {"surface_p99": FRACTION, "ao_part_mean": FRACTION}},
}


class VisualProfileError(ValueError):
    """The suit's look is incomplete or malformed: Blender is not started."""


def _weights(value: Any) -> dict[str, float]:
    """A mapping of name to positive weight (empty allowed: every weight is then 1)."""
    if not isinstance(value, dict):
        raise ValueError(f"must be a mapping of name to weight, got {value!r:.60}")
    return {str(NAME(k)): POSITIVE(v) for k, v in value.items()}


def _joints(value: Any) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"must be a mapping of joint name to height, got {value!r:.60}")
    return {str(NAME(k)): number("finite", lambda v: True)(v) for k, v in value.items()}


def _digit_bone(value: Any) -> list:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"must be [length, half_width, half_thickness, curl_deg], got {value!r:.60}")
    sizes = [POSITIVE(v) for v in value[:3]]
    return [*sizes, number("in [-120, 120]", lambda v: abs(v) <= 120)(value[3])]


def _step(value: Any) -> list:
    if not isinstance(value, list) or len(value) != 5:
        raise ValueError(f"must be [outer, inner, back, depth, material], got {value!r:.60}")
    outer, inner, back, depth = (POSITIVE(value[0]), POSITIVE(value[1]),
                                 number("finite", lambda v: True)(value[2]), POSITIVE(value[3]))
    if inner >= outer:
        raise ValueError(f"inner radius {inner} must be smaller than outer {outer}")
    return [outer, inner, back, depth, NAME(value[4])]


def _core(value: Any) -> list:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"must be [radius, back, depth, material], got {value!r:.60}")
    return [POSITIVE(value[0]), number("finite", lambda v: True)(value[1]), POSITIVE(value[2]), NAME(value[3])]


def _designs(value: Any) -> dict[str, list]:
    if not isinstance(value, dict):
        raise ValueError("must map decal design names to their elements")
    return {NAME(name): list_of(DECAL_ELEMENT, 1)(elements) for name, elements in value.items()}


def _kinds(value: Any) -> dict[str, list]:
    if not isinstance(value, dict):
        raise ValueError("must map hardware kind names to their stacked prisms")
    return {NAME(name): list_of(HARDWARE_ROW, 1)(rows) for name, rows in value.items()}


def _materials(value: Any) -> dict[str, dict]:
    if not isinstance(value, dict) or not value:
        raise ValueError("must map material names to their settings")
    return {NAME(name): validate(settings, MATERIAL, ValueError, f"materials.{name}") for name, settings in value.items()}


def validate_visual_profile(values: Any) -> dict[str, Any]:
    checked = validate(values, SCHEMA, VisualProfileError, what="the visual profile")
    keys = list(checked["viewer"]["keys"].values())
    if len(set(keys)) != len(keys):
        raise VisualProfileError(f"viewer.keys gives two gizmos the same key: {checked['viewer']['keys']}")
    _resolve_accent(checked)
    _check_ranges(checked)
    floor = checked["studio"]["floor_material"]
    if floor not in checked["materials"]:
        raise VisualProfileError(f"studio.floor_material {floor!r} is not one of the materials {sorted(checked['materials'])}")
    return checked


def _check_ranges(checked: Mapping[str, Any]) -> None:
    """Every [low, high] pair runs upward: a material's roughness range, and the noise band mapped onto it."""
    low, high = checked["surface"]["breakup_band"]
    if not low < high:
        raise VisualProfileError(f"surface.breakup_band must rise, got {[low, high]}")
    for name, spec in checked["materials"].items():
        if spec["roughness_range"] is not None and spec["roughness_range"][0] > spec["roughness_range"][1]:
            raise VisualProfileError(f"materials.{name}.roughness_range must rise, got {spec['roughness_range']}")


def _resolve_accent(checked: dict[str, Any]) -> None:
    """materials.accent is the accent mode trim_accent_mode names: switched in the profile, never in code."""
    mode, modes = checked["trim_accent_mode"], checked["accent_modes"]
    if mode not in modes:
        raise VisualProfileError(f"trim_accent_mode {mode!r} is not one of the accent_modes {sorted(modes)}")
    written = checked["materials"].setdefault(ACCENT, copy.deepcopy(modes[mode]))   # a checked profile already holds it
    if written != modes[mode]:
        raise VisualProfileError(f"materials.{ACCENT} differs from accent_modes.{mode}: it comes from trim_accent_mode")


def load_visual_profile(path: Optional[Path] = None) -> dict[str, Any]:
    source = Path(path) if path is not None else PROFILE_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise VisualProfileError(f"cannot read {source}: {error}") from error
    return validate_visual_profile(values)
