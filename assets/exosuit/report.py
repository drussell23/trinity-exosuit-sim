"""
report.py -- the build's measured facts, grouped: triangles by what made them (a part's origin,
"family:name[:kind]") and texel density by region, plus the texel weight rules the UV packing
uses. Pure Python: the Blender side counts and measures, this groups, so it is tested without Blender.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Mapping

import numpy as np

from design import side_free

PAINT_PREFIX = "paint_"   # decal ink materials (paint_white, paint_amber, ...)


def base_weight(material: str, segment: str, weights: Mapping[str, Any]) -> float:
    """export.uv_texel_weights for a part: its material's weight times its segment's (1 when unnamed)."""
    return weights["materials"].get(material, 1.0) * weights["segments"].get(side_free(segment), 1.0)


def island_weight(base: float, inward: bool, weights: Mapping[str, Any]) -> float:
    """A UV island's linear texel density relative to the suit: inward faces (turned to their bone) get less."""
    return base * (weights["inward"] if inward else 1.0)


def _tally(rows: Iterable[tuple[str, int]]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for key, count in rows:
        totals[key] += count
    return dict(sorted(totals.items(), key=lambda item: (-item[1], item[0])))


def triangle_report(rows: list[tuple[str, str, int]]) -> dict[str, Any]:
    """(origin, material, triangles) per object -> totals by family, material, hardware kind and
    placement, and decal placement (the paint_* telemetry)."""
    if any(":" not in origin for origin, _, _ in rows):
        raise ValueError(f"parts with no origin: the report would miss them ({[r for r in rows if ':' not in r[0]][:3]})")
    parts = [(origin.split(":"), material, count) for origin, material, count in rows]
    hardware = [(names, count) for names, _, count in parts if names[0] == "hardware"]
    return {"total": sum(count for _, _, count in parts),
            "by_family": _tally((names[0], count) for names, _, count in parts),
            "by_material": _tally((material, count) for _, material, count in parts),
            "hardware_by_kind": _tally((names[2], count) for names, count in hardware),
            "hardware_by_placement": _tally((names[1], count) for names, count in hardware),
            "decals_by_placement": _tally((names[1], count) for names, _, count in parts if names[0] == "decal"),
            "polygon_plates": _tally((names[1], count) for names, _, count in parts if names[0] == "polyplate"),
            "paint_total": sum(count for _, material, count in parts if material.startswith(PAINT_PREFIX))}


def floor_boosts(mm: np.ndarray, uv_part: np.ndarray, uv_other: float, target_mm: float) -> np.ndarray:
    """Per floored part, the linear factor to scale its islands by so that, once every island is packed again at
    the same fill (the packer scales all islands alike), its outward faces (now mm per texel) land exactly on
    target_mm: each part on its own, not the average of its material. With r = mm / target_mm and uv_part the
    part's share of the map (inward faces included), every part scales by k r, where k is what the repack takes
    back from all of them: k^2 = uv_other / (fill - sum r^2 uv_part). Raises ValueError when no factor can: the
    floored parts would need the whole fill."""
    ratio2 = (np.asarray(mm, float) / target_mm) ** 2
    fill, taken = float(np.sum(uv_part)) + uv_other, float(np.sum(ratio2 * uv_part))
    if taken >= fill:
        raise ValueError(f"the floored parts need {taken:.4f} of the map at {target_mm} mm per texel, more than the "
                         f"{fill:.4f} every island fills")
    return np.sqrt(ratio2 * uv_other / (fill - taken))


def mm_per_texel(area_m2: float, uv_area: float, texture_px: int) -> float:
    """The side of one texel on the surface, in millimetres (area over the texels covering it)."""
    texels = uv_area * texture_px * texture_px
    return 1000.0 * math.sqrt(area_m2 / texels) if texels > 0 else math.inf


def _density(groups: Mapping[str, list[float]], texture_px: int) -> dict[str, float]:
    return {key: round(mm_per_texel(area, uv, texture_px), 4) for key, (area, uv) in sorted(groups.items())}


def texel_report(islands: list[Mapping[str, Any]], texture_px: int) -> dict[str, Any]:
    """Islands as {part, material, segment, inward, area_m2, uv_area} -> mm per texel for the suit,
    by material and facing, by segment (outward faces) and by part (outward faces: the floater check's
    local texel size), and the share of the map the islands fill."""
    groups: dict[str, dict[str, list[float]]] = {name: defaultdict(lambda: [0.0, 0.0])
                                                 for name in ("suit", "by_material", "by_segment", "by_part")}
    for island in islands:
        facing = "inward" if island["inward"] else "outward"
        keys = {"suit": "all", "by_material": f"{island['material']}/{facing}"}
        if not island["inward"]:
            keys |= {"by_segment": side_free(island["segment"]), "by_part": island["part"]}
        for group, key in keys.items():
            groups[group][key][0] += island["area_m2"]
            groups[group][key][1] += island["uv_area"]
    report = {group: _density(found, texture_px) for group, found in groups.items()}
    report["suit"] = report["suit"]["all"]
    report["uv_fill"] = round(sum(island["uv_area"] for island in islands), 4)
    return report
