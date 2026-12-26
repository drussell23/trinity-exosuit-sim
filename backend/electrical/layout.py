"""
layout.py -- N-120's proposed harness as plain data for drawing: every part and cable point on its segment.

The viewer's wiring gizmo (backend/sim3d/gizmos.py) and the figures (scripts/draw_electrical.py) both draw
from this, so they cannot disagree. Points are in the rest-pose body frame (Y up) and ride the segment
named with them; nothing here imports MuJoCo, and nothing here reaches the physics.
"""
from __future__ import annotations

from typing import Any, Mapping

from . import analysis

ORDER = ("power", "holdup", "estop", "data")      # a cable is drawn as the first of these it carries


def cable_class(cable: Mapping[str, Any]) -> str:
    kinds = {c["kind"] for c in cable["circuits"]}
    return next(k for k in ORDER if k in kinds)


def wiring_layout(e: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """{"parts": [{name, kind, segment, at, size_m}], "cables": [{name, class, points: [(segment, point)]}]}."""
    parts = [{"name": r["name"], "kind": r.get("kind", "pack"), "segment": r["segment"],
              "at": tuple(r["at"]), "size_m": tuple(r["size_m"])} for r in e["components"] + e["packs"]]
    cables = [{"name": c["name"], "class": cable_class(c),
               "points": [(segment, tuple(float(v) for v in point)) for segment, point in analysis.cable_points(e, spec, c)]}
              for c in e["cables"]]
    return {"parts": parts, "cables": cables}
