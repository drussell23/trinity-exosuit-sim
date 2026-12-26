"""
spec.py -- N-120's proposed electrical system (config/suit_electrical.yaml), failed closed.

The file writes the left side once (names ending _l); this module mirrors it to the right across x = 0, as
backend/skeleton.py mirrors the body, so the two sides cannot drift. Every name a part, bus, loop or cable
uses must exist: segments and joints in the suit spec, components and packs here. Nothing here touches a
flight; the physics never reads this file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from .. import skeleton
from ..config_schema import FRACTION, NON_NEGATIVE, POSITIVE, choice, integer, list_of, text, validate, vector

ELECTRICAL_PATH = Path(__file__).resolve().parents[2] / "config" / "suit_electrical.yaml"
KINDS = ["power", "safety", "compute", "sensor", "radio", "estop", "node"]
CIRCUITS = ["power", "holdup", "data", "estop"]
BUS_KINDS = ["can_fd", "spi", "ethernet"]
NAME = text("a non-empty name", lambda v: bool(v.strip()))
GAUGE = text("an awg_ name", lambda v: v.startswith("awg_"))

LOAD = {"what": NAME, "rail": NAME, "nominal_w": NON_NEGATIVE, "peak_w": NON_NEGATIVE}
PLACED = {"segment": NAME, "at": vector(3), "size_m": vector(3, POSITIVE)}
CIRCUIT_KEYS = {"kind": choice(CIRCUITS), "awg": GAUGE, "conductors": integer(1, 64)}
SCHEMA: dict[str, Any] = {
    "status": choice(["proposed"]),
    "wire": None,   # filled below: tables need _table

    "fuse_ratings_a": list_of(POSITIVE, 1),
    "rules": {"max_voltage_drop_fraction": FRACTION, "fuse_over_peak": POSITIVE, "slack_factor": POSITIVE,
              "min_loop_m": NON_NEGATIVE, "termination_m": NON_NEGATIVE, "reserve_margin": POSITIVE,
              "holdup_s": POSITIVE, "coil_pickup_fraction": FRACTION, "min_clearance_m": NON_NEGATIVE,
              "route_tolerance_m": NON_NEGATIVE},
    "cells": None,

    "packs": list_of({"name": NAME, "cell": NAME, "series": integer(1, 64), "parallel": integer(1, 64),
                      "housing_kg": NON_NEGATIVE, **PLACED}, 1),
    "rails": list_of({"name": NAME, "volts": POSITIVE, "efficiency": FRACTION}, 1),
    "node_converter_efficiency": FRACTION,
    "components": list_of({"name": NAME, "kind": choice(KINDS), "mass_kg": POSITIVE, "loads": list_of(LOAD),
                           **PLACED}, 1),
    "buses": list_of({"name": NAME, "kind": choice(BUS_KINDS), "members": list_of(NAME, 2),
                      "data_bps": POSITIVE, "max_length_m": POSITIVE}, 1),
    "estop": {"members": list_of(NAME, 2), "rail": NAME, "coil_current_a": POSITIVE, "awg": GAUGE,
              "sensed_by": NAME},
    "anchors": list_of({"name": NAME, "segment": NAME, "at": vector(3)}),
    "cables": list_of({"name": NAME, "from": NAME, "to": NAME, "via": list_of(NAME), "offset_m": vector(3),
                       "circuits": list_of(dict, 1)}, 1),
}


class ElectricalError(ValueError):
    """The electrical description is incomplete or names something that does not exist."""


def _table(row_schema: Mapping[str, Any]) -> Any:
    """A mapping of name -> row, every row passing row_schema."""
    def check(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"must be a non-empty mapping, got {value!r:.80}")
        return {key: validate(row, row_schema, ValueError, str(key)) for key, row in value.items()}
    return check


SCHEMA["wire"] = _table({"ohm_milli_per_m": POSITIVE, "ampacity_a": POSITIVE, "mass_g_per_m": POSITIVE})
SCHEMA["cells"] = _table({"nominal_v": POSITIVE, "max_v": POSITIVE, "min_v": POSITIVE, "capacity_ah": POSITIVE,
                          "max_continuous_a": POSITIVE, "mass_kg": POSITIVE})


def _circuit(row: Any, where: str) -> dict[str, Any]:
    extra = {k: NAME for k in ("feeds", "bus") if isinstance(row, Mapping) and k in row}
    return validate(row, {**CIRCUIT_KEYS, **extra}, ElectricalError, where)


def _flip(point: Any) -> list[float]:
    return [-float(point[0]), float(point[1]), float(point[2])]


def _mirror(row: Mapping[str, Any], names: tuple[str, ...], points: tuple[str, ...]) -> dict[str, Any]:
    """The right side's copy of a left-side row: named fields renamed, points flipped across x = 0."""
    out = dict(row)
    for key in names:
        value = row[key]
        out[key] = [skeleton.mirrored(v) for v in value] if isinstance(value, list) else skeleton.mirrored(value)
    for key in points:
        out[key] = _flip(row[key])
    return out


def _mirror_cable(cable: Mapping[str, Any]) -> dict[str, Any]:
    out = _mirror(cable, ("name", "from", "to", "via"), ("offset_m",))
    out["circuits"] = [{k: skeleton.mirrored(v) if k in ("feeds", "bus") else v for k, v in c.items()}
                       for c in cable["circuits"]]
    return out


def _with_right(rows: list[dict[str, Any]], mirror: Any) -> list[dict[str, Any]]:
    return rows + [mirror(row) for row in rows if row["name"].endswith(skeleton.LEFT)]


def _mirrored(found: dict[str, Any]) -> dict[str, Any]:
    found["components"] = _with_right(found["components"], lambda r: _mirror(r, ("name", "segment"), ("at",)))
    found["anchors"] = _with_right(found["anchors"], lambda r: _mirror(r, ("name", "segment"), ("at",)))
    found["cables"] = _with_right(found["cables"], _mirror_cable)
    return found


def _named(found: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    parts = {row["name"] for row in found["components"]} | {row["name"] for row in found["packs"]}
    feeds = parts | {"all", "safety"}
    return parts, feeds


def _duplicates(found: Mapping[str, Any]) -> list[str]:
    names = [r["name"] for key in ("components", "packs", "anchors", "cables", "buses") for r in found[key]]
    return [f"{n} is named twice" for n in sorted({n for n in names if names.count(n) > 1})]


def _place_problems(found: Mapping[str, Any], segments: set[str]) -> list[str]:
    rows = found["components"] + found["packs"] + found["anchors"]
    wrong = [f"{r['name']} sits on unknown segment {r['segment']}" for r in rows if r["segment"] not in segments]
    cells, rails = set(found["cells"]), {r["name"] for r in found["rails"]} | {"main", "node"}
    wrong += [f"{p['name']} uses unknown cell {p['cell']}" for p in found["packs"] if p["cell"] not in cells]
    wrong += [f"{c['name']}'s {l['what']} draws from unknown rail {l['rail']}"
              for c in found["components"] for l in c["loads"] if l["rail"] not in rails]
    return wrong


def _wiring_problems(found: Mapping[str, Any], joints: set[str]) -> list[str]:
    parts, feeds = _named(found)
    buses = {b["name"] for b in found["buses"]} | {"estop"}
    wrong = [f"bus {b['name']} has unknown member {m}" for b in found["buses"] for m in b["members"] if m not in parts]
    wrong += [f"the e-stop loop has unknown member {m}" for m in found["estop"]["members"] if m not in parts]
    for cable in found["cables"]:
        wrong += [f"cable {cable['name']} ends at unknown {cable[e]}" for e in ("from", "to") if cable[e] not in parts]
        wrong += [f"cable {cable['name']} runs through unknown joint or clip {j}" for j in cable["via"]
                  if j not in joints | {a["name"] for a in found["anchors"]}]
        wrong += [f"cable {cable['name']} feeds unknown {c['feeds']}" for c in cable["circuits"]
                  if c.get("feeds") is not None and c["feeds"] not in feeds]
        wrong += [f"cable {cable['name']} carries unknown bus {c['bus']}" for c in cable["circuits"]
                  if c.get("bus") is not None and c["bus"] not in buses]
    gauges = set(found["wire"])
    wrong += [f"cable {c['name']} uses unknown gauge {x['awg']}" for c in found["cables"] for x in c["circuits"]
              if x["awg"] not in gauges]
    return wrong


def validate_electrical(values: Any, suit_spec: Mapping[str, Any]) -> dict[str, Any]:
    """The electrical description with the right side added, or ElectricalError naming what is wrong."""
    found = validate(values, SCHEMA, ElectricalError, what="the electrical description")
    for cable in found["cables"]:
        cable["circuits"] = [_circuit(c, f"cables.{cable['name']}.circuits[{i}]") for i, c in enumerate(cable["circuits"])]
    found = _mirrored(found)
    segments = {s.name for s in skeleton.segments(suit_spec)}
    wrong = _duplicates(found) + _place_problems(found, segments) + _wiring_problems(found, set(skeleton.joints(suit_spec)))
    if wrong:
        raise ElectricalError("the electrical description: " + "; ".join(wrong))
    return found


def load_electrical(suit_spec: Mapping[str, Any], path: Optional[Path] = None) -> dict[str, Any]:
    """Read and validate config/suit_electrical.yaml (or path) against the suit spec."""
    source = Path(path) if path is not None else ELECTRICAL_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise ElectricalError(f"cannot read {source}: {error}") from error
    return validate_electrical(values, suit_spec)
