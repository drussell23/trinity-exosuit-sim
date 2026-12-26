"""
analysis.py -- what N-120's proposed electrical system adds up to, from config/suit_electrical.yaml.

Every number is computed from the electrical file, the suit spec's skeleton and the safety envelope; none
is typed in twice. Lengths follow the rest pose: a cable runs from part to part through the joints it
names, each joint gets a service loop sized from that joint's range in the suit spec, and each end a
termination allowance. problems() lists every check that fails; tests require it to be empty.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Iterable, Mapping, Optional

import numpy as np

from .. import skeleton

AXES = np.eye(3)                      # a hinge turns about body x; a hinge3 about x, y and z


def part(e: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """A component or pack by name."""
    for row in e["components"] + e["packs"]:
        if row["name"] == name:
            return row
    raise KeyError(name)


def joint_owner(spec: Mapping[str, Any], joint: str) -> str:
    """The segment a joint's point moves with: the one hanging from it, else the one ending at it."""
    found = skeleton.segments(spec)
    for segment in found:
        if segment.head == joint:
            return segment.name
    return next(s.name for s in found if s.tail == joint)


def cable_points(e: Mapping[str, Any], spec: Mapping[str, Any], cable: Mapping[str, Any]) -> list[tuple[str, np.ndarray]]:
    """(segment, rest-pose point) from the cable's start, through its joints (offset), to its end."""
    joints, clips = skeleton.joints(spec), {a["name"]: a for a in e["anchors"]}
    start, end = part(e, cable["from"]), part(e, cable["to"])
    offset = np.array(cable["offset_m"], float)
    middle = [(clips[v]["segment"], np.array(clips[v]["at"], float)) if v in clips else
              (joint_owner(spec, v), joints[v] + offset) for v in cable["via"]]
    return [(start["segment"], np.array(start["at"], float)), *middle, (end["segment"], np.array(end["at"], float))]


def joint_slack_m(spec: Mapping[str, Any], rules: Mapping[str, Any], joint: str, offset: Iterable[float]) -> float:
    """Service loop a cable needs where it crosses a joint: its distance from each turning axis times that
    axis's range, times the slack factor; at least the minimum loop. A joint that does not turn needs none."""
    segment = next((s for s in skeleton.segments(spec) if s.head == joint and s.limits_rad), None)
    if segment is None:
        return 0.0
    off = np.array(list(offset), float)
    need = 0.0
    for axis, (low, high) in zip(AXES, segment.limits_rad):
        away = float(np.linalg.norm(off - off.dot(axis) * axis))
        need = max(need, away * (high - low) * rules["slack_factor"])
    return max(need, rules["min_loop_m"])


def cable_length_m(e: Mapping[str, Any], spec: Mapping[str, Any], cable: Mapping[str, Any]) -> float:
    points = [p for _, p in cable_points(e, spec, cable)]
    path = sum(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:]))
    slack = sum(joint_slack_m(spec, e["rules"], j, cable["offset_m"]) for j in cable["via"])
    return path + slack + 2.0 * e["rules"]["termination_m"]


def pack_figures(e: Mapping[str, Any], name: str) -> dict[str, float]:
    pack = part(e, name)
    cell = e["cells"][pack["cell"]]
    s, p = pack["series"], pack["parallel"]
    return {"nominal_v": s * cell["nominal_v"], "min_v": s * cell["min_v"], "max_v": s * cell["max_v"],
            "capacity_ah": p * cell["capacity_ah"], "energy_wh": s * p * cell["nominal_v"] * cell["capacity_ah"],
            "max_current_a": p * cell["max_continuous_a"], "mass_kg": s * p * cell["mass_kg"] + pack["housing_kg"]}


def _efficiency(e: Mapping[str, Any], rail: str) -> float:
    if rail == "main":
        return 1.0
    if rail == "node":
        return e["node_converter_efficiency"]
    return next(r["efficiency"] for r in e["rails"] if r["name"] == rail)


def battery_w(e: Mapping[str, Any], name: str, which: str = "nominal_w", rails: Optional[set[str]] = None) -> float:
    """What one component draws from its pack, converter losses included (only the named rails, if given)."""
    loads = part(e, name).get("loads", [])
    return sum(l[which] / _efficiency(e, l["rail"]) for l in loads if rails is None or l["rail"] in rails)


def budget(e: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """{component: {nominal_w, peak_w}} drawn from the packs, and the totals under "total"."""
    rows = {c["name"]: {w: battery_w(e, c["name"], w) for w in ("nominal_w", "peak_w")} for c in e["components"]}
    rows["total"] = {w: sum(r[w] for r in rows.values()) for w in ("nominal_w", "peak_w")}
    return rows


def _fed_w(e: Mapping[str, Any], feeds: str, which: str) -> float:
    if feeds == "all":
        return budget(e)["total"][which]
    if feeds == "safety":
        return sum(battery_w(e, c["name"], which, {"safety"}) for c in e["components"])
    return battery_w(e, feeds, which)


def _fuse(e: Mapping[str, Any], current: float) -> Optional[float]:
    need = e["rules"]["fuse_over_peak"] * current
    return next((r for r in sorted(e["fuse_ratings_a"]) if r >= need), None)


def power_circuits(e: Mapping[str, Any], spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every power and holdup circuit: its peak current, out-and-back drop, fuse and wire limits."""
    rows = []
    for cable in e["cables"]:
        for circuit in (c for c in cable["circuits"] if c["kind"] in ("power", "holdup")):
            volts = pack_figures(e, "backup_pack" if circuit["kind"] == "holdup" else "main_pack")["min_v"]
            current = _fed_w(e, circuit["feeds"], "peak_w") / volts
            wire, pairs = e["wire"][circuit["awg"]], max(1, circuit["conductors"] // 2)
            length = cable_length_m(e, spec, cable)
            drop = current * 2.0 * length * wire["ohm_milli_per_m"] / 1000.0 / pairs
            rows.append({"cable": cable["name"], "feeds": circuit["feeds"], "awg": circuit["awg"], "length_m": length,
                         "peak_a": current, "drop_v": drop, "drop_fraction": drop / volts, "fuse_a": _fuse(e, current),
                         "ampacity_a": wire["ampacity_a"] * pairs})
    return rows


def _graph(e: Mapping[str, Any], spec: Mapping[str, Any], bus: str) -> dict[str, list[tuple[str, float]]]:
    """Parts joined by the cables that carry `bus`, weighted by cable length."""
    graph: dict[str, list[tuple[str, float]]] = {}
    for cable in e["cables"]:
        if any(c.get("bus") == bus for c in cable["circuits"]):
            length = cable_length_m(e, spec, cable)
            graph.setdefault(cable["from"], []).append((cable["to"], length))
            graph.setdefault(cable["to"], []).append((cable["from"], length))
    return graph


def route_m(graph: Mapping[str, list[tuple[str, float]]], start: str, goal: str) -> Optional[float]:
    """Shortest wired distance from start to goal (Dijkstra), or None if they are not connected."""
    best, queue = {start: 0.0}, [(0.0, start)]
    while queue:
        dist, node = heapq.heappop(queue)
        if node == goal:
            return dist
        if dist > best.get(node, math.inf):
            continue
        for nxt, length in graph.get(node, []):
            if dist + length < best.get(nxt, math.inf):
                best[nxt] = dist + length
                heapq.heappush(queue, (dist + length, nxt))
    return None


def chain_length_m(e: Mapping[str, Any], spec: Mapping[str, Any], bus: str, members: list[str],
                   closed: bool = False) -> Optional[float]:
    """Wire length of a chain through its members in order (back to the first if closed); None if a link
    of the chain has no cable carrying the bus."""
    graph = _graph(e, spec, bus)
    stops = members + members[:1] if closed else members
    total = 0.0
    for a, b in zip(stops, stops[1:]):
        leg = route_m(graph, a, b)
        if leg is None:
            return None
        total += leg
    return total


def bus_lengths(e: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Optional[float]]:
    return {b["name"]: chain_length_m(e, spec, b["name"], b["members"]) for b in e["buses"]}


def reachable(edges: Mapping[str, set[str]], start: str, removed: str) -> set[str]:
    """Parts the start reaches over data links without passing through `removed` (breadth-first)."""
    seen, frontier = {start}, [start]
    while frontier:
        nxt = [n for node in frontier for n in edges.get(node, set()) if n not in seen and n != removed]
        seen.update(nxt)
        frontier = nxt
    return seen


def data_edges(e: Mapping[str, Any]) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = {}
    for bus in e["buses"]:
        for a in bus["members"]:
            edges.setdefault(a, set()).update(m for m in bus["members"] if m != a)
    return edges


def brain_reaches_thrust(e: Mapping[str, Any]) -> list[str]:
    """Thruster nodes the brain can reach without the limiter: must be none."""
    seen = reachable(data_edges(e), "brain", removed="limiter")
    return sorted(c["name"] for c in e["components"] if c["kind"] == "node" and c["name"] in seen)


def reserve(e: Mapping[str, Any], envelope: Mapping[str, float]) -> dict[str, float]:
    """The low-charge reserve against the worst failsafe descent: from the ceiling at the failsafe rate."""
    descent_s = envelope["max_altitude_m"] / envelope["failsafe_descent_rate_m_s"]
    need = budget(e)["total"]["nominal_w"] * descent_s / 3600.0 * e["rules"]["reserve_margin"]
    have = envelope["min_battery_soc"] * pack_figures(e, "main_pack")["energy_wh"]
    return {"descent_s": descent_s, "need_wh": need, "have_wh": have}


def holdup(e: Mapping[str, Any]) -> dict[str, float]:
    """The backup pack against the safety rail's peak draw for the hold-up time."""
    draw = _fed_w(e, "safety", "peak_w")
    return {"draw_w": draw, "need_wh": draw * e["rules"]["holdup_s"] / 3600.0,
            "have_wh": pack_figures(e, "backup_pack")["energy_wh"]}


def estop_loop(e: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """The series loop's wire length and the voltage its relay coil still sees."""
    loop = e["estop"]
    length = chain_length_m(e, spec, "estop", loop["members"], closed=True)
    rail = next(r["volts"] for r in e["rails"] if r["name"] == loop["rail"])
    drop = 0.0 if length is None else loop["coil_current_a"] * length * e["wire"][loop["awg"]]["ohm_milli_per_m"] / 1000.0
    return {"length_m": length, "rail_v": rail, "coil_v": rail - drop}


def _axis_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    t = float(np.clip((point - a).dot(b - a) / (b - a).dot(b - a), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * (b - a))))


def clearances(e: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, float]:
    """How far each part's inner face stands outside its segment's capsule (negative: inside the body)."""
    joints, found = skeleton.joints(spec), {s.name: s for s in skeleton.segments(spec)}
    out = {}
    for row in e["components"] + e["packs"]:
        segment = found[row["segment"]]
        if segment.capsule_radius_m is None:
            continue
        away = _axis_distance(np.array(row["at"], float), joints[segment.head], joints[segment.tail])
        out[row["name"]] = away - 0.5 * min(row["size_m"]) - segment.capsule_radius_m
    return out


def mass_kg(e: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, float]:
    packs = sum(pack_figures(e, p["name"])["mass_kg"] for p in e["packs"])
    parts = sum(c["mass_kg"] for c in e["components"])
    harness = sum(cable_length_m(e, spec, c) * x["conductors"] * e["wire"][x["awg"]]["mass_g_per_m"] / 1000.0
                  for c in e["cables"] for x in c["circuits"])
    return {"packs": packs, "parts": parts, "harness": harness, "total": packs + parts + harness}


def _capsules(spec: Mapping[str, Any]) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    joints = skeleton.joints(spec)
    return [(s.name, joints[s.head], joints[s.tail], s.capsule_radius_m) for s in skeleton.segments(spec)
            if s.capsule_radius_m is not None]


def route_clearance_m(e: Mapping[str, Any], spec: Mapping[str, Any], samples: int = 24) -> dict[str, float]:
    """Each cable's deepest dip into any body capsule along its straight runs, in the rest pose (negative:
    inside). The ends sit on parts, which clearances() checks, so the outermost samples are left out."""
    capsules, out = _capsules(spec), {}
    for cable in e["cables"]:
        points = [p for _, p in cable_points(e, spec, cable)]
        worst = math.inf
        for a, b in zip(points, points[1:]):
            for t in np.linspace(0.0, 1.0, samples)[1:-1]:
                q = a + t * (b - a)
                worst = min(worst, min(_axis_distance(q, h, k) - r for _, h, k, r in capsules))
        out[cable["name"]] = worst
    return out


def _power_problems(rows: list[dict[str, Any]], rules: Mapping[str, Any]) -> list[str]:
    wrong = []
    for r in rows:
        if r["fuse_a"] is None or r["fuse_a"] > r["ampacity_a"]:
            wrong.append(f"{r['cable']}: no fuse of {rules['fuse_over_peak']} x {r['peak_a']:.1f} A within the "
                         f"wire's {r['ampacity_a']:.1f} A")
        if r["drop_fraction"] > rules["max_voltage_drop_fraction"]:
            wrong.append(f"{r['cable']}: drops {100 * r['drop_fraction']:.1f} % at peak")
    return wrong


def _bus_problems(e: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    lengths, wrong = bus_lengths(e, spec), []
    for bus in e["buses"]:
        got = lengths[bus["name"]]
        if got is None:
            wrong.append(f"bus {bus['name']}: some link of its chain has no cable carrying it")
        elif got > bus["max_length_m"]:
            wrong.append(f"bus {bus['name']}: {got:.2f} m of wire, over its {bus['max_length_m']} m")
    return wrong


def _energy_problems(e: Mapping[str, Any], envelope: Mapping[str, float]) -> list[str]:
    wrong, r, h = [], reserve(e, envelope), holdup(e)
    if r["have_wh"] < r["need_wh"]:
        wrong.append(f"the {envelope['min_battery_soc']:.0%} reserve holds {r['have_wh']:.1f} Wh; the worst "
                     f"failsafe descent needs {r['need_wh']:.1f} Wh")
    if h["have_wh"] < h["need_wh"]:
        wrong.append(f"the backup holds {h['have_wh']:.1f} Wh; hold-up needs {h['need_wh']:.1f} Wh")
    peak_a = budget(e)["total"]["peak_w"] / pack_figures(e, "main_pack")["min_v"]
    if peak_a > pack_figures(e, "main_pack")["max_current_a"]:
        wrong.append(f"the main pack cannot deliver the {peak_a:.1f} A peak")
    return wrong


def _layout_problems(e: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    rules = e["rules"]
    wrong = [f"{n} stands {1000 * c:.1f} mm off its segment (needs {1000 * rules['min_clearance_m']:.0f})"
             for n, c in clearances(e, spec).items() if c < rules["min_clearance_m"]]
    wrong += [f"cable {n} dips {1000 * -c:.1f} mm into the body" for n, c in route_clearance_m(e, spec).items()
              if c < -rules["route_tolerance_m"]]
    return wrong


def _safety_problems(e: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    wrong = [f"the brain reaches {n} without the limiter" for n in brain_reaches_thrust(e)]
    kinds = {c["name"]: c["kind"] for c in e["components"]}
    wrong += [f"the e-stop loop passes through {m}, a {kinds[m]}" for m in e["estop"]["members"]
              if kinds.get(m) in ("compute", "safety", "node")]
    loop = estop_loop(e, spec)
    if loop["length_m"] is None:
        wrong.append("the e-stop loop is not wired all the way round")
    elif loop["coil_v"] < e["rules"]["coil_pickup_fraction"] * loop["rail_v"]:
        wrong.append(f"the e-stop relay sees only {loop['coil_v']:.2f} V")
    return wrong


def problems(e: Mapping[str, Any], spec: Mapping[str, Any], envelope: Mapping[str, float]) -> list[str]:
    """Every failed check of the electrical design; empty when it holds together."""
    return (_power_problems(power_circuits(e, spec), e["rules"]) + _bus_problems(e, spec)
            + _energy_problems(e, envelope) + _layout_problems(e, spec) + _safety_problems(e, spec))
