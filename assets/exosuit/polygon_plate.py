"""
polygon_plate.py -- armour plates traced as closed contours in a chain's own surface coordinates (theta, z).

A plate is any polygon, concave or not, drawn in (theta deg, z m) on a body chain (0 front, +90 the suit's
right, 180 back), with optional grooves: polylines cut into its face. It becomes one closed, watertight,
outward-wound solid:

- chart: the contour is unwrapped round its circular mean angle (a plate across the back's +-180 degree seam
  is one continuous piece) and laid flat, u = local angle x metres per degree along the outline at the
  plate's middle height, so distances there are metres;
- mesh: Delaunay over the contour (each edge split where the body curves under it: no piece sags more than
  max_chord_error off its chord, none longer than max_straight_step, so a long straight edge stays lean),
  every groove centre line and its two shoulder lines (densified to their spacings) and an interior grid, refined until every constraint segment is an edge of the triangulation
  (conforming), so the outline and every cut line are crisp edges, never a sawtooth;
- shape: with d the distance to the outline, the face stands thickness x (edge_ratio rising to 1 over edge)
  + crown x ease(d / crown_reach) off its underside, less each groove's V; ease is the quintic smootherstep
  (C2), so the dome has no ridge along the medial axis and its plateau is flat;
- offsets: along the outline's normal; every offset is held under max_offset_to_radius of the outline's
  concave radius there (no fold over a hollow), and the whole plate is lifted until every flat underside
  triangle clears the body by its standoff (a chord sags inside the curve it spans); an undercut plate is
  seated in its middle and its rim stands higher: a proud shell shows a thin edge and still sits on the body;
- guard: a triangle whose face turns against the body's normal (a fold) refuses the plate, and so does an
  underside standing further than max_surface_gap off what the plate sits on (the body, or the plate it
  rests on): a shell hovering off its limb;
- UVs: the chart is the map. The face and the underside are each one island, as flat as they were drawn, and
  the wall one strip (its length round the outline by its height), all in metres.

Pure Python + numpy + scipy (Delaunay); no Blender. scipy is imported where the triangulation runs: Blender's
Python has none, and imports design (and so this module) for its types; the suit is generated, plates and
all, in the repo's .venv (scripts/build_suit_model.py) and handed to Blender as JSON.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np

import dome_chart as dc
import geometry as g


class PlateError(ValueError):
    """A polygon plate that cannot be built as asked (too wide a span, a groove outside it, a fold)."""


@dataclass(frozen=True)
class Groove:
    path: tuple[tuple[float, float], ...]   # (theta deg, z m) centre line
    width: float                           # m, shoulder to shoulder
    depth: float                           # m, at the centre line


@dataclass(frozen=True)
class Tuning:
    """The engine's settings (visual profile geometry.polygon_plate)."""
    interior_spacing: float
    boundary_spacing: float
    groove_spacing: float
    min_wall_ratio: float          # the face never comes nearer its underside than this share of thickness
    max_offset_to_radius: float    # offsets stay under this share of a hollow's radius
    max_span_deg: float            # a contour wider than this round its chain is refused
    conform_passes: int            # constraint-splitting rounds before the mesh is refused
    lift_passes: int               # underside clearance rounds
    sliver_area_ratio: float       # a triangle under this share of boundary_spacing^2 is a hull sliver, dropped
    ring_first: float              # the first inset ring's depth (m) under the outline
    ring_growth: float             # each further ring's step is this times the last, across the edge and crown band
    max_chord_error: float         # an outline piece is split while its middle sags more than this off its chord on the body
    max_straight_step: float       # and while it is longer than this (chart metres), never below boundary_spacing
    max_surface_gap: float         # the underside may stand this far off its host (body or plate), no further
    dome: dc.DomeTuning | None = None   # a tangent chart's settings (plates with `tangent`)


@dataclass(frozen=True)
class PolygonPlate:
    contour: tuple[tuple[float, float], ...]
    standoff: float
    thickness: float
    crown: float
    crown_reach: float
    edge: float
    edge_ratio: float
    grooves: tuple[Groove, ...]
    host: float = 0.0              # how far off the body the surface it sits on is (0: the body itself)
    undercut: float = 0.0          # its underside's rim stands this much higher than its middle, which is seated at standoff
    undercut_reach: float = 0.0    # and comes down to it over this from the border
    tangent: dc.Tangent | None = None   # charted on a plane tangent to the chain (contour in metres there), not round it


# --- chart -----------------------------------------------------------------------------------------

def wrap(degrees: np.ndarray) -> np.ndarray:
    """Angles into [-180, 180)."""
    return (np.asarray(degrees, float) + 180.0) % 360.0 - 180.0


def circular_mean(degrees: Sequence[float], weights: Sequence[float] | None = None) -> float:
    radians = np.radians(np.asarray(degrees, float))
    w = np.ones(len(radians)) if weights is None else np.asarray(weights, float)
    return float(np.degrees(math.atan2((w * np.sin(radians)).sum(), (w * np.cos(radians)).sum())))


def unwrapped(theta: np.ndarray) -> np.ndarray:
    """A closed contour's angles made continuous along its own edges, each step taken the short way;
    a contour whose steps wind once round its chain is refused (it would be a band, not a plate)."""
    steps = wrap(np.diff(np.append(theta, theta[0])))
    if abs(steps.sum()) > 180.0:
        raise PlateError("the contour winds all the way round its chain: split it in two plates")
    return theta[0] + np.concatenate([[0.0], np.cumsum(steps[:-1])])


def _below(points: np.ndarray, sign: float, level: float) -> np.ndarray:
    """A closed polygon cut to the side of a height where sign * z <= sign * level (Sutherland-Hodgman)."""
    out = []
    for here, ahead in zip(points, np.roll(points, -1, axis=0)):
        keep, next_keep = sign * here[1] <= sign * level, sign * ahead[1] <= sign * level
        if keep:
            out.append(here)
        if keep != next_keep:
            out.append(here + (ahead - here) * (level - here[1]) / (ahead[1] - here[1]))
    return np.array(out).reshape(-1, 2)


def pocketed(contour: Sequence[Sequence[float]], band: Sequence[float]) -> list[list[float]]:
    """A contour cut to the heights band [low, high] in its unwrapped chart: a plate stopped short of a joint so its
    fabric stays open there (a pocket the bend needs, where the sheet draws armour)."""
    if not band[0] < band[1]:
        raise PlateError(f"its pocket band {list(band)} is empty")
    points = np.asarray(contour, float).copy()
    points[:, 0] = unwrapped(points[:, 0])
    points = _below(_below(points, 1.0, band[1]), -1.0, band[0])
    if len(points) < 3 or abs(signed_area(points)) <= 0.0:
        raise PlateError(f"its pocket band {list(band)} leaves nothing of it")
    return [[float(wrap(t)), float(z)] for t, z in points]


def edge_mean(local: np.ndarray, z: np.ndarray) -> float:
    """The circular mean of a closed contour's edges (unwrapped angles), each its midpoint weighted by its length."""
    a, b = (local, np.roll(local, -1)), (z, np.roll(z, -1))
    length = np.hypot(np.radians(a[1] - a[0]), b[1] - b[0])
    return circular_mean(0.5 * (a[0] + a[1]), length)


def _arc_per_degree(profile: g.Profile1D, z: float, low: float, high: float) -> float:
    """Metres along the outline per degree, between two angles at height z."""
    section, steps = profile(z), max(8, int(abs(high - low)))
    points = np.array([g.section_point(section, t) for t in np.linspace(low, high, steps + 1)])
    return float(np.hypot(*np.diff(points, axis=0).T).sum() / max(abs(high - low), 1e-9))


@dataclass(frozen=True)
class Chart:
    """The plate's flat map: u = (theta - centre) x scale, z as is, with theta - centre taken in the one
    turn [low, low + 360) that holds the whole contour (no seam inside it)."""
    centre: float
    scale: float
    low: float = -180.0
    decimals: tuple[int, int] = (2, 4)   # a contour's (theta, z) written to these places

    def flat(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 2)
        return np.column_stack([((p[:, 0] - self.centre - self.low) % 360.0 + self.low) * self.scale, p[:, 1]])

    def angles(self, flat: np.ndarray) -> np.ndarray:
        return self.centre + flat[:, 0] / self.scale

    def contour(self, flat: np.ndarray) -> list[tuple[float, float]]:
        return [(float(t), float(z)) for t, z in zip(self.angles(flat), flat[:, 1])]

    def points(self, profile: g.Profile1D, flat: np.ndarray) -> np.ndarray:
        """Chart points' body points (suit metres, the chain's frame)."""
        out = np.empty((len(flat), 3))
        for k, (theta, z) in enumerate(zip(self.angles(flat), flat[:, 1])):
            out[k] = (*g.section_point(profile(float(z)), float(theta)), z)
        return out

    def body(self, profile: g.Profile1D, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per chart point: the body point, its outward normal (in the section's plane), the hollow's radius."""
        base, normal, radius = self.points(profile, flat), np.zeros((len(flat), 3)), np.empty(len(flat))
        for k, (theta, z) in enumerate(zip(self.angles(flat), flat[:, 1])):
            section = profile(float(z))
            normal[k, :2] = g.outward_normal(section, float(theta))
            radius[k] = concave_radius(section, float(theta))
        return base, normal, radius


def chart(profile: g.Profile1D, contour: Sequence[Sequence[float]], max_span: float) -> Chart:
    """Unwrapped along the contour's edges round their length-weighted circular mean, scaled at its middle height."""
    points = np.asarray(contour, float)
    along = unwrapped(points[:, 0])
    centre = edge_mean(along, points[:, 1])
    local = along - centre
    local -= 360.0 * np.round(local.mean() / 360.0)
    span = local.max() - local.min()
    if span > max_span:
        raise PlateError(f"contour spans {span:.0f} deg round its chain (at most {max_span:.0f})")
    middle = 0.5 * (local.max() + local.min())
    z = float(points[:, 1].mean())
    return Chart(centre, _arc_per_degree(profile, z, centre + local.min(), centre + local.max()), middle - 180.0)


AnyChart = Union[Chart, dc.TangentChart]   # what a plate is charted on: round its chain, or on a tangent plane


def plate_chart(profile: g.Profile1D, plate: PolygonPlate, tuning: Tuning) -> AnyChart:
    """Its chart: round its chain (theta, z), or on the plane its `tangent` touches (u, v metres)."""
    if plate.tangent is None:
        return chart(profile, plate.contour, tuning.max_span_deg)
    if tuning.dome is None:
        raise PlateError("it asks for a tangent chart and geometry.polygon_plate has no tangent settings")
    return dc.tangent_chart(profile, plate.tangent, tuning.dome)


# --- 2D helpers ------------------------------------------------------------------------------------

def signed_area(loop: np.ndarray) -> float:
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def densify(points: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    """A polyline (or loop) with points added so no step is longer than spacing; its corners kept."""
    ends = np.vstack([points, points[:1]]) if closed else points
    out = []
    for a, b in zip(ends[:-1], ends[1:]):
        steps = max(1, int(math.ceil(np.hypot(*(b - a)) / spacing)))
        out += [a + (b - a) * k / steps for k in range(steps)]
    return np.array(out + ([] if closed else [ends[-1]]))


def on_body(profile: g.Profile1D, ch: AnyChart, flat: np.ndarray) -> np.ndarray:
    """Chart points' body points (suit metres, the chain's frame)."""
    return ch.points(profile, flat)


def _pieces(a: np.ndarray, b: np.ndarray, profile: g.Profile1D, ch: AnyChart, tuning: Tuning) -> int:
    """How many equal pieces a chart edge needs: doubled from what max_straight_step asks until no piece's
    middle sags more than max_chord_error off its chord on the body, or a piece reaches boundary_spacing."""
    length = float(np.hypot(*(b - a)))
    count, finest = max(1, math.ceil(length / tuning.max_straight_step)), max(1, math.ceil(length / tuning.boundary_spacing))
    while count < finest:
        t = np.arange(2 * count + 1)[:, None] / (2 * count)
        body = on_body(profile, ch, a + (b - a) * t)
        sag = np.hypot.reduce(body[1::2] - 0.5 * (body[:-1:2] + body[2::2]), axis=1)
        if sag.max() <= tuning.max_chord_error:
            return count
        count *= 2
    return min(count, finest)


def adaptive(loop: np.ndarray, profile: g.Profile1D, ch: AnyChart, tuning: Tuning) -> np.ndarray:
    """The closed outline with each edge split into the pieces _pieces asks for; its corners kept."""
    out = []
    for a, b in zip(loop, np.roll(loop, -1, axis=0)):
        count = _pieces(a, b, profile, ch, tuning)
        out += [a + (b - a) * k / count for k in range(count)]
    return np.array(out)


def segment_distance(points: np.ndarray, polyline: np.ndarray, closed: bool) -> np.ndarray:
    """Each point's distance to a polyline (or loop)."""
    ends = np.vstack([polyline, polyline[:1]]) if closed else polyline
    a, b = ends[:-1], ends[1:]
    span = b - a
    t = np.clip(((points[:, None, :] - a) * span).sum(-1) / np.maximum((span * span).sum(-1), 1e-18), 0.0, 1.0)
    nearest = a + t[..., None] * span
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(-1)).min(axis=1)


def inside(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon."""
    x, y = points[:, 0:1], points[:, 1:2]
    ax, ay = loop[:, 0], loop[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    crosses = (ay > y) != (by > y)
    at = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1e-18, by - ay)
    return (crosses & (x < at)).sum(axis=1) % 2 == 1


def shoulders(path: np.ndarray, half_width: float) -> tuple[np.ndarray, np.ndarray]:
    """The polyline offset half_width to either side (mitred at its corners)."""
    steps = np.diff(path, axis=0)
    normals = np.column_stack([-steps[:, 1], steps[:, 0]]) / np.hypot(*steps.T)[:, None]
    at = np.vstack([normals[:1], normals[:-1] + normals[1:], normals[-1:]])
    at /= np.hypot(*at.T)[:, None]
    cosines = np.vstack([[1.0], (normals[:-1] * normals[1:]).sum(-1)[:, None] * 0.5 + 0.5, [1.0]])
    miter = half_width / np.sqrt(np.maximum(cosines, 0.25))
    return path + at * miter, path - at * miter


def ease(t: np.ndarray) -> np.ndarray:
    """Quintic smootherstep: 0 at 0, 1 at 1, first and second derivatives 0 at both (C2)."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


# --- conforming mesh -------------------------------------------------------------------------------

Line = tuple[list[int], bool]   # vertex indices along a constraint, and whether it closes on itself


def _segments(lines: Sequence[Line]) -> set[tuple[int, int]]:
    out = set()
    for indices, closed in lines:
        seq = indices + indices[:1] if closed else indices
        out |= {(min(a, b), max(a, b)) for a, b in zip(seq[:-1], seq[1:])}
    return out


def _split(line: Line, missing: set[tuple[int, int]], points: list[np.ndarray]) -> Line:
    """The line with a midpoint added on each of its segments the triangulation lacks."""
    indices, closed = line
    seq, out = (indices + indices[:1] if closed else indices), []
    for a, b in zip(seq[:-1], seq[1:]):
        out.append(a)
        if (min(a, b), max(a, b)) in missing:
            points.append(0.5 * (points[a] + points[b]))
            out.append(len(points) - 1)
    return (out if closed else out + [seq[-1]]), closed


def _edges(triangles: np.ndarray) -> set[tuple[int, int]]:
    pairs = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    return set(map(tuple, pairs.tolist()))


def conform(points: np.ndarray, lines: list[Line], passes: int) -> tuple[np.ndarray, np.ndarray, list[Line]]:
    """Delaunay, its constraint segments split until every one is a triangulation edge."""
    from scipy.spatial import Delaunay   # here, not at the top: see the module's note on Blender
    work = [np.asarray(p, float) for p in points]
    for _ in range(passes):
        triangles = Delaunay(np.array(work)).simplices
        missing = _segments(lines) - _edges(triangles)
        if not missing:
            return np.array(work), triangles, lines
        lines = [_split(line, missing, work) for line in lines]
    raise PlateError(f"the mesh did not conform to its outline and grooves in {passes} passes: finer spacing needed")


@dataclass(frozen=True)
class Flat:
    """The plate laid flat: chart points, counter-clockwise triangles, the outline's vertices in order."""
    points: np.ndarray
    triangles: np.ndarray
    outline: list[int]
    loop: np.ndarray                 # the outline as given (chart), counter-clockwise
    grooves: list[np.ndarray]        # each groove's centre line (chart)


def _groove_lines(plate: PolygonPlate, ch: AnyChart, loop: np.ndarray, tuning: Tuning) -> list[np.ndarray]:
    """Every groove's centre line and its two shoulders, densified; each wholly inside the outline."""
    out = []
    for groove in plate.grooves:
        centre = ch.flat(groove.path)
        for line in (centre, *shoulders(centre, 0.5 * groove.width)):
            if not inside(line, loop).all() or segment_distance(line, loop, True).min() < 0.5 * tuning.boundary_spacing:
                raise PlateError(f"a groove (or its shoulder) reaches the outline: keep it {0.5 * tuning.boundary_spacing} m inside")
            out.append(densify(line, tuning.groove_spacing, closed=False))
    return out


def crossings(loop: np.ndarray) -> list[tuple[int, int]]:
    """Every pair of a closed outline's edges (by index) that cross, other than neighbours at their shared ends."""
    ring, n = np.vstack([loop, loop[:1]]), len(loop)
    return [(i, j) for i, _, j, _, _ in _hits(ring, ring) if i < j and (j - i) % n not in (0, 1, n - 1)]


def crossing(loop: np.ndarray) -> tuple[int, int] | None:
    """The first pair of a closed outline's edges that cross (crossings), or None."""
    found = crossings(loop)
    return found[0] if found else None


def check_simple(loop: np.ndarray) -> None:
    """Refuse an outline that crosses itself: no mesh can conform to it."""
    if crossing(loop) is not None:
        raise PlateError("the contour crosses itself")


def _hits(p: np.ndarray, q: np.ndarray) -> list[tuple[int, float, int, float, np.ndarray]]:
    """Where open polylines p and q cross: (p's segment, its t, q's segment, its t, the point)."""
    a, b = p[:-1, None, :], p[1:, None, :]
    c, d = q[None, :-1, :], q[None, 1:, :]
    r, s = b - a, d - c
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    ok = np.abs(den) > 1e-18
    w = c - a
    t = np.where(ok, (w[..., 0] * s[..., 1] - w[..., 1] * s[..., 0]) / np.where(ok, den, 1.0), -1.0)
    u = np.where(ok, (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / np.where(ok, den, 1.0), -1.0)
    i, j = np.nonzero(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
    return [(int(k), float(t[k, m]), int(m), float(u[k, m]), p[k] + t[k, m] * r[k, 0]) for k, m in zip(i, j)]


def _threaded(line: np.ndarray, cuts: list[tuple[int, float, np.ndarray]], gap: float) -> np.ndarray:
    """The polyline with its crossing points threaded in order, and its own points nearer one than gap dropped
    (the ends kept): a crossing is one vertex of both lines, never a sliver beside one."""
    if not cuts:
        return line
    marks = np.array([c[2] for c in cuts])
    out = [line[0]]
    for k in range(len(line) - 1):
        out += [pt for _, _, pt in sorted((c for c in cuts if c[0] == k), key=lambda c: c[1])]
        last = k + 1 == len(line) - 1
        if last or np.hypot(*(marks - line[k + 1]).T).min() >= gap:
            out.append(line[k + 1])
    return np.array(out)


def crossed(lines: list[np.ndarray], gap: float) -> list[np.ndarray]:
    """Groove lines with every crossing between two of them made a vertex of both."""
    cuts: list[list[tuple[int, float, np.ndarray]]] = [[] for _ in lines]
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            for si, ti, sj, tj, pt in _hits(lines[i], lines[j]):
                cuts[i].append((si, ti, pt))
                cuts[j].append((sj, tj, pt))
    return [_threaded(line, own, gap) for line, own in zip(lines, cuts)]


def _merged(blocks: list[np.ndarray], tolerance: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """All points once (coincident ones, as a crossing in two lines, share an index), and each block's indices."""
    stacked = np.vstack(blocks)
    keys = np.round(stacked / tolerance).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    index, sizes = rank[inverse.ravel()], np.cumsum([0] + [len(b) for b in blocks])
    return stacked[first[order]], [index[sizes[k]:sizes[k + 1]] for k in range(len(blocks))]


def ring_depths(band: float, tuning: Tuning) -> list[tuple[float, float]]:
    """(depth, step) of each inset ring, steps growing from ring_first by ring_growth, until the band is crossed."""
    out, depth, step = [], tuning.ring_first, tuning.ring_first
    while depth < band:
        out.append((depth, step))
        step *= tuning.ring_growth
        depth += step
    return out


def inset(loop: np.ndarray, depth: float) -> np.ndarray:
    """A counter-clockwise loop moved `depth` inward (mitred at its corners)."""
    edges = np.roll(loop, -1, axis=0) - loop
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.hypot(*edges.T)[:, None]   # left: inward
    before = np.roll(normals, 1, axis=0)
    at = before + normals
    at /= np.maximum(np.hypot(*at.T), 1e-12)[:, None]
    cosine = np.sqrt(np.clip(0.5 * (1.0 + (before * normals).sum(axis=1)), 0.0625, 1.0))
    return loop + at * (depth / cosine)[:, None]


def corners(loop: np.ndarray) -> np.ndarray:
    """Which vertices of a closed loop turn (densified points along a straight edge do not)."""
    edges = np.roll(loop, -1, axis=0) - loop
    before = np.roll(edges, 1, axis=0)
    cross = before[:, 0] * edges[:, 1] - before[:, 1] * edges[:, 0]
    return np.abs(cross) > 1e-9 * np.hypot(*before.T) * np.hypot(*edges.T)


def _mirrored_round(t: np.ndarray, count: int) -> np.ndarray:
    """t rounded to whole indices, halves toward the run's middle: the same picks walked either way."""
    return np.where(t <= 0.5 * count, np.floor(t + 0.5), np.ceil(t - 0.5)).astype(int)


def evenly(outline: np.ndarray, turning: np.ndarray, along: float) -> np.ndarray:
    """Which outline vertices to keep for about one per `along` of arc: each run between two corners split
    into equal pieces, the vertex nearest each piece's end kept. Picked per run, not by arc from wherever the
    loop starts, so a contour mirrored about its middle keeps mirrored vertices (one run when no corner)."""
    starts = np.flatnonzero(turning) if turning.any() else np.array([0])
    keep, n = np.zeros(len(outline), bool), len(outline)
    for a, b in zip(starts, np.append(starts[1:], starts[0] + n)):
        run = outline[np.arange(a, b + 1) % n]
        length = float(np.hypot(*np.diff(run, axis=0).T).sum())
        pieces = max(1, round(length / along))
        keep[(a + _mirrored_round(np.arange(pieces + 1) * (b - a) / pieces, b - a)) % n] = True
    return keep


def rings(outline: np.ndarray, loop: np.ndarray, grooves: list[np.ndarray], band: float, tuning: Tuning) -> list[np.ndarray]:
    """Inset copies of the densified outline across its rolled edge and crown, vertex for vertex (so the strips
    between rings are regular quads, never out of phase), about one vertex kept per `along` of the outline's
    arc once a ring's spacing grows past the outline's (its corners always; see evenly). A point a hollow corner pushes nearer the outline than
    0.7 of its depth, or nearer a groove line than half its spacing, is dropped."""
    out, turning = [], corners(outline)
    for depth, step in ring_depths(band, tuning):
        along = float(np.clip(2.0 * step, tuning.boundary_spacing, tuning.interior_spacing))
        first = evenly(outline, turning, along)
        ring = inset(outline, depth)[first | turning]
        keep = inside(ring, loop) & (segment_distance(ring, loop, True) >= 0.7 * depth)
        for line in grooves:
            keep &= segment_distance(ring, line, False) >= 0.5 * along
        out.append(_thinned(ring[keep], 0.5 * min(step, along)))
    return out


def _thinned(points: np.ndarray, gap: float) -> np.ndarray:
    """The points in order, each kept only if no point kept before it lies within gap (a mitred corner's crowd)."""
    kept: list[np.ndarray] = []
    for point in points:
        if not kept or np.hypot(*(np.array(kept) - point).T).min() >= gap:
            kept.append(point)
    return np.array(kept).reshape(-1, 2)


def _interior(loop: np.ndarray, lines: list[np.ndarray], tuning: Tuning, clear: float) -> np.ndarray:
    """A grid inside the outline, centred on its box (a symmetric contour gets a symmetric grid), kept half a
    spacing off the outline and every groove line."""
    low, high, step = loop.min(axis=0), loop.max(axis=0), tuning.interior_spacing
    middle, half = 0.5 * (low + high), np.floor(0.5 * (high - low) / step) * step
    u, v = np.meshgrid(np.arange(middle[0] - half[0], high[0], step), np.arange(middle[1] - half[1], high[1], step))
    grid = np.column_stack([u.ravel(), v.ravel()])
    keep = inside(grid, loop) & (segment_distance(grid, loop, True) >= clear) if len(grid) else np.zeros(0, bool)
    for line in lines:
        keep &= segment_distance(grid, line, False) >= 0.5 * step
    return grid[keep]


def flatten(plate: PolygonPlate, ch: AnyChart, tuning: Tuning, profile: g.Profile1D) -> Flat:
    """The conforming triangulation of the plate's chart."""
    loop = ch.flat(plate.contour)
    if np.ptp(loop, axis=0).min() < tuning.boundary_spacing:
        raise PlateError(f"the contour is {np.ptp(loop, axis=0).min() * 1000:.2f} mm across, under one boundary_spacing: "
                         f"nothing to mesh (its points at one angle or one height)")
    loop = loop if signed_area(loop) > 0 else loop[::-1]
    check_simple(loop)
    outline = adaptive(loop, profile, ch, tuning)
    grooves = crossed(_groove_lines(plate, ch, loop, tuning), 0.5 * tuning.groove_spacing)
    band = rings(outline, loop, grooves, max(plate.edge, plate.crown_reach), tuning)
    last = ring_depths(max(plate.edge, plate.crown_reach), tuning)[-1:] or [(0.0, 0.0)]
    clear = last[0][0] + 0.5 * max(last[0][1], tuning.interior_spacing)
    blocks = [outline, *grooves, *band, _interior(loop, grooves, tuning, clear)]
    merged, index = _merged(blocks, 1e-9)
    lines = [(index[0].tolist(), True)] + [(ix.tolist(), False) for ix in index[1:1 + len(grooves)]]
    points, triangles, lines = conform(merged, lines, tuning.conform_passes)
    a, b, c = (points[triangles[:, k]] for k in range(3))
    turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    triangles[turn < 0] = triangles[turn < 0][:, ::-1]
    rim = np.isin(triangles, lines[0][0]).all(axis=1)   # Delaunay's flat hull slivers lie wholly on a straight outline
    flat = rim & (np.abs(turn) <= 2.0 * tuning.sliver_area_ratio * tuning.boundary_spacing ** 2)
    triangles = triangles[~flat & inside(points[triangles].mean(axis=1), loop)]
    return Flat(points, triangles, lines[0][0], loop, [ch.flat(gr.path) for gr in plate.grooves])


# --- shape and offsets -----------------------------------------------------------------------------

def face_height(plate: PolygonPlate, flat: Flat, tuning: Tuning, at: np.ndarray | None = None) -> np.ndarray:
    """How far the face stands off the underside at every vertex (or at chart points `at`): rolled edge, dome, grooves."""
    points = flat.points if at is None else at
    d = segment_distance(points, flat.loop, closed=True)
    rise = ease(d / plate.edge) if plate.edge > 0 else np.ones(len(d))
    height = plate.thickness * (plate.edge_ratio + (1.0 - plate.edge_ratio) * rise)
    height = height + plate.crown * (ease(d / plate.crown_reach) if plate.crown_reach > 0 else 1.0)
    cut = np.zeros(len(d))
    for groove, centre in zip(plate.grooves, flat.grooves):   # where grooves cross, the deeper cut, never their sum
        cut = np.maximum(cut, groove.depth * ease(1.0 - segment_distance(points, centre, False) / (0.5 * groove.width)))
    height = height - cut
    return np.maximum(height, tuning.min_wall_ratio * plate.thickness)


def concave_radius(section: g.Section, theta: float, step: float = 1.0) -> float:
    """The outline's radius of curvature at theta where it is hollow (bends away from its inside); inf elsewhere."""
    a, b, c = (np.array(g.section_point(section, theta + k * step)) for k in (-1, 0, 1))
    normal = np.array(g.outward_normal(section, theta))
    if (0.5 * (a + c) - b) @ normal <= 0:
        return math.inf
    cross = (b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]
    return float(np.hypot(*(b - a)) * np.hypot(*(c - b)) * np.hypot(*(c - a)) / max(2.0 * abs(cross), 1e-18))


def footings(profile: g.Profile1D, ch: AnyChart, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per chart point: the body point, its outward normal, the hollow's radius (the chart's own)."""
    return ch.body(profile, flat)


def _deficit(profile: g.Profile1D, ch: AnyChart, flat: Flat, underside: np.ndarray, wanted: np.ndarray) -> float:
    """How far the flat underside triangles come nearer the body than wanted, at most (centroids and edge midpoints)."""
    weights = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    worst = 0.0
    for w in weights:
        at = np.einsum("k,tkd->td", w, flat.points[flat.triangles])
        base, normal, _ = footings(profile, ch, at)
        chord = np.einsum("k,tkd->td", w, underside[flat.triangles])
        clearance = ((chord - base) * normal).sum(axis=1)
        worst = max(worst, float((np.einsum("k,tk->t", w, wanted[flat.triangles]) - clearance).max()))
    return worst


def rim_rise(flat: Flat, reach: float) -> np.ndarray:
    """0 at the outline rising to 1 `reach` inside it, at every vertex (1 everywhere without a reach)."""
    return ease(segment_distance(flat.points, flat.loop, closed=True) / reach) if reach > 0 else np.ones(len(flat.points))


def offsets(plate: PolygonPlate, flat: Flat, radius: np.ndarray, tuning: Tuning) -> tuple[np.ndarray, np.ndarray]:
    """Underside and face offsets off the body at every vertex, both under the hollow's safe share."""
    cap = tuning.max_offset_to_radius * radius
    wall = tuning.min_wall_ratio * plate.thickness
    if (cap < plate.standoff + wall).any():
        raise PlateError(f"a hollow of radius {radius.min():.4f} m is too tight for this plate's standoff")
    outer = np.minimum(plate.standoff + face_height(plate, flat, tuning), cap)
    inner = plate.standoff + plate.undercut * (1.0 - rim_rise(flat, plate.undercut_reach))
    if (outer - inner < tuning.min_wall_ratio * (plate.thickness - plate.undercut) - 1e-9).any():
        raise PlateError(f"undercut by {plate.undercut * 1000:.1f} mm, it is thinner there than min_wall_ratio of its rim's thickness")
    return inner, outer


# --- the solid -------------------------------------------------------------------------------------

def lifted(profile: g.Profile1D, ch: AnyChart, flat: Flat, feet: tuple, inner: np.ndarray, tuning: Tuning) -> float:
    """How far the whole plate must rise along its normals so every flat underside triangle clears the body
    by its standoff (a chord sags inside the curve it spans)."""
    base, normal, _ = feet
    lift = 0.0
    for _ in range(tuning.lift_passes):
        deficit = _deficit(profile, ch, flat, base + normal * (inner + lift)[:, None], inner)
        if deficit <= 1e-9:
            return lift
        lift += deficit
    return lift


def _solid(flat: Flat, underside: np.ndarray, face: np.ndarray) -> g.Mesh:
    """Face triangles, underside triangles (rewound) and a wall round the outline: closed, wound outward."""
    n = len(underside)
    faces = [tuple(int(n + i) for i in t) for t in flat.triangles] + [tuple(int(i) for i in t[::-1]) for t in flat.triangles]
    ring = flat.outline
    faces += [(i, j, n + j, n + i) for i, j in zip(ring, ring[1:] + ring[:1])]
    vertices = [tuple(map(float, p)) for p in np.vstack([underside, face])]
    return g.outward(g.Mesh(vertices, faces))  # type: ignore[arg-type]


def _normals(mesh: g.Mesh, faces: Sequence[tuple[int, ...]]) -> np.ndarray:
    v = np.asarray(mesh.vertices)
    tri = np.array([f[:3] for f in faces])
    return np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])


def check_folds(mesh: g.Mesh, flat: Flat, normal: np.ndarray) -> None:
    """Every face triangle must face out along the body's normal and every underside one in (a triangle
    turned against it is a fold), none has zero area, and the solid is closed."""
    count = len(flat.triangles)
    body = normal[flat.triangles].mean(axis=1)
    face, under = _normals(mesh, mesh.faces[:count]), _normals(mesh, mesh.faces[count:2 * count])
    if ((face * body).sum(axis=1) <= 0).any() or ((under * body).sum(axis=1) >= 0).any():
        raise PlateError("the plate folds over itself: a triangle faces against the body's normal")
    if (np.hypot.reduce(np.vstack([face, under]), axis=1) <= 1e-14).any():
        raise PlateError("a degenerate (zero-area) triangle")
    if g.open_edges(mesh):
        raise PlateError(f"the solid is not closed ({g.open_edges(mesh)} open edges): the chart's mesh lost a triangle "
                         f"at a hook in the contour")


@dataclass(frozen=True)
class Solid:
    """A built plate: its mesh, and the only edges that may be creased (chamfered, shaded sharp) when they
    turn sharply: the wall's top and bottom loops and its uprights. Its face's rolled edge, dome and
    grooves are already sampled smooth by rings and eases; a chamfer there would only cut them up again."""
    mesh: g.Mesh
    creases: tuple[tuple[int, int], ...]
    uv: tuple[tuple[tuple[float, float], ...], ...]   # per face, per corner: its place in the chart (m)
    chart: AnyChart
    flat: Flat
    underside: float                                   # how far off the body its underside stands, lift included


def wall_edges(outline: Sequence[int], count: int) -> tuple[tuple[int, int], ...]:
    """The wall round an outline of a solid with `count` underside vertices: bottom loop, top loop, uprights."""
    ring = list(outline)
    loops = [(i, j) for i, j in zip(ring, ring[1:] + ring[:1])]
    return tuple(loops + [(count + i, count + j) for i, j in loops] + [(i, count + i) for i in ring])


def face_under(plate: PolygonPlate, built: Solid, contour: Sequence[Sequence[float]], tuning: Tuning) -> float:
    """The highest a built plate's face stands off the body under a contour laid on it (the contour's own edge
    and the plate's vertices inside it): what a plate resting there is seated on."""
    loop = built.chart.flat(contour)
    edge = densify(loop, tuning.ring_first, closed=True)
    under = np.vstack([edge[inside(edge, built.flat.loop)], built.flat.points[inside(built.flat.points, loop)]])
    if not len(under):
        raise PlateError("it does not lie over the plate it rests on")
    return built.underside + float(face_height(plate, built.flat, tuning, under).max())


def _stretch(loop: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The indices of a loop's corners between the two nearest given points, the shorter way round, in order."""
    first, last = (int(np.argmin(np.hypot(*(loop - p).T))) for p in (start, end))
    if first == last:
        raise PlateError("its along stretch starts and ends at the same corner")
    ways = [(a + np.arange((b - a) % len(loop) + 1)) % len(loop) for a, b in ((first, last), (last, first))]
    return min(ways, key=lambda way: float(np.hypot(*np.diff(loop[way], axis=0).T).sum()))


def _nearest_on(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Each point's nearest point on a closed loop's edges."""
    a, b = loop, np.roll(loop, -1, axis=0)
    ab = b - a
    t = np.clip(((points[:, None, :] - a) * ab).sum(axis=2) / np.maximum((ab * ab).sum(axis=1), 1e-24), 0.0, 1.0)
    feet = a + t[:, :, None] * ab
    best = np.argmin(np.hypot(*(points[:, None, :] - feet).transpose(2, 0, 1)), axis=1)
    return feet[np.arange(len(points)), best]


OFFSET_REACH, OFFSET_STEPS = 8.0, 320   # how far (x depth) and how finely a corner's ray is searched: a search, no look


def offset(loop: np.ndarray, way: np.ndarray, depth: float) -> np.ndarray:
    """The loop's corners along `way` set `depth` inward: each the first point along its corner's mitre ray (inset)
    that is inside the loop and at least `depth` from every edge. That is the mitred inset itself wherever it already
    clears; where a tab or sliver narrower than twice `depth` would fold it (or throw it outside), the ray runs on
    into the plate, onto the true offset that bridges the tab. Corners with no such point, or that would step back
    along the path, are dropped."""
    corners, mitred = loop[way], inset(loop, depth)[way]
    reach = np.hypot(*(mitred - corners).T)
    ray = (mitred - corners) / np.maximum(reach, 1e-300)[:, None]
    t = reach[:, None] + np.linspace(0.0, 1.0, OFFSET_STEPS)[None, :] * (OFFSET_REACH * depth - reach)[:, None]
    tries = (corners[:, None, :] + ray[:, None, :] * t[:, :, None]).reshape(-1, 2)
    clear = inside(tries, loop) & (np.hypot(*(tries - _nearest_on(tries, loop)).T) >= depth * (1.0 - 1e-9))
    clear = clear.reshape(len(way), OFFSET_STEPS)
    found = np.flatnonzero(clear.any(axis=1))
    if len(found) < 2:
        raise PlateError(f"its hairline leaves the plate it follows: no room {depth * 1000:.1f} mm inside it there")
    path, along = tries.reshape(len(way), OFFSET_STEPS, 2)[found, clear[found].argmax(axis=1)], np.gradient(corners, axis=0)[found]
    kept = [0]
    for k in range(1, len(path)):
        step = path[k] - path[kept[-1]]
        if k == len(path) - 1 or (np.hypot(*step) > 1e-3 * depth and step @ along[k] > 0.0):
            kept.append(k)
    return path[kept]


def _untangled(near: np.ndarray, far: np.ndarray) -> np.ndarray:
    """The band between two offset paths (near out, far back), points dropped where the band crosses itself: round
    a hook in the outline the two paths can swap sides, or one can fold at its end. Each crossing drops whichever of
    its two edges' four ends leaves the fewest crossings; refused when either path is left with fewer than two."""
    band, split = np.vstack([near, far[::-1]]), len(near)
    while (found := crossing(band)) is not None:
        ends = sorted({k % len(band) for edge in found for k in (edge, edge + 1)})
        point = min(ends, key=lambda k: (len(crossings(np.delete(band, k, axis=0))), k))
        band, split = np.delete(band, point, axis=0), split - (point < split)
        if split < 2 or len(band) - split < 2:
            raise PlateError("its hairline leaves the plate it follows: its band crosses itself all along")
    return band


def ribbon(built: Solid, start: Sequence[float], end: Sequence[float], inset_m: float, width_m: float) -> tuple:
    """The contour of a hairline `width_m` wide, `inset_m` inside a built plate's outline (its ends as far inside
    the edges they meet), between the corners nearest two (theta deg, z) points."""
    loop = built.flat.loop
    way = _stretch(loop, *built.chart.flat([start, end]))
    band = _untangled(offset(loop, way, inset_m), offset(loop, way, inset_m + width_m))
    if not inside(band, loop).all():
        raise PlateError("its hairline leaves the plate it follows")
    return tuple(built.chart.contour(band))


def chart_uv(mesh: g.Mesh, flat: Flat) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Every face's corners in the map (m), as seen from outside, where theta runs right to left: face triangles
    at the chart's points with u negated, underside ones (seen from the body) at its points, wall quads along a
    strip. No island is mirrored, and the three share no UV, so each is its own."""
    n, count, v = len(flat.points), len(flat.triangles), np.asarray(mesh.vertices)
    ring = list(flat.outline)
    step = np.linalg.norm(v[ring[1:] + ring[:1]] - v[ring], axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    aside = float(np.ptp(flat.points[:, 0])) + float(np.abs(flat.points[:, 0]).max()) * 2.0   # clear of both charts
    found = []
    for k, face in enumerate(mesh.faces):
        if k < 2 * count:
            found.append(tuple((float(flat.points[i % n, 0]) * (-1.0 if i >= n else 1.0) - (0.0 if i >= n else aside),
                                float(flat.points[i % n, 1])) for i in face))
            continue
        edge = k - 2 * count
        found.append(tuple((aside + float(along[-1] - along[edge + (i % n != ring[edge])]),
                            float(np.linalg.norm(v[n + i % n] - v[i % n])) if i >= n else 0.0) for i in face))
    return tuple(found)


def check_gap(plate: PolygonPlate, underside: float, tuning: Tuning) -> None:
    """Refuse a plate whose underside (its lowest offset off the body, lift included) hovers off its host."""
    gap = underside - plate.host
    if gap > tuning.max_surface_gap:
        raise PlateError(f"its underside floats {gap * 1000:.1f} mm off the surface it sits on (at most max_surface_gap_m, "
                         f"{tuning.max_surface_gap * 1000:.1f} mm): seat it lower and thicken it, or rest it on a plate")


def build(profile: g.Profile1D, plate: PolygonPlate, tuning: Tuning) -> g.Mesh:
    """The plate as one closed, outward-wound solid in its chain's own frame."""
    return solid(profile, plate, tuning).mesh


def solid(profile: g.Profile1D, plate: PolygonPlate, tuning: Tuning) -> Solid:
    """The plate built, with the edges it allows to crease (a tangent chart's refusal is the plate's)."""
    try:
        return _built(profile, plate, tuning)
    except dc.DomeError as error:
        raise PlateError(str(error)) from error


def _built(profile: g.Profile1D, plate: PolygonPlate, tuning: Tuning) -> Solid:
    ch = plate_chart(profile, plate, tuning)
    flat = flatten(plate, ch, tuning, profile)
    feet = footings(profile, ch, flat.points)
    inner, outer = offsets(plate, flat, feet[2], tuning)
    lift = lifted(profile, ch, flat, feet, inner, tuning)
    check_gap(plate, float(inner.min()) + lift, tuning)
    if (inner + lift + tuning.min_wall_ratio * plate.thickness > tuning.max_offset_to_radius * feet[2]).any():
        raise PlateError("lifted clear of the body, the plate no longer fits the hollow under it")
    outer = np.minimum(outer + lift, tuning.max_offset_to_radius * feet[2])
    base, normal, _ = feet
    mesh = _solid(flat, base + normal * (inner + lift)[:, None], base + normal * outer[:, None])
    check_folds(mesh, flat, normal)
    return Solid(mesh, wall_edges(flat.outline, len(flat.points)), chart_uv(mesh, flat), ch, flat, plate.standoff + lift)
