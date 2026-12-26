"""
geometry.py -- the suit's solids, in pure Python (no Blender): every vertex is testable.

Frame: Z up, the suit faces -Y, metres. Angles around a body chain: 0 deg is the
front (-Y), +90 deg the suit's right (-X), 180 deg the back. A section is
(half_width, front_depth, back_depth, cx, cy, n): an asymmetric superellipse,
deeper in front or behind (pecs, glutes, quads, calves), squarer as n grows.

Solids are closed, consistently wound meshes (outward normals):
- loft: rings through interpolated sections, capped;
- shell: an armour plate floating `gap` off a chain's surface over an angle and
  height window, `thickness` thick, thinning to a razor edge at its borders; its
  outline may round into a superellipse and its middle dome (crown) off the body;
- phalanx / knob: a finger bone (a tapered, rounded-end loft) and a joint ball;
- frame: a stepped polygon ring (outer and inner outline) extruded along +z.
"""
from __future__ import annotations

import bisect
import math

import numpy as np
from dataclasses import dataclass
from typing import Optional, Sequence

Vec = tuple[float, float, float]
Section = tuple[float, ...]  # half_width, front, back, cx, cy, n, then HARMONICS (a_k, b_k) pairs, k = 1..
HARMONICS = 4                # low-order polar harmonics a station may carry (missing ones are 0)


@dataclass(frozen=True)
class Mesh:
    vertices: list[Vec]
    faces: list[tuple[int, ...]]

    def __add__(self, other: "Mesh") -> "Mesh":
        shift = len(self.vertices)
        return Mesh(self.vertices + other.vertices, self.faces + [tuple(i + shift for i in f) for f in other.faces])


def _spow(value: float, exponent: float) -> float:
    return math.copysign(abs(value) ** exponent, value)


def section_point(section: Section, theta_deg: float) -> tuple[float, float]:
    """The outline point at an angle (0 front, +90 the suit's right): the superellipse's, moved along its
    ray from the centre by the section's harmonics."""
    half_width, front, back, cx, cy, n = section[:6]
    t = math.radians(theta_deg)
    along_x, along_y = -math.sin(t), -math.cos(t)
    depth = front if along_y < 0 else back
    dx, dy = _spow(along_x, 2.0 / n) * half_width, _spow(along_y, 2.0 / n) * depth
    swell = _swell(section, dx, dy)
    return cx + dx * swell, cy + dy * swell


def _swell(section: Section, dx: float, dy: float) -> float:
    """1 + sum of a_k cos(k phi) + b_k sin(k phi), phi the polar angle of (dx, dy) from the centre (0 front,
    +90 the suit's right): k = 1 shifts mass front/back (a) or out/in (b), k = 2 widens or deepens, k = 3..4
    shape a belly or a flat (a calf's posterior bulge, a crisp shin, a fuller outer quad)."""
    if len(section) <= 6 or (dx == 0.0 and dy == 0.0):
        return 1.0
    phi = math.atan2(-dx, -dy)
    pairs = zip(section[6::2], section[7::2])
    return 1.0 + sum(a * math.cos(k * phi) + b * math.sin(k * phi) for k, (a, b) in enumerate(pairs, start=1))


def _shaped(section: Section) -> bool:
    return any(section[6:])


def outward_normal(section: Section, theta_deg: float, step_deg: float = 0.25) -> tuple[float, float]:
    """Unit 2D normal of the outline, pointing away from its centre."""
    (x0, y0), (x1, y1) = section_point(section, theta_deg - step_deg), section_point(section, theta_deg + step_deg)
    nx, ny = y1 - y0, -(x1 - x0)
    px, py = section_point(section, theta_deg)
    if nx * (px - section[3]) + ny * (py - section[4]) < 0:
        nx, ny = -nx, -ny
    length = math.hypot(nx, ny) or 1.0
    return nx / length, ny / length


def _station(row: Sequence) -> tuple[float, tuple[float, ...]]:
    """(z, values) of a station row [z, half_width, front, back, cx, cy, n] with an optional last item, its
    harmonics [[a1, b1], [a2, b2], ...]: flattened and padded so every station carries HARMONICS pairs."""
    shape = [float(v) for v in row[1:7]]
    pairs = list(row[7]) if len(row) > 7 else []
    flat = [float(c) for pair in pairs for c in pair] + [0.0] * (2 * (HARMONICS - len(pairs)))
    return float(row[0]), tuple(shape + flat)


class Profile1D:
    """Catmull-Rom through (z, values) stations: smooth anatomy between the stated sections."""

    def __init__(self, stations: Sequence[Sequence]):
        rows = sorted(_station(r) for r in stations)
        self.z = [z for z, _ in rows]
        self.values = [v for _, v in rows]
        if len(self.z) < 2 or len(set(self.z)) != len(self.z):
            raise ValueError("a chain needs at least two sections at distinct heights")

    @property
    def span(self) -> tuple[float, float]:
        return self.z[0], self.z[-1]

    def __call__(self, z: float) -> Section:
        z = min(max(z, self.z[0]), self.z[-1])
        i = min(max(bisect.bisect_right(self.z, z) - 1, 0), len(self.z) - 2)
        z1, z2 = self.z[i], self.z[i + 1]
        t = (z - z1) / (z2 - z1)
        p0, p1, p2 = self.values[max(i - 1, 0)], self.values[i], self.values[i + 1]
        p3 = self.values[min(i + 2, len(self.values) - 1)]
        return tuple(_catmull_rom(a, b, c, d, t) for a, b, c, d in zip(p0, p1, p2, p3))  # type: ignore[return-value]


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    t2, t3 = t * t, t * t * t
    value = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (3 * p1 - p0 - 3 * p2 + p3) * t3)
    return min(max(value, min(p1, p2)), max(p1, p2))  # monotone between stations: no bulge overshoot


def heights(z0: float, z1: float, spacing: float) -> list[float]:
    count = max(1, math.ceil(abs(z1 - z0) / spacing))
    return [z0 + (z1 - z0) * k / count for k in range(count + 1)]


def angles(a0: float, a1: float, count: int) -> list[float]:
    return [a0 + (a1 - a0) * k / count for k in range(count + 1)]


def ring(section: Section, z: float, facets: int, phase: float = 0.5) -> list[Vec]:
    """`facets` outline points; phase 0.5 puts a flat face, not an edge, at the front."""
    return [(*section_point(section, 360.0 * (k + phase) / facets), z) for k in range(facets)]


def loft(rings: Sequence[Sequence[Vec]]) -> Mesh:
    """A closed solid through rings of equal size (ordered bottom to top), both ends capped."""
    count = len(rings[0])
    vertices = [p for r in rings for p in r]
    faces: list[tuple[int, ...]] = []
    for level in range(len(rings) - 1):
        a, b = level * count, (level + 1) * count
        faces += [(a + k, b + k, b + (k + 1) % count, a + (k + 1) % count) for k in range(count)]
    faces.append(tuple(range(count)))
    top = (len(rings) - 1) * count
    faces.append(tuple(top + k for k in reversed(range(count))))
    return _outward(Mesh(vertices, faces))


LOFT_FINEST_M = 0.0005   # no ring interval is split finer than this


def _chord_error(profile: Profile1D, za: float, zb: float, facets: int) -> float:
    """How far the outline halfway between two rings stands off the straight loft between them (m)."""
    a, b, mid = (np.array(ring(profile(z), z, facets)) for z in (za, zb, 0.5 * (za + zb)))
    return float(np.linalg.norm(mid - 0.5 * (a + b), axis=1).max())


def loft_heights(profile: Profile1D, z0: float, z1: float, spacing: float, tolerance: float, facets: int) -> list[float]:
    """Ring heights: every `spacing`, and halved wherever the profile between two rings departs from their chord
    by more than `tolerance` (a dome's cap closing over a few millimetres), so the loft is the profile to within it."""
    out, todo = [], list(zip(heights(z0, z1, spacing)[:-1], heights(z0, z1, spacing)[1:]))[::-1]
    while todo:
        za, zb = todo.pop()
        if zb - za > LOFT_FINEST_M and _chord_error(profile, za, zb, facets) > tolerance:
            todo += [(0.5 * (za + zb), zb), (za, 0.5 * (za + zb))]
        else:
            out.append(za)
    return out + [z1]


def chain_loft(profile: Profile1D, z0: float, z1: float, spacing: float, facets: int, tolerance: float) -> Mesh:
    low, high = min(z0, z1), max(z0, z1)
    return loft([ring(profile(z), z, facets) for z in loft_heights(profile, low, high, spacing, tolerance, facets)])


def _taper(distance: float, edge: float, minimum: float) -> float:
    """Thickness factor: `minimum` at a plate's border, rising smoothly to 1 one `edge` inside it."""
    s = min(max(distance / edge, 0.0), 1.0) if edge > 0 else 1.0
    return minimum + (1.0 - minimum) * s * s * (3.0 - 2.0 * s)


@dataclass(frozen=True)
class Plate:
    z: tuple[float, float]
    degrees: tuple[float, float]          # angle span at the bottom edge
    gap: float
    thickness: float
    edge: float           # how far in from the border the plate reaches full thickness (m)
    edge_ratio: float     # thickness at the border, as a share of full thickness
    degrees_top: Optional[tuple[float, float]] = None  # angle span at the top edge (a taper); None: the same
    chevron: float = 0.0  # metres the plate rises per 90 deg away from its centre line (V shapes)
    skew: float = 0.0     # metres it rises per 90 deg across it, toward its second angle (slants)
    outline_n: Optional[float] = None  # superellipse outline (2 an oval, larger squarer); None: square corners
    crown: float = 0.0    # metres the plate's middle stands further off the body than its border
    facets: Optional[int] = None  # flat planes across the plate (hard-angled panels); None: follows the curve
    facet_softness: float = 0.0   # facets bowed back toward the limb's curve: 0 flat planes, 1 the curve itself
    gap_top: Optional[float] = None  # the gap at the top edge (a lame leaning out at its foot); None: gap all over
    top_curve: Optional[tuple[tuple[float, float], ...]] = None  # (theta deg, z): a top edge lower than z[1] where
    # it is lower (a collar cut clear of a turning head), linear between, wrapping at +-180; None: z[1] all round


def top_at(plate: Plate, theta: float) -> float:
    """The plate's top edge at an angle: z[1], or its top_curve there where that is lower."""
    if not plate.top_curve:
        return plate.z[1]
    thetas, tops = zip(*plate.top_curve)
    return min(plate.z[1], float(np.interp((theta + 180.0) % 360.0 - 180.0, thetas, tops, period=360.0)))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _plate_point(plate: Plate, u: float, v: float) -> tuple[float, float]:
    """(theta, z) at fraction u across and v up the plate."""
    top = plate.degrees_top or plate.degrees
    left, right = _lerp(plate.degrees[0], top[0], v), _lerp(plate.degrees[1], top[1], v)
    theta = _lerp(left, right, u)
    offset = theta - 0.5 * (left + right)
    lift = (plate.chevron * abs(offset) + plate.skew * offset) / 90.0
    return theta, _lerp(plate.z[0], top_at(plate, theta), v) + lift


def squircle(a: float, b: float, n: Optional[float]) -> tuple[float, float]:
    """A point of the square [-1, 1]^2 moved along its direction onto the superellipse of exponent n
    with the same square norm: concentric squares become concentric superellipses (None: unchanged)."""
    if n is None or (a == 0.0 and b == 0.0):
        return a, b
    norm = (abs(a) ** n + abs(b) ** n) ** (1.0 / n)
    factor = max(abs(a), abs(b)) / norm
    return a * factor, b * factor


def shell(profile: Profile1D, plate: Plate, row_spacing: float, column_spacing: float) -> Mesh:
    """An armour plate over a chain: inner surface `gap` off the body, outer `thickness` further out."""
    middle = profile(0.5 * (plate.z[0] + plate.z[1]))
    radius = max(middle[0], middle[1], middle[2])
    top = plate.degrees_top or plate.degrees
    arc = math.radians(max(abs(plate.degrees[1] - plate.degrees[0]), abs(top[1] - top[0]))) * radius
    height = abs(plate.z[1] - plate.z[0])
    rows = max(2, math.ceil(height / row_spacing)) + 1
    columns = max(2, math.ceil(arc / column_spacing)) + 1
    inner, outer = [], []
    for row in range(rows):
        for column in range(columns):
            a, b = 2.0 * column / (columns - 1) - 1.0, 2.0 * row / (rows - 1) - 1.0
            point_in, point_out = _plate_sample(profile, plate, (a, b), arc, height)
            inner.append(point_in)
            outer.append(point_out)
    return _outward(_slab(inner, outer, rows, columns))


def _plate_sample(profile: Profile1D, plate: Plate, square: tuple[float, float], arc: float,
                  height: float) -> tuple[Vec, Vec]:
    """Inner and outer surface points at (a across, b up) in [-1, 1]^2 of the plate."""
    a, b = square
    across, up = squircle(a, b, plate.outline_n)
    u, v = 0.5 * (across + 1.0), 0.5 * (up + 1.0)
    theta, z = _plate_point(plate, u, v)
    (px, py), (nx, ny) = _surface(profile(z), plate, u, v)
    border = 0.5 * min((1.0 - abs(b)) * min(height, top_at(plate, theta) - plate.z[0]), (1.0 - abs(a)) * arc)
    lift = standoff(plate, v) + plate.crown * (1.0 - a * a) * (1.0 - b * b)
    out = lift + plate.thickness * _taper(border, plate.edge, plate.edge_ratio)
    return (px + nx * lift, py + ny * lift, z), (px + nx * out, py + ny * out, z)


Footing = tuple[tuple[float, float], tuple[float, float]]   # a body point and its outward normal


def standoff(plate: Plate, v: float) -> float:
    """The plate's gap off the body at fraction v up it: gap at the foot, gap_top at the top edge."""
    return plate.gap if plate.gap_top is None else _lerp(plate.gap, plate.gap_top, v)


def _surface(section: Section, plate: Plate, u: float, v: float) -> Footing:
    """Body point and outward normal under (u, v): on the outline, or with `facets`, on the chord of the
    facet holding u (that many flat planes meeting at hard angles), bowed by facet_softness toward the outline."""
    theta = _plate_point(plate, u, v)[0]
    curve = (section_point(section, theta), outward_normal(section, theta))
    if not plate.facets:
        return curve
    (fx, fy), (fnx, fny) = _facet(section, plate, u, v)
    (cx, cy), (cnx, cny) = curve
    s = plate.facet_softness
    nx, ny = _lerp(fnx, cnx, s), _lerp(fny, cny, s)
    length = math.hypot(nx, ny) or 1.0
    return (_lerp(fx, cx, s), _lerp(fy, cy, s)), (nx / length, ny / length)


FACET_SAG_SAMPLES = 16  # points across a facet where the curve is checked against its chord
SAG_REFINE_STEPS = 30   # ternary steps round the best sample: its span shrinks by (2/3)^30, under a micron


def _facet(section: Section, plate: Plate, u: float, v: float) -> Footing:
    """The point and normal under u on the chord of its facet, moved out by the facet's sag: the chord
    clears the curve everywhere across the facet, so the plate's gap is its least clearance."""
    k = min(int(u * plate.facets), plate.facets - 1)
    share = u * plate.facets - k
    (ax, ay), (bx, by) = (section_point(section, _plate_point(plate, (k + e) / plate.facets, v)[0]) for e in (0, 1))
    nx, ny = by - ay, -(bx - ax)
    if nx * (ax - section[3]) + ny * (ay - section[4]) < 0:   # away from the outline's centre
        nx, ny = -nx, -ny
    length = math.hypot(nx, ny) or 1.0
    nx, ny = nx / length, ny / length
    sag = _sag(section, plate, k, v, (ax, ay), (nx, ny))
    return (_lerp(ax, bx, share) + sag * nx, _lerp(ay, by, share) + sag * ny), (nx, ny)


def _sag(section: Section, plate: Plate, k: int, v: float, corner: tuple[float, float],
         normal: tuple[float, float]) -> float:
    """How far the curve stands out past facet k's chord (through `corner`, facing `normal`), at most."""
    def out(s: float) -> float:
        x, y = section_point(section, _plate_point(plate, (k + s) / plate.facets, v)[0])
        return (x - corner[0]) * normal[0] + (y - corner[1]) * normal[1]
    best = max(range(1, FACET_SAG_SAMPLES), key=lambda i: out(i / FACET_SAG_SAMPLES))
    low, high = (best - 1) / FACET_SAG_SAMPLES, (best + 1) / FACET_SAG_SAMPLES
    for _ in range(SAG_REFINE_STEPS):   # the reach is one hump near the best sample: close in on its top
        a, b = low + (high - low) / 3.0, high - (high - low) / 3.0
        low, high = (a, high) if out(a) < out(b) else (low, b)
    return max(0.0, out(0.5 * (low + high)), out(best / FACET_SAG_SAMPLES))


@dataclass(frozen=True)
class Panel:
    """A plate drawn on an orthographic view of its chain and projected onto it, the way the
    reference sheets draw it: front/back (u = x, v = z), side (the right side: u = y, v = z) or
    top (u = x, v = y, projected down onto the dome)."""
    view: str
    u: tuple[float, float]
    v: tuple[float, float]
    gap: float
    thickness: float
    taper: tuple[float, float] = (1.0, 1.0)  # width scale at v[0] and at v[1]
    chevron: float = 0.0   # metres the panel's two ends lift along v (a V); negative drops them
    arch: float = 0.0      # metres its middle lifts along v, on an ellipse (a curved band)
    skew: float = 0.0      # metres its u-max end lifts over its u-min end
    crown: float = 0.0
    outline_n: Optional[float] = None
    lean: float = 0.0      # metres its v[1] end shifts along u from its v[0] end (a slanted slash)


def _reach(t: float, n: float) -> float:
    """How far a superellipse of exponent n reaches across at fraction t of its half-width."""
    return (1.0 - min(abs(t), 1.0) ** n) ** (1.0 / n)


def _inside(section: Section, x: float, y: float) -> bool:
    """Whether (x, y) is within the outline: moved back along its ray by the swell there (a ray keeps its
    angle, so this is exact), then tested against the superellipse."""
    half_width, front, back, cx, cy, n = section[:6]
    swell = _swell(section, x - cx, y - cy)
    x, y = cx + (x - cx) / swell, cy + (y - cy) / swell
    depth = front if y < cy else back
    return abs((x - cx) / half_width) ** n + abs((y - cy) / depth) ** n <= 1.0


def widest(profile: Profile1D) -> float:
    """The station with the largest outline: above it a top view sees the dome."""
    return max(profile.z, key=lambda z: (lambda s: s[0] * (s[1] + s[2]))(profile(z)))


def _onto_outline(section: Section, x: float, y: float) -> tuple[float, float]:
    """(x, y) pulled straight in toward the outline's centre until the outline holds it."""
    cx, cy = section[3], section[4]
    low, high = 0.0, 1.0
    for _ in range(32):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _inside(section, cx + middle * (x - cx), cy + middle * (y - cy)) else (low, middle)
    return cx + low * (x - cx), cy + low * (y - cy)


def _top(profile: Profile1D, x: float, y: float, floor: float) -> Vec:
    """The dome's point over (x, y): the highest z whose outline still holds it; past the dome's
    rim, the rim itself (so a panel overhanging the rim folds onto it instead of dropping away)."""
    if not _inside(profile(floor), x, y):
        return (*_onto_outline(profile(floor), x, y), floor)
    return (x, y, _top_z(profile, x, y, floor))


def _top_z(profile: Profile1D, x: float, y: float, floor: float) -> float:
    low, high = floor, profile.span[1]
    for _ in range(32):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _inside(profile(middle), x, y) else (low, middle)
    return low


def view_point(profile: Profile1D, view: str, u: float, v: float, floor: float) -> Vec:
    """The chain's surface under (u, v) of an orthographic view."""
    if view == "top":
        return _top(profile, u, v, floor)
    section = profile(v)
    if _shaped(section):
        return _view_edge(section, view, u, v)
    half_width, front, back, cx, cy, n = section[:6]
    if view == "side":
        return (cx - half_width * _reach((u - cy) / (front if u < cy else back), n), u, v)
    reach = _reach((u - cx) / half_width, n)
    return (u, cy - front * reach if view == "front" else cy + back * reach, v)


def _view_edge(section: Section, view: str, u: float, v: float) -> Vec:
    """view_point on a shaped section: along the view's line through u, the outline's edge facing the viewer
    (front: least y, back: most y, side: least x, the suit's right), found by bisection with _inside."""
    cx, cy = section[3], section[4]
    reach = 2.0 * max(section[:3]) * (1.0 + sum(abs(c) for c in section[6:]))
    if view == "side":
        line, centre, toward = (lambda s: (cx - s, u)), (cx, u), -1.0
    else:
        toward = -1.0 if view == "front" else 1.0
        line, centre = (lambda s: (u, cy + toward * s)), (u, cy)
    if not _inside(section, *centre):
        return (*centre, v) if view != "side" else (cx, u, v)
    low, high = 0.0, reach
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _inside(section, *line(middle)) else (low, middle)
    return (*line(low), v)


def _unit(vector: Vec) -> Vec:
    length = math.hypot(*vector) or 1.0
    return (vector[0] / length, vector[1] / length, vector[2] / length)


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def frame_on(normal: Vec, across: Vec) -> Matrix:
    """A frame whose z is `normal` and whose x is `across` laid flat on the plane it faces."""
    dot = sum(a * n for a, n in zip(across, normal))
    tangent = _unit((across[0] - dot * normal[0], across[1] - dot * normal[1], across[2] - dot * normal[2]))
    bitangent = _cross(normal, tangent)
    return tuple((tangent[i], bitangent[i], normal[i]) for i in range(3))  # type: ignore[return-value]


def surface_frame(profile: Profile1D, view: str, u: float, v: float, floor: float) -> tuple[Vec, Matrix]:
    """The surface point under (u, v) of a view and the frame there: local x along the view's u
    (laid flat on the surface), local z the outward normal, local y completing them."""
    normal = _view_normal(profile, view, u, v, floor)
    step = 1e-4
    (ax, ay, az), (bx, by, bz) = view_point(profile, view, u + step, v, floor), view_point(profile, view, u - step, v, floor)
    along = (ax - bx, ay - by, az - bz)
    dot = sum(a * n for a, n in zip(along, normal))
    if math.dist(along, tuple(dot * n for n in normal)) < 1e-12:      # grazing: any direction across the normal
        along = _cross(normal, (0.0, 0.0, 1.0)) if abs(normal[2]) < 0.9 else (1.0, 0.0, 0.0)
    return view_point(profile, view, u, v, floor), frame_on(normal, along)


def _view_normal(profile: Profile1D, view: str, u: float, v: float, floor: float) -> Vec:
    """Unit surface normal at (u, v) of a view, away from the chain's axis (the dome's base for top)."""
    at = lambda a, b: view_point(profile, view, a, b, floor)  # noqa: E731
    step = 1e-4
    (ax, ay, az), (bx, by, bz) = at(u + step, v), at(u - step, v)
    (cx_, cy_, cz), (dx, dy, dz) = at(u, v + step), at(u, v - step)
    du, dv = (ax - bx, ay - by, az - bz), (cx_ - dx, cy_ - dy, cz - dz)
    normal = (du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0])
    here = at(u, v)
    section = profile(here[2])
    away = (here[0] - section[3], here[1] - section[4], here[2] - floor if view == "top" else 0.0)
    if math.hypot(*normal) < 1e-12:      # the view grazes the surface: fall back to straight out
        normal = away
    sign = 1.0 if sum(a * b for a, b in zip(normal, away)) >= 0 else -1.0
    length = math.hypot(*normal) or 1.0
    return (sign * normal[0] / length, sign * normal[1] / length, sign * normal[2] / length)


def _panel_uv(panel: Panel, square: tuple[float, float]) -> tuple[float, float]:
    across, up = squircle(square[0], square[1], panel.outline_n)
    t = 0.5 * (up + 1.0)
    half = 0.5 * (panel.u[1] - panel.u[0]) * _lerp(panel.taper[0], panel.taper[1], t)
    u = 0.5 * (panel.u[0] + panel.u[1]) + across * half + panel.lean * (t - 0.5)
    v = (_lerp(panel.v[0], panel.v[1], t) + panel.chevron * abs(across) + panel.skew * across
         + panel.arch * math.sqrt(max(0.0, 1.0 - across * across)))
    return u, v


def projected(profile: Profile1D, panel: Panel, row_spacing: float, column_spacing: float) -> Mesh:
    """A panel as a solid: inner surface `gap` off the chain along its normal, outer `thickness` further."""
    floor = widest(profile)
    span_v = abs(panel.v[1] - panel.v[0]) + abs(panel.arch) + abs(panel.chevron) + abs(panel.skew)
    rows = max(2, math.ceil(span_v / (0.5 * row_spacing))) + 1
    columns = max(2, math.ceil(abs(panel.u[1] - panel.u[0]) * max(panel.taper) / column_spacing)) + 1
    inner, outer = [], []
    for row in range(rows):
        for column in range(columns):
            a, b = 2.0 * column / (columns - 1) - 1.0, 2.0 * row / (rows - 1) - 1.0
            u, v = _panel_uv(panel, (a, b))
            base, normal = view_point(profile, panel.view, u, v, floor), _view_normal(profile, panel.view, u, v, floor)
            lift = panel.gap + panel.crown * (1.0 - a * a) * (1.0 - b * b)
            inner.append(tuple(p + n * lift for p, n in zip(base, normal)))  # type: ignore[arg-type]
            outer.append(tuple(p + n * (lift + panel.thickness) for p, n in zip(base, normal)))  # type: ignore[arg-type]
    return _outward(_slab(inner, outer, rows, columns))


def _outline(sides: int, rx: float, ry: float, cx: float, cy: float) -> list[tuple[float, float]]:
    """A rectangle (4 sides: exactly +-rx, +-ry) or an ellipse polygon, centred on (cx, cy)."""
    if sides == 4:
        return [(cx - rx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry)]
    return [(cx + rx * math.cos(2.0 * math.pi * k / sides), cy + ry * math.sin(2.0 * math.pi * k / sides))
            for k in range(sides)]


def stack(rows: Sequence[Sequence[float]]) -> Mesh:
    """Hardware as stacked prisms, each row [sides, rx, ry, cx, cy, z0, z1]: a bolt head on its
    washer, a grille's frame and slats. Local z is up off the surface it will sit on."""
    mesh = Mesh([], [])
    for sides, rx, ry, cx, cy, z0, z1 in rows:
        mesh = mesh + translate(prism(_outline(int(sides), rx, ry, cx, cy), z1 - z0), (0.0, 0.0, z0))
    return mesh


def tube(points: Sequence[Vec], radius: float, facets: int) -> Mesh:
    """A capped tube of `radius` swept through `points` (a piston body, a rod, a cable)."""
    rings = []
    for k, point in enumerate(points):
        ahead, behind = points[min(k + 1, len(points) - 1)], points[max(k - 1, 0)]
        axis = _unit((ahead[0] - behind[0], ahead[1] - behind[1], ahead[2] - behind[2]))
        side = _unit(_cross(axis, (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (1.0, 0.0, 0.0)))
        up = _cross(axis, side)
        rings.append([tuple(p + radius * (math.cos(a) * s + math.sin(a) * w) for p, s, w in zip(point, side, up))
                      for a in (2.0 * math.pi * i / facets for i in range(facets))])
    return loft(rings)  # type: ignore[arg-type]


def phalanx(length: float, half_width: float, half_thickness: float, n: float, facets: int,
            end_share: float, end_scale: float) -> Mesh:
    """A finger bone along -z from the origin: full size between rounded-down ends.

    `end_share` of the length at each end narrows to `end_scale` of the full section, so a
    row of bones reads as jointed, not as one tube. Thickness is along x, width along y."""
    full = (half_thickness, half_width, half_width, 0.0, 0.0, n)
    small = tuple(v * end_scale for v in full[:3]) + (0.0, 0.0, n)
    stations = [(0.0, small), (end_share, full), (1.0 - end_share, full), (1.0, small)]
    return loft([ring(section, -length * t, facets) for t, section in reversed(stations)])  # type: ignore[arg-type]


def knob(radius: float, facets: int, reach: float = 0.9) -> Mesh:
    """A ball at the origin (a finger's joint): rings of a sphere from -reach to +reach of its radius."""
    count = max(3, facets // 2)
    rings = []
    for k in range(count + 1):
        z = radius * reach * (2.0 * k / count - 1.0)
        r = math.sqrt(max(radius * radius - z * z, 0.0))
        rings.append(ring((r, r, r, 0.0, 0.0, 2.0), z, facets))
    return loft(rings)


def _slab(inner: list[Vec], outer: list[Vec], rows: int, columns: int) -> Mesh:
    """Two rows x columns grids joined round their border into one closed solid."""
    offset = len(inner)
    at = lambda r, c: r * columns + c  # noqa: E731
    faces: list[tuple[int, ...]] = []
    for r in range(rows - 1):
        for c in range(columns - 1):
            quad = (at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c))
            faces.append(tuple(offset + i for i in quad))
            faces.append(tuple(reversed(quad)))
    border = ([at(0, c) for c in range(columns)] + [at(r, columns - 1) for r in range(1, rows)]
              + [at(rows - 1, c) for c in reversed(range(columns - 1))] + [at(r, 0) for r in reversed(range(1, rows - 1))])
    for i, j in zip(border, border[1:] + border[:1]):
        faces.append((i, j, offset + j, offset + i))
    return Mesh(inner + outer, faces)


def frame(outer: Sequence[tuple[float, float]], inner: Sequence[tuple[float, float]], depth: float) -> Mesh:
    """An outline with a hole (equal point counts), extruded from z = 0 to z = depth."""
    count = len(outer)
    layers = [[(x, y, z) for x, y in outline] for z in (0.0, depth) for outline in (outer, inner)]
    vertices = [p for layer in layers for p in layer]
    o0, i0, o1, i1 = (k * count for k in range(4))
    faces: list[tuple[int, ...]] = []
    for k in range(count):
        j = (k + 1) % count
        faces += [(o0 + k, o0 + j, o1 + j, o1 + k), (i0 + j, i0 + k, i1 + k, i1 + j),
                  (o1 + k, o1 + j, i1 + j, i1 + k), (o0 + j, o0 + k, i0 + k, i0 + j)]
    return _outward(Mesh(vertices, faces))


def polygon(radius: float, sides: int, phase_deg: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(math.radians(phase_deg + 360.0 * k / sides)),
             radius * math.sin(math.radians(phase_deg + 360.0 * k / sides))) for k in range(sides)]


def prism(outline: Sequence[tuple[float, float]], depth: float) -> Mesh:
    return loft([[(x, y, z) for x, y in outline] for z in (0.0, depth)])


# --- decal ink: flat shapes in a decal's own plane (x right, y up, metres), z the ink's depth ---

def chamfered_rect(width: float, height: float, chamfer: float, at: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    """A rectangle's outline, counter-clockwise, with its corners cut by `chamfer` (always 8 points)."""
    w, h = 0.5 * width, 0.5 * height
    c = min(max(chamfer, 1e-6), 0.49 * min(width, height))
    x, y = at
    return [(x - w + c, y - h), (x + w - c, y - h), (x + w, y - h + c), (x + w, y + h - c),
            (x + w - c, y + h), (x - w + c, y + h), (x - w, y + h - c), (x - w, y - h + c)]


def ink(outline: Sequence[tuple[float, float]], z0: float, depth: float) -> Mesh:
    """A filled outline as a closed solid from z0 to z0 + depth."""
    return _outward(translate(prism(outline, depth), (0.0, 0.0, z0)))


def ink_frame(outer: Sequence[tuple[float, float]], inner: Sequence[tuple[float, float]], z0: float, depth: float) -> Mesh:
    return _outward(translate(frame(outer, inner, depth), (0.0, 0.0, z0)))


def hazard_stripes(width: float, height: float, count: int, angle_deg: float, at: tuple[float, float]) -> list[list[tuple[float, float]]]:
    """`count` slanted stripes filling a band, each as wide as the gap after it, all inside the band."""
    shear = height * math.tan(math.radians(angle_deg))
    pitch = (width - abs(shear)) / (count - 0.5)
    x0 = at[0] - 0.5 * width + max(0.0, -shear)
    y0, y1 = at[1] - 0.5 * height, at[1] + 0.5 * height
    return [[(x0 + k * pitch, y0), (x0 + k * pitch + 0.5 * pitch, y0),
             (x0 + k * pitch + 0.5 * pitch + shear, y1), (x0 + k * pitch + shear, y1)] for k in range(count)]


def chevrons(width: float, height: float, count: int, stroke: float, at: tuple[float, float], pointing: float) -> list[list[tuple[float, float]]]:
    """`count` chevrons side by side filling width x height, pointing right (+1) or left (-1), arms `stroke` thick."""
    pitch = width / count
    depth = pitch - stroke
    shapes = []
    for k in range(count):
        x = at[0] - 0.5 * width + k * pitch
        arm = [(0.0, 0.5 * height), (stroke, 0.5 * height), (depth, 0.0), (stroke, -0.5 * height), (0.0, -0.5 * height), (depth - stroke, 0.0)]
        local = [(px - 0.5 * depth, py) for px, py in arm]
        shapes.append([(x + 0.5 * pitch + pointing * px, at[1] + py) for px, py in local])
    return shapes   # ink() winds each outward, whichever way it points


def triangle(width: float, height: float, at: tuple[float, float]) -> list[tuple[float, float]]:
    """An upright triangle, counter-clockwise, `width` across its base."""
    return [(at[0] - 0.5 * width, at[1] - 0.5 * height), (at[0] + 0.5 * width, at[1] - 0.5 * height), (at[0], at[1] + 0.5 * height)]


def barcode(code: str, width: float, height: float, at: tuple[float, float]) -> list[list[tuple[float, float]]]:
    """Bars read from the code's characters (each one's bits as narrow or wide), spread over width."""
    widths = [2 if (ord(ch) >> bit) & 1 else 1 for ch in code for bit in range(4)]
    unit = width / (sum(widths) + len(widths) - 1)   # bars, with a one-unit gap between each two
    x, bars = at[0] - 0.5 * width, []
    for size in widths:
        bars.append(chamfered_rect(size * unit, height, 0.0, (x + 0.5 * size * unit, at[1])))
        x += (size + 1) * unit
    return bars


# --- transforms ----------------------------------------------------------------

Matrix = tuple[Vec, Vec, Vec]


def euler(rx_deg: float, ry_deg: float, rz_deg: float) -> Matrix:
    """Rotation matrix of XYZ Euler angles, as Blender applies them (Rz @ Ry @ Rx)."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(math.radians(a)), math.sin(math.radians(a)))
                                    for a in (rx_deg, ry_deg, rz_deg))
    return ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
            (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
            (-sy, cy * sx, cy * cx))


def compose(first: Matrix, second: Matrix) -> Matrix:
    """The rotation `second` then `first` (first @ second)."""
    columns = list(zip(*second))
    return tuple(tuple(sum(a * b for a, b in zip(row, column)) for column in columns) for row in first)  # type: ignore[return-value]


def apply(matrix: Matrix, point: Vec) -> Vec:
    return tuple(sum(m * p for m, p in zip(row, point)) for row in matrix)  # type: ignore[return-value]


def transform(mesh: Mesh, matrix: Matrix, offset: Vec = (0.0, 0.0, 0.0)) -> Mesh:
    return Mesh([translate_point(apply(matrix, p), offset) for p in mesh.vertices], mesh.faces)


def translate_point(point: Vec, offset: Vec) -> Vec:
    return (point[0] + offset[0], point[1] + offset[1], point[2] + offset[2])


def translate(mesh: Mesh, offset: Vec) -> Mesh:
    return Mesh([translate_point(p, offset) for p in mesh.vertices], mesh.faces)


def mirror_x(mesh: Mesh) -> Mesh:
    """The suit's other side: x negated, faces rewound so normals still point out."""
    return Mesh([(-x, y, z) for x, y, z in mesh.vertices], [tuple(reversed(f)) for f in mesh.faces])


def scale(mesh: Mesh, factor: float) -> Mesh:
    return Mesh([(x * factor, y * factor, z * factor) for x, y, z in mesh.vertices], mesh.faces)


# --- facts ----------------------------------------------------------------------

def signed_volume(mesh: Mesh) -> float:
    """Positive for a closed mesh wound with outward normals."""
    total = 0.0
    for face in mesh.faces:
        a = mesh.vertices[face[0]]
        for i in range(1, len(face) - 1):
            b, c = mesh.vertices[face[i]], mesh.vertices[face[i + 1]]
            total += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                      + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return total / 6.0


def open_edges(mesh: Mesh) -> int:
    """Directed edges without their opposite: 0 for a closed, consistently wound mesh."""
    edges = {(f[i], f[(i + 1) % len(f)]) for f in mesh.faces for i in range(len(f))}
    return sum(1 for a, b in edges if (b, a) not in edges)


def _outward(mesh: Mesh) -> Mesh:
    """Rewind every face if the solid came out inside-out."""
    return mesh if signed_volume(mesh) >= 0 else Mesh(mesh.vertices, [tuple(reversed(f)) for f in mesh.faces])


outward = _outward


# The inside test's three rays: fixed, unit length, off every axis and axis plane, none another's mirror
# across x = 0 (tests/test_geometry.py holds them to that).
INSIDE_RAYS = tuple(tuple(c / math.sqrt(sum(x * x for x in r)) for c in r)
                    for r in ((1.0, 0.0137, 0.0071), (-0.0113, 1.0, 0.0193), (0.0167, -0.0089, 1.0)))


class Caster:
    """Rays against one mesh's faces (fanned into triangles once, tested together: Moller-Trumbore)."""

    def __init__(self, mesh: Mesh) -> None:
        corners = [(face[0], face[i], face[i + 1]) for face in mesh.faces for i in range(1, len(face) - 1)]
        points = np.asarray(mesh.vertices, dtype=float)
        self.a, b, c = (points[[tri[k] for tri in corners]] for k in range(3))
        self.e1, self.e2 = b - self.a, c - self.a

    def inside(self, points: Sequence[Vec]) -> list[bool]:
        """Whether each point is inside the (closed) mesh: the odd-crossings vote of three skewed rays.
        A ray along an axis runs exactly along the edges of a loft's rings at a station height and counts
        a crossing twice; skewed rays meet an edge only by chance, and the vote outlasts one such chance."""
        return [sum(self._crossings(point, ray) % 2 for ray in INSIDE_RAYS) >= 2 for point in points]

    def _crossings(self, origin: Vec, direction: Vec) -> int:
        s = np.asarray(origin, dtype=float) - self.a
        d = np.asarray(direction, dtype=float)
        p = np.cross(d, self.e2)
        det = np.einsum("ij,ij->i", self.e1, p)
        live = np.abs(det) > 1e-15
        inv = np.where(live, 1.0 / np.where(live, det, 1.0), 0.0)
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, self.e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", self.e2, q) * inv
        return int(np.count_nonzero(live & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)))

    def first_hit(self, origin: Vec, direction: Vec) -> Optional[float]:
        """The distance to the nearest face along a ray (direction a unit vector), or None."""
        found = self.hit(origin, direction)
        return None if found is None else found[0]

    def hit(self, origin: Vec, direction: Vec) -> Optional[tuple[float, Vec]]:
        """The nearest face along a ray: its distance and its unit normal turned to face the ray, or None."""
        d = np.asarray(direction, dtype=float)
        p = np.cross(d, self.e2)
        det = np.einsum("ij,ij->i", self.e1, p)
        live = np.abs(det) > 1e-15
        inv = np.where(live, 1.0 / np.where(live, det, 1.0), 0.0)
        s = np.asarray(origin, dtype=float) - self.a
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, self.e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", self.e2, q) * inv
        ahead = live & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
        if not ahead.any():
            return None
        k = int(np.flatnonzero(ahead)[np.argmin(t[ahead])])
        normal = np.cross(self.e1[k], self.e2[k])
        normal = normal / np.linalg.norm(normal) * (-1.0 if normal @ d > 0 else 1.0)
        return float(t[k]), tuple(float(c) for c in normal)  # type: ignore[return-value]


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def bounds(mesh: Mesh) -> tuple[Vec, Vec]:
    xs, ys, zs = zip(*mesh.vertices)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
