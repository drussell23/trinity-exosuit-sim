"""
contour_extract.py -- polygon plate seeds traced off the reference line art (scripts/extract_plates.py).

A plate on a sheet is a region the ink closes. From a seed point (metres, in the view):

- region: the connected part of the sketch's silhouette, off the (sealed) ink, holding the seed, grown into
  the ink round it to the line's middle, its holes filled (detail drawn inside a plate is on the plate);
- trace: its outer boundary in order (Moore neighbour tracing, Jacob's stopping rule);
- simplify: Ramer-Douglas-Peucker to rdp_epsilon_mm, in metres;
- invert: each (u, z) of the view solved for the angle theta where the chain's live section (harmonics and
  all), offset out by the plate's rim, projects to u: bracketed on a scan of the visible arc, then brentq.
  Where the view grazes the surface past max_grazing_deg the point is held at that horizon and flagged:
  a contour that wraps out of one view wants another (the side) to finish it.

A region on the suit's left is mirrored onto its right first: polygon plates are written once, on the right
(or centre), and mirrored.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.optimize import brentq
from scipy.spatial import cKDTree

import design
import dome_chart as dc
import geometry as g
import ortho
import polygon_plate as pp

FULL_TURN = 360.0   # no span limit while tracing: the plate builder enforces max_span_deg
DIRS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))   # clockwise from north (row, col)


class ExtractError(ValueError):
    """No region at the seed, or a region the tracer cannot follow."""


def region(lines: np.ndarray, silhouette: np.ndarray, seed: tuple[int, int], spec: Mapping[str, Any]) -> np.ndarray:
    """The ink-closed region holding the seed pixel, grown grow_px into the ink round it."""
    free = silhouette & ~ndimage.binary_dilation(lines, iterations=spec["seal_px"])
    labels, _ = ndimage.label(free)
    if not free[seed]:
        raise ExtractError(f"the seed {seed} is on a line or outside the suit")
    found = labels == labels[seed]
    if found.sum() < spec["min_region_px"]:
        raise ExtractError(f"the region at {seed} has {int(found.sum())} px (< {spec['min_region_px']}): a gap in the ink?")
    grown = ndimage.binary_dilation(found, iterations=spec["seal_px"] + spec["grow_px"])
    return well_composed(ndimage.binary_fill_holes(grown))   # a grille or slot drawn inside a plate is on the plate, not a hole in it


def on_chain(mask: np.ndarray, frame: ortho.Frame, span: tuple[float, float], outline: "_Outline | None" = None) -> np.ndarray:
    """The region's rows lying wholly within the chain's span of heights, pixel edges and all (a traced edge runs
    along a pixel's border): a plate lies on its chain's surface, and below its first station (the helmet's at
    the chin joint, where the head bone starts) there is none to lie on. Past an end the region keeps only what
    lies on the suit's outline (`outline`, the region passable) beyond that end, its way out leading on past it:
    there the plate is seen past its body's end, its shell over a dome's closing top held on the horizon (not
    past the chin, where a pixel near the jaw's outline leaves sideways)."""
    heights, half = frame.height_of_rows(), 0.5 / frame.px_per_m
    kept = mask & ((heights - half >= span[0]) & (heights + half <= span[1]))[:, None]
    if outline is None:
        return kept
    rows, cols = np.nonzero(mask & ~kept)
    out_row = outline.nearest[0][rows, cols]
    onward = np.where(heights[rows] > 0.5 * (span[0] + span[1]), out_row < rows, out_row > rows)
    on = outline.on(rows, cols, mask) & onward
    kept[rows[on], cols[on]] = True
    return well_composed(largest(kept))


def symmetric(mask: np.ndarray, frame: ortho.Frame) -> np.ndarray:
    """A centre plate's region seen head on (front or back) as the suit is, symmetric about its centre line:
    the mask and its mirror about frame.centre_col averaged (mean signed distance). Refined against the drawn
    region as it is, a trace settled leaning 2 mm (the crown's back half) where the pixels were even to 0.5 px."""
    width = mask.shape[1]
    cols = 2.0 * frame.centre_col - 1.0 - np.arange(width)          # each column's mirror image
    source = np.clip(np.rint(cols).astype(int), 0, width - 1)
    if not np.allclose(cols, np.rint(cols)):
        raise ExtractError("the sheet's centre line is on neither a pixel's edge nor its middle: its mirror is no pixel")
    distance = signed(mask)
    return well_composed(largest(distance + distance[:, source] < 0.0))


def well_composed(mask: np.ndarray) -> np.ndarray:
    """The mask with every diagonal-only touch filled (two pixels meeting at a corner, their two shared
    neighbours empty, get one of those filled) until none is left: a 4-connected region whose boundary trace
    never pinches through a single corner into a figure eight."""
    out = mask.astype(bool).copy()
    while True:
        a, b, c, d = out[:-1, :-1], out[:-1, 1:], out[1:, :-1], out[1:, 1:]
        falling, rising = a & d & ~b & ~c, b & c & ~a & ~d
        if not (falling.any() or rising.any()):
            return out
        out[:-1, 1:] |= falling          # the top-right neighbour joins a top-left / bottom-right pair
        out[:-1, :-1] |= rising          # the top-left neighbour joins a top-right / bottom-left pair


def _step(mask: np.ndarray, here: tuple[int, int], back: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """Moore: clockwise round `here` from the background cell `back` to the next region cell."""
    start = DIRS.index((back[0] - here[0], back[1] - here[1]))
    previous = back
    for k in range(1, 9):
        d = DIRS[(start + k) % 8]
        cell = (here[0] + d[0], here[1] + d[1])
        if mask[cell]:
            return cell, previous
        previous = cell
    return here, back   # a single pixel


def trace(mask: np.ndarray) -> np.ndarray:
    """The region's outer boundary pixels (row, col), in order round it."""
    padded = np.pad(mask.astype(bool), 1)
    start = tuple(int(v) for v in np.argwhere(padded)[0])   # topmost, then leftmost: its west is background
    first_back = (start[0], start[1] - 1)
    here, back, loop = start, first_back, []
    for _ in range(8 * padded.size):
        loop.append(here)
        here, back = _step(padded, here, back)
        if here == start and back == first_back:
            return np.array(loop) - 1
    raise ExtractError("the boundary trace did not close")


def rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker on an open polyline (iterative: no recursion limit): which points it keeps."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        span = points[b] - points[a]
        rel = points[a + 1:b] - points[a]
        d = np.abs(span[0] * rel[:, 1] - span[1] * rel[:, 0]) / max(float(np.hypot(*span)), 1e-12)
        k = int(np.argmax(d))
        if d[k] > epsilon:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


def _rdp_loop(loop: np.ndarray, epsilon: float) -> np.ndarray:
    """RDP on a closed loop, cut at its first point and the point farthest from it: the kept indices in order."""
    far = int(np.argmax(np.hypot(*(loop - loop[0]).T)))
    first = np.nonzero(rdp(loop[:far + 1], epsilon))[0]
    second = (np.nonzero(rdp(np.vstack([loop[far:], loop[:1]]), epsilon))[0] + far) % len(loop)
    return np.concatenate([first[:-1], second[:-1]])


def _worst_between(loop: np.ndarray, kept: np.ndarray, edge: int) -> int | None:
    """The point of `loop` farthest from the kept chord `edge` among those it skips, or None (it skips none)."""
    a, b = int(kept[edge]), int(kept[(edge + 1) % len(kept)])
    skipped = np.arange(a + 1, b if b > a else b + len(loop)) % len(loop)
    if not len(skipped):
        return None
    span = loop[b] - loop[a]
    rel = loop[skipped] - loop[a]
    off = np.abs(span[0] * rel[:, 1] - span[1] * rel[:, 0]) / max(float(np.hypot(*span)), 1e-12)
    return int(skipped[int(np.argmax(off))])


def rdp_loop(loop: np.ndarray, epsilon: float) -> np.ndarray:
    """RDP on a closed loop, topology kept: while two kept chords cross (a thin hook's arm collapsed across the
    other), each is split at the point it skips that lies farthest from it. A loop that crosses itself before
    simplifying is left so (polygon_plate.check_simple refuses it)."""
    kept = _rdp_loop(loop, epsilon)
    while (found := pp.crossing(loop[kept])) is not None:
        added = {k for edge in found if (k := _worst_between(loop, kept, edge)) is not None}
        if not added:
            break
        kept = np.array(sorted(set(kept.tolist()) | added))
    return kept


def resampled(loop: np.ndarray, step: float) -> np.ndarray:
    """A closed loop's points every `step` of its length (at least eight)."""
    ring = np.vstack([loop, loop[:1]])
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))])
    at = np.linspace(0.0, along[-1], max(8, int(along[-1] / step)), endpoint=False)
    return np.column_stack([np.interp(at, along, ring[:, 0]), np.interp(at, along, ring[:, 1])])


def outset(loop: np.ndarray, distance: float) -> np.ndarray:
    """A closed loop moved `distance` outward along its normals (central differences): traced boundary
    pixel centres lie half a pixel inside the region's edge."""
    tangent = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]
    area = 0.5 * float(np.dot(loop[:, 0], np.roll(loop[:, 1], -1)) - np.dot(np.roll(loop[:, 0], -1), loop[:, 1]))
    return loop + normal * distance * (1.0 if area > 0 else -1.0)


def to_metres(pixels: np.ndarray, frame: ortho.Frame) -> np.ndarray:
    """(row, col) pixel centres to (u, z) metres in the view."""
    u = (pixels[:, 1] + 0.5 - frame.centre_col) / frame.px_per_m
    return np.column_stack([u, (frame.floor_row - pixels[:, 0] - 0.5) / frame.px_per_m])


@dataclass(frozen=True)
class Surface:
    """A chain's live outline seen by one camera: u of the point at angle theta, offset out by `offset`."""
    profile: g.Profile1D
    matrix: g.Matrix
    origin: tuple[float, float, float]
    right: np.ndarray       # the camera's u direction (suit frame)
    away: np.ndarray        # its depth direction

    def point(self, theta: float, z: float, offset: float) -> tuple[float, float]:
        """(u, cosine of the view's angle to the surface normal) at theta, height z."""
        section = self.profile(z)
        (px, py), (nx, ny) = g.section_point(section, theta), g.outward_normal(section, theta)
        world = np.add(g.apply(self.matrix, (px + nx * offset, py + ny * offset, z)), self.origin)
        normal = np.array(g.apply(self.matrix, (nx, ny, 0.0)))
        return float(world @ self.right), float(-(normal @ self.away))

    def on_outline(self, targets: np.ndarray) -> np.ndarray:
        """No point is held for lying on the suit's outline (round a chain, invert holds past-horizon points)."""
        return np.zeros(len(targets), bool)

    def solve(self, targets: np.ndarray, offset: float, spec: Mapping[str, Any]) -> tuple[list[list[float]], int]:
        """Every (u, z) target inverted: the contour [[theta, z], ...] and how many points grazed."""
        solved = [invert(self, float(u), float(z), offset, spec) for u, z in targets]
        return [[t, float(z)] for (t, _), (_, z) in zip(solved, targets)], sum(1 for _, flag in solved if flag)

    def flat(self, found: list[list[float]]) -> np.ndarray:
        """The contour in its own chart, where its edges are straight."""
        return pp.chart(self.profile, found, FULL_TURN).flat(found)

    def covers(self, chart: pp.AnyChart, flat: np.ndarray, found: list[list[float]]) -> np.ndarray:
        """Which chart points this view's contour holds."""
        return pp.inside(flat, chart.flat(found))

    def shared_chart(self, contours: Sequence[list[list[float]]]) -> pp.AnyChart:
        """The chart several views' contours of one plate are fused in: round the chain, over all of them."""
        return pp.chart(self.profile, [p for c in contours for p in c], FULL_TURN)

    def cosines(self, chart: pp.AnyChart, flat: np.ndarray) -> np.ndarray:
        """How head on this view sees the body under each chart point (cosine to its normal)."""
        return np.array([self.point(float(t), float(z), 0.0)[1] for t, z in zip(chart.angles(flat), flat[:, 1])])


def surface(chain: Any, camera: str, mirrored: bool) -> Surface:
    """The chain seen by a camera; mirrored: the camera turned across x = 0, so a region on the suit's left
    is solved on its right (where polygon plates are written)."""
    right, away = (np.array(v, float) for v in ortho.CAMERAS[camera])
    flip = np.array([-1.0, 1.0, 1.0]) if mirrored else np.ones(3)
    return Surface(chain.profile, chain.matrix, tuple(chain.origin), right * flip, away * flip)  # type: ignore[arg-type]


def edge_samples(mask: np.ndarray, frame: ortho.Frame, spec: Mapping[str, Any]) -> np.ndarray:
    """The region's traced edge, on the line's middle, every trace_step_mm (u, z metres in the view)."""
    return resampled(outset(to_metres(trace(mask), frame), 0.5 / frame.px_per_m), spec["trace_step_mm"] / 1000.0)


@dataclass(frozen=True)
class DomeView:
    """A chain seen by one camera, a region laid on a tangent chart (dome_chart) instead of round it: each view
    point cast along the camera onto the chain's surface, then moved so that the surface offset out by the plate's
    rim is what projects there (dome_offset_passes rounds), and read in the chart as (u, v) metres."""
    chart: dc.TangentChart | dc.RingChart
    profile: g.Profile1D
    matrix: g.Matrix
    origin: tuple[float, float, float]
    right: np.ndarray
    away: np.ndarray
    on_outline: Callable[[np.ndarray], np.ndarray] = lambda targets: np.zeros(len(targets), bool)  # noqa: E731

    def _rays(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rotation, reach = np.array(self.matrix), self.chart.tuning.reach
        world = np.outer(targets[:, 0], self.right) + np.outer(targets[:, 1], (0.0, 0.0, 1.0)) - self.away * reach * 0.5
        return (world - self.origin) @ rotation, rotation.T @ self.away

    def _cast(self, targets: np.ndarray, outline: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Each (u, z) of the view cast along the camera onto the chain (its own frame), and which are held at the
        horizon: a miss, and any `outline` point, is held at the chain's horizon on the line from the middle of the
        points that hit through it (out past it while it still hits, then bisect halvings)."""
        tuning = self.chart.tuning
        found, hit = self.chart.surface.hits(*self._rays(targets), tuning)
        if not hit.any():
            raise ExtractError("the region lies wholly off the chain its tangent chart is on")
        held = ~hit if outline is None else ~hit | outline
        middle, far = targets[hit].mean(axis=0), targets[held]
        low, high = np.zeros(len(far)), np.ones(len(far))
        for _ in range(tuning.bisect):
            landed = self.chart.surface.hits(*self._rays(middle + high[:, None] * (far - middle)), tuning)[1]
            if not landed.any():
                break
            low, high = np.where(landed, high, low), np.where(landed, 2.0 * high, high)
        for _ in range(tuning.bisect):
            half = 0.5 * (low + high)
            landed = self.chart.surface.hits(*self._rays(middle + half[:, None] * (far - middle)), tuning)[1]
            low, high = np.where(landed, half, low), np.where(landed, high, half)
        found[held] = self.chart.surface.hits(*self._rays(middle + low[:, None] * (far - middle)), tuning)[0]
        return found, held

    def _laid(self, body: np.ndarray) -> np.ndarray:
        return self.chart.laid(body)

    def solve(self, targets: np.ndarray, offset: float, spec: Mapping[str, Any]) -> tuple[list[list[float]], int]:
        """Every (u, z) target on the chart: the contour [[u, v], ...] and how many points grazed. A point past the
        chain's horizon, or on the suit's outline (on_outline), is held where the first cast put it, on the horizon:
        there the rim's offset lies along the
        normal, square to the camera, so stepping the aim in by it (as for every other point) would drag it down
        the far side of the curve (20 degrees off the top of a 10 cm dome for a 6 mm rim)."""
        aimed, horizon, outline = targets, None, self.on_outline(targets)
        for _ in range(spec["dome_offset_passes"]):
            body, missed = self._cast(aimed, outline if horizon is None else None)
            if horizon is None:
                horizon, held = missed, body
            body = np.where(horizon[:, None], held, body)
            flat = self._laid(body)
            normal = self.chart.body(self.profile, flat)[1] @ np.array(self.matrix).T
            aimed = targets - offset * np.column_stack([normal @ self.right, normal[:, 2]])
        missed = horizon
        grazing = -(normal @ self.away) < math.cos(math.radians(spec["max_grazing_deg"]))
        return flat.tolist(), int((grazing | missed).sum())

    def flat(self, found: list[list[float]]) -> np.ndarray:
        return np.asarray(found, float)

    def rounded(self, found: list[list[float]]) -> list[list[float]]:
        return [[round(u, 4), round(v, 4)] for u, v in found]

    def covers(self, chart: pp.AnyChart, flat: np.ndarray, found: list[list[float]]) -> np.ndarray:
        """Which chart points this view's contour holds."""
        return pp.inside(flat, chart.flat(found))

    def shared_chart(self, contours: Sequence[list[list[float]]]) -> pp.AnyChart:
        return self.chart

    def cosines(self, chart: pp.AnyChart, flat: np.ndarray) -> np.ndarray:
        return chart.facing(flat, -(np.array(self.matrix).T @ self.away))


@dataclass(frozen=True)
class Symmetric:
    """A side view of a centre plate on a chart symmetric about the centre plane (u -> -u is x -> -x): the side
    sees one flank, the plate's other is its mirror, so the view holds and faces both."""
    view: DomeView

    def __post_init__(self) -> None:
        chart, tolerance = self.view.chart, self.view.chart.tuning.table_step
        if not chart.symmetric(tolerance):
            raise ExtractError("a centre plate's side view needs a chart on the centre plane (towards straight ahead or behind)")

    def shared_chart(self, contours: Sequence[list[list[float]]]) -> pp.AnyChart:
        return self.view.chart

    def covers(self, chart: pp.AnyChart, flat: np.ndarray, found: list[list[float]]) -> np.ndarray:
        return self.view.covers(chart, flat, found) | self.view.covers(chart, flat * (-1.0, 1.0), found)

    def cosines(self, chart: pp.AnyChart, flat: np.ndarray) -> np.ndarray:
        return np.maximum(self.view.cosines(chart, flat), self.view.cosines(chart, flat * (-1.0, 1.0)))


class _Outline:
    """A view's outline: each pixel's straight path to its nearest pixel outside the suit's silhouette, and
    whether nothing but ink lies on it within stroke_px (the pixel sits on or under the outline's stroke)."""

    def __init__(self, sheet: tuple[np.ndarray, np.ndarray], stroke_px: float) -> None:
        silhouette, ink = (np.asarray(a, bool) for a in sheet)
        outside, nearest = ndimage.distance_transform_edt(np.pad(silhouette, 1), return_indices=True)
        self.outside, self.nearest = outside[1:-1, 1:-1], nearest[:, 1:-1, 1:-1] - 1
        self.passable, self.stroke_px = ink | ~silhouette, stroke_px
        self.steps = np.linspace(0.0, 1.0, int(math.ceil(stroke_px)) * 2 + 2)

    def paths(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pixels (rows, cols; one row per pixel given) on each one's path out of the silhouette."""
        shape = self.outside.shape
        ends = self.nearest[0][rows, cols], self.nearest[1][rows, cols]
        path_r = np.clip(np.rint(rows[:, None] + self.steps * (ends[0] - rows)[:, None]).astype(int), 0, shape[0] - 1)
        path_c = np.clip(np.rint(cols[:, None] + self.steps * (ends[1] - cols)[:, None]).astype(int), 0, shape[1] - 1)
        return path_r, path_c

    def on(self, rows: np.ndarray, cols: np.ndarray, through: np.ndarray | None = None) -> np.ndarray:
        """Whether each pixel lies on the outline; `through`, pixels (a region) its path may cross as ink."""
        path_r, path_c = self.paths(rows, cols)
        passable = self.passable if through is None else self.passable | through
        return (self.outside[rows, cols] <= self.stroke_px) & passable[path_r, path_c].all(axis=1)


def outline(sheet: tuple[np.ndarray, np.ndarray], stroke_px: float) -> "_Outline":
    """The sheet's outline: _Outline.on says which pixels (rows, cols[, through]) lie on it."""
    return _Outline(sheet, stroke_px)


def outline_test(sheet: tuple[np.ndarray, np.ndarray], frame: ortho.Frame, stroke_px: float) -> Callable[[np.ndarray], np.ndarray]:
    """Which view points (u, z metres) lie on the suit's outline: nothing but ink between them and the nearest
    pixel outside the silhouette, at most stroke_px away. The outline's stroke is drawn thicker in places (over
    a helmet's crown); a fixed distance held some points of one edge on the horizon and left their neighbours."""
    outline = _Outline(sheet, stroke_px)
    return lambda points: outline.on(*_pixels(points, frame, outline.outside.shape))


def dome_view(chain: Any, camera: str, mirrored: bool, mask: np.ndarray, frame: ortho.Frame, joint: str,
              spec: Mapping[str, Any], tuning: dc.DomeTuning,
              shared: tuple[dc.TangentChart | dc.RingChart, dict[str, Any]] | None = None, centre: bool = False,
              form: tuple[str, float | None] = ("plane", None),
              sheet: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[DomeView, dict[str, Any]]:
    """The region's DomeView, its chart touching the chain toward the region's middle (as seen from the axis at
    the joint's height, to dome_towards_step_deg; a `centre` plate's straight ahead or behind, so its chart is
    symmetric about the centre plane as the plate is; `form` its (shape, ring axis_deg), dome_chart.Tangent), and that tangent
    as a plate spec writes it (its points on the outline of `sheet`, (silhouette, ink), held on the horizon); with `shared`
    (a plate's second view), that chart and tangent instead, so both views' contours lie in one chart."""
    right, away = (np.array(v, float) for v in ortho.CAMERAS[camera])
    flip = np.array([-1.0, 1.0, 1.0]) if mirrored else np.ones(3)
    probe = dc.TangentChart(dc.Surface(chain.profile, tuning.table_step), tuning)
    rough = DomeView(probe, chain.profile, chain.matrix, tuple(chain.origin), right * flip, away * flip)
    if sheet is not None:
        rough = dataclasses.replace(rough, on_outline=outline_test(sheet, frame, spec["dome_outline_stroke_px"]))
    if shared is not None:
        return dataclasses.replace(rough, chart=shared[0]), shared[1]
    middle = rough._cast(edge_samples(mask, frame, spec))[0].mean(axis=0)
    section, z = chain.profile(chain.joint(joint)), chain.joint(joint)
    d = middle - np.array([section[3], section[4], z])
    step = spec["dome_towards_step_deg"]
    azimuth = math.degrees(math.atan2(-d[0], -d[1]))
    azimuth = (0.0 if abs(azimuth) < 90.0 else 180.0) if centre else round(azimuth / step) * step
    towards = [azimuth, round(math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))) / step) * step]
    chart = dc.tangent_chart(chain.profile, dc.Tangent(z, (towards[0], towards[1]), *form), tuning)
    written = {"from": joint, "towards": towards, "shape": form[0]}
    return dataclasses.replace(rough, chart=chart), written if form[1] is None else {**written, "axis_deg": form[1]}


def invert(at: Surface, u: float, z: float, offset: float, spec: Mapping[str, Any]) -> tuple[float, bool]:
    """The theta whose offset outline point projects to u at height z, on the arc the camera sees within
    max_grazing_deg; past that horizon, the nearer horizon point and True."""
    limit = np.cos(np.radians(spec["max_grazing_deg"]))
    thetas = np.arange(-180.0, 180.0, spec["theta_step_deg"])
    seen = [(t, uu) for t, (uu, c) in ((t, at.point(float(t), z, offset)) for t in thetas) if c >= limit]
    if not seen:
        raise ExtractError(f"the camera sees none of the chain at z {z:.3f}")
    closed = seen + [(seen[0][0] + 360.0, seen[0][1])]   # the scan is a circle: 179 and -180 are neighbours too
    for (t0, u0), (t1, u1) in zip(closed, closed[1:]):
        if t1 - t0 <= spec["theta_step_deg"] * 1.5 and (u0 - u) * (u1 - u) <= 0:
            if u0 == u:
                return float(t0), False
            found = brentq(lambda t: at.point(t, z, offset)[0] - u, t0, t1, xtol=1e-6)
            return float((found + 180.0) % 360.0 - 180.0), False
    nearest = min(seen, key=lambda item: abs(item[1] - u))
    return float(nearest[0]), True


def signed(mask: np.ndarray) -> np.ndarray:
    """Pixels from a mask's edge: positive outside it, negative inside."""
    return ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)


def outward(loop: np.ndarray) -> np.ndarray:
    """Unit normals out of a closed loop in (u, z), at its vertices."""
    tangent = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]
    area = float(np.dot(loop[:, 0], np.roll(loop[:, 1], -1)) - np.dot(np.roll(loop[:, 0], -1), loop[:, 1]))
    return normal if area > 0 else -normal


def _pixels(points: np.ndarray, frame: ortho.Frame, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The pixel (row, column) each view point (u, z metres) falls in."""
    rows = np.clip(np.round(frame.floor_row - points[:, 1] * frame.px_per_m - 0.5).astype(int), 0, shape[0] - 1)
    cols = np.clip(np.round(frame.centre_col + points[:, 0] * frame.px_per_m - 0.5).astype(int), 0, shape[1] - 1)
    return rows, cols


def _at(field: np.ndarray, points: np.ndarray, frame: ortho.Frame) -> np.ndarray:
    return field[_pixels(points, frame, field.shape)]


def hats(count: int, kept: np.ndarray) -> np.ndarray:
    """(samples x vertices): each sample of a closed loop as the linear blend of the two kept vertices either
    side of it (by index along the loop), the weights a polyline through those vertices moves it with."""
    weights = np.zeros((count, len(kept)))
    for a, (i, j) in enumerate(zip(kept, np.roll(kept, -1))):
        span = int((j - i) % count) or count
        steps = np.arange(span)
        weights[(i + steps) % count, a] += 1.0 - steps / span
        weights[(i + steps) % count, (a + 1) % len(kept)] += steps / span
    return weights


def _drawable(draw: Callable[[list[list[float]]], np.ndarray], found: list[list[float]]) -> np.ndarray | None:
    """The contour's plate drawn, or None when it cannot be built (it crosses itself, folds, ...)."""
    try:
        return draw(found)
    except (pp.PlateError, design.DesignError):
        return None


def _backtracked(at: Surface, targets: np.ndarray, move: np.ndarray, offset: float, spec: Mapping[str, Any],
                 draw: Callable[[list[list[float]]], np.ndarray], score: Callable[[np.ndarray], tuple],
                 worst: tuple) -> tuple | None:
    """A refinement step, halved up to refine_backtracks times until its plate builds (a full step can push
    two vertices of a rounded corner across each other) and its edges score better than `worst` (edge_score:
    what the round trip gate measures): (targets, contour, grazed, picture, its score), or None. Refining
    only ever improves what the gate judges."""
    for halving in range(spec["refine_backtracks"] + 1):
        moved = targets + move * 0.5 ** halving
        found, grazed = at.solve(moved, offset, spec)
        picture = _drawable(draw, found)
        if picture is not None and (scored := score(picture)) < worst:
            return moved, found, grazed, picture, scored
    return None


def contour(mask: np.ndarray, frame: ortho.Frame, at: Surface, offset: float, spec: Mapping[str, Any],
            draw: Callable[[list[list[float]]], np.ndarray] | None = None) -> dict[str, Any]:
    """The region as a polygon plate contour [[theta deg, z m], ...] on its chain (a mirrored Surface puts a
    left-side region on the right), and how many points grazed. The traced edge is sampled every
    trace_step_mm, every sample inverted, and simplified (RDP) in the plate's own chart, where its edges
    are straight lines (one simplified in the view would bow between vertices where theta turns fast).
    With `draw` (a contour to its plate's mask in this view), refined up to refine_passes times against the
    drawn plate: how far its edge misses the region's is read at every sample, and each vertex's target
    moved along its normal by the least-squares fit of those misses through the polyline's own weights,
    a step kept only when it brings the edges nearer (see _backtracked). Read at the vertices alone, a corner the
    plate's thickness rounds is chased round and round, and an edge that bows between its vertices is
    never seen."""
    samples = edge_samples(mask, frame, spec)
    everything, _ = at.solve(samples, offset, spec)
    kept = rdp_loop(at.flat(everything), spec["rdp_epsilon_mm"] / 1000.0)   # the plate's own chart: its edges are straight there
    targets, normals, weights = samples[kept], outward(samples[kept]), hats(len(samples), kept)
    found, grazed = at.solve(targets, offset, spec)
    picture = _drawable(draw, found) if draw is not None else None
    score = lambda drawn_: edge_score(drawn_, mask, spec["round_trip"])  # noqa: E731
    scored = score(picture) if picture is not None else (0.0, 0.0)
    held = at.on_outline(targets)      # on the suit's outline: the horizon places them, refining never moves them
    for _ in range(spec["refine_passes"] if picture is not None else 0):
        missed = _at(signed(picture), samples, frame) / frame.px_per_m
        shift = np.where(held, 0.0, np.linalg.lstsq(weights, missed, rcond=None)[0])
        step = _backtracked(at, targets, normals * shift[:, None], offset, spec, draw, score, scored)  # type: ignore[arg-type]
        if step is None:
            break
        targets, found, grazed, picture, scored = step
    return {"contour": at.rounded(found) if isinstance(at, DomeView) else [[round(t, 2), round(z, 4)] for t, z in found],
            "grazed": grazed, "points": len(kept)}


@dataclass(frozen=True)
class ChartGrid:
    """Cells every fuse_step_mm over a box of a chart: their centres (flat) and the box's corner."""
    chart: pp.AnyChart
    low: np.ndarray
    step: float
    shape: tuple[int, int]
    flat: np.ndarray

    def contour(self, mask: np.ndarray, spec: Mapping[str, Any]) -> list[list[float]]:
        """A mask of these cells traced and back in the chart's own coordinates, simplified only of the grid's own
        staircase (one cell): the views' contours it was rasterised from are already simplified and refined, and
        simplifying them again (rdp_epsilon_mm) cuts every convex corner in a second time, with no refining after."""
        loop = outset(trace(mask).astype(float), 0.5)            # (row, col) where the cells end
        flat = np.column_stack([self.low[0] + (loop[:, 1] + 0.5) * self.step, self.low[1] + (loop[:, 0] + 0.5) * self.step])
        kept = flat[rdp_loop(flat, self.step)]
        return [[round(a, self.chart.decimals[0]), round(b, self.chart.decimals[1])] for a, b in self.chart.contour(kept)]


def chart_grid(ch: pp.AnyChart, contours: Sequence[list[list[float]]], spec: Mapping[str, Any],
               margin: float = 0.0, centre: bool = False) -> ChartGrid:
    """The cells over the contours' box in their shared chart, widened by two cells and `margin` (m); for a
    `centre` plate's dome chart (symmetric about u = 0) its columns mirror each other about u = 0."""
    every, step = np.vstack([ch.flat(c) for c in contours]), spec["fuse_step_mm"] / 1000.0
    low = every.min(axis=0) - 2 * step - margin
    cols, rows = np.ceil((every.max(axis=0) + 2 * step + margin - low) / step).astype(int)
    if centre:
        half = int(np.ceil((np.abs(every[:, 0]).max() + 2 * step + margin) / step))
        low[0], cols = -half * step, 2 * half
    u, v = np.meshgrid(low[0] + (np.arange(cols) + 0.5) * step, low[1] + (np.arange(rows) + 0.5) * step)
    return ChartGrid(ch, low, step, (int(rows), int(cols)), np.column_stack([u.ravel(), v.ravel()]))


def cosines(grid: ChartGrid, views: Sequence[Surface | DomeView | Symmetric]) -> np.ndarray:
    """Per view, per cell, how head on it sees the body there (cosine to its normal, the rim's offset aside)."""
    return np.array([at.cosines(grid.chart, grid.flat).reshape(grid.shape) for at in views])


def facing(grid: ChartGrid, views: Sequence[Surface | DomeView | Symmetric]) -> np.ndarray:
    """For every cell, the view that sees the body there most nearly head on: the one whose trace speaks for it."""
    return np.argmax(cosines(grid, views), axis=0)


def _bracketed(plate: np.ndarray, unseen: np.ndarray) -> np.ndarray:
    """The runs of unseen cells down each column (axis 0) with a plate cell at both ends."""
    runs, _ = ndimage.label(unseen, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]))
    out = np.zeros_like(plate)
    for k, box in enumerate(ndimage.find_objects(runs), start=1):
        if box is None:
            continue
        col, above, below = box[1].start, box[0].start - 1, box[0].stop
        if above >= 0 and below < plate.shape[0] and plate[above, col] and plate[below, col]:
            out[box] |= runs[box] == k
    return out


def bridged(plate: np.ndarray, unseen: np.ndarray) -> np.ndarray:
    """The plate's cells, with the cells no view sees but edge on (`unseen`: a dome's cap between a front and a back
    view, each tracing up to its own horizon) filled where they lie between them: a run of them along either chart
    axis closed by plate cells at both ends. Never past the plate's own ends (a convex hull filled a curved band's
    hollow side, growing a tip over the cap)."""
    if not (plate.any() and unseen.any()):
        return plate
    return plate | _bracketed(plate, unseen) | _bracketed(plate.T, unseen.T).T


def fused(contours: Sequence[list[list[float]]], views: Sequence[Surface], profile: g.Profile1D,
          spec: Mapping[str, Any], centre: bool = False) -> list[list[float]]:
    """One plate traced in two views (a flank the side sees head on, wrapping round to where the back does):
    in their shared chart each cell is the plate's where the view that sees it most head on (facing) traced
    it. A view seeing the surface edge on puts its edge where a pixel is many millimetres: a union let the
    oblique view's edge stand (the side's lat plate reached theta 93 where the back saw 104). A `centre` plate
    (on a dome chart, across the centre plane) is the suit's own symmetry: the cells and their mirror image
    averaged (mean signed distance), as each view's trace leans its own way (the crown's back half 1 mm)."""
    grid = chart_grid(views[0].shared_chart(contours), contours, spec, centre=centre)
    seen = cosines(grid, views)
    owner, unseen = np.argmax(seen, axis=0), seen.max(axis=0) < math.cos(math.radians(spec["max_grazing_deg"]))
    inside = [at.covers(grid.chart, grid.flat, c).reshape(grid.shape) for at, c in zip(views, contours)]
    plate = bridged(np.any([inside[k] & (owner == k) for k in range(len(contours))], axis=0), unseen)
    if centre:
        plate = well_composed(largest(signed(plate) + signed(plate[:, ::-1]) < 0.0))
    return grid.contour(plate, spec)


def zones(contours: Sequence[list[list[float]]], views: Sequence[Surface], profile: g.Profile1D,
          spec: Mapping[str, Any]) -> list[list[list[float]] | None]:
    """Per view, the part of the plate's box (widened by zone_margin_mm) it sees most head on, and within
    max_grazing_deg (what every view sees only edge on no view can judge), as a contour to build and draw: the round
    trip in that view is held only there (None: the plate has nothing there)."""
    grid = chart_grid(views[0].shared_chart(contours), contours, spec, spec["zone_margin_mm"] / 1000.0)
    seen = cosines(grid, views)
    judged = [(np.argmax(seen, axis=0) == k) & (seen[k] >= math.cos(math.radians(spec["max_grazing_deg"]))) for k in range(len(views))]
    return [grid.contour(largest(zone), spec) if zone.any() else None for zone in judged]


def _distance(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Each point's distance to a closed loop's nearest edge."""
    a, b = loop, np.roll(loop, -1, axis=0)
    ab = b - a
    t = np.clip(((points[:, None, :] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0.0, 1.0)
    return np.linalg.norm(points[:, None, :] - (a + t[..., None] * ab), axis=-1).min(axis=1)


def footprints(specs: Sequence[Mapping[str, Any]], chain: Any, geometry: Mapping[str, Any],
               seam: float) -> Callable[[np.ndarray], np.ndarray]:
    """Which body points (the chain's frame) lie under any of these polygon plates or within `seam` of one, each
    read in its own chart: only a dome-charted plate (tangent) lays a body point back on its chart."""
    built = []
    for spec in specs:
        plate = design.polygon_plate(spec, {}, geometry, chain)
        chart = pp.plate_chart(chain.profile, plate, design._tuning(geometry, spec))
        if spec["chain"] != chain.name or not hasattr(chart, "laid"):
            raise ExtractError(f"clear_of {spec['name']}: only a tangent-charted plate on chain {chain.name} is cleared")
        built.append((chart, chart.flat(spec["contour"])))

    def test(body: np.ndarray) -> np.ndarray:
        laid = [(chart.laid(body), loop) for chart, loop in built]
        return np.any([pp.inside(at, loop) | (_distance(at, loop) < seam) for at, loop in laid], axis=0)
    return test


def cleared(contour: list[list[float]], chart: pp.AnyChart, profile: g.Profile1D, test: Callable[[np.ndarray], np.ndarray],
            spec: Mapping[str, Any]) -> list[list[float]]:
    """A contour's cells (fuse_step_mm, in its chart) less those whose body point `test` claims, traced again."""
    grid = chart_grid(chart, [contour], spec)
    plate = pp.inside(grid.flat, chart.flat(contour)).reshape(grid.shape)
    keep = plate & ~test(chart.points(profile, grid.flat)).reshape(grid.shape)
    if not keep.any():
        raise ExtractError("clearing the plates it names leaves nothing of it")
    return grid.contour(largest(keep), spec)


def largest(mask: np.ndarray) -> np.ndarray:
    """A mask's largest connected piece: a view judges one region, and where two views see a cap equally edge on
    their cosines flicker cell by cell, leaving flecks a trace would start from."""
    labels, count = ndimage.label(mask)
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:])) if count > 1 else mask


def front_angle(contour_: list[list[float]], steps: int) -> float:
    """Where a traced plate starts round its chain, nearest the chain's front: the median over the middle half
    of its height (`steps` heights; its corners taper)."""
    points = np.asarray(contour_, float)
    theta, z = pp.unwrapped(points[:, 0]), points[:, 1]
    low, high = z.min() + 0.25 * np.ptp(z), z.max() - 0.25 * np.ptp(z)
    firsts = []
    for level in np.linspace(low, high, steps):
        a, b = z - level, np.roll(z, -1) - level
        on = (a > 0) != (b > 0)
        firsts.append(float((theta + (np.roll(theta, -1) - theta) * a / np.where(on, a - b, 1.0))[on].min()))
    return float(np.median(firsts))


def behind(contour_: list[list[float]], start: float, both: bool = False) -> list[list[float]]:
    """The part of a contour (theta, z) further round its chain than `start`: clipped there by a straight edge;
    with `both` (a centre plate across the back, its two ends past the view's horizon), at the mirror of `start`
    on the other side too."""
    if both:                       # round the back: its angles about 180, where its mirror is 360 - theta
        theta = pp.unwrapped(np.asarray(contour_, float)[:, 0])
        theta = theta + 360.0 * round((180.0 - float(theta.mean())) / 360.0)
        across = [[float(t), float(z)] for t, (_, z) in zip(theta, contour_)]
        once = [[360.0 - t, z] for t, z in behind(across, start)]
        return [[360.0 - t, z] for t, z in behind(once, start)][::-1]
    points = np.asarray(contour_, float)
    points[:, 0] = pp.unwrapped(points[:, 0])
    out: list[list[float]] = []
    for (t0, z0), (t1, z1) in zip(points, np.roll(points, -1, axis=0)):
        if t0 >= start:
            out.append([float(t0), float(z0)])
        if (t0 >= start) != (t1 >= start):
            out.append([start, float(z0 + (z1 - z0) * (start - t0) / (t1 - t0))])
    if len(out) < 3:
        raise ExtractError(f"nothing of it lies behind {start:.1f} degrees")
    return out


def seed_spec(name: str, chain: str, segment: str, contour_: list[list[float]], plate: Mapping[str, Any],
              mirror: bool = True, tangent: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A polygon plate spec for a traced contour, with `plate`'s standoff, thickness, crown and material
    (extract.seed_plate, or a plate_blocks seed), drawn whole (a seed's pocket_z is the extractor's to add after
    the round trip, which judges the traced shape); with `tangent`, its contour is (u, v) on that chart."""
    return {"name": name, "chain": chain, "segment": segment, "material": plate["material"], "mirror": mirror,
            "contour": contour_, "along": None, "standoff_m": plate["standoff_m"], "rests_on": None, "gap_m": 0.0,
            "thickness_m": plate["thickness_m"], "crown_m": plate.get("crown_m", 0.0), "crown_reach_m": None,
            "edge_m": None, "edge_ratio": plate.get("edge_ratio"), "undercut_m": plate.get("undercut_m", 0.0), "pocket_z": None, "grooves": [], "spacing": plate.get("spacing"), "tangent": tangent,
            "recessed_under": plate.get("recessed_under")}


def rim(geometry: Mapping[str, Any], plate: Mapping[str, Any]) -> float:
    """How far a seed plate's rim stands off the body: where the sheet's line is, seen head on."""
    ratio = plate.get("edge_ratio")
    return plate["standoff_m"] + (geometry["polygon_plate"]["edge_ratio"] if ratio is None else ratio) * plate["thickness_m"]


def seed_pixel(seed_m: Sequence[float], frame: ortho.Frame) -> tuple[int, int]:
    return int(frame.floor_row - seed_m[1] * frame.px_per_m), int(frame.centre_col + seed_m[0] * frame.px_per_m)


def split_region(mask: np.ndarray, frame: ortho.Frame, line_m: Sequence[Sequence[float]], keep_m: Sequence[float]) -> np.ndarray:
    """The part of a region on `keep_m`'s side of a straight line (both in view metres): one drawn region traced as
    plates a single chart each can hold (a crown band wrapping over the head). Refused when `keep_m` is on the line
    or nothing of the region is left on its side."""
    (r0, c0), (r1, c1), (rk, ck) = (seed_pixel(p, frame) for p in (*line_m, keep_m))
    rows, cols = np.indices(mask.shape)
    side = lambda r, c: (c1 - c0) * (r - r0) - (r1 - r0) * (c - c0)  # noqa: E731
    keep = np.sign(side(rk, ck))
    if keep == 0:
        raise ExtractError("a split's keep point lies on its line: it names neither side")
    kept = mask & (np.sign(side(rows, cols)) == keep)
    if not kept.any():
        raise ExtractError("a split leaves nothing of its region on the keep point's side")
    return kept


def placement(mask: np.ndarray, frame: ortho.Frame, camera: str) -> tuple[bool, bool]:
    """(solve it mirrored, write it mirror: true): a region across the centre line is a centre plate, solved
    as seen and not mirrored; one on the suit's left (x > 0: u > 0 from the front, u < 0 from the back, the
    whole left side view) is solved on the right and mirrored; one on the right is mirrored as it is."""
    if camera == "left":
        return True, True
    cols = np.nonzero(mask)[1] + 0.5 - frame.centre_col
    if cols.min() < -1.0 and cols.max() > 1.0:
        return False, False
    return (cols.mean() > 0) == (camera == "front"), True


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def perimeter(mask: np.ndarray) -> float:
    """A region's outer boundary length in pixels: its traced pixel loop, diagonal steps counted as sqrt 2."""
    loop = trace(mask)
    return float(np.hypot(*np.diff(np.vstack([loop, loop[:1]]), axis=0).T).sum())


def iou_floor(mask: np.ndarray, gate_: Mapping[str, Any]) -> float:
    """The IoU a region of area A and perimeter P can be held to: min(iou_floor, (A - a P) / (A + a P)), a the
    boundary_tol_px every edge pixel may honestly fall either way. Wide plates keep iou_floor; a strip a few
    tens of pixels across is held to what its pixels allow."""
    area, band = float(mask.sum()), gate_["boundary_tol_px"] * perimeter(mask)
    return min(gate_["iou_floor"], (area - band) / (area + band))


def cracks(mask: np.ndarray) -> np.ndarray:
    """Every crack between a pixel in the mask and one out of it (holes included), as its midpoint (row,
    col), pixel centres on whole numbers."""
    padded = np.pad(mask.astype(bool), 1)
    rows, cols = np.nonzero(padded[:, 1:] != padded[:, :-1])     # between columns c and c + 1
    across = np.column_stack([rows, cols + 0.5])
    rows, cols = np.nonzero(padded[1:, :] != padded[:-1, :])     # between rows r and r + 1
    return np.vstack([across, np.column_stack([rows + 0.5, cols])]) - 1.0


def edge_line(mask: np.ndarray, box: tuple[slice, slice], gate_: Mapping[str, Any]) -> np.ndarray:
    """A mask's edge at sub-pixel: the mask smoothed (edge_sigma_px), resampled every edge_step_px over
    `box` and cut at one half, its cracks there in the image's (row, col). The smoothing takes the
    staircase out of a slanted edge: two stairs a fraction of a pixel apart can lie a pixel and more apart
    crack to crack."""
    step = gate_["edge_step_px"]
    smooth = ndimage.gaussian_filter(mask.astype(float), gate_["edge_sigma_px"])
    rows = np.arange(box[0].start, box[0].stop, step)
    cols = np.arange(box[1].start, box[1].stop, step)
    grid = np.meshgrid(rows, cols, indexing="ij")
    fine = ndimage.map_coordinates(smooth, grid, order=1) >= 0.5
    return cracks(fine) * step + np.array([rows[0], cols[0]])


def edge_errors(drawn_: np.ndarray, mask: np.ndarray, gate_: Mapping[str, Any]) -> np.ndarray:
    """Pixels between the two masks' sub-pixel edges, from every point of either to the other (both ways)."""
    if not drawn_.any() or not mask.any():
        return np.array([np.inf])
    found = np.argwhere(drawn_ | mask)
    margin = int(np.ceil(4 * gate_["edge_sigma_px"])) + 2
    low, high = np.maximum(found.min(0) - margin, 0), np.minimum(found.max(0) + margin + 1, mask.shape)
    box = (slice(int(low[0]), int(high[0])), slice(int(low[1]), int(high[1])))
    a, b = edge_line(drawn_, box, gate_), edge_line(mask, box, gate_)
    return np.concatenate([cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]])


def edge_score(drawn_: np.ndarray, mask: np.ndarray, gate_: Mapping[str, Any]) -> tuple[float, float]:
    """How near the gate's edge limits a drawing comes, the larger of p95 / max_p95_edge_px and worst /
    max_edge_px (under 1 passes), to the resolution the edges are measured at (edge_step_px: two drawings whose
    margins differ by less are tied), then the mean edge distance to break ties: lower is better."""
    errors = np.round(edge_errors(drawn_, mask, gate_), 9)
    margin = max(float(np.percentile(errors, 95)) / gate_["max_p95_edge_px"], float(errors.max()) / gate_["max_edge_px"])
    resolution = gate_["edge_step_px"] / max(gate_["max_p95_edge_px"], gate_["max_edge_px"])
    return round(margin / resolution) * resolution, float(errors.mean())


def gate(drawn_: np.ndarray, mask: np.ndarray, gate_: Mapping[str, Any]) -> dict[str, Any]:
    """The round trip's dual gate: IoU at least the region's perimeter-aware floor, and the edges within
    max_p95_edge_px (95th percentile) and max_edge_px (worst) of each other. A narrow strip may lose IoU to
    its pixels but never to a shift or a warp: those move its edges. Nothing on either side is no plate where
    the sheet has none (ok); a plate on one side only is refused."""
    if not mask.any() or not drawn_.any():
        empty = not mask.any() and not drawn_.any()
        return {"iou": float(empty), "floor": 1.0, "p95_edge_px": 0.0 if empty else float("inf"),
                "max_edge_px": 0.0 if empty else float("inf"), "ok": empty}
    errors = np.round(edge_errors(drawn_, mask, gate_), 9)   # lattice distances: a whole pixel is 1.0, not 1.0 + 1e-15
    iou, floor = overlap(drawn_, mask), iou_floor(mask, gate_)
    p95, worst = float(np.percentile(errors, 95)), float(errors.max())
    ok = iou >= floor and p95 <= gate_["max_p95_edge_px"] and worst <= gate_["max_edge_px"]
    return {"iou": iou, "floor": floor, "p95_edge_px": p95, "max_edge_px": worst, "ok": bool(ok)}



def protrusion(drawn_: np.ndarray, silhouette: np.ndarray, gate_: Mapping[str, Any]) -> dict[str, Any]:
    """How far a drawn plate stands outside the sheet's outline (pixels): any pixel past max_edge_px fails."""
    outside = ndimage.distance_transform_edt(~silhouette.astype(bool))
    past = drawn_ & (outside > gate_["max_edge_px"])
    return {"protruding_px": int(past.sum()), "worst_px": float(outside[drawn_].max()) if drawn_.any() else 0.0,
            "ok": not past.any()}


def extent_gate(drawn_: np.ndarray, mask: np.ndarray, gate_: Mapping[str, Any]) -> dict[str, Any]:
    """The round trip of a plate another view cut (a seed's `cut`): this view sets its height and width but sees
    its far edge only past its horizon, so it is held to the IoU floor and to each of its four extents within
    max_edge_px. Its edge distances are still measured and printed, not judged."""
    found = gate(drawn_, mask, gate_)
    if not mask.any() or not drawn_.any():
        return found
    spans = [np.array([where.min(), where.max()]) for m in (drawn_, mask) for where in np.nonzero(m)]
    extent = float(max(np.abs(spans[0] - spans[2]).max(), np.abs(spans[1] - spans[3]).max()))
    return {**found, "extent_px": extent, "ok": bool(found["iou"] >= found["floor"] and extent <= gate_["max_edge_px"])}


def drawn(spec: Mapping[str, Any], chain: Any, geometry: Mapping[str, Any], camera: str, frame: ortho.Frame,
          mirrored: bool) -> np.ndarray:
    """A polygon plate spec built on its chain and drawn by the camera: its mask where the chain's own body does
    not hide it (a crown band over the head: its far half lies behind the head), on the suit's left again when it
    was solved mirrored."""
    plate = design.polygon_plate(spec, {}, geometry, chain)
    mesh = chain.place(pp.build(chain.profile, plate, design._tuning(geometry, spec)))
    body = chain.place(g.chain_loft(chain.profile, *chain.profile.span, geometry["station_spacing_m"],
                                    chain.spec["facets"] or geometry["body_facets"], geometry["loft_tolerance_m"]))
    meshes = [g.mirror_x(m) for m in (mesh, body)] if mirrored else [mesh, body]
    return ortho.raster(*ortho.triangles(meshes), camera, frame) == 0
