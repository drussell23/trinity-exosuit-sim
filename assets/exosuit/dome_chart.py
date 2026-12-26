"""
dome_chart.py -- a polygon plate's chart on a plane tangent to its chain (polygon_plates' `tangent`): for shells
over a dome (a helmet's crown), where the chain's own (theta, z) pinch to a point at the top.

The plane touches the chain's surface where a ray from a point on its axis (at the height of one of its joints),
along azimuth / elevation `towards` (azimuth as theta: 0 front, +90 the suit's right; elevation 90 straight up),
leaves the surface, and it is set square to the surface's normal there. A chart point (u, v), in metres in that
plane (u toward the suit's right, as theta runs; v up the meridian, toward the back over the pole), lies on the
body where the line through it along the plane's normal meets the surface: one smooth, single-valued map over any
cap that stays within max_tilt_deg of the plane, the pole included. Normals come from the map itself (the cross of
neighbouring casts), and so do the hollows' radii (three-point circles along u and along v).

The surface is the chain's own (geometry's superellipse sections and harmonics, Catmull-Rom between stations),
tabled every table_step_m of height and tested in bulk; nothing above its top station or below its bottom one is
inside it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

import geometry as g


class DomeError(ValueError):
    """A tangent chart that cannot be laid (a cast that misses the surface, a plate wrapping too far round)."""


@dataclass(frozen=True)
class DomeTuning:
    """The chart's settings (visual profile geometry.polygon_plate.tangent)."""
    table_step: float      # m between the tabled sections
    reach: float           # m a cast starts outside the plane and runs (well past the chain's widest radius)
    march_step: float      # m between a cast's samples before it is bisected (under the thinnest feature it must see)
    bisect: int            # halvings of the step a cast's hit is narrowed by
    stencil: float         # m to the neighbouring casts a normal and a hollow's radius are taken from
    max_tilt_deg: float    # the surface may turn at most this far from the plane under a plate


@dataclass(frozen=True)
class Tangent:
    """Where a tangent chart touches its chain: from the axis at `from_z`, toward (azimuth, elevation) degrees;
    `shape` plane (a plane there) or ring (round a level axis through that point: square to the azimuth, or at
    azimuth `axis_deg` when given, for a band running over the dome off the centre plane)."""
    from_z: float
    towards: tuple[float, float]
    shape: str = "plane"
    axis_deg: Optional[float] = None


class Surface:
    """A chain's surface as a bulk inside test: its sections tabled, linear between table rows."""

    def __init__(self, profile: g.Profile1D, step: float) -> None:
        low, high = profile.span
        self.z = np.linspace(low, high, max(2, int(math.ceil((high - low) / step)) + 1))
        self.table = np.array([profile(float(h)) for h in self.z])

    def _sections(self, z: np.ndarray) -> np.ndarray:
        k = np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2)
        t = ((z - self.z[k]) / (self.z[k + 1] - self.z[k]))[:, None]
        return self.table[k] * (1.0 - t) + self.table[k + 1] * t

    def inside(self, points: np.ndarray) -> np.ndarray:
        """geometry._inside for many points at once, false off the chain's span."""
        z = points[:, 2]
        s = self._sections(np.clip(z, self.z[0], self.z[-1]))
        dx, dy = points[:, 0] - s[:, 3], points[:, 1] - s[:, 4]
        k = np.arange(1, (s.shape[1] - 6) // 2 + 1)
        phi = np.outer(np.arctan2(-dx, -dy), k)
        swell = 1.0 + (s[:, 6::2] * np.cos(phi)).sum(axis=1) + (s[:, 7::2] * np.sin(phi)).sum(axis=1)
        x, y = dx / swell, dy / swell
        depth = np.where(y < 0.0, s[:, 1], s[:, 2])
        held = np.abs(x / s[:, 0]) ** s[:, 5] + np.abs(y / depth) ** s[:, 5] <= 1.0
        return held & (z >= self.z[0]) & (z <= self.z[-1])

    def hits(self, origins: np.ndarray, direction: np.ndarray, tuning: DomeTuning) -> tuple[np.ndarray, np.ndarray]:
        """Where each ray from origins along direction (one for all, or one each) first enters the surface (nan
        where it never does), and which did; refused if one starts inside."""
        direction = np.broadcast_to(direction, origins.shape)
        t = np.arange(0.0, tuning.reach + tuning.march_step, tuning.march_step)
        held = self.inside((origins[:, None, :] + t[None, :, None] * direction[:, None, :]).reshape(-1, 3)).reshape(len(origins), len(t))
        if held[:, 0].any():
            raise DomeError("a cast starts inside the chain's surface: reach_m is under the chain's size")
        hit, k = held.any(axis=1), np.maximum(held.argmax(axis=1), 1)
        low, high = t[k - 1], t[k]
        for _ in range(tuning.bisect):
            middle = 0.5 * (low + high)
            inside = self.inside(origins + middle[:, None] * direction)
            low, high = np.where(inside, low, middle), np.where(inside, middle, high)
        return np.where(hit[:, None], origins + (0.5 * (low + high))[:, None] * direction, np.nan), hit

    def cast(self, origins: np.ndarray, direction: np.ndarray, tuning: DomeTuning) -> np.ndarray:
        """hits, refused if a ray misses."""
        found, hit = self.hits(origins, direction, tuning)
        if not hit.all():
            raise DomeError("a cast along the chart's normal misses the chain's surface: the plate reaches past the "
                            "dome its chart touches")
        return found


def direction(azimuth: float, elevation: float) -> np.ndarray:
    """Unit vector at an azimuth (theta: 0 front -y, +90 the suit's right -x) and elevation (90 up +z)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([-math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def _hollow(before: np.ndarray, here: np.ndarray, after: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The radius of the circle through three surface points where it is hollow (its middle below the chord
    along the outward normal); inf where it bulges."""
    ab, bc, ca = here - before, after - here, before - after
    hollow = ((0.5 * (before + after) - here) * normal).sum(axis=1) > 0.0
    cross = np.linalg.norm(np.cross(ab, bc), axis=1)
    lengths = np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ca, axis=1)
    return np.where(hollow, lengths / np.maximum(2.0 * cross, 1e-18), np.inf)


@dataclass(frozen=True)
class _CastChart:
    """polygon_plate's chart interface (flat, contour, points, body, facing) for a chart whose points are cast onto
    the surface: rays(flat) gives each point's ray, laid(body) takes a body point back to the chart."""
    surface: Surface
    tuning: DomeTuning
    decimals: tuple[int, int] = (4, 4)   # a contour's (u, v) metres written to these places

    def rays(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def laid(self, body: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def flat(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        return np.asarray(points, float).reshape(-1, 2).copy()

    def contour(self, flat: np.ndarray) -> list[tuple[float, float]]:
        return [(float(u), float(v)) for u, v in flat]

    def points(self, profile: g.Profile1D, flat: np.ndarray) -> np.ndarray:
        """Chart points' body points: each cast along its ray onto the surface."""
        return self.surface.cast(*self.rays(flat), self.tuning)

    def _outward(self, du: np.ndarray, dv: np.ndarray, ray: np.ndarray) -> np.ndarray:
        normal = np.cross(du, dv)
        with np.errstate(invalid="ignore"):
            return normal * (-np.sign(np.einsum("...k,...k", normal, ray)) / np.linalg.norm(normal, axis=-1))[..., None]

    def facing(self, flat: np.ndarray, toward: np.ndarray) -> np.ndarray:
        """Per chart point, the cosine between the surface's outward normal under it and `toward` (chain frame), -1
        off the dome (nothing sees it there, so a fusion grid may reach past it). The normals are the cast points'
        over a lattice every stencil_m across the points' box (one cast a node), its cosines read bilinearly: a
        normal per fine cell, four casts each, made a two-view fusion take minutes."""
        h = self.tuning.stencil
        low, high = flat.min(axis=0) - h, flat.max(axis=0) + h
        us, vs = (np.arange(a, b + h, h) for a, b in zip(low, high))
        lattice = np.stack(np.meshgrid(us, vs, indexing="ij"), axis=-1).reshape(-1, 2)
        origins, ray = self.rays(lattice)
        found = self.surface.hits(origins, ray, self.tuning)[0].reshape(len(us), len(vs), 3)
        du, dv = np.gradient(found, h, axis=(0, 1))
        cosine = np.nan_to_num(self._outward(du, dv, ray.reshape(found.shape)) @ toward, nan=-1.0)
        from scipy.interpolate import RegularGridInterpolator   # here, not at the top: Blender's Python has no scipy
        return RegularGridInterpolator((us, vs), cosine, bounds_error=False, fill_value=-1.0)(flat)

    def body(self, profile: g.Profile1D, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per chart point: the body point, its outward normal and the tightest hollow's radius under it; refused
        where the surface turns more than max_tilt_deg from the point's ray."""
        h = self.tuning.stencil
        base, ray = self.points(profile, flat), self.rays(flat)[1]
        pu, mu, pv, mv = (self.points(profile, flat + step) for step in np.array([[h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]]))
        normal = self._outward(pu - mu, pv - mv, ray)
        if (-np.einsum("ij,ij->i", normal, ray) < math.cos(math.radians(self.tuning.max_tilt_deg))).any():
            raise DomeError(f"the surface turns more than {self.tuning.max_tilt_deg:.0f} deg from its tangent chart under "
                            f"the plate: it wraps too far round for one chart (split it)")
        return base, normal, np.minimum(_hollow(mu, base, pu, normal), _hollow(mv, base, pv, normal))


@dataclass(frozen=True)
class TangentChart(_CastChart):
    """A plane tangent to the surface: (u, v) metres in it, each point cast along the plane's normal."""
    centre: np.ndarray = None   # type: ignore[assignment]
    normal: np.ndarray = None   # type: ignore[assignment]
    e1: np.ndarray = None       # type: ignore[assignment]
    e2: np.ndarray = None       # type: ignore[assignment]

    def rays(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        plane = self.centre + np.outer(flat[:, 0], self.e1) + np.outer(flat[:, 1], self.e2)
        return plane + self.normal * self.tuning.reach * 0.5, np.broadcast_to(-self.normal, plane.shape)

    def laid(self, body: np.ndarray) -> np.ndarray:
        return np.column_stack([(body - self.centre) @ self.e1, (body - self.centre) @ self.e2])

    def symmetric(self, tolerance: float) -> bool:
        """Whether u -> -u is x -> -x (the chart on the suit's centre plane)."""
        return abs(self.centre[0]) <= tolerance and abs(abs(self.e1[0]) - 1.0) <= tolerance


@dataclass(frozen=True)
class RingChart(_CastChart):
    """A ring round a level axis (a band running over the head, front to back, which no plane holds): u metres
    along the axis (toward the suit's right as the plane's u), v metres of arc at `radius` round it (up the
    meridian toward the back), each point cast toward the axis."""
    origin: np.ndarray = None   # type: ignore[assignment]   # the axis point under the chart's middle
    axis: np.ndarray = None     # type: ignore[assignment]   # unit, the suit's right as seen from `out`
    out: np.ndarray = None      # type: ignore[assignment]   # unit, from the axis to the chart's middle (v = 0)
    along: np.ndarray = None    # type: ignore[assignment]   # unit, axis x out: where v grows
    radius: float = 0.0         # m from the axis to the surface at the chart's middle

    def rays(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = flat[:, 1] / self.radius
        radial = np.outer(np.cos(angle), self.out) + np.outer(np.sin(angle), self.along)
        return self.origin + np.outer(flat[:, 0], self.axis) + radial * self.tuning.reach, -radial

    def laid(self, body: np.ndarray) -> np.ndarray:
        rel = body - self.origin
        return np.column_stack([rel @ self.axis, np.arctan2(rel @ self.along, rel @ self.out) * self.radius])

    def symmetric(self, tolerance: float) -> bool:
        return abs(self.origin[0]) <= tolerance and abs(abs(self.axis[0]) - 1.0) <= tolerance


def _frame(normal: np.ndarray, meridian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(e1, e2): e2 the meridian laid square to the normal, e1 = normal x e2 (toward the suit's right)."""
    e2 = meridian - (meridian @ normal) * normal
    e2 /= np.linalg.norm(e2)
    return np.cross(normal, e2), e2


def _ring(surface: Surface, tuning: DomeTuning, start: np.ndarray, centre: np.ndarray, axis: np.ndarray) -> RingChart:
    """The ring round the level `axis` through `start` that passes through `centre`: its out direction is the
    centre's square to the axis, its radius the centre's distance from the axis line."""
    rel = centre - start
    square = rel - (rel @ axis) * axis
    radius = float(np.linalg.norm(square))
    out = square / radius
    return RingChart(surface, tuning, origin=start, axis=axis, out=out, along=np.cross(axis, out), radius=radius)


def tangent_chart(profile: g.Profile1D, tangent: Tangent, tuning: DomeTuning) -> TangentChart | RingChart:
    """The chart touching the surface toward tangent.towards from the axis at tangent.from_z: a plane square to
    its normal there, or a ring round the level axis through the axis point square to the azimuth."""
    surface = Surface(profile, tuning.table_step)
    section, (azimuth, elevation) = profile(tangent.from_z), tangent.towards
    out, start = direction(azimuth, elevation), np.array([section[3], section[4], tangent.from_z])
    centre = surface.cast(np.array([start]) + out * tuning.reach, -out, tuning)[0]
    if tangent.shape == "ring":
        return _ring(surface, tuning, start, centre, direction(azimuth + 90.0 if tangent.axis_deg is None else tangent.axis_deg, 0.0))
    if tangent.shape != "plane":
        raise DomeError(f"a tangent chart's shape is plane or ring, not {tangent.shape}")
    e1, e2 = _frame(out, direction(azimuth, elevation + 90.0))
    first = TangentChart(surface, tuning, centre=centre, normal=out, e1=e1, e2=e2)
    normal = first.body(profile, np.zeros((1, 2)))[1][0]
    e1, e2 = _frame(normal, direction(azimuth, elevation + 90.0))
    return TangentChart(surface, tuning, centre=centre, normal=normal, e1=e1, e2=e2)
