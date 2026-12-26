"""
texture_ops.py -- what the bake checks and finishes on its maps, in numpy (tested without Blender).

Maps are (height, width, channels) float arrays. Island texels are those the low mesh covers (its
identity map's part id > 0). The bake writes islands only; dilation then extends each island's
border into the gutter round it (what Blender's EXTEND margin did), so mips never sample black.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

NONE = -1   # no seed within reach


def nearest_island(island: np.ndarray, reach_px: int) -> tuple[np.ndarray, np.ndarray]:
    """For every texel, the row and column of the nearest island texel within reach_px (jump flooding),
    NONE where there is none. Island texels are their own nearest."""
    rows, cols = np.indices(island.shape, dtype=np.int32)   # 4096^2 squared distances fit int32
    near_r, near_c = np.where(island, rows, NONE), np.where(island, cols, NONE)
    step = 1 << max(0, int(np.ceil(np.log2(max(reach_px, 1)))))
    while step >= 1:
        for dr in (-step, 0, step):
            for dc in (-step, 0, step):
                near_r, near_c = _closer(near_r, near_c, np.roll(near_r, (dr, dc), (0, 1)),
                                         np.roll(near_c, (dr, dc), (0, 1)), rows, cols)
        step //= 2
    far = (near_r == NONE) | ((near_r - rows) ** 2 + (near_c - cols) ** 2 > reach_px * reach_px)
    return np.where(far, NONE, near_r), np.where(far, NONE, near_c)


def _closer(near_r, near_c, cand_r, cand_c, rows, cols):
    """Each texel keeps whichever of its seed and the candidate seed lies nearer."""
    have, offer = near_r != NONE, cand_r != NONE
    now = np.where(have, (near_r - rows) ** 2 + (near_c - cols) ** 2, np.iinfo(np.int32).max)
    then = np.where(offer, (cand_r - rows) ** 2 + (cand_c - cols) ** 2, np.iinfo(np.int32).max)
    take = offer & (then < now)
    return np.where(take, cand_r, near_r), np.where(take, cand_c, near_c)


def gutter_owners(ids: np.ndarray, glowing: np.ndarray, margin: int, glow_reach: int) -> tuple[np.ndarray, np.ndarray]:
    """nearest_island, except a glowing island (glowing[id]) claims only the gutter within glow_reach of it:
    farther gutter goes to the nearest plain island, so a plain island's coarse mips never average in glow."""
    near_r, near_c = nearest_island(ids > 0, margin)
    found = near_r != NONE
    owner_glows = np.zeros(ids.shape, bool)
    owner_glows[found] = glowing[ids[near_r[found], near_c[found]]]
    rows, cols = np.indices(ids.shape, dtype=np.int32)
    far = owner_glows & ((near_r - rows) ** 2 + (near_c - cols) ** 2 > glow_reach * glow_reach)
    if not far.any():
        return near_r, near_c
    plain_r, plain_c = nearest_island((ids > 0) & ~glowing[ids], margin)
    return np.where(far, plain_r, near_r), np.where(far, plain_c, near_c)


def dilate(pixels: np.ndarray, near: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Every gutter texel within reach takes its nearest island texel's value; the rest stay as they are."""
    near_r, near_c = near
    found = near_r != NONE
    out = pixels.copy()
    out[found] = pixels[near_r[found], near_c[found]]
    return out


def _shifted(values: np.ndarray, dr: int, dc: int, fill: Any) -> np.ndarray:
    """values moved so each texel holds its neighbour at (+dr, +dc); `fill` where that neighbour is off the map."""
    out = np.full_like(values, fill)
    h, w = values.shape[:2]
    out[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)] = values[max(0, dr):h + min(0, dr),
                                                                      max(0, dc):w + min(0, dc)]
    return out


def fill_holes(pixels: np.ndarray, ids: np.ndarray, hole: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Island texels whose ray found no surface (Blender's rasterizer claims a texel whose centre lies just off
    a sliver triangle; nothing is written there) take the value of the nearest texel of their own part that
    has one, within `radius` texels, nearer first. The filled pixels, and the holes that found no donor."""
    out, left = pixels.copy(), hole.copy()
    donor = (ids > 0) & ~hole
    steps = sorted(((dr, dc) for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)
                    if (dr, dc) != (0, 0)), key=lambda s: (s[0] ** 2 + s[1] ** 2, s))
    for dr, dc in steps:
        if not left.any():
            break
        take = left & _shifted(donor, dr, dc, False) & (_shifted(ids, dr, dc, 0) == ids)
        out[take] = _shifted(pixels, dr, dc, 0.0)[take]
        left &= ~take
    return out, left


@dataclass(frozen=True)
class Surface:
    """Where the low mesh's triangles lie in the map (texels: column, row) and in the world (metres), and the
    id (part + 1) each belongs to."""
    texels: np.ndarray   # (n, 3, 2)
    world: np.ndarray    # (n, 3, 3)
    ids: np.ndarray      # (n,)

    def of(self, part_id: int) -> "Surface":
        mine = self.ids == part_id
        return Surface(self.texels[mine], self.world[mine], self.ids[mine])


def surface_point(surface: Surface, row: int, col: int) -> np.ndarray:
    """The world point of a texel claimed off a triangle's edge: the nearest edge point to its centre."""
    a, b = surface.texels, np.roll(surface.texels, -1, axis=1)
    centre, along = np.array([col + 0.5, row + 0.5]), b - a
    share = ((centre - a) * along).sum(axis=2) / np.maximum((along ** 2).sum(axis=2), 1e-12)
    share = np.clip(share, 0.0, 1.0)[..., None]
    gap = ((a + share * along - centre) ** 2).sum(axis=2)
    tri, edge = np.unravel_index(int(gap.argmin()), gap.shape)
    ends = surface.world[tri, edge], surface.world[tri, (edge + 1) % 3]
    return ends[0] + share[tri, edge] * (ends[1] - ends[0])


def _centres(texels: np.ndarray, world: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The texels (row, col) whose centre one triangle covers, and the world point under each."""
    low = np.clip(np.floor(texels.min(axis=0)).astype(int), 0, None)
    high = np.minimum(np.floor(texels.max(axis=0)).astype(int) + 1, (shape[1], shape[0]))
    cols, rows = (grid.ravel() for grid in np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1])))
    (ax, ay), (bx, by), (cx, cy) = texels
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    if abs(area) < 1e-12 or not len(cols):
        return np.empty((0, 2), int), np.empty((0, 3))
    x, y = cols + 0.5, rows + 0.5
    u = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area
    v = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    weights = np.column_stack([1 - u - v, u, v])[inside]
    return np.column_stack([rows, cols])[inside], weights @ world


def surface_donor(surface: Surface, donor: np.ndarray, row: int, col: int, reach_m: float) -> tuple[int, int, float] | None:
    """The landed texel (donor[row, col]) of a hole's own part nearest it on the body, and how far (m); None
    beyond reach_m. `surface` is the part's own. An island's neighbours on the map say nothing of its
    neighbours on the body: a bevel strip that tapers past every texel centre has donors beside it there."""
    point = surface_point(surface, row, col)
    apart = np.maximum(surface.world.min(axis=1) - point, point - surface.world.max(axis=1))
    near = np.nonzero((np.maximum(apart, 0.0) ** 2).sum(axis=1) <= reach_m ** 2)[0]
    best = None
    for k in near:
        at, places = _centres(surface.texels[k], surface.world[k], donor.shape)
        landed = donor[at[:, 0], at[:, 1]]
        if not landed.any():
            continue
        gap = np.linalg.norm(places[landed] - point, axis=1)
        j = int(gap.argmin())
        if gap[j] <= reach_m and (best is None or gap[j] < best[2]):
            best = (int(at[landed][j, 0]), int(at[landed][j, 1]), float(gap[j]))
    return best


def interior(ids: np.ndarray) -> np.ndarray:
    """Island texels whose eight neighbours all carry the same id: no border, no anti-aliased edge."""
    inside = ids > 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            inside &= np.roll(ids, (dr, dc), (0, 1)) == ids
    return inside


def decode(channel: np.ndarray) -> np.ndarray:
    """A raw identity channel (id + 1 written as a float) back to integers (0: nothing there)."""
    return np.rint(channel).astype(np.int64)


def mismatches(low_ids: np.ndarray, high_ids: np.ndarray, mask: np.ndarray) -> Counter:
    """(texel's own part, part its ray landed on, 0 for nothing) -> texels, over `mask`, where the two differ."""
    wrong = mask & (low_ids != high_ids)
    return Counter(zip(low_ids[wrong].tolist(), high_ids[wrong].tolist()))


def coverage(floater_ids: np.ndarray, count: int) -> np.ndarray:
    """Texels each floater (1..count) landed on."""
    return np.bincount(floater_ids.ravel(), minlength=count + 1)[1:count + 1]


def _blocks(values: np.ndarray, size: int) -> np.ndarray:
    """(H, W, ...) summed over size x size blocks: one texel of mip log2(size)."""
    h, w = values.shape[0] // size * size, values.shape[1] // size * size
    trimmed = values[:h, :w]
    return trimmed.reshape(h // size, size, w // size, size, *values.shape[2:]).sum(axis=(1, 3))


def owners(ids: np.ndarray, near: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The island id each texel's value comes from after dilation (0: none)."""
    near_r, near_c = near
    found = near_r != NONE
    return np.where(found, ids[np.where(found, near_r, 0), np.where(found, near_c, 0)], 0)


def bleed(pixels: np.ndarray, ids: np.ndarray, glowing: np.ndarray, owner: np.ndarray, mip: int,
          limit: float) -> dict[str, Any]:
    """Light glowing islands' gutter carries onto plain islands at `mip`: over every mip texel that holds plain
    island texels and none of a glowing island, the luminance its gutter texels filled from a glowing island
    (owner) add above the mean of its plain texels; `over` counts mip texels above `limit`. Plain islands'
    gutter is not glow: it is the island gap's own matter (uv_island_gap_px). `glowing[id]`: part id glows."""
    size = 1 << mip
    h, w = ids.shape[0] // size * size, ids.shape[1] // size * size
    luminance = (pixels[..., :3] @ np.array([0.2126, 0.7152, 0.0722]))[:h, :w]
    ids, owner = ids[:h, :w], owner[:h, :w]
    plain, lit = (ids > 0) & ~glowing[ids], glowing[ids]
    n_plain, n_lit = _blocks(plain.astype(np.float64), size), _blocks(lit.astype(np.float64), size)
    own = _blocks(np.where(plain, luminance, 0.0), size) / np.maximum(n_plain, 1)
    from_glow = (ids == 0) & glowing[owner]
    above = luminance - np.repeat(np.repeat(own, size, axis=0), size, axis=1)
    added = _blocks(np.where(from_glow, np.maximum(above, 0.0), 0.0), size) / size ** 2
    judged = (n_plain > 0) & (n_lit == 0)
    excess = np.where(judged, added, 0.0)
    return {"mip": mip, "blocks": int(judged.sum()), "max_excess": round(float(excess.max(initial=0.0)), 5),
            "over": int((excess > limit).sum())}


def parity(ours: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """How far two bakes of the same map differ over `mask`: the 99th percentile and the largest texel difference."""
    difference = np.abs(ours[mask] - reference[mask])
    return {"p99": round(float(np.percentile(difference, 99)), 5) if difference.size else 0.0,
            "max": round(float(difference.max(initial=0.0)), 5)}


def part_means(values: np.ndarray, ids: np.ndarray, mask: np.ndarray) -> dict[int, float]:
    """Each part's mean of a single-channel map over `mask` (a noisy map, AO, compares by part)."""
    picked = ids[mask]
    sums = np.bincount(picked, weights=values[mask], minlength=int(ids.max()) + 1)
    counts = np.bincount(picked, minlength=int(ids.max()) + 1)
    return {int(i): float(sums[i] / counts[i]) for i in np.nonzero(counts)[0] if i > 0}


def worst_part_gap(ours: Mapping[int, float], reference: Mapping[int, float], names: Sequence[str]) -> tuple[str, float]:
    """The part whose means differ most, and by how much."""
    gaps = {i: abs(ours[i] - reference[i]) for i in ours if i in reference}
    worst = max(gaps, key=lambda i: gaps[i], default=None)
    return (str(names[worst - 1]), round(gaps[worst], 5)) if worst is not None else ("", 0.0)
