"""
sketch_fit.py -- the reference line art as measurable masks, and how far the suit is from it (numpy, scipy).

config/sketch_fit.yaml drives every number. For one view of one sheet:

- ruler() reads the sheet's own 0-1.80 m ruler (its axis line and tick marks): pixels per metre and
  the floor's row, refused if the ticks do not fall on one line;
- ink(), silhouette() and thin() turn the drawing into its ink, the area inside its outline (the
  outside flood-filled after hairline gaps are sealed) and one-pixel-wide lines;
- symmetry_axis() finds a drawing's own centre line, limb_angle() a hanging limb's lean;
- iou(), edge_scores() and boundary_scores() score the suit's silhouette and visible part boundaries
  (ortho.py) against them, over the whole view or one region; overlay() draws both, coloured by distance.

The edge score is an oriented chamfer distance, both ways: precision from every suit boundary pixel to
the nearest ink line (the suit draws an edge the sketch does not), recall from every ink pixel to the
nearest suit boundary (the sketch draws a line the suit lacks). Each distance is sqrt(d^2 + (w sin
dtheta)^2), dtheta the angle between the two lines' directions there, so an edge that crosses dense ink
is not scored as if it ran along it. The boundary score is signed: where the suit's outline lies outside
the sketch's (protrusion) and where the sketch's lies outside the suit's (deficit).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy import ndimage

from ortho import Frame


class SketchError(ValueError):
    """A sheet cannot be read as the config says (its ruler, its view)."""


@dataclass(frozen=True)
class Ruler:
    px_per_m: float
    floor_row: float


def _longest_run(flags: np.ndarray) -> tuple[int, int]:
    """First and last index of the longest run of True."""
    padded = np.concatenate([[False], flags, [False]]).astype(int)
    starts, ends = np.nonzero(np.diff(padded) == 1)[0], np.nonzero(np.diff(padded) == -1)[0]
    if not len(starts):
        raise SketchError("no ruler axis: no column of ink")
    longest = int(np.argmax(ends - starts))
    return int(starts[longest]), int(ends[longest] - 1)


def _tick_rows(ink: np.ndarray, axis: int, span: tuple[int, int], spec: Mapping[str, Any]) -> np.ndarray:
    """The centre row of every tick mark along the axis's span."""
    lo, hi = (int(v) for v in spec["tick_reach_px"])
    filled = ink[span[0]:span[1] + 1, axis + lo:axis + hi].mean(axis=1) >= spec["tick_fill"]
    rows = np.nonzero(filled)[0] + span[0]
    if not len(rows):
        return rows.astype(float)
    return np.array([group.mean() for group in np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)])


def ruler(gray: np.ndarray, spec: Mapping[str, Any]) -> Ruler:
    """The sheet's scale and floor, from its ruler: the longest ink column in its left tenth, and its ticks."""
    ink = gray <= spec["ink_max"]
    left = ink[:, : max(1, gray.shape[1] // 10)]
    axis = int(np.argmax(left.sum(axis=0)))
    rows = _tick_rows(ink, axis, _longest_run(left[:, axis]), spec)
    if len(rows) != spec["ticks"]:
        raise SketchError(f"ruler: found {len(rows)} ticks, expected {spec['ticks']}")
    heights = np.arange(spec["ticks"])[::-1] * spec["step_m"]          # the top tick is the highest
    slope, floor = np.polyfit(heights, rows, 1)
    residual = float(np.max(np.abs(floor + slope * heights - rows)) / abs(slope))
    if slope >= 0 or residual > spec["max_residual_m"]:
        raise SketchError(f"ruler: ticks off a straight scale by {residual * 1000:.2f} mm")
    return Ruler(float(-slope), float(floor))


def window(found: Ruler, columns: tuple[int, int], top_m: float, margin_m: float, shape: tuple[int, int]) -> tuple[slice, slice]:
    """The view's crop: its columns, from margin_m below the floor to margin_m above top_m."""
    first = max(0, int(np.floor(found.floor_row - (top_m + margin_m) * found.px_per_m)))
    last = min(shape[0], int(np.ceil(found.floor_row + margin_m * found.px_per_m)))
    return slice(first, last), slice(max(0, columns[0]), min(shape[1], columns[1]))


def ink(gray: np.ndarray, ink_max: float, min_island_px: int) -> np.ndarray:
    """Drawn lines: dark pixels, without specks smaller than min_island_px (8-connected)."""
    dark = gray <= ink_max
    labels, count = ndimage.label(dark, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= min_island_px
    keep[0] = False
    return keep[labels]


def silhouette(lines: np.ndarray, seal_px: int) -> np.ndarray:
    """Inside the drawing's outline: everything the outside (flood-filled from the border once the lines
    are grown by seal_px, closing hairline gaps) does not reach, lines included."""
    grown = ndimage.binary_dilation(lines, iterations=seal_px) if seal_px else lines
    labels, _ = ndimage.label(~grown)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, border[border > 0])
    if seal_px:
        outside = ndimage.binary_dilation(outside, iterations=seal_px) & ~lines
    return ~outside


def _ring(image: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """A padded image's interior and its 8 neighbours, clockwise from north (P2..P9)."""
    return image[1:-1, 1:-1], [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
                               image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2]]


def _removable(image: np.ndarray, step: int) -> np.ndarray:
    """Zhang-Suen: the pixels one sub-iteration may peel off."""
    centre, p = _ring(image)
    neighbours = sum(p)
    crossings = sum((p[k] == 0) & (p[(k + 1) % 8] == 1) for k in range(8))
    if step == 0:
        first, second = p[0] * p[2] * p[4], p[2] * p[4] * p[6]
    else:
        first, second = p[0] * p[2] * p[6], p[0] * p[4] * p[6]
    return (centre == 1) & (neighbours >= 2) & (neighbours <= 6) & (crossings == 1) & (first == 0) & (second == 0)


def thin(mask: np.ndarray) -> np.ndarray:
    """Lines thinned to one pixel wide (Zhang-Suen), keeping their connectivity."""
    image = np.pad(mask, 1).astype(np.int32)
    while True:
        changed = False
        for step in (0, 1):
            gone = _removable(image, step)
            if gone.any():
                image[1:-1, 1:-1][gone] = 0
                changed = True
        if not changed:
            return image[1:-1, 1:-1].astype(bool)


def iou(suit: np.ndarray, sketch: np.ndarray, where: np.ndarray) -> float:
    """Intersection over union of two masks, within `where` (1.0 when both are empty there)."""
    union = ((suit | sketch) & where).sum()
    return float(((suit & sketch) & where).sum() / union) if union else 1.0


def symmetry_axis(mask: np.ndarray, search_px: int) -> float:
    """The column (in pixel-edge units: pixel i spans [i, i + 1)) a mask is most nearly mirror-symmetric about,
    searched in half pixels within search_px of its centroid: the drawing's own centre line."""
    columns = np.arange(mask.shape[1])
    centroid = float(columns @ mask.sum(axis=0) / mask.sum()) + 0.5
    flipped, width = mask[:, ::-1], mask.shape[1]
    everywhere = np.ones(mask.shape, bool)
    best = max(range(int(2 * (centroid - search_px)), int(2 * (centroid + search_px)) + 1),
               key=lambda k: iou(mask, _slid(flipped, k - width), everywhere))
    return best / 2.0


def _slid(mask: np.ndarray, columns: int) -> np.ndarray:
    """A mask moved `columns` to the right, False coming in."""
    out = np.zeros_like(mask)
    if columns >= 0:
        out[:, columns:] = mask[:, :mask.shape[1] - columns]
    else:
        out[:, :columns] = mask[:, -columns:]
    return out


def tangents(lines: np.ndarray, sigma_px: float) -> np.ndarray:
    """Per pixel, the direction (radians, modulo pi) a line drawing runs there: perpendicular to the dominant
    gradient of the structure tensor of the blurred lines."""
    blurred = ndimage.gaussian_filter(lines.astype(float), sigma_px)
    gy, gx = np.gradient(blurred)
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, sigma_px) for v in (gx * gx, gy * gy, gx * gy))
    return 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + 0.5 * np.pi


def oriented_distance(source: np.ndarray, target: np.ndarray, angles: tuple[np.ndarray, np.ndarray],
                      weight_px: float) -> np.ndarray:
    """Per pixel of `source`, sqrt(d^2 + (weight sin(dtheta))^2) to its nearest `target` pixel: a line crossing
    the target counts as far as one beside it, however near (oriented chamfer). Empty target: inf."""
    if not target.any():
        return np.full(int(source.sum()), np.inf)
    distance, (rows, cols) = ndimage.distance_transform_edt(~target, return_indices=True)
    r, c = np.nonzero(source)
    turn = np.sin(angles[0][r, c] - angles[1][rows[r, c], cols[r, c]])
    return np.hypot(distance[r, c], weight_px * turn)


def edge_scores(edges: np.ndarray, lines: np.ndarray, where: np.ndarray, angles: tuple[np.ndarray, np.ndarray],
                spec: Mapping[str, float], mm_per_px: float) -> dict[str, float]:
    """Oriented chamfer within `where`, mm: precision (suit edges to ink: does the suit draw lines the sketch
    has), recall (ink to suit edges: does the sketch draw lines the suit lacks), their mean and the 95th
    percentile of both."""
    weight = spec["orientation_weight_mm"] / mm_per_px
    precision = oriented_distance(edges & where, lines, angles, weight) * mm_per_px
    recall = oriented_distance(lines & where, edges, angles[::-1], weight) * mm_per_px
    both = np.concatenate([precision, recall])
    if not len(both):
        return {"precision_mm": 0.0, "recall_mm": 0.0, "mean_mm": 0.0, "p95_mm": 0.0}
    return {"precision_mm": _mean(precision), "recall_mm": _mean(recall),
            "mean_mm": float(np.nanmean([_mean(precision), _mean(recall)])), "p95_mm": float(np.percentile(both, 95))}


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else float("nan")


def nearest_ink(lines: np.ndarray) -> np.ndarray:
    """Per pixel, the distance (px) to the nearest ink line."""
    return ndimage.distance_transform_edt(~lines)


def signed_field(mask: np.ndarray) -> np.ndarray:
    """Signed distance (px) to a mask's outline: positive outside it, negative inside."""
    return ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)


def outline(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def boundary_scores(suit: np.ndarray, sketch: np.ndarray, where: np.ndarray, mm_per_px: float) -> dict[str, float]:
    """Signed outline error within `where`, mm: protrusion (how far the suit's outline lies outside the
    sketch's, red), deficit (how far the sketch's lies outside the suit's, blue), and their difference."""
    out = signed_field(sketch)[outline(suit) & where] * mm_per_px
    short = signed_field(suit)[outline(sketch) & where] * mm_per_px
    protrusion = float(np.clip(out, 0, None).mean()) if len(out) else 0.0
    deficit = float(np.clip(short, 0, None).mean()) if len(short) else 0.0
    return {"protrusion_mm": protrusion, "deficit_mm": deficit, "signed_boundary_error_mm": protrusion - deficit}


def limb_angle(mask: np.ndarray, rows: slice, side: str) -> float:
    """The angle (radians, + when it runs toward the image's right going down) of the outermost run of a mask
    on one side of the image ("image_left" or "image_right"), over `rows`: a hanging limb's lean."""
    centres, at = [], []
    for row in range(rows.start, rows.stop):
        filled = np.nonzero(mask[row])[0]
        if not len(filled):
            continue
        runs = np.split(filled, np.nonzero(np.diff(filled) > 1)[0] + 1)
        run = runs[0] if side == "image_left" else runs[-1]
        centres.append(run.mean())
        at.append(row)
    if len(at) < 2:
        raise SketchError(f"limb_angle: no {side} limb in rows {rows.start}..{rows.stop}")
    return float(np.arctan(np.polyfit(at, centres, 1)[0]))


def regions(bone_index: np.ndarray, bone_names: list[str], frame: Frame, entries: list[Mapping[str, Any]]) -> np.ndarray:
    """Per pixel, the index of the first region whose bones hold its nearest bone and whose band holds
    its height; -1 where none does."""
    heights = np.repeat(frame.height_of_rows()[:, None], frame.shape[1], axis=1)
    out = np.full(frame.shape, -1)
    for index, entry in enumerate(entries):
        bones = [bone_names.index(name) for name in entry["bones"]]
        hit = np.isin(bone_index, bones) & (heights >= entry["above_m"]) & (out < 0)
        out[hit] = index
    return out


def overlay(sketch: np.ndarray, suit: np.ndarray, lines: np.ndarray, edges: np.ndarray, to_line: np.ndarray,
            colours: Mapping[str, float], mm_per_px: float) -> np.ndarray:
    """RGB picture: shared silhouette light grey, sketch-only blue, suit-only red, ink dark grey, suit edges
    green (within near_mm of ink) shading to red (beyond far_mm)."""
    image = np.full(sketch.shape + (3,), 255, np.uint8)
    image[sketch & suit] = (232, 232, 232)
    image[sketch & ~suit] = (190, 215, 255)
    image[suit & ~sketch] = (255, 200, 200)
    image[lines] = (90, 90, 90)
    span = max(colours["far_mm"] - colours["near_mm"], 1e-9)
    t = np.clip((to_line[edges] * mm_per_px - colours["near_mm"]) / span, 0.0, 1.0)
    image[edges] = np.stack([220 * t, 170 * (1 - t), np.zeros_like(t)], axis=1).astype(np.uint8)
    return image
