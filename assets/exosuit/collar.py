"""
collar.py -- a plate's top edge cut clear of the parts a bone turns (the gorget under the turning helmet).

The bone turns about its head through every pose of the fit section's pose_boxes for it: a grid of step_deg over
each axis's span, ends and zero included, every combination (the compound corners too), as XYZ Euler angles the
way Blender applies them. The moving hard parts' surfaces, sampled every sample_m, are swept through them; wherever
a swept point stands in the plate's column -- at its own height and angle round the chain, between the plate's inner
face less the clearance and its outer face plus it -- the plate's top there must stay the clearance below the
point. The top edge is the lowest such height in each rim_step_deg bin, widened by a min filter smooth_deg wide and
smoothed by a moving mean no wider (a mean of a min filter at least as wide never rises above a bound), so any
angle between bins is cut too. The plate is refused rather than cut below its floor: what turns there cannot clear it.
"""
from __future__ import annotations

import hashlib
import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np

import geometry as g
import ortho


class CollarError(ValueError):
    """A collar the turning parts would have to cut below its floor."""


_RIMS: dict[str, tuple[tuple[float, float], ...]] = {}    # rim()'s results by a digest of everything it reads


def _span(low: float, high: float, step: float) -> list[float]:
    """low..high every step at most, ends included, and zero when it lies inside."""
    values = set(np.linspace(low, high, max(2, math.ceil((high - low) / step) + 1)).round(9).tolist())
    return sorted(values | ({0.0} if low < 0.0 < high else set()))


def grid_poses(box: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    """Every pose of a pose box on its step_deg grid: (x, y, z) degrees."""
    return list(itertools.product(*(_span(low, high, box["step_deg"]) for low, high in box["deg"])))


def corner_poses(box: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    """A pose box's ends and zero on each axis, every combination but rest: the cardinal turns and the compound
    corners (yaw, nod and tilt at once), what the fit check holds the armour to."""
    ends = [sorted({low, high} | ({0.0} if low < 0.0 < high else set())) for low, high in box["deg"]]
    return [pose for pose in itertools.product(*ends) if any(pose)]


def surface_points(meshes: Sequence[g.Mesh], spacing: float) -> np.ndarray:
    """Points over every face of the meshes, no two neighbours further apart than `spacing`."""
    corners = ortho.triangles(meshes)[0]
    if not len(corners):
        return np.zeros((0, 3))
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    counts = np.maximum(np.ceil(edges / spacing).astype(int), 1)
    found = []
    for n in np.unique(counts):
        steps = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
        found.append(np.einsum("kc,tcd->tkd", steps, corners[counts == n]).reshape(-1, 3))
    return np.concatenate(found)


def _table(chain: Any, plate: g.Plate, heights: np.ndarray, thetas: np.ndarray) -> dict[str, np.ndarray]:
    """The plate's column on a (height, angle) grid: the outline point and outward normal there (the chain's own
    frame), and the inner and outer faces' offsets along it."""
    sections = [chain.profile(z) for z in heights]
    at = np.array([[g.section_point(s, t) for t in thetas] for s in sections])
    normal = np.array([[g.outward_normal(s, t) for t in thetas] for s in sections])
    v = np.clip((heights - plate.z[0]) / (plate.z[1] - plate.z[0]), 0.0, 1.0)
    inner = np.array([g.standoff(plate, f) for f in v])[:, None]
    centre = np.array([[s[3], s[4]] for s in sections])
    return {"at": at, "normal": normal, "inner": inner, "outer": inner + plate.thickness + plate.crown, "centre": centre}


def _in_column(local: np.ndarray, table: Mapping[str, np.ndarray], grid: tuple[float, float, float], clearance: float) -> tuple[np.ndarray, np.ndarray]:
    """Which local points (chain frame) stand in the plate's column, with each one's angle bin."""
    z_low, z_step, t_step = grid
    rows = np.clip(np.rint((local[:, 2] - z_low) / z_step).astype(int), 0, len(table["centre"]) - 1)
    off = local[:, :2] - table["centre"][rows]
    theta = np.degrees(np.arctan2(-off[:, 0], -off[:, 1]))
    bins = np.rint((theta + 180.0) / t_step).astype(int) % table["at"].shape[1]
    reach = ((local[:, :2] - table["at"][rows, bins]) * table["normal"][rows, bins]).sum(axis=1)
    return (reach >= table["inner"][rows, 0] - clearance) & (reach <= table["outer"][rows, 0] + clearance), bins


def _reachable(points: np.ndarray, pivot: np.ndarray, table: Mapping[str, np.ndarray], heights: np.ndarray,
               frame: tuple[np.ndarray, np.ndarray, float], clearance: float) -> np.ndarray:
    """Which points any turn about the pivot could bring into the column: a turn keeps a point's distance from
    the pivot, so only those between the column's nearest and furthest distances (less and plus the clearance);
    and a turn of at most `frame`'s angle (rad) tips a point's direction from the pivot no further, so only
    those it can bring down to the column's top."""
    rotation, origin, turn = frame
    faces = [table["at"] + table["normal"] * table[side][:, :, None] for side in ("inner", "outer")]
    column = np.concatenate([np.dstack([f, np.broadcast_to(heights[:, None, None], f.shape[:2] + (1,))]).reshape(-1, 3)
                             for f in faces]) @ rotation.T + origin
    spread = np.linalg.norm(column - pivot, axis=1)
    reach = np.linalg.norm(points - pivot, axis=1)
    from_down = np.arccos(np.clip((pivot[2] - points[:, 2]) / np.maximum(reach, 1e-12), -1.0, 1.0))
    lowest = pivot[2] - reach * np.cos(np.maximum(from_down - turn, 0.0))
    return (reach >= spread.min() - clearance) & (reach <= spread.max() + clearance) & (lowest <= column[:, 2].max() + clearance)


def turn_angle(turns: Sequence[np.ndarray]) -> float:
    """The largest angle (rad) any of the turns turns through."""
    return float(max(np.arccos(np.clip((np.trace(t) - 1.0) / 2.0, -1.0, 1.0)) for t in turns))


def _lowest(points: np.ndarray, turns: list[np.ndarray], pivot: np.ndarray, chain: Any, plate: g.Plate,
            spec: Mapping[str, Any]) -> np.ndarray:
    """Per angle bin, the lowest height a swept point stands in the column, less the clearance (z[1] where none)."""
    clearance, step = spec["collar_clearance_m"], spec["rim_step_deg"]
    heights = np.arange(plate.z[0] - clearance, plate.z[1] + clearance + spec["sample_m"], spec["sample_m"])
    thetas = np.arange(-180.0, 180.0, step)
    table, grid = _table(chain, plate, heights, thetas), (heights[0], spec["sample_m"], step)
    rotation, origin = np.asarray(chain.matrix), np.asarray(chain.origin)
    points = points[_reachable(points, pivot, table, heights, (rotation, origin, turn_angle(turns)), clearance)]
    top = np.full(len(thetas), plate.z[1])
    for turn in turns:
        local = ((points - pivot) @ turn.T + pivot - origin) @ rotation
        local = local[(local[:, 2] >= heights[0]) & (local[:, 2] <= heights[-1])]
        inside, bins = _in_column(local, table, grid, clearance)
        np.minimum.at(top, bins[inside], local[inside, 2] - clearance)
    return top


def _smoothed(top: np.ndarray, width: int) -> np.ndarray:
    """A min filter `width` bins wide (wrapping), then a moving mean as wide: never above any bin's bound."""
    half = width // 2
    rolled = np.stack([np.roll(top, k) for k in range(-half, half + 1)])
    low = rolled.min(axis=0)
    return np.stack([np.roll(low, k) for k in range(-half, half + 1)]).mean(axis=0)


def rim(meshes: Sequence[g.Mesh], pivot: Sequence[float], boxes: Sequence[Mapping[str, Any]], chain: Any,
        plate: g.Plate, spec: Mapping[str, Any]) -> tuple[tuple[float, float], ...]:
    """The plate's top_curve: (theta, z) every rim_step_deg, cut clear of `meshes` turning about `pivot` through
    every pose of `boxes`. Refused if it would fall below gorget_min_height_m anywhere. A rim already cut from the
    same inputs in this process is given again (a design generated twice cuts it once)."""
    key = _digest(meshes, pivot, boxes, chain, plate, spec)
    if key not in _RIMS:
        _RIMS[key] = _cut(meshes, pivot, boxes, chain, plate, spec)
    return _RIMS[key]


def _digest(meshes: Sequence[g.Mesh], pivot: Sequence[float], boxes: Sequence[Mapping[str, Any]], chain: Any,
            plate: g.Plate, spec: Mapping[str, Any]) -> str:
    """Every input of a rim, hashed: the meshes' vertices and faces, the pivot, boxes, the chain (frame and spec),
    the plate and the collar spec."""
    sha = hashlib.sha256()
    for mesh in meshes:
        sha.update(np.asarray(mesh.vertices, float).tobytes())
        sha.update(np.asarray([len(face) for face in mesh.faces], np.int64).tobytes())   # faces of any size
        sha.update(np.asarray([k for face in mesh.faces for k in face], np.int64).tobytes())
    sha.update(repr((tuple(pivot), list(boxes), chain.matrix, chain.origin, chain.spec, plate, sorted(spec.items()))).encode())
    return sha.hexdigest()


def _cut(meshes: Sequence[g.Mesh], pivot: Sequence[float], boxes: Sequence[Mapping[str, Any]], chain: Any,
         plate: g.Plate, spec: Mapping[str, Any]) -> tuple[tuple[float, float], ...]:
    points, pivot_ = surface_points(meshes, spec["sample_m"]), np.asarray(pivot, float)
    turns = [np.asarray(g.euler(*pose)) for box in boxes for pose in grid_poses(box)]
    top = _smoothed(_lowest(points, turns, pivot_, chain, plate, spec), max(1, round(spec["smooth_deg"] / spec["rim_step_deg"])))
    thetas = np.arange(-180.0, 180.0, spec["rim_step_deg"])
    held = np.where(_spanned(plate, thetas), top, np.inf)
    if held.min() < spec["gorget_min_height_m"]:
        raise CollarError(f"clearing the turning parts would cut it to z {held.min():.4f} at {thetas[held.argmin()]:.0f} deg, "
                          f"below its floor {spec['gorget_min_height_m']}")
    return tuple((float(t), round(float(z), 5)) for t, z in zip(thetas, top))


def _spanned(plate: g.Plate, thetas: np.ndarray) -> np.ndarray:
    """Which angles the plate covers, at its foot or its top (a tapered plate's wider span)."""
    spans = [plate.degrees, plate.degrees_top or plate.degrees]
    low, high = min(min(s) for s in spans), max(max(s) for s in spans)
    if high - low >= 360.0:
        return np.ones(len(thetas), bool)
    return ((thetas - low) % 360.0) <= (high - low)
