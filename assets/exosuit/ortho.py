"""
ortho.py -- the generated suit drawn orthographically into a pixel grid, in numpy (no Blender).

The reference sheets are orthographic line art on a ruler; to compare the suit with them it is drawn
the same way, at the sheet's own scale and floor:

- raster() covers every pixel whose centre lies in a triangle (edge functions, vectorised over
  triangles of one box size) and keeps, per pixel, the nearest triangle's part: an id buffer with -1
  where nothing is drawn;
- boundaries() marks where the visible part changes: the outline, and every plate's edge where it
  meets another part (what a line drawing inks);
- nearest_bone() gives each pixel the rig bone whose projection lies nearest, so the sketch and the
  suit can be cut into the same anatomical regions.

Suit coordinates are metres, Z up, facing -Y (design.py). A camera maps a point to (u, depth): u runs
to the image's right, smaller depth is nearer the camera.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# camera: (unit vector to the image's right, unit vector away from the camera)
CAMERAS = {
    "front": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),    # from -Y: the suit's left (+x) on the image's right
    "back": ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),   # from +Y
    "left": ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),    # from +x (its left side): its front (-Y) on the left
    "top": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),     # from above: its back (+Y) at the image's top
}
NOTHING = -1


@dataclass(frozen=True)
class Frame:
    """Where the suit lands on the image: pixels per metre, the row of height 0 along the image's up (the floor's; from
    above, y = 0), the column of u = 0."""
    px_per_m: float
    floor_row: float
    centre_col: float
    shape: tuple[int, int]

    def shifted(self, columns: int) -> "Frame":
        return Frame(self.px_per_m, self.floor_row, self.centre_col + columns, self.shape)

    def height_of_rows(self) -> np.ndarray:
        """The height (m) each row of the image shows."""
        return (self.floor_row - np.arange(self.shape[0]) - 0.5) / self.px_per_m


def triangles(meshes: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Every face of every mesh fanned into triangles: (N, 3, 3) corners and the index of the owning mesh."""
    corners, owners = [], []
    for index, mesh in enumerate(meshes):
        vertices = np.asarray(mesh.vertices, float)
        fans = [(face[0], face[k], face[k + 1]) for face in mesh.faces for k in range(1, len(face) - 1)]
        if fans:
            corners.append(vertices[np.asarray(fans)])
            owners.append(np.full(len(fans), index))
    if not corners:
        return np.zeros((0, 3, 3)), np.zeros(0, int)
    return np.concatenate(corners), np.concatenate(owners)


def project(points: np.ndarray, camera: str, frame: Frame) -> np.ndarray:
    """Points (..., 3) in suit metres to (..., 3): image column, image row, depth (m)."""
    right, away = (np.asarray(v) for v in CAMERAS[camera])
    column = frame.centre_col + (points @ right) * frame.px_per_m
    row = frame.floor_row - (points @ np.cross(right, away)) * frame.px_per_m
    return np.stack([column, row, points @ away], axis=-1)


def _centres(drawn: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """For triangles whose pixel box is at most size x size: every candidate pixel (n, k, 2: column, row)
    and its centre's barycentric weights (n, k, 3)."""
    first = np.ceil(drawn[:, :, :2].min(axis=1) - 0.5).astype(int)    # the first pixel centre in the box
    steps = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1).reshape(-1, 2)
    pixels = first[:, None, :] + steps[None, :, :]
    centre = pixels + 0.5
    a, b, c = (drawn[:, k, None, :2] for k in range(3))
    area = _cross2(b - a, c - a)
    weights = np.stack([_cross2(c - b, centre - b), _cross2(a - c, centre - c), _cross2(b - a, centre - a)], axis=-1)
    return pixels, weights / area[..., None]


def _cross2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def raster(corners: np.ndarray, owners: np.ndarray, camera: str, frame: Frame) -> np.ndarray:
    """The id buffer: per pixel whose centre a triangle covers, the owner of the nearest one; NOTHING elsewhere."""
    drawn = project(corners, camera, frame)
    flat = np.abs(_cross2(drawn[:, 1, :2] - drawn[:, 0, :2], drawn[:, 2, :2] - drawn[:, 0, :2])) > 1e-12
    drawn, owners = drawn[flat], owners[flat]
    box = np.ceil(drawn[:, :, :2].max(axis=1) - drawn[:, :, :2].min(axis=1)).astype(int).max(axis=1) + 2
    found = [_covered(drawn[box == size], owners[box == size], int(size)) for size in np.unique(box)]
    if not found:
        return np.full(frame.shape, NOTHING)
    return _nearest(*(np.concatenate(column) for column in zip(*found)), frame.shape)


def _covered(drawn: np.ndarray, owners: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pixels these triangles cover (centre inside or on an edge), their depths and owners."""
    pixels, weights = _centres(drawn, size)
    inside = np.all(weights >= -1e-9, axis=-1)
    depth = np.einsum("nkj,nj->nk", weights, drawn[:, :, 2])
    return pixels[inside], depth[inside], np.broadcast_to(owners[:, None], inside.shape)[inside]


def _nearest(pixels: np.ndarray, depth: np.ndarray, owner: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Z-buffer: each pixel keeps the owner of its nearest covering triangle."""
    column, row = pixels[:, 0], pixels[:, 1]
    inside = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
    flat, depth, owner = (row * shape[1] + column)[inside], depth[inside], owner[inside]
    order = np.lexsort((depth, flat))
    first = np.ones(len(order), bool)
    first[1:] = flat[order][1:] != flat[order][:-1]
    ids = np.full(shape[0] * shape[1], NOTHING)
    ids[flat[order][first]] = owner[order][first]
    return ids.reshape(shape)


def shift(ids: np.ndarray, columns: int) -> np.ndarray:
    """The id buffer moved `columns` to the right, NOTHING coming in."""
    out = np.full_like(ids, NOTHING)
    if columns >= 0:
        out[:, columns:] = ids[:, :ids.shape[1] - columns]
    else:
        out[:, :columns] = ids[:, -columns:]
    return out


def boundaries(ids: np.ndarray) -> np.ndarray:
    """Pixels where the visible part changes to the right or below (one pixel per boundary), outline included."""
    edge = np.zeros(ids.shape, bool)
    edge[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    edge[:-1, :] |= ids[:-1, :] != ids[1:, :]
    return edge


def nearest_bone(bones: Sequence[tuple[Sequence[float], Sequence[float]]], camera: str, frame: Frame) -> np.ndarray:
    """Per pixel, the index of the bone (head, tail in suit metres) whose projected segment lies nearest."""
    rows, cols = np.mgrid[0:frame.shape[0], 0:frame.shape[1]] + 0.5
    best, nearest = np.full(frame.shape, np.inf), np.zeros(frame.shape, int)
    for index, (head, tail) in enumerate(bones):
        a, b = (project(np.asarray(p, float), camera, frame)[:2] for p in (head, tail))
        span = b - a
        t = np.clip(((cols - a[0]) * span[0] + (rows - a[1]) * span[1]) / max(float(span @ span), 1e-12), 0.0, 1.0)
        distance = np.hypot(cols - a[0] - t * span[0], rows - a[1] - t * span[1])
        closer = distance < best
        best, nearest = np.where(closer, distance, best), np.where(closer, index, nearest)
    return nearest
