#!/usr/bin/env python3
"""
measure_centre_of_pressure.py -- the suit's projected areas and centres of pressure, for suit_spec.yaml's
aerodynamics.bluff_body (docs/specs/step4_mujoco_flight.md §7.1).

The built look (config/suit_visual_profile.yaml, pure Python, no Blender) is drawn orthographically from the front, the
side and above at the reference sheets' own scale (assets/exosuit/ortho.py). Each view gives an area and its centroid
in the suit frame (x left, y up, z forward, from the soles' midpoint): a force from flow along the view's axis acts
through that centroid.

The uncertainty is half a pixel plus the furthest any centroid moves between the rest pose and the extremes of
telemetry.yaml's limb poses. The drawn suit is not posed here, so that part is measured on the collision shapes.

Prints the YAML block; the physics reads only the spec.

Usage: python scripts/measure_centre_of_pressure.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_shape as shape  # noqa: E402  (puts the repo and assets/exosuit on the path)
import ortho  # noqa: E402
from backend.sim3d.frames import from_mujoco  # noqa: E402
from backend.sim3d.model import SUIT_CONTACT, build_model  # noqa: E402
from backend.stream.config import load_stream_config  # noqa: E402

ROUND_RINGS = 64          # facets round a capsule: its outline within r (1 - cos(pi / 64)), about 0.1 mm
SHAFT_ROWS = 24           # rows along a capsule's shaft


class View(NamedTuple):
    camera: str
    sheet: str            # whose ruler sets the scale (sketch_fit.yaml sheets)
    axes: tuple[int, int]  # the suit-frame axes its centroid gives, in the spec's order


VIEWS = {"front": View("front", "panel_map", (0, 1)), "side": View("left", "side_views", (2, 1)),
         "top": View("top", "panel_map", (0, 2))}


@dataclass(frozen=True)
class Silhouette:
    area_m2: float
    centroid_m: np.ndarray   # suit frame, the view's two axes


def look_from_suit(points: np.ndarray) -> np.ndarray:
    """Suit frame (y up, z forward) to the look's (z up, facing -y)."""
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


def silhouette(corners: np.ndarray, view: View, px_per_m: float) -> Silhouette:
    """The covered pixels' area and mean, of triangles in the look's frame."""
    unit = ortho.project(corners, view.camera, ortho.Frame(px_per_m, 0.0, 0.0, (0, 0)))[..., :2].reshape(-1, 2)
    low, high = np.floor(unit.min(axis=0)) - 1.0, np.ceil(unit.max(axis=0)) + 1.0
    columns, rows = (high - low).astype(int)
    frame = ortho.Frame(px_per_m, -low[1], -low[0], (int(rows), int(columns)))
    row, column = np.nonzero(ortho.raster(corners, np.zeros(len(corners), int), view.camera, frame) >= 0)
    across, up = (column.mean() + 0.5 - frame.centre_col) / px_per_m, (frame.floor_row - row.mean() - 0.5) / px_per_m
    right, away = (np.asarray(v) for v in ortho.CAMERAS[view.camera])
    at = across * right + up * np.cross(right, away)               # the look's frame, 0 along the view's axis
    suit = np.array([at[0], at[2], -at[1]])
    return Silhouette(len(row) / px_per_m ** 2, suit[list(view.axes)])


def scales(cfg: Mapping[str, Any]) -> dict[str, float]:
    """Each view's pixels per metre, read off its sheet's ruler."""
    found = {sheet: shape.fit.ruler(np.asarray(Image.open(shape.ROOT / path).convert("L"), float), cfg["ruler"]).px_per_m
             for sheet, path in cfg["sheets"].items()}
    return {name: found[view.sheet] for name, view in VIEWS.items()}


def _quads(grid: np.ndarray) -> np.ndarray:
    """The triangles of a (rows, columns, 3) grid of points."""
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], axis=-2), np.stack([a, c, d], axis=-2)]).reshape(-1, 3, 3)


def _capsule(radius: float, half_length: float) -> np.ndarray:
    """A capsule along z. The shaft is cut into rows, since the rasterizer pays for each triangle's bounding square."""
    cap = np.linspace(0.0, np.pi / 2.0, ROUND_RINGS // 4 + 1)
    shaft = np.linspace(half_length, -half_length, SHAFT_ROWS + 1)
    rings = np.concatenate([radius * np.sin(cap), np.full(SHAFT_ROWS - 1, radius), radius * np.sin(cap[::-1])])
    heights = np.concatenate([half_length + radius * np.cos(cap), shaft[1:-1], -half_length - radius * np.cos(cap[::-1])])
    turn = np.linspace(0.0, 2.0 * np.pi, ROUND_RINGS + 1)
    return _quads(np.stack([np.outer(rings, np.cos(turn)), np.outer(rings, np.sin(turn)),
                            np.broadcast_to(heights[:, None], (len(rings), len(turn)))], axis=-1))


def _box(half: np.ndarray) -> np.ndarray:
    faces = []
    for axis in range(3):
        u, v = np.eye(3)[(axis + 1) % 3] * half, np.eye(3)[(axis + 2) % 3] * half
        for sign in (-1.0, 1.0):
            centre = sign * np.eye(3)[axis] * half
            faces.append(_quads(np.array([[centre - u - v, centre - u + v], [centre + u - v, centre + u + v]])))
    return np.concatenate(faces)


def posed_shapes(model: mujoco.MjModel, targets: Mapping[str, float]) -> np.ndarray:
    """The collision shapes' triangles in the look's frame, the hinges at `targets` (rad), the torso as at rest."""
    data = mujoco.MjData(model)
    for joint, angle in targets.items():
        data.joint(joint).qpos[0] = angle
    mujoco.mj_kinematics(model, data)
    found = []
    for g in (g for g in range(model.ngeom) if int(model.geom_contype[g]) == SUIT_CONTACT["contype"]
              and int(model.geom_conaffinity[g]) == SUIT_CONTACT["conaffinity"]):
        size = model.geom_size[g]
        local = _capsule(size[0], size[1]) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else _box(size)
        world = local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        found.append(np.apply_along_axis(from_mujoco, -1, world))
    return look_from_suit(np.concatenate(found))


def extremes(poses: Mapping[str, Mapping[str, Any]]) -> Iterator[tuple[str, dict[str, float]]]:
    """The far end of every limb pose; both ends of one that swings."""
    for name, pose in poses.items():
        for sign in ((1.0, -1.0) if pose["frequency_hz"] else (1.0,)):
            yield f"{name} {sign:+.0f}", {j: sign * t for j, t in zip(pose["joints"], pose["target_rad"])}


def pose_shifts(spec: Mapping[str, Any], poses: Mapping[str, Any], px_per_m: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """How far each view's centroid moves from the rest pose to each extreme (m), on the collision shapes."""
    model = build_model(spec)
    rest = {name: silhouette(posed_shapes(model, {}), view, px_per_m[name]) for name, view in VIEWS.items()}
    out = {}
    for pose, targets in extremes(poses):
        corners = posed_shapes(model, targets)
        out[pose] = {name: float(np.linalg.norm(silhouette(corners, view, px_per_m[name]).centroid_m - rest[name].centroid_m))
                     for name, view in VIEWS.items()}
    return out


def look_views(spec: Mapping[str, Any], px_per_m: Mapping[str, float]) -> dict[str, Silhouette]:
    """The built look's silhouette in each view."""
    suit = shape.design.generate(shape.load_visual_profile(), shape.skeleton.rig(spec))
    corners = ortho.triangles([part.mesh for part in suit.parts])[0]
    return {name: silhouette(corners, view, px_per_m[name]) for name, view in VIEWS.items()}


def uncertainty_m(shifts: Mapping[str, Mapping[str, float]], px_per_m: Mapping[str, float]) -> float:
    """Half the coarsest pixel plus the furthest shift."""
    return 0.5 / min(px_per_m.values()) + max(m for by_view in shifts.values() for m in by_view.values())


def main() -> None:
    spec, px_per_m = shape.load_suit_spec(), scales(shape.load_sketch_fit())
    shifts = pose_shifts(spec, load_stream_config()["pilot"]["poses"], px_per_m)
    for pose, by_view in shifts.items():
        print(f"# {pose:22s} " + "  ".join(f"{name} {1000.0 * m:.1f} mm" for name, m in by_view.items()))
    views = look_views(spec, px_per_m)
    print("projected_area_m2: {" + ", ".join(f"{n}: {s.area_m2:.4f}" for n, s in views.items()) + "}")
    print("centre_of_pressure_m: {" + ", ".join(f"{n}: [{s.centroid_m[0]:.4f}, {s.centroid_m[1]:.4f}]" for n, s in views.items()) + "}")
    print(f"cop_uncertainty_m: {uncertainty_m(shifts, px_per_m):.4f}")


if __name__ == "__main__":
    main()
