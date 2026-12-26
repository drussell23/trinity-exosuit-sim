"""
blender_mujoco.py -- MuJoCo visual meshes (inside Blender): one single-object OBJ per (segment, material).

One object per file because MuJoCo's OBJ loader keeps every vertex but only the
first object's faces. Vertices are in the suit frame (Blender's own: Z up,
metres, origin at the soles), modifiers (bevels) applied, triangulated. Each
corner carries Blender's shading normal (smooth by angle, so bevels stay crisp):
without them MuJoCo averages normals across hard edges and smears every bevel.
parts.json lists how MuJoCo draws each file (display colour, glow, highlights);
a glowing material is drawn in its emission colour (MuJoCo has one glow level, mujoco_look.glow_emission).
scripts/build_suit_model.py folds parts.json into asset_manifest.json with each file's measured facts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import bpy
from mathutils import Matrix, Vector

from backend.asset_manifest import OBJ_DECIMALS, PARTS_DRAFT


def linear_to_srgb(value: float) -> float:
    """Blender colours are linear; MuJoCo's rgba is display (sRGB) colour."""
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1.0 / 2.4) - 0.055


def look(spec: Mapping[str, Any], colour: tuple, glows: bool, mujoco: Mapping[str, float]) -> dict:
    """A PBR material as MuJoCo's simpler model draws it (the profile's mujoco_look says how)."""
    specular = mujoco["specular_base"] + mujoco["specular_per_metallic"] * spec["metallic"]
    return {"rgba": [round(linear_to_srgb(c), 4) for c in colour] + [1.0],
            "emission": mujoco["glow_emission"] if glows else 0.0,
            "specular": round(min(specular, 1.0), 3), "shininess": round(1.0 - spec["roughness"], 3)}


NORMAL_DECIMALS = 4  # a unit normal to 1e-4: finer than any shading difference, and repeats dedupe


def _face(triangle: Any, offset: int, rotation: Matrix, normals: dict) -> str:
    """One triangle as an OBJ face line, each corner with its (deduplicated) shading normal."""
    corners = []
    for vertex, normal in zip(triangle.vertices, triangle.split_normals):
        key = tuple(round(c, NORMAL_DECIMALS) + 0.0 for c in (rotation @ Vector(normal)).normalized())
        corners.append(f"{offset + vertex}//{normals.setdefault(key, len(normals) + 1)}")
    return "f " + " ".join(corners)


def write_obj(objects: list[bpy.types.Object], path: Path) -> None:
    """Every piece as one OBJ object."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices, faces, normals, offset = [], [], {}, 1
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        points = [obj.matrix_world @ v.co for v in mesh.vertices]
        vertices += [f"v {p.x:.{OBJ_DECIMALS}f} {p.y:.{OBJ_DECIMALS}f} {p.z:.{OBJ_DECIMALS}f}" for p in points]
        rotation = obj.matrix_world.to_3x3().inverted_safe().transposed()   # normals move by the inverse transpose
        faces += [_face(t, offset, rotation, normals) for t in mesh.loop_triangles]
        offset += len(mesh.vertices)
        evaluated.to_mesh_clear()
    lines = [f"o {path.parent.name}_{path.stem}", *vertices,
             *(f"vn {x:.{NORMAL_DECIMALS}f} {y:.{NORMAL_DECIMALS}f} {z:.{NORMAL_DECIMALS}f}" for x, y, z in normals),
             *faces]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export(objects: list[bpy.types.Object], out_dir: Path, profile: Mapping[str, Any]) -> list[Path]:
    root, parts, written = out_dir / "mujoco", [], []
    for segment, name in sorted({(o["segment"], o["material"]) for o in objects}):
        path = root / segment / f"{name}.obj"
        write_obj([o for o in objects if o["segment"] == segment and o["material"] == name], path)
        spec = profile["materials"][name]
        glows = spec["emission"] is not None
        colour = tuple(spec["emission"]["color"] if glows else spec["color"])
        parts.append({"segment": segment, "material": name, "file": path.relative_to(root).as_posix(),
                      **look(spec, colour, glows, profile["mujoco_look"])})
        written.append(path)
    draft = root / PARTS_DRAFT
    draft.write_text(json.dumps({"parts": parts}, indent=2) + "\n")
    return [*written, draft]
