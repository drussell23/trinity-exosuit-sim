"""
blender_mend.py -- faces with no area taken out of a mesh (Blender only).

A face standing less than a height (geometry.weld_m for the decals' ink, geometry.mend_m for the Unity
export) over its longest edge has a normal pointing nowhere: smart_project
gives it an island of its own, and the bake's ray from it misses the surface. The decals' ink (the font's
T-junctions) and the armour's bevel corners both leave them; each was a bake hole with no texel of its part
within reach.
"""
from __future__ import annotations

import bmesh
import bpy


def _thin(face: bmesh.types.BMFace, weld_m: float) -> bool:
    """Whether the face stands less than weld_m over its longest edge."""
    return 2.0 * face.calc_area() < weld_m * max(e.calc_length() for e in face.edges)


def _needles(bm: bmesh.types.BMesh, weld_m: float) -> list[tuple[bmesh.types.BMEdge, bmesh.types.BMVert]]:
    """Every triangle standing less than weld_m over its longest edge (its third corner lies on that edge: a
    T-junction the font's tessellation leaves): the edge and that corner."""
    found = []
    for face in bm.faces:
        if len(face.verts) == 3 and _thin(face, weld_m):
            longest = max(face.edges, key=lambda e: e.calc_length())
            found.append((longest, next(v for v in face.verts if v not in longest.verts)))
    return found


def _mend(bm: bmesh.types.BMesh, edge: bmesh.types.BMEdge, corner: bmesh.types.BMVert) -> None:
    """A T-junction mended: the edge split where the corner lies on it and the new point merged into the
    corner, so the needle between them closes and the face across the edge takes the corner in."""
    start, end = (v.co for v in edge.verts)
    t = (corner.co - start).dot(end - start) / max((end - start).length_squared, 1e-30)
    _, made = bmesh.utils.edge_split(edge, edge.verts[0], min(max(t, 0.0), 1.0))
    bmesh.ops.pointmerge(bm, verts=[made, corner], merge_co=corner.co)


def tidy(bm: bmesh.types.BMesh, weld_m: float, every: bool) -> None:
    """Faces with no area taken out: edges under weld_m dissolved (the font's coincident outline points and
    its corner facets), then each T-junction's needle mended (_mend). Each such face was its own sub-texel UV
    island, a bake hole with no texel of its part near. every: triangulate every face first (the decals' ink);
    else only the thin ones, so the armour keeps its quads. (Turning the needle's edge instead folded closed
    ink: 46 needles became 865.)"""
    for _ in range(4):
        bmesh.ops.dissolve_degenerate(bm, dist=weld_m, edges=bm.edges[:])
        bmesh.ops.triangulate(bm, faces=bm.faces[:] if every else [f for f in bm.faces if _thin(f, weld_m)])
        needles = _needles(bm, weld_m)
        if not needles:
            return
        for edge, corner in needles:
            if edge.is_valid and corner.is_valid and corner not in edge.verts:
                _mend(bm, edge, corner)


def tidy_object(obj: bpy.types.Object, weld_m: float) -> None:
    """The object's mesh mended in place (tidy, its quads kept); every attribute of the faces left rides along."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    tidy(bm, weld_m, every=False)
    bm.to_mesh(obj.data)
    bm.free()
