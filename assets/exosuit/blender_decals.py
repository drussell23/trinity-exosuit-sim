"""
blender_decals.py -- the suit's decals (inside Blender), from the visual profile's decals section.

A decal is a design (frames, bars, stripes, chevrons, warning triangles, barcodes and text, drawn in
its own plane: x right, y up, metres) placed on a named part at [u, v] of an orthographic view, as
the panels are (front and back: u = x, side: u = y, top: u = x and v = y; v = z otherwise). Its ink
is real geometry, ink_m thick: every vertex is cast along the view onto the part's finished surface
(bevels included) and set lift_m off it along the surface normal, so the decal hugs facets, crowns
and curves exactly. A decal that hangs off its part is refused, never left floating.

Text is set in Blender's built-in font, thickened by font_weight (a share of the text's height), so
no font file is needed and the decals are the same on every machine. A left copy is laid on the
right twin with the design flipped, then mirrored, so its text reads the right way round.
Decals are visual only: in MuJoCo they are drawn, never felt, like every other part.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import blender_mend
import geometry as g
from design import CAST_FROM_M, LEFT, RIGHT, VIEW_AXES, VIEW_PLANE, Part, decal_ink, decal_target, mirrored_name

ALIGN = {"left": "LEFT", "center": "CENTER", "right": "RIGHT"}


def text_ink(element: Mapping[str, Any], decals: Mapping[str, Any]) -> g.Mesh:
    """A text element as closed ink in the decal's plane: the built-in font, centred on its line at `at`."""
    curve = bpy.data.curves.new("decal_text", "FONT")
    curve.body, curve.size = element["text"], element["height"]
    curve.align_x, curve.align_y = ALIGN[element["align"]], "CENTER"
    curve.space_character = element["spacing"]
    curve.offset = decals["font_weight"] * element["height"]
    curve.extrude = 0.5 * decals["ink_m"]
    holder = bpy.data.objects.new("decal_text", curve)
    bpy.context.scene.collection.objects.link(holder)
    evaluated = holder.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    (ax, ay), z0 = element["at"], (element["layer"] + 0.5) * decals["ink_m"]
    ink = g.Mesh([(v.co.x + ax, v.co.y + ay, v.co.z + z0) for v in mesh.vertices],
                 [tuple(p.vertices) for p in mesh.polygons])
    evaluated.to_mesh_clear()
    bpy.data.objects.remove(holder)
    bpy.data.curves.remove(curve)
    return ink


def design_ink(elements: list, decals: Mapping[str, Any]) -> dict[str, g.Mesh]:
    """A design's ink by material: shapes from the design module, text from the font."""
    by_material: dict[str, g.Mesh] = {}
    for element in elements:
        ink = decal_ink(element, decals["ink_m"])
        ink = text_ink(element, decals) if ink is None else ink
        by_material[element["material"]] = by_material.get(element["material"], g.Mesh([], [])) + ink
    return by_material


def _bm(mesh: g.Mesh) -> bmesh.types.BMesh:
    bm = bmesh.new()
    verts = [bm.verts.new(v) for v in mesh.vertices]
    for face in mesh.faces:
        bm.faces.new([verts[i] for i in face])
    return bm


def _mesh(bm: bmesh.types.BMesh) -> g.Mesh:
    bm.verts.index_update()
    out = g.Mesh([tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces])
    bm.free()
    return out


def tidy(mesh: g.Mesh, weld_m: float) -> g.Mesh:
    """The mesh with its faces of no area taken out (blender_mend.tidy)."""
    bm = _bm(mesh)
    blender_mend.tidy(bm, weld_m, every=True)
    return _mesh(bm)


def fine(ink: g.Mesh, max_edge_m: float, weld_m: float) -> g.Mesh:
    """The ink cut into triangles no edge of which is longer than max_edge_m, so that once each vertex is
    cast onto a curved part no straight edge between two of them cuts under the surface; tidied (blender_mend.tidy)
    before and after the cut."""
    bm = _bm(ink)
    blender_mend.tidy(bm, weld_m, every=True)
    for _ in range(32):
        long = [e for e in bm.edges if e.calc_length() > max_edge_m]
        if not long:
            break
        # use_single_edge: a face with one cut edge is split from the new vertex; left a quad with three corners
        # in a line, triangulating it could join them into a needle
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1, use_grid_fill=True, use_single_edge=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    blender_mend.tidy(bm, weld_m, every=True)
    return _mesh(bm)


def _plane_point(placement: Mapping[str, Any], x: float, y: float, factor: float) -> Vector:
    """Where a design point (x, y) lies on the view's plane, before the cast."""
    right, up, _ = (Vector(a) for a in VIEW_AXES[placement["view"]])
    u_axis, v_axis = (Vector(a) for a in VIEW_PLANE[placement["view"]])
    spin = math.radians(placement["spin_deg"])
    sx, sy = x * math.cos(spin) - y * math.sin(spin), x * math.sin(spin) + y * math.cos(spin)
    u, v = placement["at"]
    return (u * u_axis + v * v_axis) * factor + (sx * right + sy * up) * placement["scale"] * factor


def _heights(ink: g.Mesh, placement: Mapping[str, Any], factor: float, lift_m: float) -> list[float]:
    """Each ink vertex's height over the part: lift_m plus its depth in the stacked ink."""
    return [lift_m + z * placement["scale"] * factor for _, _, z in ink.vertices]


def lay(ink: g.Mesh, placement: Mapping[str, Any], target: BVHTree, flip: bool, factor: float,
        lift_m: float) -> g.Mesh:
    """Cast each ink vertex along the view onto the target and raise it lift_m plus its depth off the surface."""
    into = Vector(VIEW_AXES[placement["view"]][2])
    laid = []
    for (x, y, _), height in zip(ink.vertices, _heights(ink, placement, factor, lift_m)):
        start = _plane_point(placement, -x if flip else x, y, factor) - into * CAST_FROM_M
        hit, normal, _, _ = target.ray_cast(start, into, 2.0 * CAST_FROM_M)
        if hit is None:
            raise ValueError(f"decal {placement['name']} hangs off its part at ({x:.4f}, {y:.4f})")
        laid.append(tuple(hit + normal * height))
    return g.Mesh(laid, ink.faces)


def settle(mesh: g.Mesh, heights: list[float], target: BVHTree) -> g.Mesh:
    """Ink mirrored from the right twin, put back at its heights over the left part's own surface: the parts
    are mirrors as generated, but their bevels are not exactly (up to half a millimetre at a boot's heel)."""
    settled = []
    for point, height in zip(mesh.vertices, heights):
        nearest, normal, _, _ = target.find_nearest(Vector(point))
        settled.append(tuple(nearest + normal * height))
    return g.Mesh(settled, mesh.faces)


def _surfaces(objects: list[bpy.types.Object]) -> Callable[[str], BVHTree]:
    """The finished surface (modifiers applied) of a part by name, built once per part."""
    found, trees = {o.name: o for o in objects}, {}
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def surface(name: str) -> BVHTree:
        if name not in trees:
            trees[name] = BVHTree.FromObject(found[name], depsgraph)
        return trees[name]
    return surface


INK_ROLE = "ink_role"   # face attribute of decal ink: 1 cap (faces the way its part's surface does), 2 wall, 3 underside
CAP, WALL, UNDER = 1, 2, 3


def mark_roles(obj: bpy.types.Object, target: BVHTree, cap_min_cos: float) -> None:
    """Each ink face's role, by its normal against its part's surface normal under it: within cap_min_cos of
    it a cap, of its opposite an underside, else a wall (blender_uv lays the walls onto their caps' edges:
    ink_m tall, they are thinner than a texel and would bake as holes)."""
    turn = obj.matrix_world.to_3x3()
    roles = []
    for poly in obj.data.polygons:
        _, normal, _, _ = target.find_nearest(obj.matrix_world @ poly.center)
        along = (turn @ poly.normal).normalized().dot(normal)
        roles.append(CAP if along >= cap_min_cos else UNDER if along <= -cap_min_cos else WALL)
    obj.data.attributes.new(INK_ROLE, "INT", "FACE").data.foreach_set("value", roles)


def build(profile: Mapping[str, Any], height_m: float, objects: list[bpy.types.Object],
          make: Callable[[Part], bpy.types.Object]) -> list[bpy.types.Object]:
    """Every placed decal as one object per (placement, side, material), on its part's segment."""
    decals, factor = profile["decals"], height_m / profile["nominal_height_m"]
    surface, segments, made = _surfaces(objects), {o.name: o["segment"] for o in objects}, []
    for placement in decals["placements"]:
        inks = design_ink(decals["designs"][placement["design"]], decals)
        for side in placement["sides"]:
            target, flip = decal_target(set(segments), placement, side)
            for material, ink in inks.items():
                ink = fine(ink, decals["max_edge_m"], profile["geometry"]["weld_m"])
                mesh = lay(ink, placement, surface(target), flip, factor, decals["lift_m"] * factor)
                name, segment = f"{placement['name']}_{material}", segments[target]
                if flip:
                    heights = _heights(ink, placement, factor, decals["lift_m"] * factor)
                    mesh = settle(g.mirror_x(mesh), heights, surface(mirrored_name(target)))
                    name, segment = name + LEFT, mirrored_name(segment)
                elif target.endswith(RIGHT):
                    name += RIGHT
                mesh = tidy(mesh, profile["geometry"]["weld_m"] * factor)   # laid across a curve, a thin face can thin to nothing
                made.append(make(Part(name, segment, material, g.outward(mesh), origin=f"decal:{placement['name']}")))
                mark_roles(made[-1], surface(mirrored_name(target) if flip else target), decals["cap_min_cos"])
    return made
