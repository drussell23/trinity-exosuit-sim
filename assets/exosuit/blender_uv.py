"""
blender_uv.py -- the Unity mesh's UVs, packed by weighted texel density (export.uv_texel_weights).

Each part's copy is tagged with its weight (material x segment), its index and whether its material is
held to the texel floor before the join. After smart_project, every UV island is scaled to a uniform density
times its weight (less when its faces turn toward their bone: plate undersides), then all islands are packed
without overlap; the floored islands (decal ink) are then scaled up and everything packed again until they
are no coarser than the floor, each part on its own (report.floor_boosts). The measured density (mm per texel by region and part)
goes into the build report.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import bmesh
import bpy
from mathutils import kdtree
import numpy as np

from design import Bone
from report import base_weight, floor_boosts, island_weight, mm_per_texel

WEIGHT, PART = "texel_weight", "texel_part"   # face attributes: the weight goes once the UVs are measured, the part
                                               # stays for the bake (blender_projection strips it before export)
FLOORED = "texel_floored"                      # face attribute: the part's material is held to the texel floor
CHARTED, UV_LAYER = "uv_charted", "UVMap"       # face attribute: its UVs are the part's own flat map (lay_chart)
INK_ROLE, CAP, WALL = "ink_role", 1, 2         # decal ink faces (blender_decals.mark_roles): cap and wall
# smart_project's own angle limit, passed to it explicitly: a face up to this far off its projection plane
# shrinks by at most cos(limit), which bounds how far a real island's density can stray from the median
SMART_ANGLE = bpy.ops.uv.smart_project.get_rna_type().properties["angle_limit"].default


def lay_chart(mesh: bpy.types.Mesh, uv: Any) -> None:
    """A part's own flat map (design.Part.uv: per face, per corner, metres) written as its UVs, its faces marked:
    the unwrap keeps these islands. Its chamfers, added later, carry the map on over the edge they cut."""
    layer = mesh.uv_layers.new(name=UV_LAYER)
    layer.data.foreach_set("uv", np.asarray([corner for face in uv for corner in face], np.float32).ravel())
    mesh.attributes.new(CHARTED, "INT", "FACE").data.foreach_set("value", np.ones(len(mesh.polygons), np.int32))


def tag(copy: bpy.types.Object, source: bpy.types.Object, index: int, weights: Mapping[str, Any]) -> None:
    """Every face of a part's copy carries the part's base weight and its index among the parts."""
    faces = len(copy.data.polygons)
    weight = base_weight(source["material"], source["segment"], weights)
    floored = int(source["material"] in weights["floor"]["materials"])
    copy.data.attributes.new(WEIGHT, "FLOAT", "FACE").data.foreach_set("value", np.full(faces, weight, np.float32))
    copy.data.attributes.new(PART, "INT", "FACE").data.foreach_set("value", np.full(faces, index, np.int32))
    copy.data.attributes.new(FLOORED, "INT", "FACE").data.foreach_set("value", np.full(faces, floored, np.int32))


def _read(collection: Any, name: str, width: int, dtype: Any = np.float64) -> np.ndarray:
    values = np.empty(len(collection) * width, dtype)
    collection.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected components of `count` nodes joined by pairs (a[i], b[i]): each node's smallest member."""
    label = np.arange(count)
    while True:
        root_a, root_b = label[a], label[b]
        if np.array_equal(root_a, root_b):
            return label
        low, high = np.minimum(root_a, root_b), np.maximum(root_a, root_b)
        np.minimum.at(label, high, low)
        while not np.array_equal(label, label[label]):
            label = label[label]


def _edge_keys(mesh: bpy.types.Mesh, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per loop: its face, the loop after it round the face, and its edge's group: the same for two loops
    whose edge is one and whose two ends have the same UVs in both (an edge inside an island)."""
    start, total = _read(mesh.polygons, "loop_start", 1, np.int64), _read(mesh.polygons, "loop_total", 1, np.int64)
    face = np.repeat(np.arange(len(total)), total)
    following = np.arange(len(face)) + 1
    following[start + total - 1] = start
    vertex, edge = _read(mesh.loops, "vertex_index", 1, np.int64), _read(mesh.loops, "edge_index", 1, np.int64)
    flip = vertex > vertex[following]
    first, second = np.where(flip, following, np.arange(len(face))), np.where(flip, np.arange(len(face)), following)
    key = np.column_stack([edge, np.round(uv[first] * 1e7), np.round(uv[second] * 1e7)]).astype(np.int64)
    return face, following, np.unique(key, axis=0, return_inverse=True)[1].ravel()


def islands(mesh: bpy.types.Mesh, uv: np.ndarray) -> np.ndarray:
    """Each face's UV island: faces joined across an edge whose two ends have the same UVs in both."""
    face, _, group = _edge_keys(mesh, uv)
    order = np.argsort(group, kind="stable")
    same = group[order][1:] == group[order][:-1]
    return _components(len(mesh.polygons), face[order][:-1][same], face[order][1:][same])


def _widths(mesh: bpy.types.Mesh, uv: np.ndarray, island: np.ndarray, uv_area: np.ndarray) -> np.ndarray:
    """Each island's width in UV: 4 x area / boundary length (a square's side, a strip's own width, near
    nothing for a sliver however long), the boundary being the edges no other face of the island shares."""
    face, following, group = _edge_keys(mesh, uv)
    outline = np.bincount(group)[group] == 1
    length = np.where(outline, np.hypot(*(uv[following] - uv).T), 0.0)
    return 4.0 * uv_area / np.maximum(_per_island(length, island[face], len(uv_area)), 1e-30)


def _uv_areas(mesh: bpy.types.Mesh, uv: np.ndarray) -> np.ndarray:
    """Each face's area in UV space (the shoelace sum over its loops)."""
    start, total = _read(mesh.polygons, "loop_start", 1, np.int64), _read(mesh.polygons, "loop_total", 1, np.int64)
    following = np.arange(len(uv)) + 1
    following[start + total - 1] = start
    cross = uv[:, 0] * uv[following, 1] - uv[following, 0] * uv[:, 1]
    return 0.5 * np.abs(np.add.reduceat(cross, start))


def _per_island(values: np.ndarray, island: np.ndarray, count: int) -> np.ndarray:
    summed = np.zeros((count,) + values.shape[1:])
    np.add.at(summed, island, values)
    return summed


def _faces_bone(obj: bpy.types.Object, faces: np.ndarray, bones: Mapping[str, Bone]) -> list[Bone]:
    """These faces' bones: the vertex group of each one's first corner (every vertex is in its segment's group)."""
    names = [group.name for group in obj.vertex_groups]
    corner = _read(obj.data.polygons, "loop_start", 1, np.int64)[faces]
    vertex = _read(obj.data.loops, "vertex_index", 1, np.int64)[corner]
    return [bones[names[obj.data.vertices[int(v)].groups[0].group]] for v in vertex]


def _inward(centre: np.ndarray, normal: np.ndarray, bone: Bone) -> bool:
    """Whether an island's mean normal points toward its bone's axis (a plate's underside)."""
    head, tail = np.array(bone.head), np.array(bone.tail)
    axis = tail - head
    share = np.clip(np.dot(centre - head, axis) / max(np.dot(axis, axis), 1e-12), 0.0, 1.0)
    return float(np.dot(normal, centre - (head + share * axis))) < 0.0


def _facts(obj: bpy.types.Object, uv: np.ndarray, bones: Mapping[str, Bone]) -> dict[str, Any]:
    """Per island: 3D area (all of it, and its caps': the faces that will own texels, decal walls laid on their
    caps owning none), area-weighted centre and normal, base weight, part index, inward."""
    mesh = obj.data
    island = islands(mesh, uv)
    _, island = np.unique(island, return_inverse=True)
    count, area = int(island.max()) + 1, _read(mesh.polygons, "area", 1)
    first = np.unique(island, return_index=True)[1]
    centre = _per_island(_read(mesh.polygons, "center", 3) * area[:, None], island, count)
    normal = _per_island(_read(mesh.polygons, "normal", 3) * area[:, None], island, count)
    size = _per_island(area, island, count)
    bone = _faces_bone(obj, first, bones)
    inward = [_inward(centre[i] / max(size[i], 1e-12), normal[i], bone[i]) for i in range(count)]
    walls = _walls(mesh, island, count)
    return {"island": island, "area": size, "first": first, "inward": np.array(inward, bool),
            "cap": _per_island(np.where(walls["wall_face"], 0.0, area), island, count),
            "weight": _read(mesh.attributes[WEIGHT].data, "value", 1)[first],
            "part": _read(mesh.attributes[PART].data, "value", 1, np.int64)[first],
            "charted": _charted(mesh)[first],
            "floored": _read(mesh.attributes[FLOORED].data, "value", 1, np.int64)[first] > 0, **walls}


def _walls(mesh: bpy.types.Mesh, island: np.ndarray, count: int) -> dict[str, np.ndarray]:
    """Per face, whether it is decal wall (laid on its cap later, owning nothing); per island, whether every
    face is (an island with any cap is held to the floor: its first face being wall says nothing)."""
    face = (_read(mesh.attributes[INK_ROLE].data, "value", 1, np.int64) == WALL) if INK_ROLE in mesh.attributes \
        else np.zeros(len(mesh.polygons), bool)
    return {"wall_face": face, "wall": _per_island((~face).astype(float), island, count) == 0.0}


def _scaled(mesh: bpy.types.Mesh, uv: np.ndarray, facts: Mapping[str, Any], weights: Mapping[str, Any]) -> np.ndarray:
    """Every island scaled about its centre to a uniform density times its weight."""
    uv_area = _per_island(_uv_areas(mesh, uv), facts["island"], len(facts["area"]))
    weight = np.array([island_weight(w, i, weights) for w, i in zip(facts["weight"], facts["inward"])])
    even = np.ones(len(weight))
    for kind in (facts["charted"], ~facts["charted"]):   # metres, and smart_project's unit square: each its own scale
        if kind.any():
            even[kind] = _evened(facts["area"][kind], uv_area[kind])
    return _about_centres(mesh, uv, facts["island"], weight * even)


def _about_centres(mesh: bpy.types.Mesh, uv: np.ndarray, island: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Every island's UVs scaled by its own factor about its own centre."""
    loop_island = np.repeat(island, _read(mesh.polygons, "loop_total", 1, np.int64))
    counts = np.bincount(loop_island)
    centre = _per_island(uv, loop_island, len(counts)) / counts[:, None]
    return centre[loop_island] + (uv - centre[loop_island]) * scale[loop_island, None]


def _evened(area: np.ndarray, uv_area: np.ndarray) -> np.ndarray:
    """Each island's scale to the suit's uniform density: sqrt(3D area / UV area), held within what
    smart_project's projection can do (1 / cos(angle limit) either side of the median). A sliver with no
    UV area (a bevel's or a glyph's zero-width face) has no measurable density: unheld, it would scale
    by ten thousand and the packer would shrink every other island to fit it."""
    measured = (area > 0) & (uv_area > 0)
    ratio = np.sqrt(area / np.where(measured, uv_area, 1.0))
    middle, spread = float(np.median(ratio[measured])), 1.0 / np.cos(SMART_ANGLE)
    return np.where(measured, np.clip(ratio, middle / spread, middle * spread), middle)


def _edit_all(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")


def _charted(mesh: bpy.types.Mesh) -> np.ndarray:
    """Per face, whether its UVs are its part's own flat map."""
    if CHARTED not in mesh.attributes:
        return np.zeros(len(mesh.polygons), bool)
    return _read(mesh.attributes[CHARTED].data, "value", 1, np.int64) > 0


def _project(obj: bpy.types.Object) -> None:
    """UVs for every face without a flat map of its own: smart_project (its packing is replaced later)."""
    rest = ~_charted(obj.data)
    _edit_all(obj)
    if not rest.all():
        made = bmesh.from_edit_mesh(obj.data)
        bpy.ops.mesh.select_mode(type="FACE")
        for face, chosen in zip(made.faces, rest):
            face.select_set(bool(chosen))
        made.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
    if rest.any():
        bpy.ops.uv.smart_project(angle_limit=SMART_ANGLE)
    bpy.ops.object.mode_set(mode="OBJECT")


def _pack(obj: bpy.types.Object, uv: np.ndarray, export: Mapping[str, Any]) -> np.ndarray:
    """The islands packed without overlap, all scaled alike to fill the map; the packed UVs."""
    obj.data.uv_layers.active.data.foreach_set("uv", uv.ravel())
    _edit_all(obj)
    gap = export["uv_island_gap_px"] / export["texture_px"]
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=gap,
                            shape_method="CONCAVE", merge_overlap=False)
    bpy.ops.object.mode_set(mode="OBJECT")   # edit mode rebuilt the mesh: the old UV layer handle is stale
    return _read(obj.data.uv_layers.active.data, "uv", 2)


def _floored_parts(facts: Mapping[str, Any], uv_area: np.ndarray, texture_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Each floored part with outward texels: its index, and its outward density in mm per texel over the faces
    that own texels (its caps: a decal's walls own none). Both empty when the suit has none."""
    outward = facts["floored"] & ~facts["inward"] & (uv_area > 0.0)
    parts = np.unique(facts["part"][outward])
    mm = [mm_per_texel(facts["cap"][outward & (facts["part"] == part)].sum(),
                       uv_area[outward & (facts["part"] == part)].sum(), texture_px) for part in parts]
    return parts, np.array(mm, float)


def _part_boosts(facts: Mapping[str, Any], uv_area: np.ndarray, found: tuple[np.ndarray, np.ndarray],
                 floor: Mapping[str, Any]) -> np.ndarray:
    """Per island, report.floor_boosts for its part, aimed at floor.aim of max_mm_per_texel (1 for islands of
    no floored part with outward texels)."""
    parts, mm = found
    member = facts["floored"] & np.isin(facts["part"], parts)
    uv_part = np.array([uv_area[member & (facts["part"] == part)].sum() for part in parts])
    boosts = floor_boosts(mm, uv_part, float(uv_area[~member].sum()), floor["aim"] * floor["max_mm_per_texel"])
    scale = np.ones(len(uv_area))
    scale[member] = boosts[np.searchsorted(parts, facts["part"][member])]
    return scale


def _measure(obj: bpy.types.Object, packed: np.ndarray, island: np.ndarray, facts: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Per island, as packed: UV area and width (_widths) of the faces that will own texels (decal walls
    become points), and whether it is all wall."""
    wall = facts["wall"]
    uv_area = _per_island(np.where(facts["wall_face"], 0.0, _uv_areas(obj.data, packed)), island, len(wall))
    return {"area": uv_area, "width": _widths(obj.data, packed, island, uv_area), "wall": wall}


def _too_thin(measured: Mapping[str, np.ndarray], floor: Mapping[str, Any], texture_px: int) -> np.ndarray:
    """Islands under floor.min_island_width_px texels wide: the bake marks texels a triangle merely touches,
    casting from off its edge; in an island that thin no texel may hold a centre under the triangle, its
    rays all miss and no texel of its part is near to fill them (the build's last holes, whole 3-texel
    islands of single triangles)."""
    return (measured["area"] > 0.0) & (measured["width"] * texture_px < floor["min_island_width_px"]) & ~measured["wall"]


def _growth(facts: Mapping[str, Any], measured: Mapping[str, np.ndarray], floor: Mapping[str, Any], px: int) -> Optional[np.ndarray]:
    """Each island's scale for the next pack (None when every floor is met): when any floored part is coarser
    than max_mm_per_texel, every floored part by _part_boosts; every island under min_island_width_px to that
    width over aim."""
    uv_area, floored = measured["area"], facts["floored"]
    found = _floored_parts(facts, uv_area, px)
    coarse, thin = bool((found[1] > floor["max_mm_per_texel"]).any()), _too_thin(measured, floor, px)
    if not coarse and not thin.any():
        return None
    boost = _part_boosts(facts, uv_area, found, floor) if coarse else np.ones(len(uv_area))
    width = np.where(thin, measured["width"], 1.0) * px
    return np.maximum(np.where(floored, boost, 1.0), np.where(thin, floor["min_island_width_px"] / (floor["aim"] * width), 1.0))


def _meet_floor(obj: bpy.types.Object, facts: Mapping[str, Any], export: Mapping[str, Any], packed: np.ndarray) -> np.ndarray:
    """Packed again with the islands _growth scales, until the floored islands are no coarser than
    uv_texel_weights.floor.max_mm_per_texel and no island is under its min_island_width_px; refused if
    either still fails after floor.passes."""
    floor, px, island, count = export["uv_texel_weights"]["floor"], export["texture_px"], facts["island"], len(facts["area"])
    for _ in range(floor["passes"]):
        scale = _growth(facts, _measure(obj, packed, island, facts), floor, px)
        if scale is None:
            return packed
        packed = _pack(obj, _about_centres(obj.data, packed, island, scale), export)
    measured = _measure(obj, packed, island, facts)
    mm, thin = _floored_parts(facts, measured["area"], px)[1], int(_too_thin(measured, floor, px).sum())
    coarse = int((mm > floor["max_mm_per_texel"]).sum())
    if coarse or thin:
        raise ValueError(f"after {floor['passes']} passes {coarse} floored parts ({floor['materials']}) pack coarser than "
                         f"export.uv_texel_weights.floor.max_mm_per_texel {floor['max_mm_per_texel']} (the worst at "
                         f"{mm.max(initial=0.0):.3f} mm per texel) and {thin} islands are under floor.min_island_width_px "
                         f"{floor['min_island_width_px']}")
    return packed


def _check_fill(obj: bpy.types.Object, packed: np.ndarray, facts: Mapping[str, Any], export: Mapping[str, Any]) -> np.ndarray:
    """Each island's packed UV area, refused when together they fill less of the map than export.uv_min_fill."""
    uv_area = _per_island(_uv_areas(obj.data, packed), facts["island"], len(facts["area"]))
    if uv_area.sum() < export["uv_min_fill"]:
        raise ValueError(f"the UV islands cover {uv_area.sum():.3f} of the map, under export.uv_min_fill "
                         f"{export['uv_min_fill']}: {len(uv_area)} islands at {export['uv_island_gap_px']} px apart "
                         f"do not fit a {export['texture_px']} px map")
    return uv_area


def _walls_on_caps(mesh: bpy.types.Mesh, uv: np.ndarray) -> np.ndarray:
    """Decal ink's wall faces laid onto their caps: every corner of a wall takes the UV of the cap vertex of its
    own part nearest (3D) the wall's centre, so the wall is a point in UV (it owns no texels; it shows that cap
    texel's colour). By position, not by shared vertex: in the joined mesh most walls (14,312 of 20,315) share
    no vertex with a cap, and kept their own sub-texel UV (bake holes). Of its own part: a wall laid on another
    decal's island spans the map between them (171,416 texels crossed). A mesh without ink roles is as it is."""
    if INK_ROLE not in mesh.attributes:
        return uv
    role = _read(mesh.attributes[INK_ROLE].data, "value", 1, np.int64)
    part = _read(mesh.attributes[PART].data, "value", 1, np.int64)
    start, total = _read(mesh.polygons, "loop_start", 1, np.int64), _read(mesh.polygons, "loop_total", 1, np.int64)
    cap_loops = np.nonzero(np.repeat(role == CAP, total))[0]
    cap_part = np.repeat(part, total)[cap_loops]
    co, centre = _read(mesh.vertices, "co", 3), _read(mesh.polygons, "center", 3)
    vertex = _read(mesh.loops, "vertex_index", 1, np.int64)
    out = uv.copy()
    for owner in np.unique(part[role == WALL]):
        mine = cap_loops[cap_part == owner]
        if not len(mine):
            continue
        tree = kdtree.KDTree(len(mine))
        for k, loop in enumerate(mine):
            tree.insert(co[vertex[loop]], k)
        tree.balance()
        for face in np.nonzero((role == WALL) & (part == owner))[0]:
            out[start[face]:start[face] + total[face]] = uv[mine[tree.find(centre[face])[1]]]
    return out


def unwrap_weighted(obj: bpy.types.Object, export: Mapping[str, Any], bones: Mapping[str, Bone]) -> list[dict]:
    """Unwrap, weight, pack, hold the islands to their floors, lay the decal walls onto their caps; the packed
    islands' facts for the report (part index, not name; 3D area of the faces that own texels)."""
    _project(obj)
    weights = export["uv_texel_weights"]
    uv = _read(obj.data.uv_layers.active.data, "uv", 2)
    facts = _facts(obj, uv, bones)
    packed = _pack(obj, _scaled(obj.data, uv, facts, weights), export)
    _check_fill(obj, packed, facts, export)   # first: a map the gaps overfill has no density to hold to a floor
    packed = _walls_on_caps(obj.data, _meet_floor(obj, facts, export, packed))
    obj.data.uv_layers.active.data.foreach_set("uv", packed.ravel())
    uv_area = _check_fill(obj, packed, facts, export)
    for name in (WEIGHT, FLOORED, INK_ROLE, CHARTED):
        if name in obj.data.attributes:
            obj.data.attributes.remove(obj.data.attributes[name])
    return [{"part": int(p), "inward": bool(i), "area_m2": float(a), "uv_area": float(u)}
            for p, i, a, u in zip(facts["part"], facts["inward"], facts["cap"], uv_area)]
