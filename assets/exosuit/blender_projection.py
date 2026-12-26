"""
blender_projection.py -- the Unity maps, baked selected-to-active from a high scene onto the shipped LOD0.

The high scene is a copy of LOD0 joined with the floaters (bake-only detail, never shipped), split into
buckets (buckets.py); LOD0 is split the same way. Every pass bakes bucket by bucket into one shared image:
a bucket's texels cast rays at its own high parts only (selected). Any two parts within a ray's reach, on any
bone, bake in different buckets, so the surface passes leave every vertex where it is: the materials' patterns
are computed from object-space position, and moving a vertex would move its pattern. AO alone moves the bones
apart (as Phase A did), with every high part visible, so a part is shaded by its own bone's parts only (the
hanging arm never shades the chest). Then, failing the build otherwise:
- identity: the part each interior texel's ray landed on (a raw float id, baked unfiltered) is its own part;
- coverage: every floater lands on at least floaters.min_texels texels;
- the islands are dilated bake_margin_px into their gutter (Unity's mips never sample black);
- bleed: a glowing island's gutter lights no plain island's texel at export.bleed_check.mip.
Every pass and bucket is timed for the build report.
"""
from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import buckets as bucketing
import texture_ops as ops
from blender_bake import (GLTF_NORMAL_AXES, Projection, _emission_source, _socket_source, bake, bake_through_emission,
                          new_map, pack_orm, use_cycles)

PART = "texel_part"                         # face attribute (int): the part's index among the joined parts
ID, FLOATER = "texel_id", "texel_floater"   # face attributes (float) the identity bake reads: part + 1, floater number
SURFACES = {"albedo": "Base Color", "roughness": "Roughness", "metallic": "Metallic"}
MAPS = ("albedo", "roughness", "metallic", "emissive", "normal")
Floaters = Sequence[tuple[bpy.types.Object, int]]   # (bake-only object, its host part's index)


@dataclass(frozen=True)
class Parts:
    """What the bake knows of the joined parts, by index: name, bone, whether its material glows."""
    names: Sequence[str]
    segments: Sequence[str]
    glowing: Sequence[bool]


@dataclass
class Scene:
    """The bake's objects: per bucket, the low texels it writes and the high parts its rays may land on."""
    lows: list[bpy.types.Object]
    highs: list[bpy.types.Object]
    order: list[str]                       # bone names: a vertex moves by its bone's place here times step
    step: float
    cages: list[float]                     # per bucket: how far outside a texel its ray starts (looks twice that)
    facts: dict[str, Any] = field(default_factory=dict)
    timings: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# The high scene and its buckets
# ---------------------------------------------------------------------------

def _face_values(mesh: bpy.types.Mesh, name: str, dtype: Any) -> np.ndarray:
    values = np.empty(len(mesh.polygons), dtype)
    mesh.attributes[name].data.foreach_get("value", values)
    return values


def _set_face(mesh: bpy.types.Mesh, name: str, kind: str, values: np.ndarray) -> None:
    if name in mesh.attributes:
        mesh.attributes.remove(mesh.attributes[name])
    mesh.attributes.new(name, kind, "FACE").data.foreach_set("value", values)


def tag_ids(mesh: bpy.types.Mesh, floater: int = 0) -> None:
    """The identity bake's inputs: each face's part + 1, and its floater's number (0: not a floater)."""
    parts = _face_values(mesh, PART, np.int32)
    _set_face(mesh, ID, "FLOAT", (parts + 1).astype(np.float32))
    _set_face(mesh, FLOATER, "FLOAT", np.full(len(parts), floater, np.float32))


def _triangles(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    """obj's triangles in world space (n, 3, 3) and each one's part."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    corners = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("vertices", corners)
    faces = np.empty(len(mesh.loop_triangles), np.int64)
    mesh.loop_triangles.foreach_get("polygon_index", faces)
    co = np.empty(len(mesh.vertices) * 3, np.float64)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    return world[corners.reshape(-1, 3)], _face_values(mesh, PART, np.int64)[faces]


def part_geometry(objects: Sequence[bpy.types.Object]) -> dict[int, np.ndarray]:
    """Each part's high triangles (n, 3, 3): its LOD0 faces and its floaters'."""
    found = [_triangles(obj) for obj in objects]
    triangles = np.concatenate([t for t, _ in found])
    parts = np.concatenate([p for _, p in found])
    return {int(part): triangles[parts == part] for part in np.unique(parts)}


def _tree(triangles: np.ndarray) -> BVHTree:
    n = len(triangles)
    return BVHTree.FromPolygons(triangles.reshape(-1, 3).tolist(), np.arange(n * 3).reshape(n, 3).tolist())


def _near(points: np.ndarray, tree: BVHTree, box: tuple[np.ndarray, np.ndarray], reach: float) -> bool:
    """Whether any of `points` lies within `reach` of the tree's surface (points outside its grown box cannot)."""
    inside = np.all((points >= box[0] - reach) & (points <= box[1] + reach), axis=1)
    return any(tree.find_nearest(point, reach)[0] is not None for point in points[inside].tolist())


def proximity(pieces: Mapping[int, np.ndarray], groups: Sequence[str], reach: float) -> dict[int, set[int]]:
    """Parts in one group whose high geometry comes within `reach` of each other: a vertex of either near the
    other's surface, or their surfaces crossing (a piston's rod through its body's end cap has no vertex near
    the cap; left together, the body's edge texels baked from the rod)."""
    ids = sorted(pieces)
    points = {i: np.unique(pieces[i].reshape(-1, 3), axis=0) for i in ids}
    boxes = {i: (points[i].min(axis=0), points[i].max(axis=0)) for i in ids}
    trees: dict[int, BVHTree] = {}
    graph: dict[int, set[int]] = {i: set() for i in ids}
    low, high = np.array([boxes[i][0] for i in ids]), np.array([boxes[i][1] for i in ids])
    for a, b in bucketing.candidate_pairs(low, high, [groups[i] for i in ids], reach):
        p, q = ids[a], ids[b]
        for i in (p, q):
            trees.setdefault(i, _tree(pieces[i]))
        if _near(points[p], trees[q], boxes[q], reach) or _near(points[q], trees[p], boxes[p], reach) \
                or trees[p].overlap(trees[q]):
            graph[p].add(q)
            graph[q].add(p)
    return graph


def _floater_copy(floater: bpy.types.Object, part: int, number: int, segment: str) -> bpy.types.Object:
    """A floater with its modifiers applied, tagged with its host part and its own number, in its host's bone
    group, ready to join the high scene."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(floater.evaluated_get(depsgraph))
    copy = bpy.data.objects.new(floater.name + "_high", mesh)
    copy.matrix_world = floater.matrix_world
    bpy.context.scene.collection.objects.link(copy)
    _set_face(mesh, PART, "INT", np.full(len(mesh.polygons), part, np.int32))
    tag_ids(mesh, number)
    copy.vertex_groups.new(name=segment).add(range(len(mesh.vertices)), 1.0, "REPLACE")
    return copy


def _copy(source: bpy.types.Object, name: str) -> bpy.types.Object:
    made = source.copy()
    made.data = source.data.copy()
    made.name = made.data.name = name
    bpy.context.scene.collection.objects.link(made)
    made.hide_render = False
    return made


def _join(target: bpy.types.Object, extra: Sequence[bpy.types.Object]) -> bpy.types.Object:
    if extra:
        with bpy.context.temp_override(active_object=target, selected_editable_objects=[target, *extra]):
            bpy.ops.object.join()
    return target


def _subset(source: bpy.types.Object, parts: set[int], name: str) -> bpy.types.Object:
    """A copy of `source` holding only the faces of `parts` (same UVs, materials, groups and attributes)."""
    made = _copy(source, name)
    mesh = bmesh.new()
    mesh.from_mesh(made.data)
    layer = mesh.faces.layers.int[PART]
    bmesh.ops.delete(mesh, geom=[f for f in mesh.faces if f[layer] not in parts], context="FACES")
    mesh.to_mesh(made.data)
    mesh.free()
    return made


def _spacing(lod0: bpy.types.Object, export: Mapping[str, Any], reach: float) -> float:
    """How far apart bones move: the mesh's span plus the longest ray, so no ray from one reaches another."""
    co = np.empty(len(lod0.data.vertices) * 3, np.float64)
    lod0.data.vertices.foreach_get("co", co)
    return float(np.ptp(co.reshape(-1, 3), axis=0).max()) + max(export["ao_distance_m"], reach)


def _graph(pieces: Mapping[int, np.ndarray], classes: Sequence[int], apart: Sequence[float]) -> dict[int, set[int]]:
    """Proximity within each class at that class's distance (any bone: the surface passes do not explode)."""
    graph: dict[int, set[int]] = {}
    for kind, reach in enumerate(apart):
        own = {p: piece for p, piece in pieces.items() if classes[p] == kind}
        graph |= proximity(own, ["suit"] * len(classes), reach) if own else {}
    return graph


def build_scene(lod0: bpy.types.Object, floaters: Floaters, parts: Parts, profile: Mapping[str, Any]) -> Scene:
    """The buckets' low and high objects (LOD0 must already carry its identity tags)."""
    classes, cages, apart = bucketing.cage_classes(len(parts.names), {host for _, host in floaters}, profile)
    copies = [_floater_copy(obj, host, number + 1, parts.segments[host]) for number, (obj, host) in enumerate(floaters)]
    graph = _graph(part_geometry([lod0, *copies]), classes, apart)
    bucket = bucketing.colour_apart(classes, graph)
    high = _join(_copy(lod0, "bake_high"), copies)
    members = [{p for p, b in enumerate(bucket) if b == k} for k in range(max(bucket) + 1)]
    lows = [_subset(lod0, m, f"bake_low_{k}") for k, m in enumerate(members)]
    highs = [_subset(high, m, f"bake_high_{k}") for k, m in enumerate(members)]
    _remove([high])
    bucket_cages = [cages[classes[min(m)]] for m in members]
    scene = Scene(lows, highs, [g.name for g in lod0.vertex_groups],
                  _spacing(lod0, profile["export"], 2 * max(bucket_cages)), bucket_cages)
    scene.facts = {**bucketing.summary(bucket, graph), "floaters": len(floaters), "cages_m": bucket_cages}
    return scene


def _remove(objects: Sequence[bpy.types.Object]) -> None:
    for obj in objects:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

def _vertex_bones(obj: bpy.types.Object, order: Sequence[str]) -> np.ndarray:
    """Each vertex's place in `order`, through its vertex group's name (copies joined from different objects
    number their groups differently)."""
    place = np.array([order.index(group.name) for group in obj.vertex_groups], np.int64)
    groups = np.array([v.groups[0].group for v in obj.data.vertices], np.int64)
    return place[groups] if len(groups) else groups


@contextmanager
def exploded(objects: Sequence[bpy.types.Object], step: float, order: Sequence[str]):
    """Every object's vertices moved along x by its bone's place times `step`, then put back: no ray from one
    bone's parts can reach another's (a part is shadowed by its own bone's parts only)."""
    saved = []
    for obj in objects:
        rest = np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get("co", rest)
        moved = rest.reshape(-1, 3).copy()
        moved[:, 0] += _vertex_bones(obj, order) * step
        obj.data.vertices.foreach_set("co", moved.ravel())
        obj.data.update()
        saved.append((obj, rest))
    try:
        yield
    finally:
        for obj, rest in saved:
            obj.data.vertices.foreach_set("co", rest)
            obj.data.update()


def use_pass(spec: Mapping[str, Any]) -> None:
    """Cycles as a pass's budget in export.bake_passes says."""
    use_cycles(spec["samples"])
    cycles = bpy.context.scene.cycles
    cycles.max_bounces = spec["max_bounces"]
    cycles.use_denoising = spec["denoise"]
    cycles.pixel_filter_type = spec["filter"]


def _identity_source(created: list) -> Callable:
    """The emission colour (part + 1, floater number, 0), read from the face attributes; its nodes are noted
    in `created` for removal."""
    def source(bsdf: bpy.types.Node):
        tree = bsdf.id_data
        reads = [tree.nodes.new("ShaderNodeAttribute") for _ in (ID, FLOATER)]
        for node, name in zip(reads, (ID, FLOATER)):
            node.attribute_type, node.attribute_name = "GEOMETRY", name
        combine = tree.nodes.new("ShaderNodeCombineColor")
        tree.links.new(reads[0].outputs["Fac"], combine.inputs["Red"])
        tree.links.new(reads[1].outputs["Fac"], combine.inputs["Green"])
        created.append((tree, [*reads, combine]))
        return combine.outputs["Color"], ()
    return source


def bake_identity(obj: bpy.types.Object, image: bpy.types.Image, projection: Projection | None = None) -> None:
    created: list = []
    try:
        bake_through_emission(obj, image, _identity_source(created), 0, projection)
    finally:
        for tree, nodes in created:
            for node in nodes:
                tree.nodes.remove(node)


def _pass(name: str, image: bpy.types.Image) -> Callable[[bpy.types.Object, Projection], None]:
    """How one bucket bakes the map `name` into `image`."""
    if name in SURFACES:
        return lambda low, p: bake_through_emission(low, image, _socket_source(SURFACES[name]), 0, p)
    if name == "emissive":
        return lambda low, p: bake_through_emission(low, image, _emission_source, 0, p)
    if name == "normal":
        return lambda low, p: bake(low, image, "NORMAL", 0, p, normal_space="TANGENT", **GLTF_NORMAL_AXES)
    if name == "ao":
        return lambda low, p: bake(low, image, "AO", 0, p)
    return lambda low, p: bake_identity(low, image, p)


def project(scene: Scene, name: str, image: bpy.types.Image) -> None:
    """Bake the map `name` bucket by bucket into `image`, timing each bucket. Only AO sees the other buckets'
    high parts (its occluders); every other pass casts at its own bucket alone."""
    one = _pass(name, image)
    for k, (low, high, cage) in enumerate(zip(scene.lows, scene.highs, scene.cages)):
        start = time.perf_counter()
        one(low, Projection([high], scene.highs if name == "ao" else (), cage, 2 * cage))
        scene.timings.append({"pass": name, "bucket": k, "seconds": round(time.perf_counter() - start, 3)})


def read(image: bpy.types.Image) -> np.ndarray:
    width, height = image.size
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(height, width, 4)


def write(image: bpy.types.Image, pixels: np.ndarray) -> None:
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())


def low_identity(lod0: bpy.types.Object, size: int) -> np.ndarray:
    """Each texel's own part + 1 (0 in the gutter): LOD0 baked on itself, raw."""
    image = new_map("identity_low", size, raw=True)
    bake_identity(lod0, image)
    ids = ops.decode(read(image)[..., 0])
    bpy.data.images.remove(image)
    return ids


def bake_all(scene: Scene, size: int, export: Mapping[str, Any]) -> dict[str, bpy.types.Image]:
    """Every map and the high identity, projected bucket by bucket with each pass's budget."""
    images = {name: new_map(name, size) for name in (*MAPS, "ao")}
    images["identity"] = new_map("identity_high", size, raw=True)
    for budget, names in (("identity", ("identity",)), ("surface", MAPS)):
        use_pass(export["bake_passes"][budget])
        for name in names:
            project(scene, name, images[name])
    use_pass(export["bake_passes"]["ao"])
    bpy.context.scene.world.light_settings.distance = export["ao_distance_m"]
    with exploded([*scene.lows, *scene.highs], scene.step, scene.order):
        project(scene, "ao", images["ao"])
    return images


# ---------------------------------------------------------------------------
# Checks and the whole bake
# ---------------------------------------------------------------------------

def _named(wrong: Counter, parts: Parts) -> str:
    return ", ".join(f"{parts.names[a - 1]} -> {parts.names[b - 1] if b else 'nothing'} ({n} texels)"
                     for (a, b), n in wrong.most_common(5))


def check_identity(own: np.ndarray, landed: np.ndarray, parts: Parts, spec: Mapping[str, Any]) -> dict[str, int]:
    """Refuse a bake whose interior texels' rays landed on another part than their own (crossed), naming both.
    A ray that lands on nothing (missed) comes from a texel Blender's rasterizer marks with no triangle under
    its centre (decal glyph slivers): allowed up to identity_missed_share of the interior texels."""
    inside = ops.interior(own)
    wrong = ops.mismatches(own, landed, inside)
    crossed = Counter({key: n for key, n in wrong.items() if key[1] != 0})
    missed = Counter({key: n for key, n in wrong.items() if key[1] == 0})
    if sum(crossed.values()) > spec["identity_mismatch_texels"]:
        raise ValueError(f"identity: interior texels baked from another part than their own: {_named(crossed, parts)}")
    if sum(missed.values()) > spec["identity_missed_share"] * inside.sum():
        raise ValueError(f"identity: interior texels whose ray found no surface: {_named(missed, parts)}")
    return {"interior_texels": int(inside.sum()), "crossed": int(sum(crossed.values())),
            "missed": int(sum(missed.values()))}


def check_coverage(floater_ids: np.ndarray, floaters: Floaters, least: int) -> dict[str, Any]:
    """Refuse a bake where a floater landed on fewer than `least` texels (too small, or under another part)."""
    counts = ops.coverage(floater_ids, len(floaters)).tolist()
    lost = [f"{obj.name} ({n} texels)" for (obj, _), n in zip(floaters, counts) if n < least]
    if lost:
        raise ValueError(f"coverage: floaters under floaters.min_texels ({least}): {', '.join(lost)}")
    return {"texels": dict(zip((obj.name for obj, _ in floaters), counts))}


def check_bleed(maps: Mapping[str, np.ndarray], own: np.ndarray, glowing: np.ndarray, owner: np.ndarray,
                spec: Mapping[str, Any]) -> dict:
    """Refuse dilated maps where glow reaches a plain island at the checked mip by more than max_excess."""
    found = {name: ops.bleed(maps[name], own, glowing, owner, spec["mip"], spec["max_excess"])
             for name in ("albedo", "emissive")}
    over = {name: fact for name, fact in found.items() if fact["over"]}
    if over:
        raise ValueError(f"bleed: glow lights plain islands at mip {spec['mip']}: {over}")
    return found


def map_surface(lod0: bpy.types.Object, size: int) -> ops.Surface:
    """LOD0's triangles in the map's texels and in the world, with each one's part + 1."""
    world, parts = _triangles(lod0)
    mesh = lod0.data
    loops = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("loops", loops)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    return ops.Surface(uv.reshape(-1, 2).astype(float)[loops.reshape(-1, 3)] * size, world, parts + 1)


def surface_donors(left: np.ndarray, own: np.ndarray, landed: np.ndarray, surface: ops.Surface, reach_m: float,
                   most: int, parts: Parts) -> list[tuple[int, int, int, int, float]]:
    """(row, col, donor row, donor col, metres apart) for every hole still `left` by the map's own reach;
    refuses any with no landed texel of its part within reach_m on the body, and more than `most` in all
    (the fallback is for strays, not for broken islands), naming the parts."""
    found, lost = [], Counter()
    for part_id in np.unique(own[left]):
        mine, donor = surface.of(int(part_id)), (own == part_id) & (landed > 0)
        for row, col in np.argwhere(left & (own == part_id)):
            best = ops.surface_donor(mine, donor, int(row), int(col), reach_m)
            if best is None:
                lost[(int(part_id), 0)] += 1
            else:
                found.append((int(row), int(col), *best))
    if len(found) > most:
        raise ValueError(f"holes: {len(found)} texels needed a donor off the body, over floaters.max_surface_fallback_texels "
                         f"{most}: {_named(Counter((int(own[r, c]), 0) for r, c, *_ in found), parts)}")
    if lost:
        raise ValueError(f"holes: {sum(lost.values())} island texels have no texel of their own part within floaters."
                         f"hole_fill_px on the map or {reach_m * 1000:g} mm on the body: {_named(lost, parts)}")
    return found


def fill_all(images: Mapping[str, bpy.types.Image], own: np.ndarray, landed: np.ndarray, surface: ops.Surface,
             spec: Mapping[str, Any], parts: Parts) -> dict[str, Any]:
    """Every map's unwritten island texels (own part, but the ray landed on nothing) filled from their own part,
    written back: from the map within floaters.hole_fill_px (ops.fill_holes), else from the nearest landed texel
    on the body within floaters.hole_fill_m (surface_donors), else refused."""
    hole = (own > 0) & (landed == 0)
    donors = None
    for image in images.values():
        pixels, left = ops.fill_holes(read(image), own, hole, spec["hole_fill_px"])
        if donors is None:   # which texels are left depends on the ids alone: one answer for every map
            donors = surface_donors(left, own, landed, surface, spec["hole_fill_m"], spec["max_surface_fallback_texels"], parts)
        for row, col, from_row, from_col, _ in donors:
            pixels[row, col] = pixels[from_row, from_col]
        write(image, pixels)
    return {"texels": int(hole.sum()), "unfilled": 0, "by_surface": len(donors or []),
            "surface_reach_mm": round(max((d[4] for d in donors or []), default=0.0) * 1000.0, 3)}


def dilate_all(images: Mapping[str, bpy.types.Image], near: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    """Every map's gutter filled from the island texel `near` names (ops.gutter_owners), written back."""
    pixels = {}
    for name, image in images.items():
        pixels[name] = ops.dilate(read(image), near)
        write(image, pixels[name])
    return pixels


def bake_maps(lod0: bpy.types.Object, floaters: Floaters, parts: Parts,
              profile: Mapping[str, Any]) -> tuple[dict[str, bpy.types.Image], dict[str, Any]]:
    """The shipped maps (albedo, normal, emissive, orm) and the bake's facts for the build report."""
    export, spec = profile["export"], profile["floaters"]
    tag_ids(lod0.data)
    use_pass(export["bake_passes"]["identity"])
    own = low_identity(lod0, export["texture_px"])
    scene = build_scene(lod0, floaters, parts, profile)
    try:
        images = bake_all(scene, export["texture_px"], export)
    finally:
        _remove([*scene.lows, *scene.highs])
    identity = images.pop("identity")
    landed = read(identity)
    bpy.data.images.remove(identity)
    facts = {**scene.facts, "identity": check_identity(own, ops.decode(landed[..., 0]), parts, spec)}
    facts["coverage"] = check_coverage(ops.decode(landed[..., 1]), floaters, spec["min_texels"])
    facts["holes"] = fill_all(images, own, ops.decode(landed[..., 0]), map_surface(lod0, export["texture_px"]), spec, parts)
    glowing = np.array([False, *parts.glowing])
    near = ops.gutter_owners(own, glowing, export["bake_margin_px"], export["glow_dilation_px"])
    filled = dilate_all(images, near)
    facts["bleed"] = check_bleed(filled, own, glowing, ops.owners(own, near), export["bleed_check"])
    facts["timings"] = scene.timings
    return ship(images, export["texture_px"]), facts


def ship(images: dict[str, bpy.types.Image], size: int) -> dict[str, bpy.types.Image]:
    """The four glTF maps; roughness, metallic and AO go into ORM."""
    maps = {name: images[name] for name in ("albedo", "normal", "emissive")}
    maps["orm"] = pack_orm(images["ao"], images["roughness"], images["metallic"], size)
    for name in ("ao", "roughness", "metallic"):
        bpy.data.images.remove(images[name])
    return maps


def strip_tags(meshes: Sequence[bpy.types.Object]) -> None:
    """The bake's face attributes are not shipped."""
    for obj in meshes:
        for name in (PART, ID, FLOATER):
            if name in obj.data.attributes:
                obj.data.attributes.remove(obj.data.attributes[name])
