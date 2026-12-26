"""
bake_probe.py -- run inside Blender by test_bake_projection.py: the projected bake on a few small parts.

blender --background --factory-startup --python bake_probe.py -- <assets dir> <profile.json> <out dir>
Prints one "CASE <name> <json>" line per case.

Parts: a floor and a shingle 1.5 mm over half of it (one bone, so they must bake in different buckets),
a lone plate and a small glowing panel on another bone, and a bolt (a floater, bake-only) on the lone plate.
"""
import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np


ASSETS, PROFILE_PATH, OUT = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, ASSETS)
import blender_bake as bb  # noqa: E402
import blender_projection as bp  # noqa: E402
import blender_unity as u  # noqa: E402
import blender_uv  # noqa: E402
import texture_ops as ops  # noqa: E402
from design import Bone  # noqa: E402

BASE = json.loads(Path(PROFILE_PATH).read_text())
WEIGHTS = {"materials": {}, "segments": {}, "inward": 1.0,
           "floor": {"materials": [], "max_mm_per_texel": 1.0, "min_island_width_px": 0.001, "aim": 1.0, "passes": 1}}   # nothing floored
BONES = [Bone("a", (0, 0, -1), (0, 0, -0.9), None), Bone("b", (0, 0.3, -1), (0, 0.3, -0.9), "a")]
GLOWS = {"glow_cyan": {"emission": {"strength": 4.0}}}


def say(case, value):
    print(f"CASE {case} {json.dumps(value, default=str)}", flush=True)


def material(name, colour, glow=0.0):
    """A flat colour; plain materials also carry a ~7 mm checker from object-space position, as the suit's
    procedural materials do (moving a vertex for the bake would move its pattern). Paint wears a full clear coat,
    as the visor does: the BSDF's coat dims emission under it, so a bake through the BSDF reads ids wrong."""
    made = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    bsdf.inputs["Emission Color"].default_value = (*colour, 1)
    bsdf.inputs["Emission Strength"].default_value = glow
    bsdf.inputs["Roughness"].default_value = 0.3 + 0.5 * colour[0]
    bsdf.inputs["Coat Weight"].default_value = 1.0 if name == "paint" else 0.0
    if not glow:
        checker, coords = tree.nodes.new("ShaderNodeTexChecker"), tree.nodes.new("ShaderNodeTexCoord")
        checker.inputs["Scale"].default_value = 137.0   # incommensurate with the bake's bone spacing
        checker.inputs["Color1"].default_value, checker.inputs["Color2"].default_value = (*colour, 1), (0.02, 0.02, 0.02, 1)
        tree.links.new(coords.outputs["Object"], checker.inputs["Vector"])
        tree.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    return made


def box(made, x, y, z, half, height):
    """A box `height` tall standing at (x, y, z), added to bmesh `made`."""
    cube = bmesh.ops.create_cube(made, size=1.0)["verts"]
    bmesh.ops.scale(made, vec=(2 * half, 2 * half, height), verts=cube)
    bmesh.ops.translate(made, vec=(x, y, z + height / 2), verts=cube)


def piece(name, segment, mat, centre, half, colour, glow=0.0, height=0.0, head=None):
    """A subdivided square at `centre` (a plate), or a box `height` tall standing on it (a bolt); with
    head = (half, height), a wider head on top of that box (a rivet)."""
    mesh, made = bpy.data.meshes.new(name), bmesh.new()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    x, y, z = centre
    if height:
        box(made, x, y, z, half, height)
        if head:
            box(made, x, y, z + height, *head)
    else:
        made.faces.new([made.verts.new((x + dx * half, y + dy * half, z)) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        bmesh.ops.subdivide_edges(made, edges=made.edges[:], cuts=7, use_grid_fill=True)
    made.to_mesh(mesh)
    mesh.materials.append(material(mat, colour, glow))
    obj["segment"], obj["material"], obj["origin"] = segment, mat, f"probe:{name}"
    return obj


def scene(shingle_gap=0.0015, bolt_half: "float | None" = 0.005, sink=0.0, lid=None, texture_px=256, rivet=False):
    """The probe's parts joined and unwrapped as the export does; (LOD0, parts, floaters, profile). A rivet is
    a real part (not a floater) sunk in the floor, whose under-head crevice a tall cage shades as open."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.world = bpy.data.worlds.new("w")
    parts = [piece("floor", "a", "armor", (0, 0, 0), 0.05, (0.8, 0.1, 0.1)),
             piece("shingle", "a", "paint", (0.06, 0, shingle_gap), 0.05, (0.1, 0.8, 0.1)),
             piece("lone", "b", "metal", (0, 0.3, 0), 0.05, (0.1, 0.1, 0.8)),
             piece("glow", "b", "glow_cyan", (0.3, 0.3, 0), 0.03, (0.2, 0.8, 1.0), glow=4.0)]
    if lid:   # a lid 2 cm over the floor, on bone lid
        parts.append(piece("lid", lid, "metal", (0, 0, 0.02), 0.08, (0.1, 0.1, 0.8)))
    if rivet:   # shank 2 mm across sunk 1.2 mm, standing 1 mm proud under a 5 mm head 1.5 mm thick
        parts.append(piece("rivet", "a", "bolt", (0.02, 0.02, -0.0012), 0.001, (0.9, 0.9, 0.1), height=0.0022,
                           head=(0.0025, 0.0015)))
    bolt = piece("bolt", "b", "bolt", (0, 0.3, -sink), bolt_half or 0.005, (0.9, 0.9, 0.1), height=0.002)
    floaters = [(bolt, 2)] if bolt_half else []
    export = dict(BASE["export"], texture_px=texture_px, uv_island_gap_px=4, uv_min_fill=0.05, uv_texel_weights=WEIGHTS)
    into = bpy.data.collections.new("u")
    bpy.context.scene.collection.children.link(into)
    joined = u.joined_mesh(parts, "joined", into, BASE["geometry"]["mend_m"], WEIGHTS)
    blender_uv.unwrap_weighted(joined, export, {bone.name: bone for bone in BONES})
    for obj in (*parts, bolt):
        obj.hide_render = True
    return joined, parts, floaters, dict(BASE, export=export)


def attempt(lod0, parts, floaters, profile):
    try:
        return bp.bake_maps(lod0, floaters, u.bake_parts(parts, GLOWS), profile)
    except ValueError as error:
        return None, {"refused": str(error)}


def direct(lod0, profile):
    """Phase A's bake: LOD0 on itself, bones moved apart for AO only."""
    export = profile["export"]
    images = {name: bb.new_map(name, export["texture_px"]) for name in (*bp.MAPS, "ao")}
    bp.use_pass(export["bake_passes"]["surface"])
    for name in bp.MAPS:
        bp._pass(name, images[name])(lod0, None)
    bp.use_pass(export["bake_passes"]["ao"])
    bpy.context.scene.world.light_settings.distance = export["ao_distance_m"]
    step = bp._spacing(lod0, export, 2 * profile["floaters"]["plain_cage_m"])   # as the engine's, no floaters
    with bp.exploded([lod0], step, [g.name for g in lod0.vertex_groups]):
        bp._pass("ao", images["ao"])(lod0, None)
    return {name: bp.read(image)[..., :3] if name in ("albedo", "normal", "emissive") else bp.read(image)[..., 0]
            for name, image in images.items()}


def projected(maps):
    orm = bp.read(maps["orm"])
    found = {name: bp.read(maps[name])[..., :3] for name in ("albedo", "normal", "emissive")}
    return {**found, "ao": orm[..., 0], "roughness": orm[..., 1], "metallic": orm[..., 2]}


def case_parity():
    """With no floaters the projected bake equals Phase A's over interior texels."""
    lod0, parts, floaters, profile = scene(bolt_half=None, texture_px=512, rivet=True)
    bp.tag_ids(lod0.data)
    raw = bb.new_map("raw_identity", profile["export"]["texture_px"], raw=True)
    bp.use_pass(profile["export"]["bake_passes"]["identity"])
    bp.bake_identity(lod0, raw, None)
    ids = bp.read(raw)[..., 0]
    off_integer = float(np.abs(ids - np.rint(ids)).max())
    reference = direct(lod0, profile)
    own = bp.low_identity(lod0, profile["export"]["texture_px"])
    maps, facts = attempt(lod0, parts, floaters, profile)
    ours, inside = projected(maps), ops.interior(own)
    found = {name: ops.parity(ours[name], reference[name], inside) for name in (*bp.MAPS,)}
    names = u.bake_parts(parts, GLOWS).names
    found["ao"] = ops.worst_part_gap(ops.part_means(ours["ao"], own, inside),
                                     ops.part_means(reference["ao"], own, inside), names)
    say("parity", {"maps": found, "buckets": facts["buckets"], "interior": int(inside.sum()), "off_integer": off_integer})


def case_floater():
    lod0, parts, floaters, profile = scene()
    triangles = u.triangle_count(lod0)
    _, facts = attempt(lod0, parts, floaters, profile)
    bp.strip_tags([lod0])
    left = sorted(o.name for o in bpy.data.objects if o.name.startswith("bake_") or o.name.endswith("_high"))
    say("floater", {**{k: facts[k] for k in ("buckets", "parts_per_bucket", "cages_m", "identity", "coverage", "bleed")},
                    "left": left, "lod0_unchanged": u.triangle_count(lod0) == triangles,
                    "tags_left": [a.name for a in lod0.data.attributes if a.name.startswith("texel_")],
                    "timed": sorted({row["pass"] for row in facts["timings"]})})


def case_refusals():
    real = bp.bucketing.colour_apart
    bp.bucketing.colour_apart = lambda classes, graph: [0] * len(classes)   # a neighbour the graph missed
    try:   # the shingle half the plain cage over the floor: the floor's rays start above it
        say("overlap", attempt(*scene(shingle_gap=BASE["floaters"]["plain_cage_m"] / 2))[1])
    finally:
        bp.bucketing.colour_apart = real
    say("tiny", attempt(*scene(bolt_half=0.0002))[1])
    say("sunk", attempt(*scene(sink=0.003))[1])


def floor_texel(lod0, image):
    """The AO at the floor's centre texel."""
    uv, face = lod0.data.uv_layers.active.data, next(p for p in lod0.data.polygons if abs(p.center.x) < 0.007
                                                     and abs(p.center.y) < 0.007 and abs(p.center.z) < 1e-6)
    cu, cv = (sum(uv[i].uv[k] for i in face.loop_indices) / len(face.loop_indices) for k in (0, 1))
    size = image.size[0]
    return float(bp.read(image)[int(cv * size), int(cu * size), 0])


def case_ao():
    """A lid 2 cm over the floor darkens it on the floor's own bone, not from another bone, nor out of reach."""
    found = {}
    for label, lid, reach in (("same_bone", "a", 0.08), ("other_bone", "b", 0.08), ("out_of_reach", "a", 0.01)):
        lod0, parts, floaters, profile = scene(bolt_half=None, lid=lid)
        profile["export"]["ao_distance_m"] = reach
        rest = [tuple(v.co) for v in lod0.data.vertices]
        maps, _ = attempt(lod0, parts, floaters, profile)
        found[label] = floor_texel(lod0, maps["orm"])
        found[label + "_restored"] = rest == [tuple(v.co) for v in lod0.data.vertices]
    say("ao", found)


def case_export():
    """Through the whole export: the bolt is baked into the maps and shipped nowhere."""
    lod0, parts, floaters, profile = scene()
    bpy.data.objects.remove(lod0)
    Path(OUT).mkdir(parents=True, exist_ok=True)   # the build makes it (build_exosuit.main)
    written = u.export(parts, BONES, Path(OUT), profile, floaters)
    report = json.loads((Path(OUT) / "build_report.json").read_text())
    exported = [o for o in bpy.data.objects if o.type == "MESH" and o.users_collection[0].name == u.UNITY_COLLECTION]
    say("export", {"written": [Path(p).name for p in written], "bake": report["bake"],
                   "lod0": report["triangles"]["lods"], "parts": sum(u.triangle_count(p) for p in parts),
                   "bolt_triangles": u.triangle_count(floaters[0][0]),
                   "meshes": sorted(o.name for o in exported), "attributes": sorted({a.name for o in exported
                                                                                     for a in o.data.attributes
                                                                                     if a.name.startswith("texel_")})})


for case in (case_parity, case_floater, case_refusals, case_ao, case_export):
    case()
