"""
blender_unity.py -- the Unity 6 asset (inside Blender): one rigged glTF with LODs and baked PBR maps.

From the same Blender objects the MuJoCo meshes come from:
- an armature from the design's bones (segment = bone);
- one skinned mesh per LOD ("trinity_exosuit_LOD0", "_LOD1", ... so Unity builds a LOD group),
  bevels applied, every vertex weighted 1.0 to its segment's bone (the suit is rigid plates);
- a shared UV atlas packed by weighted texel density (blender_uv.py), and the procedural materials baked
  into it with Cycles:
  albedo (sRGB), tangent-space normal, ORM (R occlusion, G roughness, B metallic) and emissive (sRGB);
- one material using those maps, exported with the occlusion and emissive strength glTF carries.
The maps are also written as PNGs beside the .glb. Base colour, roughness, metallic and emission
colour are baked by routing each through the emission shader, the one bake that reads a socket
as it is (Blender's diffuse bake darkens metals; it has no metallic bake).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import bpy
import numpy as np

import blender_mend
import blender_projection
import blender_uv
from blender_bake import ASSET, _select_only
from design import Bone, glow_ceiling
from report import texel_report, triangle_report

UNITY_COLLECTION = "Unity export"
STAGE_MARK = "EXOSUIT_STAGE"  # "EXOSUIT_STAGE <name> <seconds>" lines: the runner reports them
_clock = [time.perf_counter()]


def stage_done(name: str) -> None:
    now = time.perf_counter()
    print(f"{STAGE_MARK} {name} {now - _clock[0]:.2f}", flush=True)
    _clock[0] = now


# ---------------------------------------------------------------------------
# Rig and meshes
# ---------------------------------------------------------------------------

def armature(bones: list[Bone], into: bpy.types.Collection) -> bpy.types.Object:
    rig = bpy.data.objects.new(f"{ASSET}_rig", bpy.data.armatures.new(f"{ASSET}_rig"))
    into.objects.link(rig)
    _select_only([rig])
    bpy.ops.object.mode_set(mode="EDIT")
    made = {}
    for bone in bones:
        edit = rig.data.edit_bones.new(bone.name)
        edit.head, edit.tail = bone.head, bone.tail
        made[bone.name] = edit
    for bone in bones:
        made[bone.name].parent = made[bone.parent] if bone.parent else None
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def _baked_copy(obj: bpy.types.Object, into: bpy.types.Collection, mend_m: float) -> bpy.types.Object:
    """The object with its modifiers applied and its faces with no area mended (blender_mend), every vertex in
    its segment's group."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    copy = bpy.data.objects.new(obj.name + "_unity", bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph)))
    blender_mend.tidy_object(copy, mend_m)
    copy.matrix_world = obj.matrix_world
    into.objects.link(copy)
    group = copy.vertex_groups.new(name=obj["segment"])
    group.add(range(len(copy.data.vertices)), 1.0, "REPLACE")
    return copy


def joined_mesh(objects: list[bpy.types.Object], name: str, into: bpy.types.Collection, mend_m: float,
                weights: Optional[Mapping[str, Any]] = None) -> bpy.types.Object:
    """One mesh of every object's baked copy; with weights, each face tagged for the weighted UV packing."""
    copies = [_baked_copy(obj, into, mend_m) for obj in objects]
    for index, (copy, obj) in enumerate(zip(copies, objects)):
        if weights is not None:
            blender_uv.tag(copy, obj, index, weights)
    _select_only(copies)
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = joined.data.name = name
    return joined


def unwrap(obj: bpy.types.Object, island_margin: float) -> None:
    _select_only([obj])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=island_margin)
    bpy.ops.object.mode_set(mode="OBJECT")


def triangle_count(obj: bpy.types.Object) -> int:
    return sum(len(polygon.vertices) - 2 for polygon in obj.data.polygons)


def triangle_rows(objects: list[bpy.types.Object], joined: bpy.types.Object) -> list[tuple[str, str, int]]:
    """(origin, material, triangles) for every object: what each costs in LOD0, counted on the joined mesh by
    its faces' part (after the mend, which splits and merges faces: counted on the objects, the sum missed
    LOD0 by 60,124 triangles)."""
    mesh = joined.data
    totals, part = np.empty(len(mesh.polygons), np.int64), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    mesh.attributes[blender_projection.PART].data.foreach_get("value", part)
    counts = np.bincount(part, weights=totals - 2, minlength=len(objects)).astype(np.int64)
    return [(obj["origin"], obj["material"], int(counts[i])) for i, obj in enumerate(objects)]


def write_report(path: Path, rows: list, islands: list[dict], objects: list[bpy.types.Object],
                 lods: list[bpy.types.Object], export: Mapping[str, Any], bake: Mapping[str, Any]) -> Path:
    """build_report.json: triangles by origin (refused unless they add up to LOD0), texel density and the
    bake's facts (buckets, per-pass and per-bucket seconds, identity, coverage, bleed)."""
    triangles = triangle_report(rows)
    counted = triangle_count(lods[0])
    if triangles["total"] != counted:
        raise ValueError(f"the triangle report counts {triangles['total']}, LOD0 has {counted}: a part went uncounted")
    named = [{**island, "part": objects[island["part"]].name, "material": objects[island["part"]]["material"],
              "segment": objects[island["part"]]["segment"]} for island in islands]
    report = {"triangles": {**triangles, "lods": {lod.name: triangle_count(lod) for lod in lods}},
              "texels": texel_report(named, export["texture_px"]), "bake": _bake_summary(bake)}
    path.write_text(json.dumps(report, indent=1))
    return path


def _bake_summary(bake: Mapping[str, Any]) -> dict[str, Any]:
    """The bake's facts with each pass's seconds summed over its buckets."""
    seconds: dict[str, float] = {}
    for row in bake.get("timings", ()):
        seconds[row["pass"]] = round(seconds.get(row["pass"], 0.0) + row["seconds"], 3)
    return {**bake, "pass_seconds": seconds}


def bake_parts(objects: list[bpy.types.Object], materials: Mapping[str, Any]) -> blender_projection.Parts:
    """The joined parts as the bake sees them: name, bone, and whether its material glows."""
    glows = {name for name, spec in materials.items() if (spec.get("emission") or {}).get("strength", 0.0) > 0.0}
    return blender_projection.Parts([o.name for o in objects], [o["segment"] for o in objects],
                                    [o["material"] in glows for o in objects])


def lod_copy(source: bpy.types.Object, lod: Mapping[str, Any]) -> bpy.types.Object:
    """A copy with the LOD's ratio of the faces (collapse keeps UVs and weights), refused over its budget."""
    made = source.copy()
    made.data = source.data.copy()
    made.name = made.data.name = f"{ASSET}_{lod['name']}"
    source.users_collection[0].objects.link(made)
    if lod["ratio"] < 1.0:
        _select_only([made])
        made.modifiers.new("decimate", "DECIMATE").ratio = lod["ratio"]
        bpy.ops.object.modifier_apply(modifier="decimate")
        made.data.validate()   # the collapse leaves doubled faces the glTF exporter would drop: count what ships
    triangles = triangle_count(made)
    if triangles > lod["max_triangles"]:
        raise ValueError(f"{made.name} has {triangles} triangles, over its budget of {lod['max_triangles']}")
    return made


def skin(meshes: list[bpy.types.Object], rig: bpy.types.Object) -> None:
    for mesh in meshes:
        mesh.parent = rig
        mesh.modifiers.new("rig", "ARMATURE").object = rig


# ---------------------------------------------------------------------------
# Bake
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The exported material and file
# ---------------------------------------------------------------------------

def _occlusion_output() -> bpy.types.NodeTree:
    """The node group glTF's exporter reads occlusion from (it matches it by name)."""
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return group


def _texture(tree: bpy.types.NodeTree, image: bpy.types.Image) -> bpy.types.Node:
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    return node


def baked_material(maps: Mapping[str, bpy.types.Image], emission_strength: float) -> bpy.types.Material:
    made = bpy.data.materials.new(f"{ASSET}_baked")
    made.use_nodes = True
    tree, links = made.node_tree, made.node_tree.links
    bsdf = tree.nodes["Principled BSDF"]
    links.new(_texture(tree, maps["albedo"]).outputs["Color"], bsdf.inputs["Base Color"])
    orm = tree.nodes.new("ShaderNodeSeparateColor")
    links.new(_texture(tree, maps["orm"]).outputs["Color"], orm.inputs["Color"])
    links.new(orm.outputs["Green"], bsdf.inputs["Roughness"])
    links.new(orm.outputs["Blue"], bsdf.inputs["Metallic"])
    occlusion = tree.nodes.new("ShaderNodeGroup")
    occlusion.node_tree = _occlusion_output()
    links.new(orm.outputs["Red"], occlusion.inputs["Occlusion"])
    normal = tree.nodes.new("ShaderNodeNormalMap")
    links.new(_texture(tree, maps["normal"]).outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(_texture(tree, maps["emissive"]).outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = emission_strength
    return made


def save_maps(maps: Mapping[str, bpy.types.Image], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, image in maps.items():
        image.filepath_raw = str(folder / f"{name}.png")
        image.file_format = "PNG"
        image.save()
        written.append(Path(image.filepath_raw))
    return written


def write_glb(rig: bpy.types.Object, meshes: list[bpy.types.Object], path: Path) -> Path:
    _select_only([rig, *meshes])
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_yup=True,
                              export_apply=False, export_skins=True, export_animations=False)
    return path


def export(objects: list[bpy.types.Object], bones: list[Bone], out_dir: Path, profile: Mapping[str, Any],
           floaters: blender_projection.Floaters = ()) -> list[Path]:
    """Build, bake and write the Unity asset; its Blender objects stay in a collection kept out of view.
    Floaters (object, index of its host in `objects`) are baked into the maps, never shipped."""
    spec, folder = profile["export"], out_dir / "unity"
    into = bpy.data.collections.new(UNITY_COLLECTION)
    bpy.context.scene.collection.children.link(into)
    stage_done("mujoco and scene")
    rig = armature(bones, into)
    source = joined_mesh(objects, f"{ASSET}_source", into, profile["geometry"]["mend_m"], spec["uv_texel_weights"])
    rows = triangle_rows(objects, source)
    stage_done("join")
    islands = blender_uv.unwrap_weighted(source, spec, {bone.name: bone for bone in bones})
    stage_done("unwrap")
    meshes = [lod_copy(source, lod) for lod in spec["lods"]]
    bpy.data.objects.remove(source)
    stage_done("lods")
    maps, bake = blender_projection.bake_maps(meshes[0], floaters, bake_parts(objects, profile["materials"]), profile)
    blender_projection.strip_tags(meshes)   # every LOD shares the source's UVs
    stage_done("bake")
    report = write_report(out_dir / "build_report.json", rows, islands, objects, meshes, spec, bake)
    baked = baked_material(maps, glow_ceiling(profile["materials"]))   # every glow is baked as a share of it
    for mesh in meshes:
        mesh.data.materials.clear()
        mesh.data.materials.append(baked)
    skin(meshes, rig)
    written = [*save_maps(maps, folder / "textures"), write_glb(rig, meshes, folder / f"{ASSET}.glb"), report]
    stage_done("write")
    into.hide_render = True
    bpy.context.view_layer.layer_collection.children[UNITY_COLLECTION].exclude = True
    return written
