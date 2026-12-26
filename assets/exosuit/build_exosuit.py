"""
build_exosuit.py -- the Trinity Exosuit built in Blender from its visual profile.

Started by scripts/build_suit_model.py, which checks config/suit_visual_profile.yaml
and config/suit_spec.yaml and passes the profile (as JSON: Blender has no PyYAML)
and the suit's height after "--". design.py generates every part and the rig in
pure Python; this file only makes Blender objects of them: bevelled, smoothed,
given their procedural material, grouped by body segment. Exports:
- mujoco/: single-object OBJs per (segment, material) and parts.json (blender_mujoco.py);
- unity/: the rigged, baked, LOD glTF (blender_unity.py);
- the .blend (opens ready to look at) and preview renders.
Each written file is printed as "EXOSUIT_OUTPUT <path>".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import bmesh
import bpy
from mathutils import Euler, Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # Blender adds neither this folder nor the repo (stdlib-only backend modules)
import blender_bake  # noqa: E402
import blender_decals  # noqa: E402
import blender_mujoco  # noqa: E402
import blender_unity  # noqa: E402
import blender_uv  # noqa: E402
from blender_materials import material  # noqa: E402
from design import Part, Suit, suit_from_json  # noqa: E402

SUIT_COLLECTION = "Trinity Exosuit"
STUDIO_COLLECTION = "Studio"
BEVEL_WEIGHT = "bevel_weight_edge"   # Blender's edge attribute a WEIGHT-limited bevel reads


def make_object(part: Part, profile: Mapping[str, Any], height_m: float, hard: bool = True) -> bpy.types.Object:
    """A part as a Blender object: smoothed by angle, chamfered on hard edges (unless it is decal ink), its material."""
    mesh = bpy.data.meshes.new(part.name)
    mesh.from_pydata(part.mesh.vertices, [], part.mesh.faces)
    if part.uv is not None:
        blender_uv.lay_chart(mesh, part.uv)
    mesh.validate()
    obj = bpy.data.objects.new(part.name, mesh)
    obj["segment"], obj["material"], obj["origin"] = part.segment, part.material, part.origin
    suit_collection(part.segment).objects.link(obj)
    obj.data.materials.append(material(part.material, profile))
    geometry = profile["geometry"]
    if part.creases is not None:
        mark_creases(obj, part.creases, math.radians(geometry["smooth_angle_deg"]))
    else:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(geometry["smooth_angle_deg"]))
        obj.select_set(False)
    if hard:
        feature = part.feature_m if part.feature_m is not None else min(obj.dimensions)
        extent = part.extent_m if part.extent_m is not None else max(obj.dimensions)
        obj["feature_m"], obj["extent_m"] = feature, extent   # what sized its chamfer (kept, so the rules can be checked)
        hard_surface(obj, geometry, height_m / profile["nominal_height_m"], feature, extent, part.creases is not None)
    return obj


def mark_creases(obj: bpy.types.Object, creases: Any, angle: float) -> None:
    """A part that names its creases (a polygon plate: its wall): those turning past `angle` are shaded sharp
    and given bevel weight 1, every other edge is smooth and weightless, every face smooth. Its rolled edge
    and grooves are sampled shapes already: shaded smooth, never chamfered."""
    allowed = {frozenset(edge) for edge in creases}
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    weight = bm.edges.layers.float.get(BEVEL_WEIGHT) or bm.edges.layers.float.new(BEVEL_WEIGHT)
    for edge in bm.edges:
        sharp = edge.is_manifold and edge.calc_face_angle(0.0) > angle and frozenset(v.index for v in edge.verts) in allowed
        edge[weight], edge.smooth = (1.0 if sharp else 0.0), not sharp
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(obj.data)
    bm.free()


def hard_surface(obj: bpy.types.Object, geometry: Mapping[str, Any], scale: float, feature_m: float, extent_m: float,
                 weighted: bool = False) -> None:
    """Chamfer every hard edge, then (with weighted_normals) shade each large face flat so the
    light falls on the chamfers: flat machined faces with crisp, highlight-catching edges. A small
    part (a bolt, a piston rod) gets at most bevel_share of its smallest size, so the chamfer never eats it.
    A piece whose largest size is under small_part_m (a fastener) gets small_part_bevel_segments: its fillets
    are a few millimetres long, where more segments only cost triangles; a thin plate is long, and its edge
    keeps every segment for the highlight running along it. `weighted` (a part that named its creases):
    only the edges mark_creases weighted are chamfered. Edges shorter than geometry.weld_m then collapse."""
    bevel = obj.modifiers.new("bevel", "BEVEL")
    bevel.width = min(geometry["bevel_m"] * scale, geometry["bevel_share"] * feature_m)
    small = extent_m < geometry["small_part_m"] * scale
    bevel.segments = geometry["small_part_bevel_segments" if small else "bevel_segments"]
    if weighted:
        bevel.limit_method, bevel.edge_weight = "WEIGHT", BEVEL_WEIGHT
    else:
        bevel.limit_method = "ANGLE"
        bevel.angle_limit = math.radians(geometry["smooth_angle_deg"])
    bevel.profile = geometry["bevel_shape"]
    bevel.harden_normals = geometry["weighted_normals"]
    weld = obj.modifiers.new("weld", "WELD")   # the bevel's zero-area corner faces (geometry.weld_m)
    weld.mode, weld.merge_threshold = "CONNECTED", geometry["weld_m"] * scale
    if geometry["weighted_normals"]:
        weighted = obj.modifiers.new("weighted_normals", "WEIGHTED_NORMAL")
        weighted.mode, weighted.keep_sharp = "FACE_AREA", True


def build_suit(suit: Suit, profile: Mapping[str, Any], height_m: float) -> list[bpy.types.Object]:
    """Every part, then the decals laid on the finished parts."""
    objects = [make_object(part, profile, height_m) for part in suit.parts]
    ink = lambda part: make_object(part, profile, height_m, hard=False)  # noqa: E731
    return objects + blender_decals.build(profile, height_m, objects, ink)


def collection(name: str, parent: bpy.types.Collection) -> bpy.types.Collection:
    """The named collection under `parent`, made on first use."""
    found = bpy.data.collections.get(name)
    if found is None:
        found = bpy.data.collections.new(name)
        parent.children.link(found)
    return found


def suit_collection(segment: str) -> bpy.types.Collection:
    """Outliner grouping: Trinity Exosuit > one collection per body segment."""
    return collection(segment, collection(SUIT_COLLECTION, bpy.context.scene.collection))



# ---------------------------------------------------------------------------
# Scene, previews and exports
# ---------------------------------------------------------------------------

def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def stage(profile: Mapping[str, Any], height_m: float) -> None:
    """The profile's studio in its own collection: lights, a floor, a camera. Never exported with the suit."""
    studio, spec = collection(STUDIO_COLLECTION, bpy.context.scene.collection), profile["studio"]
    factor = height_m / profile["nominal_height_m"]
    environment(spec["environment"])
    colour_management(spec["render"])
    optics(spec["render"]["glare"])
    for light_spec in spec["lights"]:
        studio.objects.link(area_light(light_spec, factor, Vector((0.0, 0.0, height_m * spec["aim_height"]))))
    floor = bpy.data.objects.new("studio_floor", plane(spec["floor_half_size_m"] * factor))
    floor.data.materials.append(material(spec["floor_material"], profile))
    studio.objects.link(floor)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens = spec["camera_lens_mm"]
    studio.objects.link(camera)
    bpy.context.scene.camera = camera


def area_light(spec: Mapping[str, Any], factor: float, target: Vector) -> bpy.types.Object:
    """An area light aimed at `target`: a square, or a rectangle size_y_m tall (a studio strip box)."""
    light = bpy.data.objects.new(spec["name"], bpy.data.lights.new(spec["name"], "AREA"))
    light.data.energy, light.data.color = spec["energy_w"], spec["color"]
    light.data.size = spec["size_m"] * factor
    if spec["size_y_m"] is not None:
        light.data.shape, light.data.size_y = "RECTANGLE", spec["size_y_m"] * factor
    light.location = Vector(spec["position"]) * factor
    light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()   # local y stays up
    return light


def set_enum(owner: Any, prop: str, names: list[str]) -> None:
    """Set `owner.prop` to the first of `names` this Blender accepts. Colour-management lists are
    dynamic (not readable up front), so Blender itself is asked; its refusal, which lists the valid
    names, fails the build when none fits."""
    refusals = []
    for name in names:
        try:
            setattr(owner, prop, name)
            return
        except TypeError as error:
            refusals.append(str(error))
    raise ValueError(f"{prop}: none of {names} is accepted: {refusals[-1]}")


def colour_management(render: Mapping[str, Any]) -> None:
    """View transform, then the look, which Blender names with its view transform as a prefix
    ('AgX - Medium High Contrast'); the profile may give either form."""
    settings = bpy.context.scene.view_settings
    set_enum(settings, "view_transform", [render["view_transform"]])
    set_enum(settings, "look", [render["look"], f"{render['view_transform']} - {render['look']}"])
    settings.exposure = render["exposure"]


def optics(glare: Optional[Mapping[str, Any]]) -> None:
    """The renders' lens: emitters bloom a little onto the bevels round them (a fog glow over threshold).
    Renders only: nothing of it reaches the bake, the glTF or MuJoCo."""
    if glare is None:
        return
    tree = bpy.data.node_groups.new("studio optics", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers, lens, out = (tree.nodes.new(kind) for kind in ("CompositorNodeRLayers", "CompositorNodeGlare", "NodeGroupOutput"))
    lens.inputs["Type"].default_value = "Fog Glow"
    for name in ("threshold", "strength", "size", "saturation"):
        lens.inputs[name.capitalize()].default_value = glare[name]
    tree.links.new(layers.outputs["Image"], lens.inputs["Image"])
    tree.links.new(lens.outputs["Image"], out.inputs["Image"])
    bpy.context.scene.compositing_node_group = tree


def environment(spec: Mapping[str, Any]) -> None:
    """The world metal reflects: ground below the horizon, rising through the horizon colour to the zenith's."""
    world = bpy.data.worlds.new("studio")
    bpy.context.scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    direction = tree.nodes.new("ShaderNodeTexCoord")      # in a world, Generated is the view direction
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].position, elements[0].color = 0.5, (*spec["ground_color"], 1.0)   # z = 0 maps to 0.5
    elements[1].position, elements[1].color = 1.0, (*spec["zenith_color"], 1.0)
    elements.new(0.5 + 0.5 * spec["horizon_height"]).color = (*spec["horizon_color"], 1.0)
    to_share = tree.nodes.new("ShaderNodeMapRange")
    to_share.inputs["From Min"].default_value = -1.0
    background = tree.nodes["Background"]
    background.inputs["Strength"].default_value = spec["strength"]
    tree.links.new(direction.outputs["Generated"], split.inputs["Vector"])
    tree.links.new(split.outputs["Z"], to_share.inputs["Value"])
    tree.links.new(to_share.outputs["Result"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], background.inputs["Color"])


def plane(half_size: float) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new("studio_floor")
    corners = [(-half_size, -half_size, 0.0), (half_size, -half_size, 0.0), (half_size, half_size, 0.0),
               (-half_size, half_size, 0.0)]
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    return mesh


def aim_camera(view: Mapping[str, Any], height_m: float) -> None:
    camera = bpy.context.scene.camera
    a, e = math.radians(view["azimuth_deg"]), math.radians(view["elevation_deg"])
    target = Vector((0.0, 0.0, view["focus"] * height_m))
    offset = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * view["distance"] * height_m
    camera.location = target + offset
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()


def render_previews(profile: Mapping[str, Any], out_dir: Path, height_m: float, resolution: int) -> list[Path]:
    scene, render = bpy.context.scene, profile["studio"]["render"]
    if render["engine"] == "CYCLES":
        blender_bake.use_cycles(render["samples"])
        scene.cycles.use_denoising = render["denoise"]
    else:
        scene.render.engine = render["engine"]
    scene.render.resolution_x = resolution
    scene.render.resolution_y = round(resolution * profile["studio"]["preview_aspect"])
    written = []
    for view in profile["studio"]["views"]:
        aim_camera(view, height_m)
        scene.render.filepath = str(out_dir / "previews" / f"{view['name']}.png")
        bpy.ops.render.render(write_still=True)
        written.append(Path(scene.render.filepath))
    return written


def ready_to_open(profile: Mapping[str, Any], height_m: float) -> None:
    """Open the way the first preview looks: nothing selected, framed on the suit, in the profile's
    viewport engine, in Material Preview lit by the studio itself (the realism shows while working)."""
    viewport = profile["studio"]["viewport"]
    scene = bpy.context.scene
    set_enum(scene.render, "engine", [viewport["engine"]])
    scene.eevee.use_raytracing = viewport["raytracing"]
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = None
    first = profile["studio"]["views"][0]
    aim_camera(first, height_m)
    view = Euler((math.radians(90.0 - first["elevation_deg"]), 0.0, math.radians(first["azimuth_deg"]))).to_quaternion()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.type = "MATERIAL"     # Blender reopens a saved Rendered view as Solid
            space.shading.use_scene_lights = space.shading.use_scene_world = viewport["scene_lighting"]
            space.region_3d.view_location = (0.0, 0.0, first["focus"] * height_m)
            space.region_3d.view_distance = height_m * first["distance"]
            space.region_3d.view_rotation = view
            space.region_3d.view_perspective = "PERSP"


def save_blend(profile: Mapping[str, Any], out_dir: Path, height_m: float) -> Path:
    ready_to_open(profile, height_m)
    blend = out_dir / "trinity_exosuit.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    return blend


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Trinity Exosuit model (run inside Blender).")
    parser.add_argument("--profile-json", type=Path, required=True, help="the checked visual profile, as JSON")
    parser.add_argument("--rig-json", type=Path, required=True,
                        help="the suit spec's height and skeleton bones (backend.skeleton.rig), as JSON")
    parser.add_argument("--suit-json", type=Path, required=True,
                        help="the suit design.generate made of them (design.suit_to_json), generated outside Blender")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preview-px", type=int, default=0, help="preview width in pixels; 0 skips renders")
    return parser.parse_args(argv)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse(argv)
    profile, skeleton = json.loads(args.profile_json.read_text()), json.loads(args.rig_json.read_text())
    height_m = skeleton["height_m"]
    clear_scene()
    suit = suit_from_json(json.loads(args.suit_json.read_text()))
    objects = build_suit(suit, profile, height_m)
    stage(profile, height_m)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = blender_mujoco.export(objects, args.out_dir, profile)
    written += blender_unity.export(objects, suit.bones, args.out_dir, profile)
    if args.preview_px > 0:
        written += render_previews(profile, args.out_dir, height_m, args.preview_px)
    written.append(save_blend(profile, args.out_dir, height_m))
    for path in written:
        print(f"EXOSUIT_OUTPUT {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
