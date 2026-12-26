"""
blender_bake.py -- the bake's building blocks (inside Blender): Cycles on the GPU, bake targets, one bake
from an object itself or projected from selected high parts onto it, material sockets shown through the
emission shader (the one bake that reads a socket as it is), and the packed ORM map. blender_projection.py
runs them bucket by bucket; blender_unity.py builds the asset round them.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import bpy
import numpy as np

ASSET = "trinity_exosuit"
MAPS_SRGB = {"albedo": True, "normal": False, "orm": False, "emissive": True}
GLTF_NORMAL_AXES = {"normal_r": "POS_X", "normal_g": "POS_Y", "normal_b": "POS_Z"}  # glTF (and Unity): OpenGL, +Y up

GPU_BACKENDS = ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")  # whichever this machine's Cycles offers


def _select_only(objects: list[bpy.types.Object]) -> None:
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def use_cycles(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    cycles = bpy.context.preferences.addons["cycles"].preferences
    for backend in GPU_BACKENDS:
        try:
            cycles.compute_device_type = backend
        except TypeError:  # not offered on this machine
            continue
        cycles.get_devices()
        if any(device.type == backend for device in cycles.devices):
            for device in cycles.devices:
                device.use = True
            scene.cycles.device = "GPU"
            return
    scene.cycles.device = "CPU"


def new_map(name: str, size: int, raw: bool = False) -> bpy.types.Image:
    """A bake target; `raw` keeps exact float values (identity maps), never tone-mapped or quantised."""
    image = bpy.data.images.new(f"{ASSET}_{name}", size, size, alpha=False, float_buffer=raw)
    image.colorspace_settings.name = "sRGB" if MAPS_SRGB.get(name, False) and not raw else "Non-Color"
    return image


@dataclass(frozen=True)
class Projection:
    """A selected-to-active bake: rays start `extrusion` outside each texel of the active (low) object, travel
    up to `reach`, and land on the first of `selected`; `visible` is the scene shading sees (AO's occluders)."""
    selected: Sequence[bpy.types.Object]
    visible: Sequence[bpy.types.Object] = field(default_factory=tuple)
    extrusion: float = 0.0
    reach: float = 0.0


def _target(materials: list[bpy.types.Material], image: bpy.types.Image) -> list[bpy.types.Node]:
    """Make `image` the active bake target in every material."""
    nodes = []
    for made in materials:
        node = made.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        made.node_tree.nodes.active = node
        nodes.append(node)
    return nodes


@contextmanager
def _alone(keep: Sequence[bpy.types.Object]):
    """Only `keep` renders: the originals, the other LODs and the studio sit where the baked mesh is or beside
    it, and would occlude every ray an AO bake casts."""
    others = [o for o in bpy.context.scene.objects if o not in keep and not o.hide_render]
    for other in others:
        other.hide_render = True
    try:
        yield
    finally:
        for other in others:
            other.hide_render = False


def bake(obj: bpy.types.Object, image: bpy.types.Image, kind: str, margin: int,
         projection: Optional[Projection] = None, **options: Any) -> None:
    """Bake `kind` into `image` over obj's UVs: from obj itself, or with a projection from its selected high
    parts, writing only obj's own texels (the image is not cleared: each bucket adds its islands)."""
    materials = [slot.material for slot in obj.material_slots]
    nodes = _target(materials, image)
    selected = list(projection.selected) if projection else []
    _select_only([obj, *selected])
    if projection:
        options |= {"use_selected_to_active": True, "cage_extrusion": projection.extrusion,
                    "max_ray_distance": projection.reach}
    try:
        with _alone([obj, *selected, *(projection.visible if projection else ())]):
            bpy.ops.object.bake(type=kind, margin=margin, margin_type="EXTEND", use_clear=projection is None, **options)
    finally:
        for made, node in zip(materials, nodes):
            made.node_tree.nodes.remove(node)


Source = Callable[[bpy.types.Node], tuple[Optional[bpy.types.NodeSocket], tuple[float, ...]]]


def _socket_source(name: str) -> Source:
    """What feeds the BSDF input `name`: its link, else its value as a colour."""
    def source(bsdf: bpy.types.Node):
        socket = bsdf.inputs[name]
        if socket.is_linked:
            return socket.links[0].from_socket, ()
        value = socket.default_value
        return None, tuple(value)[:3] + (1.0,) if hasattr(value, "__len__") else (value, value, value, 1.0)
    return source


def _emission_source(bsdf: bpy.types.Node):
    """The emission colour where the material glows, black where it does not."""
    if bsdf.inputs["Emission Strength"].default_value <= 0.0:
        return None, (0.0, 0.0, 0.0, 1.0)
    return _socket_source("Emission Color")(bsdf)


def _output(tree: bpy.types.NodeTree) -> bpy.types.Node:
    return next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output)


def _show(made: bpy.types.Material, source: Source) -> tuple:
    """Route what `source` reads from the material's BSDF straight to its output through a bare Emission shader
    of strength 1, so no layer of the BSDF (a coat or sheen over the emission) can dim it: an identity must
    arrive exact, and a colour as authored. What _restore needs to put the material back."""
    tree = made.node_tree
    surface = _output(tree).inputs["Surface"]
    before = surface.links[0].from_socket if surface.is_linked else None
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    feed, value = source(tree.nodes["Principled BSDF"])
    if feed is not None:
        tree.links.new(feed, emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = value
    tree.links.new(emit.outputs["Emission"], surface)
    return tree, emit, surface, before


def bake_through_emission(obj: bpy.types.Object, image: bpy.types.Image, source: Source, margin: int,
                          projection: Optional[Projection] = None) -> None:
    """Bake what `source` gives per material as bare emission (_show), then restore. A projected bake reroutes
    the selected high parts' materials too (each material once)."""
    owners = [obj, *(projection.selected if projection else ())]
    saved = [_show(made, source) for made in dict.fromkeys(slot.material for o in owners for slot in o.material_slots)]
    try:
        bake(obj, image, "EMIT", margin, projection)
    finally:
        _restore(saved)


def _restore(saved: list) -> None:
    for tree, emit, surface, before in saved:
        tree.nodes.remove(emit)
        if before is not None:
            tree.links.new(before, surface)


def pack_orm(ao: bpy.types.Image, roughness: bpy.types.Image, metallic: bpy.types.Image, size: int) -> bpy.types.Image:
    orm = new_map("orm", size)
    channels = []
    for image in (ao, roughness, metallic):
        pixels = np.empty(size * size * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        channels.append(pixels[0::4])
    packed = np.ones(size * size * 4, dtype=np.float32)
    for index, channel in enumerate(channels):
        packed[index::4] = channel
    orm.pixels.foreach_set(packed)
    return orm
