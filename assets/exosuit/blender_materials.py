"""
blender_materials.py -- the suit's procedural PBR surfaces (inside Blender), from the visual profile.

Each material is a Principled BSDF with the profile's colour, metallic, roughness
and clear coat, plus a procedural micro-surface in object space (metres):
- weave: crossed bands, the carbon-myomer undersuit;
- brushed: fine streaks running up the part, the obsidian-titanium armour;
- knurl: a fine diamond grip;
- tiles: square panels with recessed seams (tile_seam_m wide), the studio floor.
The pattern drives a bump (normal) and a small roughness variation, so the bake
captures it in the Normal and ORM maps. On top of it, optionally:
- smudge: roughness varying over a hand's breadth (handling, weather), as a share;
- wear: convex edges worn to the bare metal under the finish (its own colour,
  roughness and metallic), broken up so it reads as use, not as an outline. Edges
  are found with inside-looking ambient occlusion, which falls from 1 on a face
  toward the edge (measured, Blender 5); surface.edge_wear_span maps that fall to 0..1.
All of it feeds the BSDF's inputs, so the bake carries it to Unity unchanged.
A material with an emission glows at the shared ceiling strength with its colour
scaled by its own strength's share (design.glow), so one baked emissive map and one
glTF strength reproduce every glow. Anisotropy and IOR come from the profile.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import bpy

from design import glow, glow_ceiling

# Each texture's own repeat length at Scale 1, so a profile's physical period sets its mapping scale:
# Wave bands repeat every 2*pi/20 units; a Noise feature is about 1 unit; a Checker repeats every 2 units.
# A Brick texture with brick width and row height 1 repeats every unit (square tiles).
NATIVE_PERIOD = {"weave": 2.0 * math.pi / 20.0, "brushed": 1.0, "knurl": 2.0, "tiles": 1.0}


def _node(tree: bpy.types.NodeTree, kind: str, **inputs: Any) -> bpy.types.Node:
    node = tree.nodes.new(kind)
    for name, value in inputs.items():
        if hasattr(node, name):
            setattr(node, name, value)
        else:
            node.inputs[name].default_value = value
    return node


def _socket(sockets: Any, name: str) -> bpy.types.NodeSocket:
    """The enabled socket called `name` (a Mix node has one per data type, all named alike)."""
    return next(socket for socket in sockets if socket.name == name and socket.enabled)


def _feed(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, name: str) -> Any:
    """What drives a BSDF input now: its link's socket, else its value."""
    socket = bsdf.inputs[name]
    return socket.links[0].from_socket if socket.is_linked else socket.default_value


def _set(tree: bpy.types.NodeTree, socket: bpy.types.NodeSocket, value: Any) -> None:
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, socket)
    else:
        socket.default_value = value


def _coordinates(tree: bpy.types.NodeTree, scale: tuple[float, float, float]) -> bpy.types.NodeSocket:
    coords = _node(tree, "ShaderNodeTexCoord")
    mapping = _node(tree, "ShaderNodeMapping", Scale=scale)
    tree.links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    return mapping.outputs["Vector"]


def _pattern(tree: bpy.types.NodeTree, kind: str, period_m: float, surface: Mapping[str, float]) -> bpy.types.NodeSocket:
    """A 0..1 height field repeating every `period_m` metres on the part."""
    scale = NATIVE_PERIOD[kind] / period_m
    if kind == "weave":
        vector = _coordinates(tree, (scale, scale, scale))
        across = _node(tree, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X", Scale=1.0)
        along = _node(tree, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z", Scale=1.0)
        both = _node(tree, "ShaderNodeMath", operation="MAXIMUM")
        for wave, slot in ((across, 0), (along, 1)):
            tree.links.new(vector, wave.inputs["Vector"])
            tree.links.new(wave.outputs["Fac"], both.inputs[slot])
        return both.outputs["Value"]
    if kind == "brushed":
        vector = _coordinates(tree, (scale, scale, scale / surface["brush_stretch"]))  # streaks along the part
        noise = _node(tree, "ShaderNodeTexNoise", Scale=1.0, Detail=surface["brush_detail"])
        tree.links.new(vector, noise.inputs["Vector"])
        return noise.outputs["Fac"]
    if kind == "tiles":
        return _tiles(tree, scale, period_m, surface["tile_seam_m"])
    vector = _coordinates(tree, (scale, scale, scale))
    checker = _node(tree, "ShaderNodeTexChecker", Scale=1.0)
    tree.links.new(vector, checker.inputs["Vector"])
    return checker.outputs["Fac"]


def _tiles(tree: bpy.types.NodeTree, scale: float, period_m: float, seam_m: float) -> bpy.types.NodeSocket:
    """1 on a square panel, 0 in the seams between panels."""
    vector = _coordinates(tree, (scale, scale, scale))
    bricks = _node(tree, "ShaderNodeTexBrick", offset=0.0, squash=1.0, Scale=1.0, **{
        "Brick Width": 1.0, "Row Height": 1.0, "Mortar Size": seam_m / period_m, "Mortar Smooth": 0.0})
    tree.links.new(vector, bricks.inputs["Vector"])
    panel = _node(tree, "ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
    panel.inputs[0].default_value = 1.0
    tree.links.new(bricks.outputs["Fac"], panel.inputs[1])   # Fac is 1 in the mortar
    return panel.outputs["Value"]


def _surface(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, spec: Mapping[str, Any],
             surface: Mapping[str, float]) -> None:
    """Bump from the pattern, and the roughness that feeds the BSDF now varied by it (times 1 +- spread)."""
    height = _pattern(tree, spec["pattern"], spec["pattern_period_m"], surface)
    bump = _node(tree, "ShaderNodeBump", Strength=spec["pattern_depth"], Distance=surface["bump_distance_m"])
    tree.links.new(height, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    spread = surface["roughness_spread"] * spec["pattern_depth"]
    factor = _node(tree, "ShaderNodeMapRange", **{"To Min": 1.0 - spread, "To Max": 1.0 + spread})
    tree.links.new(height, factor.inputs["Value"])
    rough = _node(tree, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    _set(tree, rough.inputs[0], _feed(tree, bsdf, "Roughness"))
    tree.links.new(factor.outputs["Result"], rough.inputs[1])
    tree.links.new(rough.outputs["Value"], bsdf.inputs["Roughness"])


def _breakup(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, span: Any, surface: Mapping[str, Any]) -> None:
    """Roughness across `span` from two scales of noise: a broad field (handling, weather, breakup_broad_m)
    mixed with a fine grain (breakup_fine_m) at breakup_fine_share. The field is in object space, and every
    part sits at the origin, so a decal and the plate under it share it exactly."""
    mix = _node(tree, "ShaderNodeMix", data_type="FLOAT", clamp_factor=True)
    _socket(mix.inputs, "Factor").default_value = surface["breakup_fine_share"]
    tree.links.new(_noise(tree, surface["breakup_broad_m"], surface["brush_detail"]), _socket(mix.inputs, "A"))
    tree.links.new(_noise(tree, surface["breakup_fine_m"], surface["brush_detail"]), _socket(mix.inputs, "B"))
    (low, high), (band_low, band_high) = span, surface["breakup_band"]
    rough = _node(tree, "ShaderNodeMapRange", clamp=True, **{"From Min": band_low, "From Max": band_high,
                                                             "To Min": low, "To Max": high})
    tree.links.new(_socket(mix.outputs, "Result"), rough.inputs["Value"])
    tree.links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])


def _noise(tree: bpy.types.NodeTree, period_m: float, detail: float) -> bpy.types.NodeSocket:
    """Smooth noise in 0..1 whose features are about `period_m` across on the part."""
    vector = _coordinates(tree, (1.0 / period_m,) * 3)
    noise = _node(tree, "ShaderNodeTexNoise", Scale=1.0, Detail=detail)
    tree.links.new(vector, noise.inputs["Vector"])
    return noise.outputs["Fac"]


def _smudge(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, amount: float, surface: Mapping[str, float]) -> None:
    """Roughness times 1 +- amount, varying over surface.smudge_period_m."""
    spread = _node(tree, "ShaderNodeMapRange", **{"To Min": 1.0 - amount, "To Max": 1.0 + amount})
    tree.links.new(_noise(tree, surface["smudge_period_m"], surface["brush_detail"]), spread.inputs["Value"])
    scaled = _node(tree, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    _set(tree, scaled.inputs[0], _feed(tree, bsdf, "Roughness"))
    tree.links.new(spread.outputs["Result"], scaled.inputs[1])
    tree.links.new(scaled.outputs["Value"], bsdf.inputs["Roughness"])


def _edge_mask(tree: bpy.types.NodeTree, amount: float, surface: Mapping[str, float]) -> bpy.types.NodeSocket:
    """0 on faces rising to `amount` on worn convex edges, patchy over surface.wear_breakup_period_m."""
    ao = _node(tree, "ShaderNodeAmbientOcclusion", inside=True, only_local=True,
               Distance=surface["edge_wear_width_m"])
    edge = _node(tree, "ShaderNodeMapRange", **{"From Min": 1.0, "From Max": 1.0 - surface["edge_wear_span"]})
    tree.links.new(ao.outputs["AO"], edge.inputs["Value"])
    patches = _node(tree, "ShaderNodeMapRange", **{"From Min": 0.5 - surface["wear_breakup"],
                                                   "From Max": 0.5 + surface["wear_breakup"], "To Max": amount})
    tree.links.new(_noise(tree, surface["wear_breakup_period_m"], surface["brush_detail"]), patches.inputs["Value"])
    mask = _node(tree, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    tree.links.new(edge.outputs["Result"], mask.inputs[0])
    tree.links.new(patches.outputs["Result"], mask.inputs[1])
    return mask.outputs["Value"]


def _scratch_set(tree: bpy.types.NodeTree, turn_deg: Any, surface: Mapping[str, Any]) -> bpy.types.NodeSocket:
    """1 on thin lines running one way (the 0.5 isolines of noise stretched along the turned z axis), else 0."""
    coords = _node(tree, "ShaderNodeTexCoord")
    turn = _node(tree, "ShaderNodeMapping", Rotation=tuple(math.radians(a) for a in turn_deg))
    across = 1.0 / surface["scratch_spacing_m"]
    stretch = _node(tree, "ShaderNodeMapping", Scale=(across, across, across / surface["scratch_stretch"]))
    noise = _node(tree, "ShaderNodeTexNoise", Scale=1.0, Detail=0.0)
    tree.links.new(coords.outputs["Object"], turn.inputs["Vector"])
    tree.links.new(turn.outputs["Vector"], stretch.inputs["Vector"])
    tree.links.new(stretch.outputs["Vector"], noise.inputs["Vector"])
    off = _node(tree, "ShaderNodeMath", operation="SUBTRACT")
    off.inputs[1].default_value = 0.5
    tree.links.new(noise.outputs["Fac"], off.inputs[0])
    dist = _node(tree, "ShaderNodeMath", operation="ABSOLUTE")
    tree.links.new(off.outputs["Value"], dist.inputs[0])
    line = _node(tree, "ShaderNodeMapRange", **{"From Min": 0.0, "From Max": surface["scratch_width"] * 0.5,
                                                "To Min": 1.0, "To Max": 0.0})
    tree.links.new(dist.outputs["Value"], line.inputs["Value"])
    return line.outputs["Result"]


def _scratches(tree: bpy.types.NodeTree, amount: float, surface: Mapping[str, Any]) -> bpy.types.NodeSocket:
    """Sparse micro-scratches: line sets in each of surface.scratch_turns_deg, kept only in patches about
    scratch_patch_m across that cover scratch_cover of the part, at `amount`."""
    lines: Any = 0.0
    for turn_deg in surface["scratch_turns_deg"]:
        both = _node(tree, "ShaderNodeMath", operation="MAXIMUM")
        _set(tree, both.inputs[0], lines)
        tree.links.new(_scratch_set(tree, turn_deg, surface), both.inputs[1])
        lines = both.outputs["Value"]
    patches = _node(tree, "ShaderNodeMapRange", **{"From Min": 1.0 - surface["scratch_cover"],
                                                   "From Max": 1.0 - 0.5 * surface["scratch_cover"], "To Max": amount})
    tree.links.new(_noise(tree, surface["scratch_patch_m"], surface["brush_detail"]), patches.inputs["Value"])
    mask = _node(tree, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    _set(tree, mask.inputs[0], lines)
    tree.links.new(patches.outputs["Result"], mask.inputs[1])
    return mask.outputs["Value"]


def _wear_mask(tree: bpy.types.NodeTree, wear: Mapping[str, Any], surface: Mapping[str, Any]) -> tuple[Any, Any]:
    """Where the bare metal shows (worn edges, and micro-scratches when the wear has any), and the scratches
    alone (None without). wear.edge_m narrows the edge for a skin thinner than the surface's (decal ink)."""
    if wear["edge_m"] is not None:
        surface = {**surface, "edge_wear_width_m": wear["edge_m"]}
    mask = _edge_mask(tree, wear["amount"], surface)
    if wear["scratches"] <= 0.0:
        return mask, None
    scratches = _scratches(tree, wear["scratches"], surface)
    both = _node(tree, "ShaderNodeMath", operation="MAXIMUM")
    tree.links.new(mask, both.inputs[0])
    tree.links.new(scratches, both.inputs[1])
    return both.outputs["Value"], scratches


def _grooves(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, scratches: bpy.types.NodeSocket, strength: float,
             surface: Mapping[str, Any]) -> None:
    """Each scratch cut a hair into the surface: a bump of `strength`, on top of whatever bends the normal now."""
    bump = _node(tree, "ShaderNodeBump", invert=True, Strength=strength, Distance=surface["bump_distance_m"])
    tree.links.new(scratches, bump.inputs["Height"])
    normal = bsdf.inputs["Normal"]
    if normal.is_linked:
        tree.links.new(normal.links[0].from_socket, bump.inputs["Normal"])
    tree.links.new(bump.outputs["Normal"], normal)


def _wear(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, wear: Mapping[str, Any],
          surface: Mapping[str, float]) -> None:
    """Base colour, roughness and metallic move to the worn metal's where the wear mask says; scratches
    are grooves when wear.scratch_bump is set."""
    mask, scratches = _wear_mask(tree, wear, surface)
    if scratches is not None and wear["scratch_bump"] > 0.0:
        _grooves(tree, bsdf, scratches, wear["scratch_bump"], surface)
    colour = _node(tree, "ShaderNodeMix", data_type="RGBA", clamp_factor=True)
    tree.links.new(mask, _socket(colour.inputs, "Factor"))
    _set(tree, _socket(colour.inputs, "A"), _feed(tree, bsdf, "Base Color"))
    _socket(colour.inputs, "B").default_value = (*wear["color"], 1.0)
    tree.links.new(_socket(colour.outputs, "Result"), bsdf.inputs["Base Color"])
    for name, worn in (("Roughness", wear["roughness"]), ("Metallic", wear["metallic"])):
        blend = _node(tree, "ShaderNodeMapRange", **{"To Max": worn})   # lerp(current, worn, mask)
        tree.links.new(mask, blend.inputs["Value"])
        _set(tree, blend.inputs["To Min"], _feed(tree, bsdf, name))
        tree.links.new(blend.outputs["Result"], bsdf.inputs[name])


def _glow(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, spec: Mapping[str, Any], ceiling: float) -> None:
    """Emission under the shared ceiling strength (design.glow), hottest where the emitter faces the eye and
    falling to emission.edge_share of it at grazing angles (a recessed LED's core and its softer rim). A bake
    looks along the normal, so the baked emissive map holds the core: the glTF's glow is unchanged."""
    colour, strength = glow(spec, ceiling)
    bsdf.inputs["Emission Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    edge = spec["emission"]["edge_share"]
    if edge >= 1.0:
        return
    facing = _node(tree, "ShaderNodeLayerWeight")
    fall = _node(tree, "ShaderNodeMapRange", **{"To Min": 1.0, "To Max": edge})
    tree.links.new(facing.outputs["Facing"], fall.inputs["Value"])
    tint = _node(tree, "ShaderNodeVectorMath", operation="SCALE")
    tint.inputs["Vector"].default_value = colour
    tree.links.new(fall.outputs["Result"], tint.inputs["Scale"])
    tree.links.new(tint.outputs["Vector"], bsdf.inputs["Emission Color"])


def _optics(bsdf: bpy.types.Node, spec: Mapping[str, Any]) -> None:
    """The BSDF's own scalar inputs from the profile."""
    for socket, value in (("Base Color", (*spec["color"], 1.0)), ("Metallic", spec["metallic"]),
                          ("Roughness", spec["roughness"]), ("Coat Weight", spec["coat"]),
                          ("Specular IOR Level", spec["specular"]), ("Anisotropic", spec["anisotropic"])):
        bsdf.inputs[socket].default_value = value
    if spec["ior"] is not None:
        bsdf.inputs["IOR"].default_value = spec["ior"]


def material(name: str, profile: Mapping[str, Any]) -> bpy.types.Material:
    """The named profile material, made once per file."""
    found = bpy.data.materials.get(name)
    if found is not None:
        return found
    spec = profile["materials"][name]
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    _optics(bsdf, spec)
    if spec["roughness_range"] is not None:
        _breakup(tree, bsdf, spec["roughness_range"], profile["surface"])
    if spec["pattern"] != "none":
        _surface(tree, bsdf, spec, profile["surface"])
    if spec["smudge"] > 0.0:
        _smudge(tree, bsdf, spec["smudge"], profile["surface"])
    if spec["wear"] is not None:
        _wear(tree, bsdf, spec["wear"], profile["surface"])
    if spec["emission"] is not None:
        _glow(tree, bsdf, spec, glow_ceiling(profile["materials"]))
    return made
