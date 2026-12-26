"""The suit generated from config/suit_visual_profile.yaml: sound solids, a consistent rig, a checked profile."""
import copy
import math
import subprocess
import sys
from pathlib import Path

import pytest

import design
from skeleton_rig import rig_at
import geometry as g
from backend.config_schema import values_sha256
from backend.visual_profile import VisualProfileError, load_visual_profile, validate_visual_profile

SEGMENTS = {"torso", "head", "upper_arm_r", "upper_arm_l", "forearm_r", "forearm_l",
            "thigh_r", "thigh_l", "shin_r", "shin_l", "boot_r", "boot_l"}


@pytest.fixture(scope="module")
def profile():
    return load_visual_profile()


@pytest.fixture(scope="module")
def suit(profile):
    return design.generate(profile, rig_at(profile["nominal_height_m"]))


def test_every_part_is_a_closed_outward_solid_on_a_boned_segment(suit):
    assert suit.segments == SEGMENTS == {bone.name for bone in suit.bones}
    bad = [p.name for p in suit.parts if g.open_edges(p.mesh) or g.signed_volume(p.mesh) <= 0]
    assert bad == []


def test_the_suit_stands_on_the_origin_within_its_height(suit, profile):
    low = min(g.bounds(p.mesh)[0][2] for p in suit.parts)
    high = max(g.bounds(p.mesh)[1][2] for p in suit.parts)
    assert low == pytest.approx(0.0, abs=1e-9) and high <= profile["nominal_height_m"]


def test_the_two_sides_mirror_each_other(suit):
    parts = {p.name: p for p in suit.parts}
    for name, part in parts.items():
        if name.endswith("_r"):
            other = parts[design.mirrored_name(name)]
            (lo, hi), (olo, ohi) = g.bounds(part.mesh), g.bounds(other.mesh)
            assert other.segment == part.segment[:-2] + "_l" if part.segment.endswith("_r") else part.segment
            assert (olo[0], ohi[0]) == pytest.approx((-hi[0], -lo[0])) and olo[1:] == pytest.approx(lo[1:])


def test_the_rig_is_a_tree_rooted_at_the_torso(suit):
    bones = {bone.name: bone for bone in suit.bones}
    roots = [name for name, bone in bones.items() if bone.parent is None]
    assert roots == ["torso"]
    for bone in suit.bones:
        seen, at = set(), bone
        while at.parent is not None:
            assert at.name not in seen, "the rig has a cycle"
            seen.add(at.name)
            at = bones[at.parent]
    arm = bones["upper_arm_r"]
    assert arm.head[0] < 0 and arm.tail[2] < arm.head[2], "the right arm hangs down on the suit's right (-x)"


def test_the_suit_scales_with_the_spec_height(profile, suit):
    taller = design.generate(profile, rig_at(profile["nominal_height_m"] * 1.1))
    high = max(g.bounds(p.mesh)[1][2] for p in suit.parts)
    assert max(g.bounds(p.mesh)[1][2] for p in taller.parts) == pytest.approx(high * 1.1)
    assert taller.bones[0].tail[2] == pytest.approx(suit.bones[0].tail[2] * 1.1)


def _glowing(color, strength):
    return {"emission": {"color": color, "strength": strength}}


def test_every_glow_shares_the_brightest_strength_with_its_colour_scaled():
    materials = {"bright": _glowing([1.0, 0.5, 0.0], 6.0), "dim": _glowing([0.0, 1.0, 1.0], 4.5), "matte": {"emission": None}}
    ceiling = design.glow_ceiling(materials)
    assert ceiling == 6.0
    assert design.glow(materials["bright"], ceiling) == (pytest.approx((1.0, 0.5, 0.0)), 6.0)
    colour, strength = design.glow(materials["dim"], ceiling)
    assert strength == 6.0 and colour == pytest.approx((0.0, 0.75, 0.75))   # 4.5 / 6 of the colour
    assert design.glow(materials["matte"], ceiling) == ((0.0, 0.0, 0.0), 0.0)
    assert design.glow_ceiling({"matte": {"emission": None}}) == 0.0


def test_seams_take_the_seam_material_unless_a_line_names_its_own(profile, suit):
    lines = profile["seams"]["lines"]
    own = {i: line["material"] for i, line in enumerate(lines) if line.get("material")}
    assert own, "the profile has accent hairlines"
    for part in suit.parts:
        if part.name.startswith("seam_"):
            index = int(part.name.split("_")[1])
            assert part.material == own.get(index, profile["seams"]["material"])


def test_hex_colours_are_display_srgb_converted_to_linear(profile):
    checked = validate_visual_profile(_broken(profile, lambda p: p["materials"]["armor"].__setitem__("color", "#FF8000")))
    assert checked["materials"]["armor"]["color"] == pytest.approx([1.0, 0.21586, 0.0], abs=1e-5)


def test_the_accent_material_is_the_mode_the_profile_names(profile):
    for mode in profile["accent_modes"]:
        checked = validate_visual_profile(_broken(_unresolved(profile), lambda p: p.__setitem__("trim_accent_mode", mode)))
        assert checked["materials"]["accent"] == checked["accent_modes"][mode]


def _unresolved(profile):
    """The profile as written: materials.accent is filled in by the check, not in the file."""
    raw = copy.deepcopy(profile)
    raw["materials"].pop("accent")
    return raw


def _broken(profile, change):
    copy_ = copy.deepcopy(profile)
    change(copy_)
    return copy_


@pytest.mark.parametrize("change, reason", [
    (lambda p: p["plates"][0].__setitem__("material", "chrome"), "unknown materials \\['chrome'\\]"),
    (lambda p: p["plates"][0].__setitem__("segment", "tail"), "segments without bones \\['tail'\\]"),
    (lambda p: p["rig"].append({**p["rig"][0], "bone": "wing"}), "not the skeleton's segments"),
    (lambda p: p["rig"].append(dict(p["rig"][0])), "a bone is defined twice"),
    # the helmet's crown moved down to a lower station: the chain no longer ends at the skeleton's head_top
    (lambda p: next(c for c in p["chains"] if c["name"] == "helmet")["joints"].__setitem__("crown", 1.775),
     "bone head: its chain's tail is"),
    (lambda p: p.__setitem__("rig_fit_m", 1e-7), "rig_fit_m"),
    (lambda p: p["chains"].append(dict(p["chains"][0])), "two chains share a name"),
    (lambda p: p["plates"].append(dict(p["plates"][0])), "duplicate part names True"),
    (lambda p: p["hardware"]["placements"][0].__setitem__("kind", "rivet"), "unknown hardware kind 'rivet'"),
    (lambda p: p["hardware"]["placements"][-1].__setitem__("ring", p["hardware"]["placements"][0]["ring"]), "exactly one of view and at, ring, or spots"),
    (lambda p: p["hardware"]["placements"][0].__setitem__("ring", None), "exactly one of view and at, ring, or spots"),
    (lambda p: next(s for s in p["hardware"]["placements"] if s.get("at")).__setitem__(
        "spots", {"tilt": [0.0, 0.0, 0.0], "at": [[0.0, 0.0, 0.0]]}), "exactly one of view and at, ring, or spots"),
])
def test_a_design_that_does_not_hold_together_is_refused_with_the_reason(profile, change, reason):
    with pytest.raises(design.DesignError, match=reason):
        design.generate(_broken(profile, change), rig_at(1.8))


@pytest.mark.parametrize("change, reason", [
    (lambda p: p["materials"]["armor"].__setitem__("pattern", "plaid"), "materials.armor.pattern"),
    (lambda p: p["surface"].__setitem__("scratch_width", 0.5), "surface.scratch_width"),
    (lambda p: p["export"].__setitem__("bake_margin_px", 15), "export.bake_margin_px"),
    (lambda p: p["export"].__setitem__("ao_distance_m", 0), "export.ao_distance_m"),
    (lambda p: p["surface"].__setitem__("breakup_band", [0.7, 0.3]), "breakup_band must rise"),
    (lambda p: p["surface"].__setitem__("breakup_band", [0.5, 0.5]), "breakup_band must rise"),
    (lambda p: p["materials"]["armor"].__setitem__("roughness_range", [0.5, 0.2]), "armor.roughness_range must rise"),
    (lambda p: p["materials"]["glow_cyan"]["emission"].__setitem__("edge_share", 1.5), "edge_share"),
    (lambda p: p["materials"]["armor"]["wear"].__setitem__("scratch_bump", -0.1), "scratch_bump"),
    (lambda p: p["studio"]["render"]["glare"].__setitem__("strength", 2.0), "glare.strength"),
    (lambda p: p["plates"][0].__setitem__("facet_softness", 1.2), "facet_softness"),
    (lambda p: p["fit"]["sweeps"][0].__setitem__("deg", 200.0), "fit.sweeps"),
    (lambda p: p["fit"].__setitem__("sample_every", 0), "fit.sample_every"),
    (lambda p: p["fit"]["seated"][0].pop("why"), "fit.seated"),
    (lambda p: p["export"]["lods"][0].pop("max_triangles"), "max_triangles"),
    (lambda p: p["surface"].__setitem__("scratch_width", 0.0), "surface.scratch_width"),
    (lambda p: p["surface"].__setitem__("scratch_turns_deg", []), "surface.scratch_turns_deg"),
    (lambda p: p["materials"]["armor"]["wear"].__setitem__("scratches", 1.5), "materials.armor.wear.scratches"),
    (lambda p: p["viewer"]["verdict_tint"].pop("VERDICT_PASSED"), "VERDICT_PASSED"),
    (lambda p: p["viewer"]["keys"].__setitem__("thrust", "tt"), "keys.thrust"),
    (lambda p: p["viewer"]["keys"].__setitem__("thrust", p["viewer"]["keys"]["braking_halo"]), "the same key"),
    (lambda p: p["export"].__setitem__("texture_px", 32), "export.texture_px"),
    (lambda p: p["plates"][0].__setitem__("deg", [10]), "plates\\[0\\].deg"),
    (lambda p: p.__setitem__("sparkle", True), "unknown: \\['sparkle'\\]"),
    (lambda p: p["delta"]["steps"][0].__setitem__(1, 1.0), "delta.steps"),
    (lambda p: p["studio"].__setitem__("floor_material", "marble"), "floor_material 'marble'"),
    (lambda p: p["plates"][0].__setitem__("mirror", None), "plates\\[0\\].mirror"),  # null is absence only when the default is
    (lambda p: p["hands"][0]["digits"][0]["bones"][0].__setitem__(0, -0.04), "hands\\[0\\].digits\\[0\\].bones"),
    (lambda p: p["hands"][0]["digits"][0]["bones"][0].pop(), "half_thickness, curl_deg"),
    (lambda p: p["hands"][0].__setitem__("end_share", 0.5), "hands\\[0\\].end_share"),
    (lambda p: p["materials"]["armor"]["wear"].pop("color"), "materials.armor.wear keys missing: \\['color'\\]"),
    (lambda p: p["materials"]["armor"].__setitem__("smudge", 1.5), "materials.armor.smudge"),
    (lambda p: p["studio"]["render"].__setitem__("engine", "WORKBENCH"), "studio.render.engine"),
    (lambda p: p["studio"]["environment"].__setitem__("horizon_height", 1.0), "studio.environment.horizon_height"),
    (lambda p: p["plates"][0].__setitem__("outline_n", 0.5), "plates\\[0\\].outline_n"),
    (lambda p: p["plates"][0].__setitem__("crown", -0.01), "plates\\[0\\].crown"),
    (lambda p: p["panels"][0].__setitem__("view", "oblique"), "panels\\[0\\].view"),
    (lambda p: p["panels"][0].__setitem__("taper", [1.0, 0.0]), "panels\\[0\\].taper"),
    (lambda p: p["materials"]["armor"].__setitem__("color", "#12345"), "materials.armor.color"),
    (lambda p: p["materials"]["armor"].__setitem__("color", "#GG0000"), "materials.armor.color"),
    (lambda p: p["materials"]["glow_white"]["emission"].__setitem__("strength", 0.0), "glow_white.emission.strength"),
    (lambda p: p.__setitem__("trim_accent_mode", "chrome"), "trim_accent_mode 'chrome'"),
    (lambda p: p["materials"]["accent"].__setitem__("roughness", 0.9), "materials.accent differs from accent_modes"),
    (lambda p: p["studio"]["viewport"].__setitem__("scene_lighting", 1), "studio.viewport.scene_lighting"),
    (lambda p: p["studio"]["lights"][0].__setitem__("size_y_m", 0.0), "lights\\[0\\].size_y_m"),
])
def test_a_bad_profile_is_refused_naming_the_key(profile, change, reason):
    with pytest.raises(VisualProfileError, match=reason):
        validate_visual_profile(_broken(profile, change))


def test_a_checked_profile_checks_again_unchanged(profile):
    """The builder re-validates what it was handed: defaults (nulls included) must pass a second time."""
    again = validate_visual_profile(copy.deepcopy(profile))
    assert again == profile and values_sha256(again) == values_sha256(profile)


def test_every_digit_curls_toward_the_palm_and_leaves_from_its_base(profile):
    hand = profile["hands"][0]
    for digit in hand["digits"]:
        parts = list(design._digit(hand, digit))
        assert [name for name, _, _ in parts][:2] == [f"{digit['name']}_joint_0", f"{digit['name']}_0"]
        first_joint, last_bone = parts[0][2], parts[-1][2]
        centre = [sum(c) / len(c) for c in zip(*first_joint.vertices)]
        assert centre == pytest.approx(digit["base"], abs=1e-9)
        if sum(bone[3] for bone in digit["bones"]) > 0:      # curled: the tip lies toward the palm (+x)
            assert g.bounds(last_bone)[1][0] > digit["base"][0]


def test_a_hand_is_optional_and_a_profile_without_one_has_no_digits(profile):
    bare = copy.deepcopy(profile)
    bare.pop("hands")
    checked = validate_visual_profile(bare)
    assert checked["hands"] == []
    assert not any(p.name.startswith("hand_") for p in design.generate(checked, rig_at(1.8)).parts)


def test_hardware_sits_its_lift_off_the_surface_and_carries_its_feature_size(profile):
    """A bolt's base is `lift` out along the surface normal, and its part names the bolt's own size (its chamfer cap)."""
    spec = next(s for s in profile["hardware"]["placements"] if s["name"] == "pectoral_bolts")
    chains = {c["name"]: design.Chain(c) for c in profile["chains"]}
    kind = design._kind(profile["hardware"]["kinds"], spec["kind"])
    spec = {**spec, "lift": 0.01, "at": [spec["at"][0]], "spin_deg": 0.0}   # not snapped: lift off the chain's surface
    mesh = design._on_surface(chains["torso"], spec, kind, None, profile["calm_faces"])
    point, frame = design.g.surface_frame(chains["torso"].profile, "front", *spec["at"][0], design.g.widest(chains["torso"].profile))
    normal = [row[2] for row in frame]
    heights = [sum((v - p) * n for v, p, n in zip(vertex, point, normal)) for vertex in mesh.vertices]
    assert min(heights) == pytest.approx(spec["lift"] + design.g.bounds(kind)[0][2], abs=1e-9)   # the kind's own base, lifted
    suit = design.generate(profile, rig_at(1.8))
    bolts = [p for p in suit.parts if p.name.startswith("pectoral_bolts")]
    low, high = design.g.bounds(kind)
    scale = 1.8 / profile["nominal_height_m"]
    assert len(bolts) == 2 and all(p.feature_m == pytest.approx(min(b - a for a, b in zip(low, high)) * scale) for p in bolts)
    assert next(p for p in suit.parts if p.name == "knee_piston_rod_r").feature_m == pytest.approx(2 * 0.0040 * scale)


def test_spots_place_one_turned_copy_at_each_point(profile):
    """A spots placement puts its kind at every point, turned by the tilt: knuckle guards face out of the back of the hand."""
    kinds = {"block": [[4, 0.002, 0.003, 0.0, 0.0, 0.0, 0.004]]}
    spec = {"name": "t", "kind": "block", "lift": 0.0, "spin_deg": 0.0, "at": None, "ring": None,
            "spots": {"tilt": [0.0, -90.0, 0.0], "at": [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]}}
    mesh = design._on_spots(spec, design._kind(kinds, "block"))
    low, high = design.g.bounds(mesh)
    assert low == pytest.approx((0.1 - 0.004, -0.003, -0.002)) and high == pytest.approx((0.2, 0.003, 0.002))
    assert len(mesh.vertices) == 16


def test_each_finger_bone_carries_a_plate_on_its_back(profile):
    """Plated fingers: one plate per bone, inside the bone's length, on the side away from the palm (-x)."""
    plate = {"material": "armor", "length_share": 0.7, "width_scale": 0.85, "thickness": 0.003, "embed": 0.001}
    low, high = design.g.bounds(design._bone_plate(plate, 0.040, 0.012, 0.013))
    assert low == pytest.approx((-0.013 + 0.001 - 0.003, -0.85 * 0.012, -0.040 + 0.006))
    assert high == pytest.approx((-0.013 + 0.001, 0.85 * 0.012, -0.006))
    suit = design.generate(profile, rig_at(1.8))
    bones = sum(len(d["bones"]) for h in profile["hands"] for d in h["digits"]) * 2
    assert sum(p.name.startswith("hand_") and "_plate_" in p.name for p in suit.parts) == bones


def test_a_decal_lands_on_its_part_or_its_right_twin_and_is_refused_without_one(profile):
    """A mirrored part's left decal is laid on the right twin, flipped (then mirrored); a centre part takes only one side."""
    names = {"quad_plate_r", "quad_plate_l", "lumbar_keystone"}
    place = lambda target: {"name": "d", "target": target}  # noqa: E731
    assert design.decal_target(names, place("quad_plate"), "right") == ("quad_plate_r", False)
    assert design.decal_target(names, place("quad_plate"), "left") == ("quad_plate_r", True)
    assert design.decal_target(names, place("lumbar_keystone"), "right") == ("lumbar_keystone", False)
    for target, side in (("lumbar_keystone", "left"), ("visor_r", "right"), ("nothing", "right")):
        with pytest.raises(design.DesignError, match="no .* part"):
            design.decal_target(names, place(target), side)


@pytest.mark.parametrize("change, reason", [
    (lambda p: p["decals"]["placements"][0].__setitem__("design", "nope"), "unknown design 'nope'"),
    (lambda p: p["decals"]["placements"][0].__setitem__("target", "nothing"), "no left part 'nothing'"),
    (lambda p: next(iter(p["decals"]["designs"].values()))[0].__setitem__("material", "chrome"), "unknown material 'chrome'"),
    (lambda p: p["decals"]["designs"]["no_step"][0].__setitem__("count", None), "stripes decal element needs count"),
    (lambda p: p["decals"]["designs"]["tx01_plate"][0].__setitem__("stroke", None), "frame decal element needs stroke"),
    (lambda p: p["decals"]["designs"]["tx01_plate"][1].__setitem__("height", None), "text decal element needs height"),
])
def test_a_decal_that_does_not_hold_together_is_refused(profile, change, reason):
    with pytest.raises(design.DesignError, match=reason):
        design.generate(_broken(profile, change), rig_at(1.8))


def test_decal_ink_stacks_by_layer_and_leaves_text_to_the_font(profile):
    decals = profile["decals"]
    bar, text = decals["designs"]["tx01_plate"][2], decals["designs"]["tx01_plate"][3]
    assert design.decal_ink(text, decals["ink_m"]) is None
    low, high = design.g.bounds(design.decal_ink({**bar, "layer": 2}, decals["ink_m"]))
    assert (low[2], high[2]) == pytest.approx((2 * decals["ink_m"], 3 * decals["ink_m"]))


def test_a_ring_puts_its_copies_round_a_circle_facing_its_tilt():
    """A pivot disc's bolts: count copies at radius from the centre, the first at phase_deg, turned by tilt."""
    kind = design.g.stack([[4, 0.001, 0.001, 0.0, 0.0, 0.0, 0.002]])
    ring = {"at": [0.1, 0.2, 0.3], "tilt": [0.0, -90.0, 0.0], "radius": 0.05, "count": 4, "phase_deg": 90.0}
    mesh = design._on_ring({"lift": 0.0, "spin_deg": 0.0, "chain": None, "ring": {**ring, "seat": None}}, kind, {})
    copies = [mesh.vertices[k * 8:(k + 1) * 8] for k in range(4)]
    centres = [tuple(sum(c) / 8 for c in zip(*copy)) for copy in copies]
    for centre in centres:   # tilt [0, -90, 0] turns the ring's plane to face -x: the copies sit in x = 0.1 - 0.001
        assert centre[0] == pytest.approx(0.1 - 0.001)
        assert math.dist(centre[1:], (0.2, 0.3)) == pytest.approx(0.05)
    assert centres[0][1:] == pytest.approx((0.2 + 0.05, 0.3)), "the first copy at phase_deg"


def test_a_warning_triangle_is_a_frame_its_stroke_wide():
    outer, inner = design._warning([0.02, 0.017], 0.002, (0.0, 0.0))
    def inradius(tri):
        (ax, ay), (bx, by), (cx, cy) = tri
        sides = [math.dist(tri[i], tri[(i + 1) % 3]) for i in range(3)]
        area = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2
        return 2 * area / sum(sides)
    assert inradius(outer) - inradius(inner) == pytest.approx(0.002)
    def incentre(tri):
        sides = [math.dist(tri[(i + 1) % 3], tri[(i + 2) % 3]) for i in range(3)]
        return tuple(sum(s * p[k] for s, p in zip(sides, tri)) / sum(sides) for k in (0, 1))
    assert incentre(inner) == pytest.approx(incentre(outer)), "the hole is centred: an even stroke all round"


def _area(outline):
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1])))


def test_a_frame_decal_is_its_stroke_wide_all_round(profile):
    """The ink of a frame is the outer chamfered rect less a hole set stroke in on every side."""
    ink_m = profile["decals"]["ink_m"]
    frame = {"shape": "frame", "size": [0.06, 0.03], "stroke": 0.002, "chamfer": 0.004, "at": [0.0, 0.0], "layer": 0}
    outer = design.g.chamfered_rect(0.06, 0.03, 0.004)
    hole = design.g.chamfered_rect(0.056, 0.026, 0.004 - 0.6 * 0.002)
    volume = design.g.signed_volume(design.decal_ink(frame, ink_m))
    assert volume == pytest.approx(ink_m * (_area(outer) - _area(hole)), rel=1e-6)


def test_chevrons_point_where_the_element_says(profile):
    ink_m = profile["decals"]["ink_m"]
    base = {"shape": "chevrons", "size": [0.03, 0.01], "count": 1, "stroke": 0.002, "at": [0.0, 0.0], "layer": 0}
    for pointing, sign in (("right", 1), ("left", -1)):
        mesh = design.decal_ink({**base, "pointing": pointing}, ink_m)
        tip = max(mesh.vertices, key=lambda v: sign * v[0])
        assert tip[1] == pytest.approx(0.0), pointing


def test_a_profile_without_decals_has_none(profile):
    bare = copy.deepcopy(profile)
    bare.pop("decals")
    checked = validate_visual_profile(bare)
    assert checked["decals"]["placements"] == [] and checked["decals"]["designs"] == {}


def _parts(profile):
    return {p.name: p for p in design.generate(profile, rig_at(profile["nominal_height_m"])).parts}


def test_a_bolt_sits_on_its_plate_wherever_the_plate_stands(profile):
    """quad_bolts sit on the thigh's front shell: moving it out 10 mm carries them with it, so they never float or sink."""
    near = _parts(profile)
    moved = copy.deepcopy(profile)
    next(p for p in moved["polygon_plates"] if p["name"] == "thigh_front")["standoff_m"] += 0.010
    far = _parts(moved)
    shift = [b[1] - a[1] for a, b in zip(near["quad_bolts_r"].mesh.vertices, far["quad_bolts_r"].mesh.vertices)]
    assert all(s < -0.008 for s in shift), "the bolts did not move out (to -y) with the plate"
    for parts in (near, far):   # each bolt's base is on the plate's face, not floating off it nor buried in it
        plate, vertices = design.g.Caster(parts["thigh_front_r"].mesh), parts["quad_bolts_r"].mesh.vertices
        middle = sum(v[0] for v in vertices) / len(vertices)
        for copy_ in ([v for v in vertices if v[0] < middle], [v for v in vertices if v[0] >= middle]):
            for x, base, z in sorted(copy_, key=lambda v: -v[1])[:8]:   # front is -y: the base faces the body
                face = base - 0.05 + plate.first_hit((x, base - 0.05, z), (0.0, 1.0, 0.0))
                # seated into the face (its washer starts below it): no rim stands off the plate, even where the plate
                # bends away under the flat washer, and none sinks more than 3 mm
                assert 0.0 <= base - face < 0.003, (x, z, face, base)


def test_a_trim_resting_on_a_plate_follows_it(profile):
    moved = copy.deepcopy(profile)
    next(p for p in moved["plates"] if p["name"] == "vambrace")["gap"] += 0.006
    before, after = (design.g.bounds(_parts(p)["vambrace_accent_r"].mesh) for p in (profile, moved))
    assert after != before


@pytest.mark.parametrize("change, reason", [
    (lambda p: next(h for h in p["hardware"]["placements"] if h["name"] == "quad_bolts").__setitem__("sits_on", "nothing"),
     "no part 'nothing' to sit on"),
    (lambda p: next(h for h in p["hardware"]["placements"] if h["name"] == "quad_bolts").__setitem__("sits_on", "chest"),
     "quad_bolts: a copy is not over the part it is on"),
    (lambda p: next(x for x in p["plates"] if x["name"] == "vambrace_accent").__setitem__("rests_on", "shin_plate"),
     "rests on 'shin_plate', which is no plate on chain 'arm'"),
])
def test_hardware_and_trims_need_a_real_part_under_them(profile, change, reason):
    with pytest.raises(design.DesignError, match=reason):
        design.generate(_broken(profile, change), rig_at(1.8))


def test_every_bone_end_inside_a_chain_has_its_own_station(profile):
    """The S-curve and harmonics live between stations: a joint off a station could move a bone."""
    def drop_knee(p):
        leg = next(c for c in p["chains"] if c["name"] == "leg")
        leg["sections"] = [s for s in leg["sections"] if abs(s[0] - leg["joints"]["knee"]) > 1e-9]
    with pytest.raises(design.DesignError, match="joint 'knee' at z 0.505 has no station of its own"):
        design.generate(_broken(profile, drop_knee), rig_at(1.8))


def test_the_bones_are_the_skeletons_and_sit_on_the_chain_centres(profile, suit):
    """Every bone is the suit spec's (decision D1), and each end lies within rig_fit_m of its chain's centre
    at the joint: harmonics never move the rig, and the look cannot drift from the body the physics flies."""
    chains = {c["name"]: design.Chain(c) for c in profile["chains"]}
    skeleton = {bone["name"]: bone for bone in rig_at(profile["nominal_height_m"])["bones"]}
    for entry in profile["rig"]:
        bone = next(b for b in suit.bones if b.name == entry["bone"])
        assert bone.head == tuple(skeleton[bone.name]["head"]) and bone.parent == skeleton[bone.name]["parent"]
        assert bone.head == pytest.approx(chains[entry["chain"]].centre(entry["head"]), abs=profile["rig_fit_m"])


def _behind(plane, cz, v):
    """How far a point lies behind the Delta's front plane, along the plane's normal."""
    return (v[1] - plane.at(v[2], cz)) / math.sqrt(1.0 + plane.slope ** 2)


def test_the_delta_sinks_into_the_chest_plate_never_out_of_it(profile, suit):
    """Each step's front face lies `back` behind the Delta's (tilted) plane, along its normal (step 0's negative
    back is its raised rim), and its body runs `depth` further in: no part of the Delta stands proud of the rim."""
    made, cz = {p.name: p for p in suit.parts}, profile["delta"]["centre"][1]
    plane = design._flush(profile["delta"], made)
    for index, (_, _, back, depth, _) in enumerate(profile["delta"]["steps"]):
        behind = [_behind(plane, cz, v) for v in made[f"delta_step_{index}"].mesh.vertices]
        assert min(behind) == pytest.approx(back, abs=1e-9) and max(behind) == pytest.approx(back + depth, abs=1e-9)
    rim = min(step[2] for step in profile["delta"]["steps"])
    assert min(_behind(plane, cz, v) for p in suit.parts if p.origin.startswith("delta") for v in p.mesh.vertices) >= rim - 1e-9


def test_the_delta_leans_with_the_chest_face_behind_its_rim(profile, suit):
    """The plane is the chest face's own plane behind the rim: it leans back as the chest does (an upright
    Delta's top stood out of the side outline), and half the rim's face points lie in front of it."""
    made, cz = {p.name: p for p in suit.parts}, profile["delta"]["centre"][1]
    plane, hits = design._flush(profile["delta"], made), design._rim_hits(profile["delta"], made)
    assert plane.slope > 0.2, "the chest leans back over the Delta: so must the Delta"
    offsets = [y - plane.at(z, cz) for z, y in hits]
    assert sum(o < -1e-9 for o in offsets) <= len(offsets) // 2 and sum(o > 1e-9 for o in offsets) <= len(offsets) // 2


@pytest.mark.parametrize("camera", ["front", "back", "left"])
def test_no_part_floats_free_of_the_suit_in_any_view(suit, camera):
    """Drawn orthographically, the whole suit is one connected silhouette: a part standing off the body with
    nothing under it (a stale absolute position, a gap set past its neighbours) shows as an island."""
    import numpy as np
    from scipy import ndimage

    import ortho
    frame = ortho.Frame(1000.0, 1900.0, 600.0, (2000, 1200))
    ids = ortho.raster(*ortho.triangles([p.mesh for p in suit.parts]), camera, frame)
    labels, count = ndimage.label(ids >= 0, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    islands = {suit.parts[i].name for k in np.argsort(sizes)[:-1] + 1 for i in np.unique(ids[labels == k])}
    assert count == 1, f"floating free of the suit seen from the {camera}: {sorted(islands)}"


def test_a_seated_disc_follows_the_body_it_sits_on(profile):
    """The knee's pivot discs sit on the leg's surface: a fuller knee carries both outward with it."""
    fuller = copy.deepcopy(profile)
    leg = next(c for c in fuller["chains"] if c["name"] == "leg")
    leg["sections"] = [[row[0], row[1] + 0.01, *row[2:]] for row in leg["sections"]]
    before, after = _parts(profile), _parts(fuller)
    inner = [max(v[0] for v in parts["knee_disc_inner_r"].mesh.vertices) for parts in (before, after)]
    outer = [min(v[0] for v in parts["knee_disc_outer_r"].mesh.vertices) for parts in (before, after)]
    # 1 cm more half width is 1 cm more surface, give or take the knee's harmonics (a few percent)
    assert inner[1] - inner[0] == pytest.approx(0.01, abs=1e-3) and outer[1] - outer[0] == pytest.approx(-0.01, abs=1e-3)


def test_the_delta_sits_flush_with_the_chest_plate_wherever_its_fit_puts_it(profile):
    moved = copy.deepcopy(profile)
    next(p for p in moved["polygon_plates"] if p["name"] == "chest")["standoff_m"] += 0.006
    fronts = [min(v[1] for v in _parts(p)["delta_step_0"].mesh.vertices) for p in (profile, moved)]
    assert fronts[1] - fronts[0] == pytest.approx(-0.006, abs=0.001), "the Delta did not come forward with the plate"


def test_a_trim_on_a_leaning_lame_follows_its_lean(profile):
    """A trim resting on a lame (both the test's own): tipping the lame's top out moves the trim with it."""
    arm = {"chain": "arm", "segment": "upper_arm_r", "mirror": True}
    reach = []
    for gap_top in (0.0012, 0.008):
        tried = copy.deepcopy(profile)
        tried["plates"] += [
            {**arm, "name": "lame", "z": [-0.100, -0.032], "deg": [-30, 210], "gap": 0.012, "gap_top": gap_top,
             "thickness": 0.008, "crown": 0.002, "outline_n": 6.0, "material": "armor"},
            {**arm, "name": "lame_trim", "z": [-0.098, -0.092], "deg": [-28, 208], "gap": 0.0, "rests_on": "lame",
             "thickness": 0.003, "material": "accent"}]
        parts = _parts(validate_visual_profile(tried))
        reach.append(max(abs(v[0]) for v in parts["lame_trim_r"].mesh.vertices))
    assert reach[1] > reach[0]


@pytest.mark.parametrize("change, reason", [
    (lambda p: p["chains"][0]["sections"].__setitem__(1, p["chains"][0]["sections"][1][:7] + [[[0.3, 0.3]]]), "fold"),
    (lambda p: p["chains"][0]["sections"].__setitem__(1, p["chains"][0]["sections"][1][:7] + [[[0.01, 0.0]] * 5]), "sections"),
    (lambda p: p["chains"][0]["sections"][1].extend([[[0.1, 0.0]], 1.0]), "sections"),
    (lambda p: p["plates"][0].__setitem__("gap_top", -0.001), "gap_top"),
    (lambda p: p["plates"][0].__setitem__("edge_ratio", 1.5), "edge_ratio"),
    (lambda p: p["delta"].__setitem__("flush_with", {"part": "nothing", "rim_samples": 4}), None),
])
def test_station_harmonics_and_plate_leans_are_checked(profile, change, reason):
    if reason is None:
        with pytest.raises(design.DesignError, match="no part 'nothing' to sit flush with"):
            design.generate(_broken(profile, change), rig_at(1.8))
        return
    with pytest.raises(VisualProfileError, match=reason):
        validate_visual_profile(_broken(profile, change))


def test_a_plates_own_taper_overrides_the_suits_and_reaches_its_shell(profile):
    """edge_m and edge_ratio (thick at the crown, thinner at the rim, so the muscle reads through) belong to
    the plate when it names them, else to geometry (the shell's taper itself: test_geometry)."""
    geometry = profile["geometry"]
    quad = next(p for p in profile["plates"] if p["name"] == "shin_plate")
    own, plain = design._plate(quad, 0.004, geometry), design._plate({**quad, "edge_m": None, "edge_ratio": None}, 0.004, geometry)
    assert (own.edge, own.edge_ratio) == (quad["edge_m"], quad["edge_ratio"])
    assert (plain.edge, plain.edge_ratio) == (geometry["plate_edge_m"], geometry["plate_edge_ratio"])


def test_the_profile_allows_the_harmonics_the_geometry_engine_carries():
    from backend import visual_profile
    assert visual_profile.HARMONIC_LIMIT == g.HARMONICS


def test_every_part_says_what_made_it(suit):
    """The build's triangle report groups parts by origin: an unlabelled part would go uncounted."""
    unlabelled = [p.name for p in suit.parts if ":" not in p.origin]
    assert unlabelled == []
    hardware = {p.origin for p in suit.parts if p.origin.startswith("hardware:")}
    assert "hardware:shoulder_disc_bolts:hex_bolt" in hardware


def test_a_delta_core_buried_in_the_body_is_refused(profile):
    """The core's face must clear the body behind it by delta.core_clearance_m: sunk 16 mm into a sternum
    the body fit brought forward, its base lies inside the body (which shows through it, and bakes into it)."""
    deep = copy.deepcopy(profile)
    deep["delta"]["core"][1] = 0.016
    with pytest.raises(design.DesignError, match="delta: its core's face is -.* mm clear of the body"):
        design.generate(deep, rig_at(deep["nominal_height_m"]))


def _floor(step_m):
    """Two 10 cm tiles side by side facing up, the one at x > 0 raised step_m: a groove's or rim's edge between."""
    tile = lambda x0, z: [(x0, -0.05, z), (x0 + 0.05, -0.05, z), (x0 + 0.05, 0.05, z), (x0, 0.05, z)]  # noqa: E731
    return g.Caster(g.Mesh(tile(-0.05, 0.0) + tile(0.0, step_m), [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]))


def test_a_calm_face_takes_a_footprint_and_a_step_or_an_edge_under_it_is_refused():
    spots = design.grid((-0.02, 0.02, -0.01, 0.01), (7, 5))
    starts = [(a, b, 1.0) for a, b in spots]
    design.calm(_floor(0.0), starts, (0.0, 0.0, -1.0), spots, 0.0006, "flat")
    with pytest.raises(design.DesignError, match="straddles a rim, chamfer or groove"):
        design.calm(_floor(0.002), starts, (0.0, 0.0, -1.0), spots, 0.0006, "stepped")
    with pytest.raises(design.DesignError, match="hangs off"):
        design.calm(_floor(0.0), [(a + 0.04, b, 1.0) for a, b in spots], (0.0, 0.0, -1.0), spots, 0.0006, "over the edge")


def test_a_decals_footprint_covers_its_shapes_and_its_text_at_the_fonts_advance():
    elements = [{"shape": "rect", "at": [0.0, 0.01], "size": [0.02, 0.004]},
                {"shape": "text", "at": [0.0, 0.0], "text": "ABCD", "height": 0.01, "spacing": 1.0, "align": "left"}]
    assert design.footprint(elements, 0.5) == pytest.approx((-0.01, 0.02, -0.005, 0.012))


def test_a_calm_decal_or_bolt_on_a_rim_is_refused_and_on_the_legs_none_may_skip_the_check(profile):
    """decal_heel back where the boot's heel rim now runs (Block 4C moved it 35 mm forward onto the calm side):
    refused; told not to ask, refused too while the boot is a required segment; outside one it may skip."""
    on_rim = lambda p: next(d for d in p["decals"]["placements"] if d["name"] == "decal_heel").__setitem__("at", [0.060, 0.065])  # noqa: E731
    with pytest.raises(design.DesignError, match="decal_heel .* straddles"):
        design.generate(_broken(profile, on_rim), rig_at(1.8))
    quiet = _broken(_broken(profile, on_rim),
                    lambda p: next(d for d in p["decals"]["placements"] if d["name"] == "decal_heel").__setitem__("calm", False))
    with pytest.raises(design.DesignError, match="decal_heel lies on a part of boot_r: every placement there must ask"):
        design.generate(quiet, rig_at(1.8))
    design.generate(_broken(quiet, lambda p: p["calm_faces"].__setitem__("required_segments", [])), rig_at(1.8))


def test_a_fastener_on_a_required_segment_must_ask_for_a_calm_face():
    faces = {"required_segments": ["thigh", "shin", "boot"]}
    with pytest.raises(design.DesignError, match="quad_bolts lies on a part of thigh_l"):
        design.must_be_calm({"name": "quad_bolts", "calm": False}, "thigh_l", faces)
    design.must_be_calm({"name": "quad_bolts", "calm": True}, "thigh_l", faces)
    design.must_be_calm({"name": "pectoral_bolts", "calm": False}, "torso", faces)


def test_nothing_but_its_housing_hangs_in_a_thrusters_nozzle_zone():
    rig = {"thrusters": [{"name": "boot_r", "segment": "boot_r", "exit": (0.0, 0.0, 0.02), "axis": (0.0, 0.0, 1.0),
                          "radius_m": 0.05}]}
    zones = {"thrusters": ["boot_r"], "housing": ["boot_r", "boot_sole"]}
    under = lambda name, x, segment="boot_r": design.Part(name, segment, "armor", g.Mesh([(x, 0.0, 0.01)], []))  # noqa: E731
    design._check_nozzles(zones, [under("boot_r", 0.0), under("boot_sole_r", 0.0), under("tread_r", 0.06),
                                  under("shin_r", 0.0, "shin_r")], rig)
    with pytest.raises(design.DesignError, match="tread_r lies in thruster boot_r's nozzle zone"):
        design._check_nozzles(zones, [under("tread_r", 0.04)], rig)
    with pytest.raises(design.DesignError, match="no thruster 'boot_x'"):
        design._check_nozzles({**zones, "thrusters": ["boot_x"]}, [], rig)
    with pytest.raises(design.DesignError, match="does not fire down"):
        design._check_nozzles(zones, [], {"thrusters": [{**rig["thrusters"][0], "axis": (0.0, 0.0, -1.0)}]})


def test_the_suit_spec_puts_the_boot_thrusters_in_the_rig():
    rig = rig_at(1.8)
    thrusters = {t["name"]: t for t in rig["thrusters"]}
    assert {"boot_l", "boot_r"} <= set(thrusters)
    assert all(thrusters[n]["radius_m"] > 0 and thrusters[n]["segment"] == n for n in ("boot_l", "boot_r"))


def _recess_specs(visor_thickness):
    over = {"name": "brow", "chain": "helmet", "rests_on": None, "standoff_m": 0.0015}
    visor = {"name": "visor", "chain": "helmet", "standoff_m": 0.0, "thickness_m": visor_thickness, "crown_m": 0.0,
             "recessed_under": {"plates": ["brow"], "clearance_m": 0.0005}}
    return visor, {"brow": over, "visor": visor}


def test_a_recessed_plate_keeps_its_face_clear_under_the_plates_over_it():
    design._check_recess(*_recess_specs(0.001))                       # 1.5 - 1.0 = 0.5 mm: exactly clear
    with pytest.raises(design.DesignError, match="less than clearance_m"):
        design._check_recess(*_recess_specs(0.0012))                  # 0.3 mm: refused


def test_a_dome_never_widens_again_once_it_starts_to_close(profile):
    """Each of the helmet's widths and depths rises to its own peak and only falls above it: no ledge on the cap
    (one over the brow folds the shells laid on it). The back may peak higher than the temples (the occiput)."""
    rows = sorted(next(c for c in profile["chains"] if c["name"] == "helmet")["sections"])
    for column in (1, 2, 3):
        values = [row[column] for row in rows]
        peak = max(range(len(values)), key=values.__getitem__)
        falling = values[peak:]
        assert all(b <= a + 1e-9 for a, b in zip(falling, falling[1:])), (column, [r[0] for r in rows][peak:], falling)


def test_a_plates_own_spacing_overrides_only_what_it_names(profile):
    geometry = profile["geometry"]
    base = geometry["polygon_plate"]
    tuning = design._tuning(geometry, {"spacing": {"interior_m": 0.004, "boundary_m": None, "groove_m": None}})
    assert (tuning.interior_spacing, tuning.boundary_spacing, tuning.groove_spacing) == (
        0.004, base["boundary_spacing_m"], base["groove_spacing_m"])


def test_what_blender_imports_loads_without_scipy():
    """Blender's Python has no scipy and imports these (build_exosuit's and blender_*'s own modules, and all they
    import) for their types: scipy is imported only inside the functions that run in the repo's .venv."""
    here = Path(__file__).resolve().parents[1]
    code = "import sys; sys.modules['scipy'] = None; sys.path.insert(0, sys.argv[1]); import design, geometry, buckets, texture_ops"
    result = subprocess.run([sys.executable, "-c", code, str(here)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _floor_footprint(suit, segment: str, band_m: float):
    """The look's (x, spec z) extents where the segment meets the floor: look y is -(spec z), Z is up."""
    points = [v for p in suit.parts if p.segment == segment for v in p.mesh.vertices]
    floor = min(v[2] for v in points)
    touching = [v for v in points if v[2] <= floor + band_m]
    xs, zs = [v[0] for v in touching], [-v[1] for v in touching]
    return floor, (min(xs), max(xs)), (min(zs), max(zs))


@pytest.mark.parametrize("segment", ["boot_l", "boot_r"])
def test_the_boot_collision_box_is_the_looks_sole_footprint(suit, segment):
    """The physics' boot box (suit spec) spans what the look puts on the floor (step 4a): its bottom face at the
    floor, its x and z extents the sole's contact footprint within flight_tests.yaml's tolerance."""
    from backend import skeleton
    from backend.flight_tests import load_flight_tests
    from backend.suit_spec import load_suit_spec
    gates = load_flight_tests()["boot_box"]
    box = {s.name: s for s in skeleton.segments(load_suit_spec())}[segment].box
    floor, xs, zs = _floor_footprint(suit, segment, gates["floor_band_m"])
    assert floor == pytest.approx(0.0, abs=gates["floor_band_m"])
    assert box.centre[1] - box.size[1] / 2.0 == pytest.approx(0.0, abs=1e-12)
    for axis, (low, high) in ((0, xs), (2, zs)):
        half = box.size[axis] / 2.0
        assert box.centre[axis] - half == pytest.approx(low, abs=gates["tolerance_m"]), (segment, axis)
        assert box.centre[axis] + half == pytest.approx(high, abs=gates["tolerance_m"]), (segment, axis)
