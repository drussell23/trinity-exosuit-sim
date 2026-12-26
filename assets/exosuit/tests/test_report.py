"""The build report's grouping and the texel weight rules (pure Python; Blender only counts)."""
import math

import numpy as np
import pytest

import design
from skeleton_rig import rig_at
import report
from backend.visual_profile import VisualProfileError, load_visual_profile, validate_visual_profile

WEIGHTS = {"materials": {"undersuit": 0.5, "paint_white": 1.4}, "segments": {"head": 1.35}, "inward": 0.4}


def test_triangles_are_grouped_by_family_kind_placement_and_decal():
    rows = [("hardware:knee_bolts:small_bolt", "gunmetal", 300), ("hardware:knee_bolts:small_bolt", "gunmetal", 300),
            ("hardware:hip_cap:disc_cap", "gunmetal", 500), ("plate:quad_plate", "armor", 4000),
            ("decal:serial", "paint_white", 120), ("decal:serial", "paint_amber", 80)]
    found = report.triangle_report(rows)
    assert found["total"] == 5300
    assert found["by_family"] == {"plate": 4000, "hardware": 1100, "decal": 200}
    assert found["hardware_by_kind"] == {"small_bolt": 600, "disc_cap": 500}
    assert found["hardware_by_placement"] == {"knee_bolts": 600, "hip_cap": 500}
    assert found["decals_by_placement"] == {"serial": 200}
    assert found["paint_total"] == 200 and found["by_material"]["gunmetal"] == 1100


def test_a_part_with_no_origin_is_refused_not_left_out():
    with pytest.raises(ValueError, match="no origin"):
        report.triangle_report([("plate:quad", "armor", 10), ("", "armor", 5)])


def test_weights_multiply_material_by_side_free_segment_and_inward_faces_get_less():
    assert report.base_weight("paint_white", "head", WEIGHTS) == pytest.approx(1.4 * 1.35)
    assert report.base_weight("undersuit", "thigh_l", WEIGHTS) == 0.5
    assert report.base_weight("armor", "upper_arm_r", WEIGHTS) == 1.0
    assert report.island_weight(2.0, True, WEIGHTS) == pytest.approx(0.8)
    assert report.island_weight(2.0, False, WEIGHTS) == 2.0


def test_texel_size_is_the_side_of_one_texel_on_the_surface():
    # a 1 m^2 island over a quarter of a 1000 px map: 250,000 texels of 4 mm^2 each
    assert report.mm_per_texel(1.0, 0.25, 1000) == pytest.approx(2.0)
    assert report.mm_per_texel(1.0, 0.0, 1000) == math.inf


def test_texels_are_reported_by_material_facing_segment_and_part():
    islands = [{"part": "quad_plate_r", "material": "armor", "segment": "thigh_r", "inward": False, "area_m2": 0.04, "uv_area": 0.01},
               {"part": "quad_plate_r", "material": "armor", "segment": "thigh_r", "inward": True, "area_m2": 0.04, "uv_area": 0.0025},
               {"part": "quad_plate_l", "material": "armor", "segment": "thigh_l", "inward": False, "area_m2": 0.04, "uv_area": 0.01}]
    found = report.texel_report(islands, 1000)
    assert found["by_material"] == {"armor/inward": pytest.approx(4.0), "armor/outward": pytest.approx(2.0)}
    assert found["by_segment"] == {"thigh": pytest.approx(2.0)}
    assert set(found["by_part"]) == {"quad_plate_r", "quad_plate_l"}
    assert found["uv_fill"] == pytest.approx(0.0225)
    assert found["suit"] == pytest.approx(1000 * math.sqrt(0.12 / (0.0225 * 1e6)), rel=1e-3)


def test_texel_weights_name_only_materials_and_segments_the_suit_has():
    profile = load_visual_profile()
    for group, name in (("materials", "armour"), ("segments", "thigh_r")):
        broken = {**profile, "export": {**profile["export"], "uv_texel_weights": {
            **profile["export"]["uv_texel_weights"], group: {name: 1.2}}}}
        with pytest.raises(design.DesignError, match=f"uv_texel_weights.{group}"):
            design.generate(broken, rig_at(1.8))


@pytest.mark.parametrize("weights", [{"materials": {"armor": 0.0}, "segments": {}, "inward": 0.4},
                                     {"materials": {}, "segments": {}, "inward": -1.0},
                                     {"materials": [], "segments": {}, "inward": 0.4}])
def test_a_weight_must_be_positive_and_named(weights):
    profile = load_visual_profile()
    with pytest.raises(VisualProfileError, match="uv_texel_weights"):
        validate_visual_profile({**profile, "export": {**profile["export"], "uv_texel_weights": weights}})


def test_the_small_part_bevel_is_cheaper_than_the_full_one_and_reaches_only_fasteners(suit):
    """small_part_m is a piece's largest size: every fastener kind is under it, no plate is (a thin one is long)."""
    geometry = load_visual_profile()["geometry"]
    assert 1 <= geometry["small_part_bevel_segments"] < geometry["bevel_segments"]
    small = {p.origin.rsplit(":", 1)[-1] for p in suit.parts if p.extent_m is not None and p.extent_m < geometry["small_part_m"]}
    assert small == {"hex_bolt", "small_bolt", "tick"}, small
    assert all(p.extent_m is None for p in suit.parts if p.origin.startswith("plate:"))   # sized from the plate itself


@pytest.fixture(scope="module")
def suit():
    profile = load_visual_profile()
    return design.generate(profile, rig_at(profile["nominal_height_m"]))


@pytest.mark.parametrize("armour_m2", [1.0, 3.0, 9.0])
def test_the_floor_boosts_land_every_part_on_the_floor_on_its_own(armour_m2):
    """Two inks (0.02 and 0.01 m2) share a 0.5 fill with armour, the second at a coarser weight: boosted by
    floor_boosts and packed again at the same fill, each lands exactly on the floor, not their average."""
    areas, floored, fill, px, floor = [armour_m2, 0.02, 0.01], [False, True, True], 0.5, 4096, 0.37
    weighted = [armour_m2, 0.02 * 1.4 ** 2, 0.01 * 1.1 ** 2]
    uv = [u * fill / sum(weighted) for u in weighted]
    mm = np.array([report.mm_per_texel(a, u, px) for a, u in zip(areas[1:], uv[1:])])
    boosts = report.floor_boosts(mm, np.array(uv[1:]), uv[0], floor)
    grown = [uv[0], uv[1] * boosts[0] ** 2, uv[2] * boosts[1] ** 2]
    after = [report.mm_per_texel(a, u * fill / sum(grown), px) for a, u in zip(areas[1:], grown[1:])]
    assert after == pytest.approx([floor, floor], rel=1e-9)
    assert mm[1] > mm[0]


def test_a_floor_the_map_cannot_hold_is_refused():
    with pytest.raises(ValueError, match="floored parts need"):
        report.floor_boosts(np.array([5.0]), np.array([0.01]), 0.49, 0.01)


def test_the_texel_floor_names_only_materials_the_suit_has():
    profile = load_visual_profile()
    weights = profile["export"]["uv_texel_weights"]
    broken = {**profile, "export": {**profile["export"], "uv_texel_weights": {
        **weights, "floor": {**weights["floor"], "materials": ["paint_whte"]}}}}
    with pytest.raises(design.DesignError, match="uv_texel_weights.floor.materials"):
        design.generate(broken, rig_at(1.8))
