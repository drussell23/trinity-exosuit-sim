"""Every solid the geometry engine makes is closed, faces outward, and lands where it was asked."""
import math

import pytest

import geometry as g

BODY = g.Profile1D([(0.0, 0.10, 0.08, 0.06, 0.0, 0.0, 2.6), (0.5, 0.14, 0.10, 0.09, 0.0, 0.01, 2.4),
                    (1.0, 0.08, 0.07, 0.05, 0.0, 0.0, 2.2)])
PLATE = g.Plate((0.2, 0.6), (-40.0, 40.0), 0.006, 0.012, 0.007, 0.25)


def _sound(mesh: g.Mesh) -> None:
    assert g.open_edges(mesh) == 0, "the solid has holes"
    assert g.signed_volume(mesh) > 0, "the solid is inside out"
    assert all(len(set(face)) == len(face) for face in mesh.faces), "a face repeats a vertex"


def test_lofts_shells_frames_and_prisms_are_closed_and_outward():
    _sound(g.chain_loft(BODY, 0.0, 1.0, 0.02, 24, 0.0005))
    _sound(g.shell(BODY, PLATE, 0.01, 0.01))
    _sound(g.frame(g.polygon(0.05, 3, 90.0), g.polygon(0.03, 3, 90.0), 0.01))
    _sound(g.prism(g.polygon(0.05, 6, 0.0), 0.02))


@pytest.mark.parametrize("change", [dict(degrees_top=(-20.0, 20.0)), dict(chevron=0.03), dict(skew=-0.02),
                                    dict(degrees=(150.0, 210.0))])
def test_tapered_chevroned_and_slanted_plates_stay_closed(change):
    fields = {**PLATE.__dict__, **change}
    _sound(g.shell(BODY, g.Plate(**fields), 0.01, 0.01))


def test_a_plate_floats_off_the_body_by_its_gap_and_is_thickest_inside_its_border():
    mesh = g.shell(BODY, PLATE, 0.01, 0.01)
    lowest = min(math.dist((x, y), (0.0, 0.0)) for x, y, z in mesh.vertices if abs(z - 0.4) < 1e-9)
    body = min(math.dist(g.section_point(BODY(0.4), t), (0.0, 0.0)) for t in range(-40, 41))
    assert lowest >= body + PLATE.gap - 1e-6
    assert g._taper(0.0, PLATE.edge, PLATE.edge_ratio) == pytest.approx(PLATE.edge_ratio)
    assert g._taper(PLATE.edge, PLATE.edge, PLATE.edge_ratio) == pytest.approx(1.0)


def test_a_chevron_raises_both_flanks_a_skew_one_and_a_taper_narrows_the_top():
    shaped = g.Plate(**{**PLATE.__dict__, "chevron": 0.03, "skew": 0.01, "degrees_top": (-20.0, 20.0)})
    flank = 40.0 / 90.0  # the bottom corners are 40 deg from the centre line
    assert g._plate_point(shaped, 0.0, 0.0) == pytest.approx((-40.0, 0.2 + 0.03 * flank - 0.01 * flank))
    assert g._plate_point(shaped, 1.0, 0.0) == pytest.approx((40.0, 0.2 + 0.03 * flank + 0.01 * flank))
    assert g._plate_point(shaped, 0.5, 0.0) == pytest.approx((0.0, 0.2))
    assert g._plate_point(shaped, 1.0, 1.0) == pytest.approx((20.0, 0.6 + 0.04 * 20.0 / 90.0))


def test_the_profile_passes_through_its_stations_and_clamps_outside_them():
    assert BODY(0.5) == pytest.approx((0.14, 0.10, 0.09, 0.0, 0.01, 2.4) + (0.0,) * 2 * g.HARMONICS), "no harmonics: all 0"
    assert BODY(-1.0) == BODY(0.0) and BODY(2.0) == BODY(1.0)
    with pytest.raises(ValueError, match="two sections"):
        g.Profile1D([(0.0, 0.1, 0.1, 0.1, 0, 0, 2), (0.0, 0.2, 0.2, 0.2, 0, 0, 2)])


def test_the_front_of_a_section_is_minus_y_and_plus_90_is_the_suits_right():
    section = (0.10, 0.08, 0.06, 0.0, 0.0, 2.0)
    assert g.section_point(section, 0.0) == pytest.approx((0.0, -0.08))
    assert g.section_point(section, 90.0) == pytest.approx((-0.10, 0.0))
    assert g.section_point(section, 180.0) == pytest.approx((0.0, 0.06))


def test_mirroring_keeps_a_solid_outward_and_transforms_compose_like_blender():
    mesh = g.translate(g.prism(g.polygon(0.05, 5, 0.0), 0.02), (0.3, 0.0, 0.0))
    _sound(g.mirror_x(mesh))
    assert g.bounds(g.mirror_x(mesh))[1][0] == pytest.approx(-g.bounds(mesh)[0][0])
    assert g.apply(g.euler(0.0, 0.0, 90.0), (1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0))
    assert g.apply(g.euler(90.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == pytest.approx((0.0, 0.0, 1.0))
    _sound(g.transform(mesh, g.euler(30.0, 20.0, 10.0), (0.0, 0.1, 0.2)))
    assert g.signed_volume(g.scale(mesh, 2.0)) == pytest.approx(8.0 * g.signed_volume(mesh))


def test_a_squircle_keeps_the_axes_and_rounds_the_corners():
    assert g.squircle(1.0, 0.0, 4.0) == (1.0, 0.0)
    assert g.squircle(0.0, 0.0, 4.0) == (0.0, 0.0)
    assert g.squircle(0.7, -0.7, None) == (0.7, -0.7)
    a, b = g.squircle(1.0, 1.0, 2.0)
    assert math.hypot(a, b) == pytest.approx(1.0)            # n = 2: the corner lands on the circle
    a, b = g.squircle(0.5, 0.5, 4.0)
    assert abs(a) ** 4 + abs(b) ** 4 == pytest.approx(0.5 ** 4)  # each square ring onto its own superellipse


@pytest.mark.parametrize("change", [dict(outline_n=2.0), dict(outline_n=6.0, crown=0.01),
                                    dict(outline_n=3.0, chevron=0.02, degrees_top=(-25.0, 25.0))])
def test_rounded_and_crowned_plates_stay_closed(change):
    _sound(g.shell(BODY, g.Plate(**{**PLATE.__dict__, **change}), 0.01, 0.01))


def test_a_crowned_plate_domes_off_the_body_in_its_middle_and_not_at_its_border():
    flat, domed = (g.shell(BODY, g.Plate(**{**PLATE.__dict__, "crown": crown}), 0.01, 0.01) for crown in (0.0, 0.01))
    # the plate's centre line (theta 0, x = 0): its outer surface, at the middle and at the bottom border
    reach = lambda mesh, z: max(-p[1] for p in mesh.vertices if abs(p[2] - z) < 1e-9 and abs(p[0]) < 1e-9)  # noqa: E731
    assert reach(domed, 0.4) - reach(flat, 0.4) == pytest.approx(0.01)
    assert reach(domed, 0.2) == pytest.approx(reach(flat, 0.2), abs=1e-12)


def test_a_rounded_plate_covers_less_than_its_square_window():
    square, round_ = (g.shell(BODY, g.Plate(**{**PLATE.__dict__, "outline_n": n}), 0.01, 0.01) for n in (None, 2.0))
    low = lambda mesh: [p for p in mesh.vertices if abs(p[2] - 0.2) < 1e-9]  # noqa: E731
    assert len({round(p[0], 9) for p in low(square)}) > 2           # the square's bottom edge is a full row
    assert {round(p[0], 9) for p in low(round_)} == {0.0}           # the oval touches it only mid-plate (inner, outer)


def test_finger_bones_and_joints_are_closed_and_where_asked():
    bone = g.phalanx(0.04, 0.009, 0.010, 2.6, 14, 0.18, 0.8)
    joint = g.knob(0.008, 14)
    _sound(bone)
    _sound(joint)
    (lo, hi) = g.bounds(bone)
    assert lo[2] == pytest.approx(-0.04) and hi[2] == pytest.approx(0.0)
    assert hi[0] == pytest.approx(0.010, rel=0.02) and hi[1] == pytest.approx(0.009, rel=0.02)
    assert max(math.dist(p, (0, 0, 0)) for p in joint.vertices) <= 0.008 + 1e-12


def test_compose_is_rotation_after_rotation():
    first, second = g.euler(30.0, 0.0, 0.0), g.euler(0.0, -20.0, 0.0)
    point = (0.1, -0.2, 0.3)
    assert g.apply(g.compose(first, second), point) == pytest.approx(g.apply(first, g.apply(second, point)))


DOME = g.Profile1D([(0.0, 0.10, 0.12, 0.11, 0.0, 0.0, 2.6), (0.10, 0.10, 0.12, 0.11, 0.0, 0.0, 2.6),
                    (0.20, 0.05, 0.06, 0.06, 0.0, 0.0, 2.2), (0.24, 0.01, 0.01, 0.01, 0.0, 0.0, 2.0)])


@pytest.mark.parametrize("view, u, v", [("front", (-0.05, 0.05), (0.02, 0.08)), ("back", (-0.05, 0.05), (0.02, 0.08)),
                                        ("side", (-0.08, 0.06), (0.02, 0.08)), ("top", (-0.03, 0.03), (-0.08, 0.08))])
def test_projected_panels_on_every_view_are_closed_and_outward(view, u, v):
    for shape in ({}, {"chevron": 0.01, "arch": 0.02, "skew": -0.01, "taper": (0.6, 1.2), "crown": 0.003}):
        _sound(g.projected(DOME, g.Panel(view, u, v, 0.004, 0.008, **shape), 0.01, 0.01))


def test_a_view_point_lies_on_the_surface_the_view_sees():
    section = DOME(0.05)
    assert g.view_point(DOME, "front", 0.0, 0.05, 0.0) == pytest.approx((0.0, -section[1], 0.05))
    assert g.view_point(DOME, "back", 0.0, 0.05, 0.0) == pytest.approx((0.0, section[2], 0.05))
    assert g.view_point(DOME, "side", 0.0, 0.05, 0.0) == pytest.approx((-section[0], 0.0, 0.05))  # the right side
    top = g.view_point(DOME, "top", 0.0, 0.0, g.widest(DOME))
    assert top[2] == pytest.approx(0.24, abs=1e-6)                 # straight down onto the dome's apex
    assert g._inside(DOME(top[2] - 1e-3), 0.0, 0.0)


def test_a_projected_panel_floats_its_gap_off_the_surface_along_the_normal():
    panel = g.Panel("front", (-0.02, 0.02), (0.04, 0.06), 0.005, 0.01)
    mesh = g.projected(DOME, panel, 0.01, 0.01)
    inner = mesh.vertices[: len(mesh.vertices) // 2]
    middle = min(inner, key=lambda p: abs(p[0]) + abs(p[2] - 0.05))
    assert middle[1] == pytest.approx(-DOME(0.05)[1] - 0.005, abs=1e-4)   # straight out of the front face


def test_a_top_panel_past_the_rim_folds_onto_the_rim_not_below_it():
    floor = g.widest(DOME)
    x, y, z = g.view_point(DOME, "top", 0.2, 0.0, floor)
    assert z == pytest.approx(floor) and x == pytest.approx(DOME(floor)[0], abs=1e-6)


def test_chevron_arch_skew_and_taper_move_the_panel_outline():
    panel = g.Panel("front", (-0.04, 0.04), (0.02, 0.06), 0.0, 0.01, taper=(0.5, 1.0), chevron=0.01, arch=0.02, skew=0.004)
    assert g._panel_uv(panel, (0.0, -1.0)) == pytest.approx((0.0, 0.02 + 0.02))            # middle: arched
    assert g._panel_uv(panel, (-1.0, -1.0)) == pytest.approx((-0.02, 0.02 + 0.01 - 0.004))  # a bottom corner: half width
    assert g._panel_uv(panel, (1.0, 1.0)) == pytest.approx((0.04, 0.06 + 0.01 + 0.004))
    leaning = g.Panel("front", (-0.01, 0.01), (0.0, 0.04), 0.0, 0.01, lean=-0.006)
    assert g._panel_uv(leaning, (0.0, 1.0))[0] == pytest.approx(-0.003)     # the top slants one way,
    assert g._panel_uv(leaning, (0.0, -1.0))[0] == pytest.approx(0.003)     # the bottom the other


def test_stacked_hardware_and_swept_tubes_are_closed_and_outward():
    _sound(g.stack([[24, 0.005, 0.005, 0.0, 0.0, 0.0, 0.001], [6, 0.0034, 0.0034, 0.0, 0.0, 0.001, 0.0034]]))
    _sound(g.stack([[4, 0.02, 0.01, 0.0, 0.0, 0.0, 0.002]]))
    _sound(g.tube([(0.0, 0.0, 0.0), (0.0, 0.05, 0.02), (0.01, 0.1, 0.0)], 0.004, 12))
    _sound(g.tube([(0.0, 0.0, 0.0), (0.0, 0.0, 0.1)], 0.004, 12))            # straight up the z axis too


def test_a_rectangle_row_spans_exactly_its_half_sizes():
    low, high = g.bounds(g.stack([[4, 0.02, 0.01, 0.003, -0.002, 0.001, 0.004]]))
    assert low == pytest.approx((-0.017, -0.012, 0.001)) and high == pytest.approx((0.023, 0.008, 0.004))


def test_a_tube_keeps_its_radius_along_its_path():
    points = [(0.0, 0.0, 0.0), (0.0, 0.05, 0.02), (0.01, 0.1, 0.0)]
    mesh = g.tube(points, 0.004, 12)
    for k, point in enumerate(points):
        assert all(math.dist(v, point) == pytest.approx(0.004) for v in mesh.vertices[12 * k: 12 * k + 12])


@pytest.mark.parametrize("view, u, v", [("front", 0.02, 0.05), ("side", -0.03, 0.06), ("top", 0.01, 0.02), ("back", 0.0, 0.05)])
def test_a_surface_frame_is_orthonormal_with_z_out_of_the_surface(view, u, v):
    floor = g.widest(DOME)
    point, frame = g.surface_frame(DOME, view, u, v, floor)
    columns = list(zip(*frame))
    for i, a in enumerate(columns):
        for j, b in enumerate(columns):
            assert sum(x * y for x, y in zip(a, b)) == pytest.approx(1.0 if i == j else 0.0, abs=1e-9)
    assert columns[2] == pytest.approx(g._view_normal(DOME, view, u, v, floor))
    assert point == pytest.approx(g.view_point(DOME, view, u, v, floor))


def test_decal_shapes_fill_their_box_and_make_closed_ink():
    """Chamfered rects, hazard stripes, chevrons, triangles and barcodes stay inside the size they are given,
    and each becomes closed, outward ink of the given depth."""
    rect = g.chamfered_rect(0.06, 0.03, 0.004, (0.01, -0.02))
    (lx, ly), (hx, hy) = _span(rect)
    assert len(rect) == 8 and (lx, ly, hx, hy) == pytest.approx((-0.02, -0.035, 0.04, -0.005))
    for outlines in (g.hazard_stripes(0.05, 0.008, 7, 35.0, (0.0, 0.0)), g.chevrons(0.03, 0.01, 3, 0.002, (0.0, 0.0), -1.0),
                     [g.triangle(0.02, 0.017, (0.0, 0.0))], g.barcode("TX-01", 0.04, 0.008, (0.0, 0.0))):
        (x0, y0), (x1, y1) = _span([p for outline in outlines for p in outline])
        width, height = (0.05, 0.008) if len(outlines) == 7 else (x1 - x0, y1 - y0)
        assert x1 - x0 <= width + 1e-9 and y1 - y0 <= height + 1e-9
        for outline in outlines:
            ink = g.ink(outline, 0.0003, 0.0003)
            _sound(ink)
            assert g.bounds(ink)[0][2] == pytest.approx(0.0003) and g.bounds(ink)[1][2] == pytest.approx(0.0006)
    (x0, _), (x1, _) = _span([p for bar in g.barcode("TX-01", 0.04, 0.008, (0.0, 0.0)) for p in bar])
    assert x1 - x0 == pytest.approx(0.04), "a barcode spans exactly its width"


def _span(points):
    xs, ys = zip(*points)
    return (min(xs), min(ys)), (max(xs), max(ys))


def test_a_chamfered_rect_cuts_every_corner_by_its_chamfer():
    rect = g.chamfered_rect(0.06, 0.03, 0.004, (0.0, 0.0))
    corners = [(sx * 0.03, sy * 0.015) for sx in (-1, 1) for sy in (-1, 1)]
    for cx, cy in corners:   # no outline point sits on a corner; the two nearest are the chamfer's ends
        nearest = sorted(math.dist((cx, cy), p) for p in rect)[:2]
        assert nearest == pytest.approx([0.004, 0.004])


def test_hazard_stripes_fill_their_band_evenly():
    stripes = g.hazard_stripes(0.05, 0.008, 7, 35.0, (0.01, 0.0))
    (x0, _), (x1, _) = _span([p for s in stripes for p in s])
    assert (x0, x1) == pytest.approx((0.01 - 0.025, 0.01 + 0.025)), "the stripes span the whole band"
    widths = {round(s[1][0] - s[0][0], 9) for s in stripes}
    gaps = {round(b[0][0] - a[1][0], 9) for a, b in zip(stripes, stripes[1:])}
    assert len(widths) == 1 and widths == gaps, "each stripe as wide as the gap after it"


def test_chevrons_point_the_way_they_are_told():
    for pointing in (1.0, -1.0):
        for chevron in g.chevrons(0.03, 0.01, 3, 0.002, (0.0, 0.0), pointing):
            tip = max(chevron, key=lambda p: pointing * p[0])
            assert tip[1] == pytest.approx(0.0), "the tip is on the middle line"
            assert all(pointing * (tip[0] - x) >= 0 for x, _ in chevron)


def test_a_barcode_is_read_from_its_code():
    def widths(code):
        return [round(b[1][0] - b[0][0], 9) for b in g.barcode(code, 0.04, 0.008, (0.0, 0.0))]
    assert widths("TX-01") != widths("PC-04")
    assert len(set(widths("TX-01"))) == 2, "narrow and wide bars"


def test_a_chamfer_never_cuts_past_the_middle_of_a_side():
    rect = g.chamfered_rect(0.02, 0.01, 0.5, (0.0, 0.0))
    xs = [x for x, _ in rect]
    assert xs[0] < xs[1], "the bottom edge still runs left to right"


def test_softened_facets_lie_between_the_flat_planes_and_the_limbs_curve():
    """facet_softness 0 is the faceted plate, 1 the plate that follows the curve, and between them every
    point moves part of the way: the panels bow toward the limb, still closed."""
    def plate(**change):
        return g.shell(BODY, g.Plate(**{**PLATE.__dict__, "facets": 3, **change}), 0.01, 0.01)
    flat, half, curved = plate(), plate(facet_softness=0.5), plate(facets=None)
    assert [c for v in plate(facet_softness=1.0).vertices for c in v] == pytest.approx([c for v in curved.vertices for c in v])
    _sound(half)
    offsets = [(math.dist(f, h), math.dist(h, c), math.dist(f, c)) for f, h, c in zip(flat.vertices, half.vertices, curved.vertices)]
    moved = [o for o in offsets if o[2] > 1e-5]
    assert moved and all(abs(a - b) < 0.2 * c and a + b == pytest.approx(c, rel=0.1) for a, b, c in moved)


def test_a_caster_finds_the_nearest_face_along_a_ray_and_misses_cleanly():
    box = g.stack([[4, 0.01, 0.02, 0.0, 0.0, 0.0, 0.03]])   # x +-0.01, y +-0.02, z 0..0.03
    caster = g.Caster(box)
    assert caster.first_hit((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)) == pytest.approx(0.97)
    assert caster.first_hit((0.005, 0.0, 0.01), (1.0, 0.0, 0.0)) == pytest.approx(0.005), "from inside: the far wall"
    assert caster.first_hit((0.5, 0.0, 1.0), (0.0, 0.0, -1.0)) is None
    assert caster.first_hit((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)) is None, "a face behind the ray is no hit"


SHAPED = (0.06, 0.05, 0.07, 0.01, -0.02, 2.4, -0.05, -0.02, 0.04, 0.0, -0.03, 0.01, 0.0, 0.02)   # a calf-like section


def test_harmonics_move_the_outline_along_its_ray_and_the_inside_test_agrees():
    plain = SHAPED[:6]
    for theta in range(0, 360, 15):
        (px, py), (sx, sy) = g.section_point(plain, theta), g.section_point(SHAPED, theta)
        phi = math.atan2(-(px - SHAPED[3]), -(py - SHAPED[4]))
        swell = 1 + sum(a * math.cos(k * phi) + b * math.sin(k * phi)
                        for k, (a, b) in enumerate(zip(SHAPED[6::2], SHAPED[7::2]), start=1))
        assert (sx - SHAPED[3], sy - SHAPED[4]) == pytest.approx(((px - SHAPED[3]) * swell, (py - SHAPED[4]) * swell))
        for scale, held in ((0.99, True), (1.01, False)):
            x, y = SHAPED[3] + scale * (sx - SHAPED[3]), SHAPED[4] + scale * (sy - SHAPED[4])
            assert g._inside(SHAPED, x, y) is held, (theta, scale)


def test_a_calf_harmonic_pushes_mass_to_the_back_not_the_front():
    plain, calf = SHAPED[:6], SHAPED[:6] + (-0.08, 0.0)
    assert abs(g.section_point(calf, 0)[1] - calf[4]) < abs(g.section_point(plain, 0)[1] - plain[4]), "the shin is crisper"
    assert abs(g.section_point(calf, 180)[1] - calf[4]) > abs(g.section_point(plain, 180)[1] - plain[4]), "the calf is fuller"


def test_stations_without_harmonics_carry_zeros_and_harmonics_are_splined_between_stations():
    profile = g.Profile1D([(0.0, 0.05, 0.05, 0.05, 0, 0, 2), (1.0, 0.05, 0.05, 0.05, 0, 0, 2, [[0.1, 0.0]])])
    assert profile(0.0)[6:] == (0.0,) * 2 * g.HARMONICS
    assert profile(1.0)[6:8] == pytest.approx((0.1, 0.0))
    assert 0.0 < profile(0.5)[6] < 0.1


@pytest.mark.parametrize("view", ["front", "back", "side"])
def test_a_view_lands_on_a_shaped_outlines_edge_facing_the_viewer(view):
    profile = g.Profile1D([(0.0, *SHAPED[:6], [list(SHAPED[6:8]), list(SHAPED[8:10])]),
                           (1.0, *SHAPED[:6], [list(SHAPED[6:8]), list(SHAPED[8:10])])])
    section = profile(0.5)
    u = SHAPED[4] + 0.01 if view == "side" else SHAPED[3] + 0.01
    x, y, z = g.view_point(profile, view, u, 0.5, 0.0)
    step = {"front": (0.0, -0.001), "back": (0.0, 0.001), "side": (-0.001, 0.0)}[view]
    assert g._inside(section, x - step[0], y - step[1]) and not g._inside(section, x + step[0], y + step[1])


def test_a_faceted_plate_clears_the_body_by_its_gap_even_mid_facet():
    """A flat facet across a wide arc would dip below the curve: the chord is lifted by its sag until it
    touches the curve (the gap then goes on top), so 0.1 mm out from the chord is never inside the body."""
    wide = g.Plate(**{**PLATE.__dict__, "degrees": (-60.0, 60.0), "facets": 2, "gap": 0.004})
    for u in [i / 80 for i in range(81)]:
        (x, y), (nx, ny) = g._facet(BODY(0.4), wide, u, 0.5)
        assert not g._inside(BODY(0.4), x + 1e-4 * nx, y + 1e-4 * ny), u


def test_a_leaning_plate_runs_from_its_gap_at_the_foot_to_gap_top_at_the_top():
    lame = g.Plate(**{**PLATE.__dict__, "gap": 0.012, "gap_top": 0.001})
    assert [g.standoff(lame, v) for v in (0.0, 0.5, 1.0)] == pytest.approx([0.012, 0.0065, 0.001])
    assert g.standoff(PLATE, 0.7) == PLATE.gap


def test_the_inside_test_holds_at_a_station_height_where_an_axis_ray_runs_along_ring_edges():
    body = g.chain_loft(BODY, 0.0, 1.0, 0.1, 24, 0.0005)
    caster = g.Caster(body)
    outside = [(0.20, 0.0, z) for z in (0.3, 0.4, 0.5)] + [(-0.20, 0.0, 0.5), (0.0, -0.2, 0.5)]
    inside = [(0.0, 0.0, z) for z in (0.3, 0.4, 0.5)] + [(0.05, 0.0, 0.5)]
    assert caster.inside(outside) == [False] * len(outside)
    assert caster.inside(inside) == [True] * len(inside)


def test_the_inside_rays_are_fixed_unit_vectors_off_every_axis_and_every_mirror():
    """The vote's rays are constants (the same every run), unit length, with no zero component (never along an
    axis or in an axis plane, where a loft's ring edges and seams lie), and no one is another's mirror across
    x = 0 (the suit's mirror), so a seam and its twin are never met by two rays at once."""
    rays = g.INSIDE_RAYS
    assert len(rays) == 3 and len(set(rays)) == 3
    for ray in rays:
        assert math.fsum(c * c for c in ray) == pytest.approx(1.0)
        assert min(abs(c) for c in ray) > 1e-3
    mirrored = [(-x, y, z) for x, y, z in rays]
    assert all(min(math.dist(m, r) for r in rays) > 1e-2 and min(math.dist(m, tuple(-c for c in r)) for r in rays) > 1e-2
               for m in mirrored)


TWO_HUMPS = (-0.08, 0.075, 0.028, 0.033, 0.065, -0.062, -0.002, -0.058)   # a facet over it sees two bulges


@pytest.mark.parametrize("degrees, harmonics", [((-60.0, 60.0), None), ((-90.0, 10.0), None), ((20.0, 150.0), None),
                                                ((-111.0, -23.0), TWO_HUMPS)])
def test_a_facets_sag_is_the_curves_furthest_reach_past_its_chord_wherever_it_falls(degrees, harmonics):
    """On a lopsided (muscled) section the curve stands furthest out past a chord off the facet's middle, and
    may bulge twice under one facet; the sag must find the higher bulge, to a twentieth of a millimetre."""
    section = SHAPED[:6] + (harmonics or (0.0, 0.06, 0.05, 0.0, 0.0, 0.03, 0.0, 0.0))
    plate = g.Plate(**{**PLATE.__dict__, "degrees": degrees, "facets": 1})
    (ax, ay), (bx, by) = (g.section_point(section, g._plate_point(plate, e, 0.5)[0]) for e in (0.0, 1.0))
    nx, ny = by - ay, -(bx - ax)
    if nx * (ax - section[3]) + ny * (ay - section[4]) < 0:
        nx, ny = -nx, -ny
    length = math.hypot(nx, ny); nx, ny = nx / length, ny / length
    reach = max((x - ax) * nx + (y - ay) * ny for x, y in
                (g.section_point(section, g._plate_point(plate, i / 2000, 0.5)[0]) for i in range(2001)))
    assert g._sag(section, plate, 0, 0.5, (ax, ay), (nx, ny)) == pytest.approx(max(reach, 0.0), abs=5e-5)


def test_a_leaning_plates_shell_stands_off_by_gap_at_its_foot_and_gap_top_at_its_top():
    lame = g.Plate(**{**PLATE.__dict__, "gap": 0.012, "gap_top": 0.002, "crown": 0.0, "edge": 0.0})
    mesh = g.shell(BODY, lame, 0.01, 0.01)
    for z, gap in ((0.2, 0.012), (0.6, 0.002)):
        inner = min(math.dist((x, y), (0.0, BODY(z)[4])) for x, y, vz in mesh.vertices if abs(vz - z) < 1e-9)
        body = min(math.dist(g.section_point(BODY(z), t), (0.0, BODY(z)[4])) for t in range(-40, 41))
        assert inner - body == pytest.approx(gap, abs=0.001), z


def test_one_ray_fooled_by_a_corner_is_outvoted():
    """A ray through a box's corner meets every triangle sharing it: from outside, an odd number of them reads
    as inside. That ray is one vote of three; the others see the point is out."""
    box = g.stack([[4, 0.01, 0.02, 0.0, 0.0, 0.0, 0.03]])
    caster = g.Caster(box)
    fooled = []
    for corner in {tuple(round(c, 9) for c in v) for v in box.vertices}:
        for ray in g.INSIDE_RAYS:
            point = tuple(c - 0.5 * d for c, d in zip(corner, ray))   # half a metre back along the ray: outside
            if caster._crossings(point, ray) % 2 == 1:
                fooled.append(point)
    assert fooled, "no corner fools a ray: the test lost its case"
    assert caster.inside(fooled) == [False] * len(fooled)


def test_the_loft_follows_a_closing_cap_to_within_its_tolerance_and_leaves_a_straight_limb_alone():
    cap = g.Profile1D([[0.0, 0.08, 0.08, 0.08, 0.0, 0.0, 2.0], [0.10, 0.08, 0.08, 0.08, 0.0, 0.0, 2.0],
                       [0.105, 0.04, 0.04, 0.04, 0.0, 0.0, 2.0], [0.107, 0.01, 0.01, 0.01, 0.0, 0.0, 2.0]])
    rings = g.loft_heights(cap, 0.0, 0.107, 0.01, 0.0005, 24)
    assert rings[0] == 0.0 and rings[-1] == 0.107 and len(rings) > len(g.heights(0.0, 0.107, 0.01))
    for za, zb in zip(rings, rings[1:]):
        assert zb - za <= g.LOFT_FINEST_M + 1e-12 or g._chord_error(cap, za, zb, 24) <= 0.0005
    straight = g.Profile1D([[0.0, 0.05, 0.05, 0.05, 0.0, 0.0, 2.0], [0.3, 0.05, 0.05, 0.05, 0.0, 0.0, 2.0]])
    assert g.loft_heights(straight, 0.0, 0.3, 0.01, 0.0005, 24) == g.heights(0.0, 0.3, 0.01)
