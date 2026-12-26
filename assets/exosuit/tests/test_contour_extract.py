"""Polygon plate seeds traced off line art (contour_extract.py): the tracer, RDP, the brentq inversion onto
a chain's live section with its grazing horizon, and the round trip: a plate drawn by a camera, traced,
inverted, rebuilt and drawn again passes extract.round_trip's dual gate; and the gate itself: a narrow strip may
lose IoU to its pixels, never to a shift or a warp."""
import numpy as np
import pytest

import contour_extract as ce
import design
import ortho
from backend.sketch_fit_config import load_sketch_fit
from backend.visual_profile import load_visual_profile


@pytest.fixture(scope="module")
def setup():
    profile, cfg = load_visual_profile(), load_sketch_fit()
    chains = {c["name"]: design.Chain(c) for c in profile["chains"]}
    return profile, cfg["extract"], chains


def test_the_tracer_walks_a_region_boundary_once_in_order():
    mask = np.zeros((12, 14), bool)
    mask[3:9, 2:11] = True
    mask[3:5, 5:7] = False   # a notch in the top
    loop = ce.trace(mask)
    assert len({tuple(p) for p in loop}) == len(loop)
    assert np.abs(np.diff(np.vstack([loop, loop[:1]]), axis=0)).max() == 1      # 8-connected steps, closed
    outside = np.ones_like(mask)
    outside[1:-1, 1:-1] = False
    edge = mask & ~np.pad(mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:], 1)
    assert {tuple(p) for p in loop} == {tuple(p) for p in np.argwhere(edge)}


def test_rdp_keeps_the_corners_and_drops_the_collinear():
    square = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2.01], [0, 2], [0, 1]], float)
    assert square[ce.rdp_loop(square, 0.05)].tolist() == [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert len(ce.rdp_loop(square, 0.001)) == 5


def _hook(gap: float, points: int = 40) -> np.ndarray:
    """A thin concave hook: an arc of 288 degrees and the same arc `gap` inside it, closed."""
    t = np.linspace(0.0, 1.6 * np.pi, points)
    arc = np.column_stack([np.cos(t), np.sin(t)])
    return np.vstack([arc, arc[::-1] * (1.0 - gap)])


def test_simplifying_a_thin_hook_never_collapses_one_arm_across_the_other():
    loop, epsilon = _hook(0.05), 0.1
    assert ce.pp.crossing(loop[ce._rdp_loop(loop, epsilon)]) is not None     # plain RDP: a chord crosses
    kept = ce.rdp_loop(loop, epsilon)
    assert ce.pp.crossing(loop[kept]) is None
    ce.pp.check_simple(loop[kept])
    assert list(kept) == sorted(kept) and len(kept) < len(loop)                   # still simplified, in order
    for a, b in zip(kept, np.roll(kept, -1)):                                     # every skipped point within epsilon
        skipped = np.arange(a + 1, b if b > a else b + len(loop)) % len(loop)
        span, rel = loop[b] - loop[a], loop[skipped] - loop[a]
        assert (np.abs(span[0] * rel[:, 1] - span[1] * rel[:, 0]) / np.hypot(*span) <= epsilon + 1e-12).all()


def test_a_loop_that_crosses_itself_before_simplifying_is_still_refused():
    bow = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])       # a figure eight
    kept = ce.rdp_loop(bow, 0.01)
    with pytest.raises(ce.pp.PlateError, match="crosses itself"):
        ce.pp.check_simple(bow[kept])


def test_a_region_touching_itself_only_at_a_corner_is_made_4_connected_and_traced_simply():
    mask = np.zeros((10, 10), bool)
    mask[1:5, 1:5] = True
    mask[5:9, 5:9] = True                     # meets the first block at one corner only: a figure-eight pinch
    whole = ce.well_composed(mask)
    assert (whole & mask).sum() == mask.sum() and whole.sum() == mask.sum() + 1
    labels, count = ce.ndimage.label(whole)  # 4-connected
    assert count == 1
    loop = ce.trace(whole)
    assert len({tuple(p) for p in loop}) == len(loop)


def test_cells_no_view_sees_are_bridged_only_between_the_plates_own_cells():
    """A band over a dome's cap: the front trace ends at its horizon (rows 0-3), the back's at its own (rows 8-11);
    the unseen cells between them are the plate, but unseen cells past the band's curved end (a convex hull's
    reach into its hollow side) are not."""
    plate = np.zeros((12, 10), bool)
    plate[0:4, 2:5] = True
    plate[8:12, 2:5] = True
    plate[0:2, 5:9] = True                    # the front trace curls sideways at its top: a hook, not convex
    unseen = np.zeros_like(plate)
    unseen[4:8, :] = True
    filled = ce.bridged(plate, unseen)
    assert filled[4:8, 2:5].all()                       # the gap between the two traces is bridged
    assert not filled[4:8, 5:].any() and not filled[4:8, :2].any()   # nothing past the plate's own ends


@pytest.mark.parametrize("out_px, ok", [(0, True), (2, True), (3, False)])
def test_a_plate_standing_past_the_outline_is_refused_by_the_silhouette_guard(out_px, ok):
    silhouette = np.zeros((20, 20), bool)
    silhouette[2:18, 5:18] = True
    drawn = np.zeros_like(silhouette)
    drawn[6:10, 6:10] = True
    drawn[7, 5 - out_px:5] = True                      # a sliver standing out_px past the outline's left edge
    guard = ce.protrusion(drawn, silhouette, {"max_edge_px": 2.0})
    assert guard["ok"] is ok and (guard["protruding_px"] > 0) is (not ok)
    assert guard["worst_px"] == pytest.approx(float(out_px))


def test_the_inversion_lands_on_the_section_and_flags_past_the_horizon(setup):
    _, extract, chains = setup
    at = ce.surface(chains["torso"], "front", False)
    for theta in (-60.0, -20.0, 0.0, 15.0, 50.0):
        u, _ = at.point(theta, 1.2, 0.01)
        found, grazed = ce.invert(at, u, 1.2, 0.01, extract)
        assert not grazed and found == pytest.approx(theta, abs=1e-3)
    edge = max(at.point(float(t), 1.2, 0.01)[0] for t in np.arange(-180, 180, 0.5))
    found, grazed = ce.invert(at, edge + 0.02, 1.2, 0.01, extract)
    held_u, facing = at.point(found, 1.2, 0.01)
    assert grazed and facing >= np.cos(np.radians(extract["max_grazing_deg"])) and held_u < edge + 0.02


CASES = [   # camera, chain, contour on the suit's right (or centre), mirrored onto its left
    ("front", "torso", [[15, 1.16], [50, 1.14], [55, 1.24], [25, 1.27]], False),
    ("front", "torso", [[15, 1.16], [50, 1.14], [55, 1.24], [25, 1.27]], True),
    ("back", "torso", [[160, 1.12], [-160, 1.12], [-165, 1.25], [165, 1.25]], False),
    ("back", "torso", [[110, 1.10], [150, 1.10], [145, 1.22], [115, 1.20]], True),
    ("left", "leg", [[60, 0.55], [120, 0.55], [115, 0.72], [65, 0.72]], True),   # the leg's outer side: the left camera sees it
]


def round_trip(setup, camera, chain, contour, mirrored, refine):
    """A plate drawn, traced (refined against its own drawing when `refine`), rebuilt and drawn again: the IoU."""
    profile, extract, chains = setup
    frame, geometry = ortho.Frame(1000.0, 1900.0, 400.0, (1900, 800)), profile["geometry"]

    def draw(found):
        return ce.drawn(ce.seed_spec("again", chain, chain, found, extract["seed_plate"]), chains[chain], geometry, camera, frame, mirrored)

    picture = draw(contour)
    assert ce.placement(picture, frame, camera)[0] == mirrored
    found = ce.contour(picture, frame, ce.surface(chains[chain], camera, mirrored), ce.rim(geometry, extract["seed_plate"]), extract,
                       draw if refine else None)
    assert found["grazed"] == 0
    return draw(found["contour"]), picture


@pytest.mark.parametrize("camera, chain, contour, mirrored", CASES)
def test_a_drawn_plate_traced_and_rebuilt_covers_its_own_picture(setup, camera, chain, contour, mirrored):
    gate = setup[1]["round_trip"]
    verdict = ce.gate(*round_trip(setup, camera, chain, contour, mirrored, True), gate)
    assert verdict["ok"], verdict
    assert verdict["iou"] >= gate["iou_floor"]   # these plates are wide: the full floor holds


def test_refining_against_the_drawn_plate_closes_the_oblique_gap(setup):
    """Near the flank the plate's own thickness, seen obliquely, widens its outline past the rim: one fixed
    offset misses; the refinement takes it back."""
    once, refined = (ce.overlap(*round_trip(setup, *CASES[3], refine)) for refine in (False, True))
    assert refined > once + 0.01


def strip(width, length=400, top=40, left=40, jitter=None):
    """A horizontal strip `width` px across; `jitter` (per column, -1/0/+1) moves its top and bottom edges."""
    mask = np.zeros((top * 2 + width + 4, left * 2 + length), bool)
    for c in range(length):
        dt, db = (jitter[0][c], jitter[1][c]) if jitter is not None else (0, 0)
        mask[top + dt:top + width + db, left + c] = True
    return mask


def test_the_iou_floor_holds_wide_plates_and_scales_with_a_strips_width(setup):
    gate = setup[1]["round_trip"]
    square, narrow = np.zeros((300, 300), bool), strip(25)
    square[50:250, 50:250] = True
    assert ce.iou_floor(square, gate) == gate["iou_floor"]
    area, perimeter = narrow.sum(), ce.perimeter(narrow)
    assert perimeter == pytest.approx(2 * (400 + 25) - 4, abs=1.0)
    expected = (area - gate["boundary_tol_px"] * perimeter) / (area + gate["boundary_tol_px"] * perimeter)
    assert ce.iou_floor(narrow, gate) == pytest.approx(expected) and expected < gate["iou_floor"]


def test_a_narrow_strip_off_by_its_pixels_alone_passes_under_the_flat_iou(setup):
    """A 15 px strip whose edges fall a pixel either way on half its columns: IoU under 0.95, edges honest."""
    gate, rng = setup[1]["round_trip"], np.random.default_rng(7)
    jitter = rng.choice([-1, 0, 0, 1], size=(2, 400))
    verdict = ce.gate(strip(15, jitter=jitter), strip(15), gate)
    assert verdict["iou"] < gate["iou_floor"] and verdict["ok"], verdict


@pytest.mark.parametrize("shift", [(2, 0), (0, 3)])
def test_a_shifted_narrow_strip_is_refused(setup, shift):
    """Two pixels across a 15 px strip, or three along it (an IoU near 0.99): the edges give it away."""
    gate = setup[1]["round_trip"]
    verdict = ce.gate(np.roll(strip(15), shift, axis=(0, 1)), strip(15), gate)
    assert not verdict["ok"], verdict


def test_a_warped_narrow_strip_is_refused_though_its_iou_passes(setup):
    """A 3 px bulge over 30 columns of one edge: the IoU clears the floor, the worst edge error does not."""
    gate, bulge = setup[1]["round_trip"], np.zeros((2, 400), int)
    bulge[0, 180:210] = -3
    verdict = ce.gate(strip(15, jitter=bulge), strip(15), gate)
    assert verdict["iou"] >= verdict["floor"] and not verdict["ok"], verdict


def test_a_point_on_the_back_centre_line_is_found_across_the_seam(setup):
    """The scan runs -180 .. 179: the bracket between 179 and -180 (the back centre, from behind) is checked
    too, not flagged as past the horizon."""
    _, extract, chains = setup
    at = ce.surface(chains["torso"], "back", False)
    u, _ = at.point(179.5, 1.10, 0.02)   # between the scan's last angle and its first
    theta, grazed = ce.invert(at, u, 1.10, 0.02, extract)
    assert not grazed and theta == pytest.approx(179.5, abs=1e-3)


def _views(chains):
    """The side and back cameras on the torso, the angle each sees head on at z 1.15, and the angle between
    them where both see it equally (cosines to the normal)."""
    views = [ce.surface(chains["torso"], camera, False) for camera in ("left", "back")]
    thetas = np.arange(-180.0, 180.0, 0.25)
    cos = np.array([[at.point(float(t), 1.15, 0.0)[1] for t in thetas] for at in views])
    side, back = (float(thetas[np.argmax(c)]) for c in cos)
    between = thetas[(thetas > min(side, back)) & (thetas < max(side, back))]
    gap = np.array([views[0].point(float(t), 1.15, 0.0)[1] - views[1].point(float(t), 1.15, 0.0)[1] for t in between])
    return views, side, back, float(between[np.argmin(np.abs(gap))])


def _box(t0, t1, z0, z1):
    return [[t0, z0], [t1, z0], [t1, z1], [t0, z1]]


def test_two_views_traces_of_one_plate_fuse_each_where_it_sees_the_body_head_on(setup):
    """Traces meeting across the angle where the two views see the body equally fuse to one contour round both:
    each view's trace kept on its own side of that angle, to a grid cell."""
    profile, extract, chains = setup
    views, side, back, even = _views(chains)
    way = 1.0 if back > side else -1.0
    near, far = _box(even - way * 20, even + way * 5, 1.10, 1.20), _box(even - way * 5, even + way * 20, 1.12, 1.18)
    out = np.array(ce.fused([near, far], views, chains["torso"].profile, extract))
    cell_deg = 2.0 * extract["fuse_step_mm"] / 1000.0 / 0.003   # a cell, in degrees, wherever 1 degree is over 3 mm of arc
    assert sorted([out[:, 0].min(), out[:, 0].max()]) == pytest.approx(sorted([even - way * 20, even + way * 20]), abs=cell_deg)
    assert out[:, 1].min() == pytest.approx(1.10, abs=0.002) and out[:, 1].max() == pytest.approx(1.20, abs=0.002)
    assert 6 <= len(out) <= 12   # the eight corners round both, not a staircase


def test_what_one_view_sees_edge_on_where_the_other_sees_nothing_is_not_the_plate(setup):
    """The side's trace reaching past the even angle, where the back sees the body head on and drew no plate
    there, is cut at that angle: the oblique view cannot place an edge the head-on view leaves out."""
    profile, extract, chains = setup
    views, side, back, even = _views(chains)
    way = 1.0 if back > side else -1.0
    near, far = _box(even - way * 20, even + way * 15, 1.10, 1.20), _box(even - way * 5, even + way * 3, 1.12, 1.18)
    out = np.array(ce.fused([near, far], views, chains["torso"].profile, extract))
    reach = out[:, 0].max() if way > 0 else out[:, 0].min()
    assert way * (reach - even) == pytest.approx(3.0, abs=2.0 * extract["fuse_step_mm"] / 1000.0 / 0.003)


def test_each_view_is_held_to_its_round_trip_only_where_it_sees_the_body_head_on(setup):
    """zones: one contour per view, on its own side of the even angle, the two meeting there."""
    profile, extract, chains = setup
    views, side, back, even = _views(chains)
    way = 1.0 if back > side else -1.0
    near, far = _box(even - way * 20, even + way * 5, 1.10, 1.20), _box(even - way * 5, even + way * 20, 1.12, 1.18)
    zones = [np.array(z) for z in ce.zones([near, far], views, chains["torso"].profile, extract)]
    # the zone_margin, a cell, and the even angle's drift with height over the box (taken at z 1.15 only): 3 degrees
    margin = extract["zone_margin_mm"] / 1000.0 / 0.003 + 2.0 * extract["fuse_step_mm"] / 1000.0 / 0.003 + 3.0
    edge = [zones[0][:, 0].max(), zones[1][:, 0].min()] if way > 0 else [zones[0][:, 0].min(), zones[1][:, 0].max()]
    assert edge == pytest.approx([even, even], abs=margin)


def test_a_round_trip_with_nothing_on_either_side_passes_and_with_one_side_only_fails(setup):
    _, extract, _ = setup
    none, some = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    some[5:15, 5:15] = True
    gate = extract["round_trip"]
    assert ce.gate(none, none, gate)["ok"] and not ce.gate(some, none, gate)["ok"] and not ce.gate(none, some, gate)["ok"]


def test_a_plate_is_cut_where_another_view_starts_it():
    """front_angle reads a trace's front edge over the middle of its height (not its tapered corners); behind
    keeps what lies further round, closed by a straight edge there, also over the +-180 seam."""
    tapered = [[112, 1.04], [140, 1.05], [140, 1.00], [125, 0.98], [112, 1.00]]
    start = ce.front_angle(tapered, 9)
    assert start == pytest.approx(112.0)
    found = ce.behind([[104, 1.06], [122, 1.06], [122, 0.98], [104, 0.98]], start)
    assert sorted(found) == sorted([[112.0, 1.06], [122.0, 1.06], [122.0, 0.98], [112.0, 0.98]])
    assert max(t for t, _ in ce.behind([[170, 1.0], [-170, 1.0], [-170, 1.1], [170, 1.1]], 175.0)) == pytest.approx(190.0)
    with pytest.raises(ce.ExtractError, match="nothing of it lies behind"):
        ce.behind([[104, 1.06], [110, 1.06], [110, 0.98]], start)


def test_a_cut_plate_is_held_to_its_height_and_width(setup):
    """A cut plate's corners may round off past its view's horizon (the edge test would refuse it), never its
    height or its width by more than max_edge_px."""
    gate = setup[1]["round_trip"]
    mask = np.zeros((90, 60), bool)
    mask[10:80, 10:50] = True
    rounded, short = mask.copy(), mask.copy()
    rounded[10:16, 10:16] = False
    short[10:10 + int(gate["max_edge_px"]) + 1] = False
    assert not ce.gate(rounded, mask, gate)["ok"] and ce.extent_gate(rounded, mask, gate)["ok"]
    assert not ce.extent_gate(short, mask, gate)["ok"] and not ce.extent_gate(np.zeros_like(mask), mask, gate)["ok"]


def test_a_region_is_kept_to_its_chains_heights_whole_pixels_and_all():
    """Rows whose pixel reaches below the chain's first station are cut (no surface there to lie on)."""
    frame = ce.ortho.Frame(100.0, 200.0, 50.0, (200, 100))     # row r shows height (199.5 - r) / 100
    mask = np.ones((200, 100), bool)
    kept = ce.on_chain(mask, frame, (1.0, 1.5))
    heights = frame.height_of_rows()
    rows = np.nonzero(kept.any(axis=1))[0]
    assert (heights[rows] - 0.005 >= 1.0 - 1e-9).all() and (heights[rows] + 0.005 <= 1.5 + 1e-9).all()
    assert not kept[heights < 1.005 - 1e-9].any()


def _sheet():
    """A 100 x 60 px suit: a 6 px outline stroke along its top, a 2 px one down its sides, an inner line."""
    silhouette = np.zeros((100, 60), bool)
    silhouette[20:90, 10:50] = True
    ink = np.zeros_like(silhouette)
    ink[20:26, 10:50] = True                  # the thick stroke over the top
    ink[20:90, 10:12] = ink[20:90, 48:50] = True
    ink[60:62, 10:50] = True                  # an inner line, far from the outside
    return silhouette, ink


def test_a_point_is_on_the_outline_only_through_ink_however_thick_the_stroke():
    """Under the 6 px stroke (ink all the way out) it is on the outline; past ink-free suit it is not, nor on an
    inner line: a fixed distance from the outside held some of one edge and left their neighbours."""
    outline = ce.outline(_sheet(), 8.0).on
    rows, cols = np.array([25, 27, 61, 40]), np.array([30, 30, 30, 30])
    assert outline(rows, cols).tolist() == [True, False, False, False]
    region = np.zeros((100, 60), bool)
    region[26:40, 12:48] = True
    assert outline(rows, cols, region).tolist() == [True, True, False, False]   # the region passes as its own ink


def test_past_its_chains_span_a_region_keeps_only_what_lies_on_the_outline():
    """Over a closed top the plate is seen past its body's end (kept); past the open end, on an inner line, the
    rows are cut as before."""
    silhouette, ink = _sheet()
    frame = ce.ortho.Frame(100.0, 100.0, 30.0, (100, 60))     # row r shows height (99.5 - r) / 100
    region = np.zeros((100, 60), bool)
    region[22:64, 12:48] = True
    span = (0.40, 0.72)                                        # rows 28..59 lie wholly inside
    kept = ce.on_chain(region, frame, span, ce.outline((silhouette, ink), 8.0))
    plain = ce.on_chain(region, frame, span)
    assert kept[22:28, 20].all() and not plain[22:28, 20].any()       # the top, under the outline's stroke
    assert not kept[60:64].any() and not plain[60:64].any()           # under the open end, even by the side outline


def test_a_centre_region_seen_head_on_is_made_symmetric_about_the_centre_line():
    frame = ce.ortho.Frame(100.0, 100.0, 30.0, (100, 60))
    mask = np.zeros((100, 60), bool)
    mask[20:60, 14:47] = True                                 # 16 px left of the centre line, 17 right
    out = ce.symmetric(mask, frame)
    assert (out == out[:, ::-1]).all()                        # columns c and 59 - c mirror about 30.0
    assert abs(int(out[40].sum()) - 33) <= 1
    with pytest.raises(ce.ExtractError, match="its mirror is no pixel"):
        ce.symmetric(mask, ce.ortho.Frame(100.0, 100.0, 30.25, (100, 60)))


def test_a_centre_plates_fusion_grid_mirrors_its_columns_about_the_centre_plane(setup):
    """Each cell's mirror is a cell: averaged with its mirror the plate is exactly symmetric."""
    contours = [[[-0.02, 0.0], [0.03, 0.0], [0.03, 0.05], [-0.02, 0.05]]]
    chart = type("Flat", (), {"flat": staticmethod(lambda c: np.asarray(c, float))})()
    grid = ce.chart_grid(chart, contours, setup[1], centre=True)
    u = grid.flat[: grid.shape[1], 0]
    assert np.allclose(u, -u[::-1]) and u.max() > 0.03
