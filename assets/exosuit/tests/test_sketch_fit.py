"""The line-art scorer on drawings whose answers are known: a ruler, a box outline, a square suit."""
import numpy as np
import pytest

import ortho
import sketch_fit as fit

RULER = {"step_m": 0.1, "ticks": 5, "ink_max": 128, "tick_reach_px": [4, 16], "tick_fill": 0.6, "max_residual_m": 0.002}


def sheet(px_per_m=100.0, floor=450, ticks=5, wobble=0.0):
    """A white sheet with a ruler: an axis line and ticks every 0.1 m, the floor at row `floor`."""
    gray = np.full((500, 400), 255.0)
    rows = [floor - k * 0.1 * px_per_m for k in range(ticks)]
    gray[int(rows[-1]):floor + 1, 10] = 0
    for k, row in enumerate(rows):
        gray[int(round(row + (wobble if k == 2 else 0))), 11:30] = 0
    return gray


def test_the_ruler_gives_scale_and_floor():
    found = fit.ruler(sheet(), RULER)
    assert found.px_per_m == pytest.approx(100.0, abs=0.01) and found.floor_row == pytest.approx(450.0, abs=0.5)


@pytest.mark.parametrize("gray, reason", [(sheet(ticks=4), "found 4 ticks"), (sheet(wobble=3.0), "off a straight scale")])
def test_a_ruler_that_cannot_be_trusted_is_refused(gray, reason):
    with pytest.raises(fit.SketchError, match=reason):
        fit.ruler(gray, RULER)


def box_drawing(gap=False):
    """A 40 x 30 px box outline, 2 px ink, with an inner line; optionally a 1 px gap in its outline."""
    gray = np.full((80, 80), 255.0)
    gray[20:22, 20:60] = gray[48:50, 20:60] = gray[20:50, 20:22] = gray[20:50, 58:60] = 0
    gray[34, 22:58] = 0
    if gap:
        gray[20:22, 40] = 255
    return gray


@pytest.mark.parametrize("gap", [False, True])
def test_the_silhouette_is_the_inside_of_the_outline_even_with_a_hairline_gap(gap):
    lines = fit.ink(box_drawing(gap), 110, 1)
    inside = fit.silhouette(lines, 2)
    assert inside[30, 40] and inside[20, 20] and not inside[10, 40] and not inside[30, 70]
    assert abs(int(inside.sum()) - 30 * 40) <= (2 if gap else 0)       # the gap's own pixels are not ink


def test_specks_are_not_ink_and_lines_thin_to_one_pixel():
    gray = box_drawing()
    gray[5, 5] = 0
    lines = fit.ink(gray, 110, 4)
    assert not lines[5, 5]
    thin = fit.thin(lines)
    assert thin[:, 40].sum() == 3 and thin.sum() < lines.sum()     # top, middle, bottom: one pixel each


def _angles(edges, lines, sigma=2.0):
    return fit.tangents(edges, sigma), fit.tangents(lines, sigma)


def test_the_edge_score_reads_a_known_offset_both_ways():
    """Two parallel lines 3 px apart at 2 mm/px: 6 mm precision and recall, orientation adds nothing."""
    lines, edges = np.zeros((50, 50), bool), np.zeros((50, 50), bool)
    lines[10, 5:45], edges[13, 5:45] = True, True
    found = fit.edge_scores(edges, lines, np.ones((50, 50), bool), _angles(edges, lines),
                            {"orientation_weight_mm": 10.0}, mm_per_px=2.0)
    assert found["precision_mm"] == pytest.approx(6.0, abs=0.05) and found["recall_mm"] == pytest.approx(6.0, abs=0.05)


def test_an_edge_crossing_the_ink_is_far_even_where_it_touches():
    """A vertical suit edge through a horizontal ink line: plain chamfer reads ~0 where they cross; the
    oriented distance reads about the orientation weight there."""
    lines, edges = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    lines[30, 5:55], edges[5:55, 30] = True, True
    angles = _angles(edges, lines)
    crossing = fit.oriented_distance(edges, lines, angles, weight_px=8.0)
    rows = np.nonzero(edges)[0]
    assert crossing[rows == 30][0] == pytest.approx(8.0, abs=0.5)
    parallel = fit.oriented_distance(lines, lines, (angles[1], angles[1]), weight_px=8.0)
    assert parallel.max() == pytest.approx(0.0)


def test_the_signed_boundary_splits_protrusion_from_deficit():
    """The suit 4 px wider than the sketch on one side and 2 px narrower on the other."""
    sketch, suit = np.zeros((40, 60), bool), np.zeros((40, 60), bool)
    sketch[5:35, 20:40], suit[5:35, 22:44] = True, True
    band = np.zeros((40, 60), bool)
    band[10:30] = True                                            # the sides only, clear of the shared top and bottom
    left, right = band.copy(), band.copy()
    left[:, 30:], right[:, :30] = False, False
    assert fit.boundary_scores(suit, sketch, left, 2.0) == {"protrusion_mm": 0.0, "deficit_mm": 4.0, "signed_boundary_error_mm": -4.0}
    assert fit.boundary_scores(suit, sketch, right, 2.0) == {"protrusion_mm": 8.0, "deficit_mm": 0.0, "signed_boundary_error_mm": 8.0}


def test_the_mirror_axis_and_a_limb_lean_are_read_from_the_drawing():
    mask = np.zeros((80, 100), bool)
    mask[10:70, 37:57] = True                                     # a body centred on column edge 47
    for row in range(30, 70):                                     # a limb leaning 1 px right per 4 rows
        mask[row, 60 + (row - 30) // 4: 63 + (row - 30) // 4] = True
        mask[row, 31 - (row - 30) // 4: 34 - (row - 30) // 4] = True   # its mirror image
    assert fit.symmetry_axis(mask, 10) == pytest.approx(47.0, abs=0.5)
    lean = np.degrees(fit.limb_angle(mask, slice(30, 70), "image_right"))
    assert lean == pytest.approx(np.degrees(np.arctan(0.25)), abs=1.0)
    assert np.degrees(fit.limb_angle(mask, slice(30, 70), "image_left")) == pytest.approx(-lean, abs=1.0)


def test_iou_and_regions_cut_by_bone_and_height():
    a, b = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[:, :6], b[:, 4:] = True, True
    assert fit.iou(a, b, np.ones((10, 10), bool)) == pytest.approx(20 / 100)
    frame = ortho.Frame(10.0, 10.0, 5.0, (10, 10))
    bones = np.zeros((10, 10), int)
    bones[:, 5:] = 1
    area = fit.regions(bones, ["torso", "thigh_l"], frame, [{"bones": ["torso"], "above_m": 0.5},
                                                            {"bones": ["torso", "thigh_l"], "above_m": -1e9}])
    assert area[0, 0] == 0 and area[9, 0] == 1 and area[0, 9] == 1


class Square:
    """A 0.4 x 0.6 m plate standing in the suit's x-z plane, 0.1 m off the floor."""
    vertices = [(-0.2, 0.0, 0.1), (0.2, 0.0, 0.1), (0.2, 0.0, 0.7), (-0.2, 0.0, 0.7)]
    faces = [(0, 1, 2, 3)]


def test_the_rasterizer_draws_a_plate_where_the_camera_sees_it():
    frame = ortho.Frame(100.0, 90.0, 50.0, (100, 100))
    corners, owners = ortho.triangles([Square()])
    ids = ortho.raster(corners, owners, "front", frame)
    assert (ids == 0).sum() == 40 * 60                                             # pixel centres inside
    assert ids[50, 50] == 0 and ids[85, 50] == ortho.NOTHING and ids[50, 75] == ortho.NOTHING
    assert (ortho.raster(corners, owners, "left", frame) == 0).sum() == 0   # edge-on from the side
    assert ortho.boundaries(ids)[50].sum() == 2                                       # its two sides


def test_the_nearer_part_wins_and_the_cameras_face_the_right_way():
    near = Square()
    far = type("Far", (), {"vertices": [(x, 0.3, z) for x, _, z in Square.vertices], "faces": Square.faces})()
    frame = ortho.Frame(100.0, 90.0, 50.0, (100, 100))
    corners, owners = ortho.triangles([near, far])
    assert ortho.raster(corners, owners, "front", frame)[50, 50] == 0      # from -Y the y = 0 plate is nearer
    assert ortho.raster(corners, owners, "back", frame)[50, 50] == 1
    point = np.array([0.1, -0.2, 0.0])                                             # its left, in front
    assert ortho.project(point, "front", frame)[0] > 50 and ortho.project(point, "left", frame)[0] < 50


def test_the_shipped_sheets_and_config_read():
    """Every view's sheet has a ruler that fits one straight scale; every landmark resolves on the suit."""
    from PIL import Image

    from backend.safety.abi import REPO_ROOT
    from backend.sketch_fit_config import load_sketch_fit, suit_height
    from backend.suit_spec import load_suit_spec
    from backend.visual_profile import load_visual_profile
    cfg, spec, profile = load_sketch_fit(), load_suit_spec(), load_visual_profile()
    for view in cfg["views"].values():
        gray = np.asarray(Image.open(REPO_ROOT / cfg["sheets"][view["sheet"]]).convert("L"), float)
        assert 600 < fit.ruler(gray, cfg["ruler"]).px_per_m < 800
    heights = {m["name"]: suit_height(m["suit"], spec, profile) for m in cfg["landmarks"]}
    assert heights["knee"] == pytest.approx(0.505) and 0.9 < heights["wrist"] < heights["elbow"]


@pytest.mark.parametrize("change, reason", [
    (lambda c: c["views"]["front"].__setitem__("camera", "top"), "views \\[front\\].camera must be one of"),
    (lambda c: c["landmarks"][0].__setitem__("suit", {"joint": "x", "profile": []}), "landmarks\\[0\\].suit must be one of"),
    (lambda c: c["sketch"].pop("seal_px"), "sketch keys missing"),
])
def test_a_bad_sketch_fit_config_is_refused_with_the_key(change, reason, tmp_path):
    import yaml

    from backend.sketch_fit_config import CONFIG_PATH, SketchFitConfigError, load_sketch_fit
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    change(raw)
    path = tmp_path / "sketch_fit.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(SketchFitConfigError, match=reason):
        load_sketch_fit(path)
