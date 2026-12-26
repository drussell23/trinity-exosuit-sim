"""collar.py: a plate's top edge cut clear of what a bone turns, every corner of its pose box held, refused below its floor."""
import copy

import numpy as np
import pytest

import collar
import design
import geometry as g
from skeleton_rig import rig_at


@pytest.fixture(scope="module")
def profile():
    from backend.visual_profile import load_visual_profile
    return load_visual_profile()


BOX = {"bone": "head", "deg": [[-30.0, 20.0], [-15.0, 15.0], [-60.0, 60.0]], "step_deg": 5.0, "why": "test"}


def test_the_corners_are_every_combination_of_ends_and_zero_but_rest():
    corners = collar.corner_poses(BOX)
    assert len(corners) == 26 and (0.0, 0.0, 0.0) not in corners
    assert (20.0, 15.0, 60.0) in corners and (-30.0, -15.0, -60.0) in corners and (20.0, 0.0, 0.0) in corners


def test_the_grid_reaches_both_ends_and_rest_on_every_axis():
    poses = collar.grid_poses(BOX)
    for axis, (low, high) in enumerate(BOX["deg"]):
        values = {pose[axis] for pose in poses}
        assert {low, 0.0, high} <= values and max(np.diff(sorted(values))) <= BOX["step_deg"] + 1e-9


def test_a_top_curve_only_ever_lowers_the_plate_and_wraps_round():
    plate = g.Plate((0.0, 0.1), (-180.0, 180.0), 0.0, 0.01, 0.0, 1.0, top_curve=((-180.0, 0.05), (0.0, 0.2), (179.0, 0.05)))
    assert g.top_at(plate, 0.0) == pytest.approx(0.1)          # a curve above z[1] leaves the plate whole
    assert g.top_at(plate, 180.0) == pytest.approx(0.05)       # +180 is -180
    assert g.top_at(plate, -90.0) == pytest.approx(0.1)        # half way up to 0.2, capped at z[1]


def test_smoothing_never_lifts_the_rim_above_a_bound():
    top = np.full(40, 1.0)
    top[[5, 20, 21]] = 0.5
    smooth = collar._smoothed(top, 5)
    assert (smooth <= top + 1e-12).all() and smooth.min() == pytest.approx(0.5)


def test_a_collar_cut_below_its_floor_is_refused(profile):
    high = copy.deepcopy(profile)
    gorget = next(p for p in high["plates"] if p["name"] == "gorget")
    gorget["collar"]["gorget_min_height_m"] = 1.52
    with pytest.raises(design.DesignError, match="below its floor"):
        design.generate(high, rig_at(high["nominal_height_m"]))


def test_a_mirrored_collar_needs_a_sweep_that_is_its_own_mirror(profile):
    lopsided = copy.deepcopy(profile)
    lopsided["fit"]["pose_boxes"][0]["deg"][2] = [-60.0, 30.0]
    with pytest.raises(design.DesignError, match="as wide each way"):
        design.generate(lopsided, rig_at(lopsided["nominal_height_m"]))


def test_a_rim_cut_once_is_given_again_for_the_same_inputs_only(monkeypatch):
    cuts = []
    monkeypatch.setattr(collar, "_cut", lambda *args: cuts.append(args) or ((0.0, float(len(cuts))),))
    monkeypatch.setattr(collar, "_RIMS", {})
    chain = type("C", (), {"matrix": ((1.0, 0.0, 0.0),), "origin": (0.0, 0.0, 0.0), "spec": {"name": "neck"}})()
    mesh = g.Mesh(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)), ((0, 1, 2), (1, 3, 2, 0)))
    spec = {"sample_m": 0.002}
    first = collar.rim([mesh], (0.0, 0.0, 1.5), [], chain, "plate", spec)
    assert collar.rim([mesh], (0.0, 0.0, 1.5), [], chain, "plate", dict(spec)) == first and len(cuts) == 1
    assert collar.rim([mesh], (0.0, 0.0, 1.6), [], chain, "plate", spec) != first and len(cuts) == 2
