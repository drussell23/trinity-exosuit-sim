"""extract_plates.py's fail-closed view coverage: a view that judges almost none of its own region (it sees
the plate edge on) is refused, unless the seed names it in silhouette_guard_views, whose own outline check
then speaks for it; and a guard view's plate standing past the sheet's outline is refused."""
import numpy as np
import pytest

import extract_plates as ep
from backend.sketch_fit_config import load_sketch_fit

ROUND_TRIP = load_sketch_fit()["extract"]["round_trip"]
SHARED = {"cfg": {"extract": {"round_trip": ROUND_TRIP}}}


def _trace(band_rows: slice) -> dict:
    """A 40 x 40 region drawn exactly by its plate; the view's zone (its band drawn) holds only `band_rows`."""
    region = np.zeros((40, 40), bool)
    region[8:32, 8:32] = True
    zone = np.zeros_like(region)
    zone[band_rows, :] = True
    draw = lambda contour: zone if contour == "band" else region  # noqa: E731
    return {"view": "front", "mask": region, "draw": draw, "cut": False, "grazed": 0}


def test_a_view_judging_most_of_its_region_is_held_to_its_round_trip():
    check = ep._check(_trace(slice(0, 40)), "plate", "band", SHARED, ())
    assert check["coverage"] == pytest.approx(1.0) and check["gate"]["ok"] and check["ok"]


def test_a_view_judging_almost_none_of_its_region_is_refused_whatever_its_iou():
    check = ep._check(_trace(slice(8, 12)), "plate", "band", SHARED, ())
    assert check["coverage"] < ROUND_TRIP["min_view_coverage"]
    assert check["gate"]["ok"] and not check["ok"]          # a sliver that matches is still no evidence


def test_a_silhouette_guard_view_may_judge_none_and_leaves_it_to_its_outline_check():
    check = ep._check(_trace(slice(8, 12)), "plate", "band", SHARED, ("front",))
    assert check["ok"]


def test_a_fused_plate_is_refined_against_the_whole_view_by_view_the_other_held(monkeypatch):
    """Each round re-traces each view in turn, its refinement drawing the plate fused from its own candidate and
    the other view's latest contour, judged in that view's zone: as the gate judges, the plate built whole."""
    calls, fused, zoned = [], [], []

    def traced(job, seed, ctx, start=None, shared=None, centre=False, fuse=None):
        calls.append((ctx, start, shared is not None, centre))
        fuse[0](f"candidate{len(calls)}")
        zoned.append(fuse[1])
        return {"contour": f"round{len(calls)}", "surface": None, "tangent": None, "mirror": False}

    monkeypatch.setattr(ep, "traced", traced)
    monkeypatch.setattr(ep, "_fusion", lambda job, views, traces: fused.append)
    monkeypatch.setattr(ep, "_bands", lambda job, views, traces: [f"front zone of {traces[0]['contour']}", "back zone"])
    job = {"seed": [0, 1], "view": "front", "also": {"seed": [0, 2], "view": "back"}}
    views = lambda name: {"name": name, "cfg": {"extract": {"fuse_refine_rounds": 2}}}  # noqa: E731
    first = {"contour": "front0", "surface": type("S", (), {"chart": "chart"})(), "tangent": None, "mirror": False}
    out = ep._refined(job, views, 7.0, [first, {"contour": "back0"}])
    assert [c[0]["name"] for c in calls] == ["front", "back", "front", "back"]
    assert [c[1] for c in calls] == [7.0, None, 7.0, None]        # only the first view is cut
    assert fused == [["candidate1", "back0"], ["round1", "candidate2"], ["candidate3", "round2"], ["round3", "candidate4"]]
    assert [t["contour"] for t in out] == ["round3", "round4"]
    assert zoned == ["front zone of front0", "back zone", "front zone of round1", "back zone"]   # zones of the latest traces
