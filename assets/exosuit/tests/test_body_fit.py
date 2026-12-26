"""The bare-body fit (body_fit.py, scripts/fit_body.py): it recovers a known shape, never moves a chain's
centre line, leaves what no target sees alone, and writes the profile back without losing a comment."""
import sys
from pathlib import Path

import numpy as np
import pytest

import body_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

SPEC = {"thetas": 72, "smooth_weight": 0.5, "prior_weight": 0.01, "max_change_m": 0.04, "max_harmonic": 0.08,
        "min_size_m": 0.01, "max_evaluations": 200, "min_targets": 4}
CHAIN = {"name": "limb", "sections": [[0.0, 0.05, 0.05, 0.05, -0.10, 0.004, 2.4], [0.1, 0.05, 0.05, 0.05, -0.11, 0.0, 2.4],
                                      [0.2, 0.05, 0.05, 0.05, -0.12, 0.0, 2.4], [0.3, 0.05, 0.05, 0.05, -0.13, 0.0, 2.4],
                                      [0.4, 0.05, 0.05, 0.05, -0.14, 0.002, 2.4]]}
THETAS = np.linspace(0.0, 360.0, 72, endpoint=False)


def _truth():
    """The same chain made wider and deeper toward the middle, its centre line untouched."""
    flat = body_fit.stations(CHAIN)
    for k, (_, values) in enumerate(flat):
        values[0] += 0.01 * min(k, 4 - k)
        values[1] += 0.006 * min(k, 4 - k)
    return flat


def _samples(flat, heights, cameras=("front", "left")):
    out = []
    for camera in cameras:
        low, high = body_fit.extents(flat, heights, camera, False, THETAS)
        out += [body_fit.Sample("limb", camera, False, float(z), side, float(u))
                for z, lo, hi in zip(heights, low, high) for side, u in (("lo", lo), ("hi", hi))]
    return out


def test_the_fit_recovers_a_known_shape_and_never_moves_the_centre_line():
    start = {"limb": body_fit.stations(CHAIN)}
    problem = body_fit.Problem(start, {"limb": ["half_width", "front", "back"]},
                               _samples(_truth(), np.arange(0.0, 0.401, 0.01)), SPEC)
    found = body_fit.solve(problem)
    assert np.abs(found["after_m"]).max() < 1e-3 < 5e-3 < np.abs(found["before_m"]).max()   # the smoothing leaves under 1 mm
    for (_, fitted), (_, truth), (_, begun) in zip(found["chains"]["limb"], _truth(), start["limb"]):
        assert fitted[0] == pytest.approx(truth[0], abs=1e-3) and fitted[1] == pytest.approx(truth[1], abs=1e-3)
        assert fitted[3:7] == begun[3:7]                          # cx, cy, n: exactly as they were


def test_a_station_no_target_sees_is_not_solved():
    """Targets only below 0.15 m: the stations at 0.3 and 0.4 keep every value; depth with no side view too."""
    problem = body_fit.Problem({"limb": body_fit.stations(CHAIN)}, {"limb": ["half_width", "front"]},
                               _samples(_truth(), np.arange(0.0, 0.151, 0.01), cameras=("front",)), SPEC)
    solved = {(i, j) for _, i, j in problem.keys()}
    assert (3, 0) not in solved and (4, 0) not in solved and (0, 0) in solved
    assert not any(j == body_fit.COLUMNS["front"] for _, j in solved)
    found = body_fit.solve(problem)
    assert found["chains"]["limb"][4] == problem.start["limb"][4]


def test_a_mirrored_twin_reads_the_other_side():
    flat = body_fit.stations(CHAIN)
    low, high = body_fit.extents(flat, np.array([0.2]), "front", False, THETAS)
    twin_low, twin_high = body_fit.extents(flat, np.array([0.2]), "front", True, THETAS)
    assert twin_low[0] == pytest.approx(-high[0]) and twin_high[0] == pytest.approx(-low[0])


def test_the_rows_round_trip_through_the_profile_text():
    import fit_body
    text = "chains:\n  - name: limb\n    sections:\n" + "".join(
        f"      - {fit_body.row_text(row)}   # station {k}\n" for k, row in enumerate(CHAIN["sections"])) + "    joints: {}\n"
    flat = body_fit.stations(CHAIN)
    flat[2][1][0], flat[2][1][7] = 0.061, -0.012
    written = fit_body.rewrite(text, "limb", body_fit.rows(flat))
    assert "      - [0.200, 0.061, 0.050, 0.050, -0.120, 0.000, 2.4, [[0.000, -0.012]]]   # station 2" in written
    assert written.count("# station") == 5 and written.endswith("    joints: {}\n")


def test_the_edges_of_a_row_are_its_runs_ends():
    import fit_body
    row = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0], bool)
    assert list(fit_body.edges(row, "lo")) == [1.0, 5.0] and list(fit_body.edges(row, "hi")) == [3.0, 8.0]



def test_a_station_outside_the_solve_band_is_never_moved():
    """solve_z keeps a band's stations (the pelvis under its armour) as they are, however many targets see them."""
    problem = body_fit.Problem({"limb": body_fit.stations(CHAIN)}, {"limb": ["half_width"]},
                               _samples(_truth(), np.arange(0.0, 0.401, 0.01), cameras=("front",)), SPEC, {"limb": [0.15, 0.4]})
    assert {i for _, i, _ in problem.keys()} == {2, 3, 4}
    found = body_fit.solve(problem)
    assert found["chains"]["limb"][:2] == problem.start["limb"][:2]


def test_a_column_starting_under_the_size_floor_may_stay_there_but_never_shrinks_further():
    """A dome's closing pole starts narrower than min_size_m: its bound neither forces it up nor lets it shrink."""
    small = {"name": "limb", "sections": [list(row) for row in CHAIN["sections"]]}
    small["sections"][4][1] = 0.005
    problem = body_fit.Problem({"limb": body_fit.stations(small)}, {"limb": ["half_width"]},
                               _samples(body_fit.stations(small), np.arange(0.0, 0.401, 0.01), cameras=("front",)), SPEC)
    low, high = body_fit._bounds(problem)
    pole = [k for k, (_, i, j) in enumerate(problem.keys()) if i == 4 and j == 0][0]
    assert low[pole] == pytest.approx(0.005) and problem.x0()[pole] == pytest.approx(0.005) and high[pole] > 0.005
    found = body_fit.solve(problem)
    assert found["chains"]["limb"][4][1][0] == pytest.approx(0.005, abs=1e-6)


def test_a_lid_is_left_out_of_the_smoothing_and_nothing_else_is():
    """A lid (a dome's closing top station) is in no smoothing term; every other station still is."""
    samples = _samples(_truth(), np.arange(0.0, 0.401, 0.01), cameras=("front",))
    found = {}
    for lids in ((), ("limb",)):
        problem = body_fit.Problem({"limb": body_fit.stations(CHAIN)}, {"limb": ["half_width"]}, samples, SPEC, lids=lids)
        x0, top = problem.x0(), [k for k, (_, i, _) in enumerate(problem.keys()) if i == 4][0]
        nudged = x0.copy()
        nudged[top] += 1e-3
        smooth = len(body_fit.regularizer(problem, x0)) - len(x0)          # the prior is one term per value
        found[lids] = (smooth, np.abs(body_fit.regularizer(problem, nudged) - body_fit.regularizer(problem, x0))[:smooth].max())
    assert found[()][0] == found[("limb",)][0] + 1
    assert found[()][1] > 0.0 and found[("limb",)][1] == 0.0
