"""The bluff-body numbers in config/suit_spec.yaml are the built look's (docs/specs/step4_mujoco_flight.md §7.1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import measure_centre_of_pressure as cop  # noqa: E402


@pytest.fixture(scope="module")
def spec() -> dict:
    return cop.shape.load_suit_spec()


@pytest.fixture(scope="module")
def px_per_m() -> dict:
    return cop.scales(cop.shape.load_sketch_fit())


@pytest.mark.parametrize("view, area, centroid", [("front", 0.4 * 0.6, (0.3, 1.0)), ("side", 0.2 * 0.6, (0.1, 1.0)), ("top", 0.4 * 0.2, (0.3, 0.1))])
def test_a_box_off_centre_reads_true_in_every_view(px_per_m, view, area, centroid):
    """0.4 m wide, 0.6 m tall, 0.2 m deep, 0.3 m to the left, 1 m up, 0.1 m forward: a flipped axis would show."""
    corners = cop.look_from_suit(cop._box(np.array([0.2, 0.3, 0.1])) + np.array([0.3, 1.0, 0.1]))
    pixel = 1.0 / px_per_m[view]
    seen = cop.silhouette(corners, cop.VIEWS[view], px_per_m[view])
    assert seen.area_m2 == pytest.approx(area, abs=2.0 * pixel)
    np.testing.assert_allclose(seen.centroid_m, centroid, atol=pixel)


def test_the_spec_holds_the_looks_measurement(spec, px_per_m):
    """Each stored value within half the stored uncertainty of a fresh measurement (areas: of a 1.8 m tall strip that
    wide)."""
    block = spec["aerodynamics"]["bluff_body"]
    within = block["cop_uncertainty_m"] / 2.0
    for name, seen in cop.look_views(spec, px_per_m).items():
        np.testing.assert_allclose(seen.centroid_m, block["centre_of_pressure_m"][name], atol=within)
        assert seen.area_m2 == pytest.approx(block["projected_area_m2"][name], abs=within * spec["body"]["height_m"])


def test_the_uncertainty_covers_every_limb_pose(spec, px_per_m):
    shifts = cop.pose_shifts(spec, cop.load_stream_config()["pilot"]["poses"], px_per_m)
    assert len(shifts) == 5   # both ends of the two swings, the tuck's one
    assert cop.uncertainty_m(shifts, px_per_m) == pytest.approx(spec["aerodynamics"]["bluff_body"]["cop_uncertainty_m"], abs=1e-4)
