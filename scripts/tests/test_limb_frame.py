"""limb_frame: a view resampled along a placed limb's own axis stands that limb upright at u = 0."""
import numpy as np
import pytest

import limb_frame
import ortho
import score_shape as shape

PPM, REACH = 600.0, 0.10
TURN = [{"bone": "forearm_r", "pivot": None, "moves": ["forearm_r", "hand_r"], "turned_deg": -12.0}]


def _arm() -> dict:
    return next(c for c in shape.load_visual_profile()["chains"] if c["name"] == "arm")


def _span(arm: dict) -> tuple[float, float]:
    return min(r[0] for r in arm["sections"]), max(r[0] for r in arm["sections"])


def _bar_along_axis(arm: dict, camera: str, twin: bool, turns: list) -> tuple[np.ndarray, ortho.Frame]:
    """A view with a bar 6 px wide drawn along the limb's axis as the camera sees it."""
    frame = ortho.Frame(PPM, 1200.0, 600.0, (1300, 1200))
    heights = np.linspace(*_span(arm), 4000)
    points = limb_frame.axis_line(arm, heights, twin, turns)
    right = np.array(ortho.CAMERAS[camera][0], float)
    cols, rows = frame.centre_col + points @ right * PPM, frame.floor_row - points[:, 2] * PPM
    image = np.zeros(frame.shape, bool)
    for dc in np.arange(-3.0, 3.01, 0.5):
        image[np.clip(rows.astype(int), 0, 1299), np.clip((cols + dc).astype(int), 0, 1199)] = True
    middle = len(heights) // 2   # a marker 20 px to the image's right of the axis, halfway down
    image[int(rows[middle]) - 2:int(rows[middle]) + 3, int(cols[middle]) + 18:int(cols[middle]) + 23] = True
    return image, frame


@pytest.mark.parametrize("camera,twin,turned", [("front", False, False), ("front", True, False), ("back", False, True)])
def test_a_bar_along_the_posed_axis_stands_upright_at_the_centre(camera, twin, turned):
    arm = _arm()
    turns = []
    if turned:   # the scoring pose's forearm turn, about the elbow of the limb it moves
        elbow = limb_frame.axis_line(arm, np.array([-0.29]), twin, [])[0]
        turns = [{**TURN[0], "pivot": elbow.tolist()}]
    image, frame = _bar_along_axis(arm, camera, twin, turns)
    straight = limb_frame.straight(frame, camera, arm, _span(arm), twin, turns, REACH)
    upright = straight.sample(image, False)
    beside = upright[:, int(straight.frame.centre_col) + 10:].copy()
    marker = np.nonzero(beside.any(axis=1))[0]
    upright[:, int(straight.frame.centre_col) + 10:] = False
    middles = [np.nonzero(row)[0].mean() + 0.5 - straight.frame.centre_col for row in upright[2:-2] if row.any()]
    assert len(middles) > 0.9 * (upright.shape[0] - 4)
    assert np.abs(middles).max() < 2.0
    assert len(marker) and abs(np.nonzero(beside[marker[len(marker) // 2]])[0].mean() + 10.5 - 20.0) < 2.5   # not mirrored


def test_a_chain_at_the_origin_is_not_read_along_an_axis_and_the_arm_is():
    assert limb_frame.is_placed(_arm())
    assert not limb_frame.is_placed({"name": "torso", "sections": []})


def test_the_leg_turns_lean_each_segment_as_the_side_sheets_axis_does_and_slide_the_boots():
    """leg_turns from the scoring config on the real skeleton: each segment ends up at the sheet's lean, the boots
    only slide (so they stay flat on the floor), and turned_by carries points exactly as the bones went."""
    cfg = shape.load_sketch_fit()
    bones = shape.design.generate(shape.load_visual_profile(), shape.skeleton.rig(shape.load_suit_spec())).bones
    turns = shape.leg_turns(cfg, ortho.Frame(PPM, 1200.0, 600.0, (1300, 1200)), bones)
    leans, slide = [t for t in turns if t["about"] == "x"], turns[-1]
    assert slide["about"] == "slide" and slide["moves"] == list(cfg["leg_pose"]["carried"]["bones"])
    ends = {b.name: np.array([b.head, b.tail], float) for b in bones}
    for t in leans:
        for bone in t["moves"]:
            ends[bone] = shape.turned_by(ends[bone], np.ones(2, bool), t)
        head, tail = ends[t["bone"]]
        assert np.degrees(np.arctan2(tail[1] - head[1], head[2] - tail[2])) == pytest.approx(t["sketch_deg"], abs=1e-9)
    foot = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.05]])
    slid = shape.turned_by(foot, np.ones(2, bool), slide)
    assert np.array_equal(slid[:, [0, 2]], foot[:, [0, 2]]) and np.allclose(slid[:, 1] - foot[:, 1], slide["slide_m"])
