"""The armour clears itself through every joint bend the profile names, and the check sees a clash when there is one."""
import copy

import pytest

import design
from skeleton_rig import rig_at
import fit


@pytest.fixture(scope="module")
def suit(profile):
    return design.generate(profile, rig_at(profile["nominal_height_m"]))


@pytest.fixture(scope="module")
def profile():
    from backend.visual_profile import load_visual_profile
    return load_visual_profile()


def test_every_named_bend_leaves_the_armour_clear(suit, profile):
    for sweep in profile["fit"]["sweeps"]:
        assert fit.new_clashes(suit, profile["fit"], sweep) == {}, sweep["why"]


def test_every_corner_of_every_pose_box_leaves_the_armour_clear(suit, profile):
    """The head nodding, tilting and turning at once (the compound corners) as well as alone."""
    assert profile["fit"]["pose_boxes"], "the profile holds the head to a pose box"
    for box in profile["fit"]["pose_boxes"]:
        assert fit.box_clashes(suit, profile["fit"], box) == {}, box["why"]


def test_an_uncut_gorget_is_caught_by_the_head_box(profile):
    """Without its collar the gorget's top meets the helmet's jaw as soon as the chin comes down."""
    bare = copy.deepcopy(profile)
    for plate in bare["plates"]:
        plate["collar"] = None
    box = profile["fit"]["pose_boxes"][0]
    found = fit.box_clashes(design.generate(bare, rig_at(bare["nominal_height_m"])), bare["fit"], box)
    assert any(("helmet_head", "gorget") in pairs for pairs in found.values())


def test_a_forearm_guard_reaching_up_to_the_elbow_is_caught(profile):
    """The step 7 vambrace (starting 3 cm below the elbow) meets the biceps plate at a right angle."""
    long_guard = copy.deepcopy(profile)
    for plate in long_guard["plates"]:
        if plate["name"] == "vambrace":
            plate["z"] = [-0.488, -0.322]
        if plate["name"] == "biceps_plate":
            plate["z"] = [-0.255, -0.150]
    elbow = next(s for s in profile["fit"]["sweeps"] if s["bone"] == "forearm_r")
    found = fit.new_clashes(design.generate(long_guard, rig_at(long_guard["nominal_height_m"])), long_guard["fit"], elbow)
    assert ("vambrace_r", "biceps_plate_r") in found


def test_parts_that_meet_at_rest_are_not_counted_and_ignored_parts_never_are(suit, profile):
    """The pistons telescope (rod inside body at rest): left out by name, and their meeting is no clash."""
    knee = next(s for s in profile["fit"]["sweeps"] if s["bone"] == "shin_r")
    everything = {**profile["fit"], "ignore": []}
    assert ("knee_piston_rod_r", "knee_piston_body_r") in fit.clashes(suit, everything, "shin_r", knee["axis"], 0.0)
    assert not any("piston" in a or "piston" in b for a, b in fit.clashes(suit, profile["fit"], "shin_r", knee["axis"], 90.0))


def test_a_sweep_turns_the_bone_and_everything_below_it(suit):
    below = design.bones_below(suit.bones, "upper_arm_r")
    assert {"upper_arm_r", "forearm_r"} <= below and "torso" not in below and "upper_arm_l" not in below


def test_nothing_meets_at_rest_unless_the_profile_says_it_is_seated(suit, profile):
    """Armour sunk into the fabric or into armour across a joint at rest would clip in Unity's idle stance:
    only the contacts fit.seated lists (each with its reason) are allowed."""
    assert fit.unseated(suit, profile["fit"]) == {}


def test_an_unlisted_contact_is_caught_on_either_side_and_by_its_prefix():
    seated = [{"part": "gorget", "into": "torso_torso", "why": "w"}, {"part": "hand_", "into": "hand_", "why": "w"},
              {"part": "boot_collar_r", "into": "shin_plate_r", "why": "w"}]
    assert fit._told(("gorget", "torso_torso"), seated) and fit._told(("torso_torso", "gorget"), seated)
    assert fit._told(("hand_index_0_l", "hand_index_joint_0_l"), seated), "a left twin follows its right entry"
    assert fit._told(("shin_plate_l", "boot_collar_l"), seated)
    assert not fit._told(("hip_guard_r", "leg_thigh_r"), seated)
    assert not fit._told(("boot_collar_r", "shin_plate_l"), seated), "a twin is matched side for side"


def test_a_meeting_counts_a_still_part_inside_a_moving_one_too():
    """A small still part wholly inside a moving one: none of the moving part's vertices is inside the small
    one, yet they meet."""
    big = design.Part("big", "a", "armor", design.g.stack([[4, 0.05, 0.05, 0.0, 0.0, 0.0, 0.1]]))
    small = design.Part("small", "b", "armor", design.g.stack([[4, 0.01, 0.01, 0.0, 0.0, 0.04, 0.02]]))
    assert sum(design.g.Caster(small.mesh).inside(big.mesh.vertices)) == 0
    assert fit._meeting(big, small, 1) > 0


def test_a_contact_taken_off_the_seated_list_is_reported(suit, profile):
    """The collar sits into the shoulders' fabric: listed, it passes; unlisted, it is an accident."""
    import dataclasses
    neck = dataclasses.replace(suit, parts=[p for p in suit.parts if p.name in ("gorget", "torso_torso")])
    assert fit.unseated(neck, profile["fit"]) == {}
    unlisted = {**profile["fit"], "seated": [s for s in profile["fit"]["seated"] if s["part"] != "gorget"]}
    assert ("gorget", "torso_torso") in fit.unseated(neck, unlisted)
