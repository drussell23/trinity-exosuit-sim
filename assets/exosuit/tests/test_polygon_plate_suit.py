"""Phase 3 downstream proof: synthetic polygon plates in the real suit, in place of the plates they would
replace in a region rollout, through everything a plate must pass. A concave front plate cut by two crossing
diagonal grooves (for ab_high + ab_mid), a back belt across theta = +-180 (for belt_back), two layered
shingles (for ab_low, the upper resting on the lower), and a bolt pair snapped onto the front plate. Each
is a sound solid, the bolts sit on it, the shingles clear each other, no part floats free in any view,
every joint sweep stays clear, nothing new meets at rest, the scorer draws them, and the report tallies them."""
import copy

import numpy as np
import pytest
from scipy import ndimage

import design
import fit
import geometry as g
import ortho
import report
from skeleton_rig import rig_at
from backend.visual_profile import load_visual_profile, validate_visual_profile
from test_polygon_plate import assert_sound, crossings

REPLACED = {"ab_upper", "ab_mid", "ab_low", "belt_back", "belt_back_side"}   # Block 4A's traced plates where the proofs sit


def plate(name, contour, **extra):
    base = {"name": name, "chain": "torso", "segment": "torso", "material": "armor", "mirror": True, "contour": contour, "along": None,
            "standoff_m": 0.004, "rests_on": None, "gap_m": 0.0, "thickness_m": 0.012, "crown_m": 0.0008,
            "crown_reach_m": None, "edge_m": None, "edge_ratio": None, "undercut_m": 0.0, "grooves": [], "spacing": None}
    return {**base, **extra}


PROOF = [
    plate("proof_abs", [[6, 1.085], [40, 1.085], [40, 1.188], [30, 1.188], [22, 1.150], [14, 1.188], [6, 1.188]],
          grooves=[{"path": [[10, 1.095], [36, 1.140]], "width_m": 0.004, "depth_m": 0.003},
                   {"path": [[10, 1.140], [36, 1.095]], "width_m": 0.004, "depth_m": 0.003}]),
    plate("proof_belt", [[100, 0.975], [260, 0.975], [260, 1.042], [100, 1.042]], mirror=False, material="gunmetal",
          standoff_m=0.014, thickness_m=0.03, crown_m=0.0),
    plate("proof_shingle_low", [[6, 1.010], [34, 1.010], [34, 1.062], [6, 1.062]]),
    plate("proof_shingle_high", [[6, 1.045], [36, 1.045], [36, 1.078], [6, 1.078]], standoff_m=None,
          rests_on="proof_shingle_low", gap_m=0.001, thickness_m=0.010),
]
BOLTS = {"name": "proof_abs_bolts", "kind": "hex_bolt", "chain": "torso", "segment": "torso", "view": "front",
         "sits_on": "proof_abs", "lift": 0.0, "spin_deg": 0.0, "material": "gunmetal", "mirror": True,
         "at": [[-0.035, 1.100], [-0.075, 1.100]]}


@pytest.fixture(scope="module")
def proof():
    profile = copy.deepcopy(load_visual_profile())
    raw = copy.deepcopy(profile)
    raw["polygon_plates"] = [p for p in raw["polygon_plates"] if p["name"] not in REPLACED] + copy.deepcopy(PROOF)
    raw["hardware"]["placements"] = list(raw["hardware"]["placements"]) + [dict(BOLTS)]
    profile = validate_visual_profile(raw)
    return profile, design.generate(profile, rig_at(profile["nominal_height_m"]))


def parts(suit, prefix):
    return {p.name: p for p in suit.parts if p.name.startswith(prefix)}


def test_every_proof_plate_is_a_sound_solid_on_both_sides(proof):
    _, suit = proof
    made = parts(suit, "proof_")
    expected = {"proof_belt"} | {f"{p['name']}{side}" for p in PROOF if p["mirror"] for side in ("_r", "_l")}
    assert expected <= set(made)
    for name in expected:
        assert made[name].origin == f"polyplate:{name.removesuffix('_r').removesuffix('_l')}"
        assert_sound(made[name].mesh)


def test_the_belt_wraps_the_back_through_theta_180(proof):
    _, suit = proof
    v = np.asarray(parts(suit, "proof_belt")["proof_belt"].mesh.vertices)
    assert v[:, 0].min() == pytest.approx(-v[:, 0].max(), abs=1e-9) and v[:, 1].min() > 0.0   # symmetric, behind


def test_the_bolts_snap_onto_the_plate_they_name(proof):
    """Measured along the plate's face normal where each bolt's centre meets it, the bolt spans exactly its
    kind's own height round z = 0 (lift 0: its base sunk as designed, its head standing out)."""
    profile, suit = proof
    (_, _, sink), (_, _, head) = g.bounds(g.stack(profile["hardware"]["kinds"]["hex_bolt"]))
    bolts, caster = np.asarray(parts(suit, "proof_abs_bolts")["proof_abs_bolts_r"].mesh.vertices), \
        g.Caster(parts(suit, "proof_abs")["proof_abs_r"].mesh)
    for x in (-0.035, -0.075):
        near = bolts[np.abs(bolts[:, 0] - x) < 0.012]
        centre = near.mean(axis=0)
        distance, facing = caster.hit(tuple(centre), (0.0, 1.0, 0.0))   # the suit faces -y: +y is in
        outward = np.asarray(facing)                                     # turned to face the ray: back out
        height = (near - (centre + (0.0, distance, 0.0))) @ outward
        assert height.min() == pytest.approx(sink, abs=3e-4) and height.max() == pytest.approx(head, abs=3e-4)


def test_the_upper_shingle_rests_over_the_lower_without_touching(proof):
    profile, suit = proof
    low, high = parts(suit, "proof_shingle_low")["proof_shingle_low_r"].mesh, parts(suit, "proof_shingle_high")["proof_shingle_high_r"].mesh
    assert crossings(low, high) == 0 and crossings(high, low) == 0
    made = design.polygon_plates_built(profile, {c["name"]: design.Chain(c) for c in profile["chains"]})
    upper, lower = made["proof_shingle_high"].plate, made["proof_shingle_low"]
    assert upper.standoff == pytest.approx(upper.host + 0.001)
    assert lower.solid.underside + 0.55 * 0.012 < upper.host <= lower.solid.underside + 0.012 + 0.0008   # its face under this one
    assert not any(g.Caster(high).inside(low.vertices))


@pytest.mark.parametrize("camera", ["front", "back", "left"])
def test_no_proof_plate_floats_free_in_any_view(proof, camera):
    _, suit = proof
    frame = ortho.Frame(1000.0, 1900.0, 600.0, (2000, 1200))
    ids = ortho.raster(*ortho.triangles([p.mesh for p in suit.parts]), camera, frame)
    _, count = ndimage.label(ids >= 0, structure=np.ones((3, 3)))
    assert count == 1
    drawn = {suit.parts[i].name for i in np.unique(ids[ids >= 0])}
    assert any(name.startswith("proof_") for name in drawn)   # the scorer's id buffer draws them


def test_every_joint_sweep_stays_clear_and_nothing_new_meets_at_rest(proof):
    profile, suit = proof
    assert fit.unseated(suit, profile["fit"]) == {}
    for sweep in profile["fit"]["sweeps"]:
        assert fit.new_clashes(suit, profile["fit"], sweep) == {}, sweep["why"]


def test_the_report_tallies_each_polygon_plate(proof):
    """Every polygon plate in the suit, traced or proof, gets its own line."""
    profile, suit = proof
    rows = [(p.origin, p.material, sum(len(f) - 2 for f in p.mesh.faces)) for p in suit.parts]
    tally = report.triangle_report(rows)["polygon_plates"]
    assert set(tally) == {p["name"] for p in profile["polygon_plates"]} and all(v > 0 for v in tally.values())
