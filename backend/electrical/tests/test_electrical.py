"""N-120's proposed electrical system: the file loads, both sides match, and every check holds and bites."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from backend import skeleton
from backend.electrical import analysis as a
from backend.electrical.spec import ELECTRICAL_PATH, ElectricalError, validate_electrical
from backend.safety.envelope import load_envelope
from backend.suit_spec import load_suit_spec


@pytest.fixture(scope="module")
def spec():
    return load_suit_spec()


@pytest.fixture(scope="module")
def envelope():
    return load_envelope()


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load(ELECTRICAL_PATH.read_text())


@pytest.fixture(scope="module")
def e(raw, spec):
    return validate_electrical(copy.deepcopy(raw), spec)


def changed(raw, spec, edit):
    """The design after one edit to a copy of the file."""
    values = copy.deepcopy(raw)
    edit(values)
    return validate_electrical(values, spec)


def cable(values, name):
    return next(c for c in values["cables"] if c["name"] == name)


def test_the_design_holds_together(e, spec, envelope):
    assert a.problems(e, spec, envelope) == []


def test_the_right_side_mirrors_the_left(e, spec):
    for name in ("node_boot", "node_palm", "estop_wrist"):
        left, right = a.part(e, name + "_l"), a.part(e, name + "_r")
        assert right["at"] == [-left["at"][0], left["at"][1], left["at"][2]]
        assert right["segment"] == skeleton.mirrored(left["segment"])
    left, right = cable(e, "leg_l"), cable(e, "leg_r")
    assert right["via"] == [skeleton.mirrored(v) for v in left["via"]]
    assert a.cable_length_m(e, spec, left) == pytest.approx(a.cable_length_m(e, spec, right))


def test_unknown_names_are_refused(raw, spec):
    with pytest.raises(ElectricalError, match="unknown segment"):
        changed(raw, spec, lambda v: v["components"][0].update(segment="tail"))
    with pytest.raises(ElectricalError, match="unknown joint or clip"):
        changed(raw, spec, lambda v: cable(v, "leg_l")["via"].append("wrist_l"))
    with pytest.raises(ElectricalError, match="unknown"):
        changed(raw, spec, lambda v: v["rules"].update(extra=1.0))


def test_service_loops_come_from_the_joint_ranges(e, spec):
    rules = e["rules"]
    # the hip turns 1.2 rad about y and about z; a cable 0.09 m out along x needs 0.09 x 1.2 x 1.5
    assert a.joint_slack_m(spec, rules, "hip_l", [0.09, 0.0, 0.0]) == pytest.approx(0.162)
    # the knee turns only about x: a cable along the axis needs only the minimum loop
    assert a.joint_slack_m(spec, rules, "knee_l", [0.09, 0.0, 0.0]) == pytest.approx(rules["min_loop_m"])
    assert a.joint_slack_m(spec, rules, "knee_l", [0.0, 0.0, 0.06]) == pytest.approx(0.06 * 2.2 * 1.5)
    assert a.joint_slack_m(spec, rules, "neck_base", [0.0, 0.0, 0.1]) == 0.0


def test_the_budget_and_the_packs(e):
    total = a.budget(e)["total"]
    assert total["nominal_w"] == pytest.approx(214.36, abs=0.01)
    assert total["peak_w"] == pytest.approx(723.76, abs=0.01)
    main = a.pack_figures(e, "main_pack")
    assert (main["nominal_v"], main["min_v"], main["energy_wh"]) == pytest.approx((21.6, 18.0, 194.4))


def test_the_reserve_covers_the_worst_failsafe_descent(e, envelope):
    r = a.reserve(e, envelope)
    assert r["descent_s"] == pytest.approx(250.0)          # 500 m at 2 m/s
    assert r["have_wh"] == pytest.approx(29.16)            # 15 % of 194.4 Wh
    assert r["need_wh"] == pytest.approx(214.356 * 250 / 3600 * 1.25, rel=1e-4)


def test_power_circuits_are_fused_inside_their_wire(e, spec):
    rows = {r["cable"]: r for r in a.power_circuits(e, spec)}
    assert rows["pack_feed"]["peak_a"] == pytest.approx(723.76 / 18.0, rel=1e-4)
    assert rows["pack_feed"]["ampacity_a"] == pytest.approx(66.0)     # two AWG 10 pairs in parallel
    assert rows["leg_l"]["fuse_a"] == 15.0 and rows["leg_l"]["ampacity_a"] == 17.0
    assert all(r["drop_fraction"] <= e["rules"]["max_voltage_drop_fraction"] for r in rows.values())


def test_too_thin_a_wire_is_caught(raw, spec, envelope):
    thin = changed(raw, spec, lambda v: cable(v, "leg_l")["circuits"][0].update(awg="awg_16"))
    assert any("leg_l: no fuse" in p for p in a.problems(thin, spec, envelope))
    long = changed(raw, spec, lambda v: cable(v, "arm_l")["circuits"][0].update(awg="awg_20"))
    assert any("arm_l: drops" in p for p in a.problems(long, spec, envelope))


def test_the_brain_reaches_the_thrusters_only_through_the_limiter(e, raw, spec, envelope):
    assert a.brain_reaches_thrust(e) == []
    shortcut = changed(raw, spec, lambda v: v["buses"][0]["members"].append("node_boot_l"))
    assert any("without the limiter" in p for p in a.problems(shortcut, spec, envelope))


def test_every_bus_is_wired_and_short_enough(e, raw, spec, envelope):
    lengths = a.bus_lengths(e, spec)
    assert all(v is not None and v <= b["max_length_m"] for b in e["buses"] for v in [lengths[b["name"]]])
    unwired = changed(raw, spec, lambda v: cable(v, "leg_l")["circuits"].pop(1))
    assert any("can_legs: some link" in p for p in a.problems(unwired, spec, envelope))


def test_the_estop_loop_is_hard_wired_and_fails_open(e, raw, spec, envelope):
    loop = a.estop_loop(e, spec)
    assert loop["length_m"] is not None and loop["coil_v"] > 0.75 * loop["rail_v"]
    # a broken wire is an open loop: the same as a pressed button
    broken = changed(raw, spec, lambda v: cable(v, "wrist_l")["circuits"].clear() or
                     cable(v, "wrist_l")["circuits"].append({"kind": "power", "awg": "awg_22", "conductors": 2,
                                                             "feeds": "estop_wrist_l"}))
    assert "the e-stop loop is not wired all the way round" in a.problems(broken, spec, envelope)
    through_brain = changed(raw, spec, lambda v: v["estop"]["members"].insert(1, "brain"))
    assert any("passes through brain" in p for p in a.problems(through_brain, spec, envelope))


def test_parts_and_cables_stay_on_the_suit(e, raw, spec, envelope):
    assert min(a.clearances(e, spec).values()) >= e["rules"]["min_clearance_m"]
    assert min(a.route_clearance_m(e, spec).values()) >= -e["rules"]["route_tolerance_m"]
    inside = changed(raw, spec, lambda v: v["components"][2].update(at=[0.0, 1.40, -0.1]))
    assert any("brain stands" in p for p in a.problems(inside, spec, envelope))
    shortcut = changed(raw, spec, lambda v: cable(v, "arm_l")["via"].remove("clip_shoulder_l"))
    assert any("arm_l dips" in p for p in a.problems(shortcut, spec, envelope))


def test_a_bigger_load_breaks_the_reserve(raw, spec, envelope):
    hungry = changed(raw, spec, lambda v: v["components"][2]["loads"][0].update(nominal_w=200.0))
    assert any("reserve holds" in p for p in a.problems(hungry, spec, envelope))


def test_route_is_dijkstra():
    graph = {"a": [("b", 1.0), ("c", 5.0)], "b": [("a", 1.0), ("c", 1.0)], "c": [("a", 5.0), ("b", 1.0)]}
    assert a.route_m(graph, "a", "c") == 2.0
    assert a.route_m(graph, "a", "z") is None


def test_the_physics_never_reads_the_electrical_file():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for folder in ("sim3d", "aerodynamics", "safety"):
        for path in (root / folder).rglob("*.py"):
            if "tests" not in path.parts and path.name != "gizmos.py":
                assert "suit_electrical" not in path.read_text(), path


def test_mass_is_reported(e, spec):
    mass = a.mass_kg(e, spec)
    assert mass["packs"] == pytest.approx(1.33)
    assert 0.0 < mass["harness"] < 1.0 and mass["total"] == pytest.approx(sum(np.array(
        [mass["packs"], mass["parts"], mass["harness"]])))
