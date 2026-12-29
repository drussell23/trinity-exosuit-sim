"""
The native allocator against an independent scipy statement of the same problems
(docs/specs/step2_allocator.md §7), on N-120 as the 3D model builds it:

- authority: every exact LP of the §7 table's six cases and of 500 seeded random plants against HiGHS,
  within C5's bound, and the six verdicts as approved (a change must stop the step and be flagged);
- the certified deadband (step4 §4): served intervals inside HiGHS's exact ones on 2000 seeded poses within the
  deadband (rho_low = rho_high as shipped, and split), the cone-aware epsilon under the plain bound, and the §7
  verdicts unchanged at R + rho;
- stages: the three QPs of 6 cases and 500 seeded random requests against SLSQP (its points proven by
  their KKT residual), the native point feasible with its objective within 1e-6;
- lock 2 (point mass), lock 3 (healthy counts 4..0), lock 4 (bit-identical repeats);
- the loader and rule F1 through the binding.

Run with -s to print the §7 table.
"""
from __future__ import annotations

import ctypes
from dataclasses import replace
import math

import numpy as np
import pytest

from backend.flight_control import FlightControlError, load_flight_control, sectioned, validate_flight_control
from backend.safety import allocator as native
from backend.safety.abi import field_names
from backend.safety.tests import allocator_oracle as o
from backend.suit_spec import load_suit_spec

RESERVE_NM = 20.0     # §7's proposed min_moment_reserve_nm
RANDOM_CASES = 500
SEED = 20261223
APPROVED = {"100 kg, all healthy": "fly", "100 kg, palm out": "fly", "100 kg, boot out": "fly",
            "120 kg, CoM +3 cm side, +3 cm fwd": "fly", "120 kg, CoM offset, palm out": "land now",
            "120 kg, CoM offset, boot out": "fly"}
MASK = {"palm out": 1 << 2, "boot out": 1 << 0}  # the left one, as the analysis took it


@pytest.fixture(scope="module")
def spec() -> dict:
    return load_suit_spec()


@pytest.fixture(scope="module")
def settings() -> dict:
    return load_flight_control()


@pytest.fixture(scope="module")
def dt(spec) -> float:
    return spec["simulation_3d"]["control_dt_s"]


@pytest.fixture(scope="module")
def plant(spec) -> o.Plant:
    return o.built_plant(spec)


@pytest.fixture(scope="module")
def allocator(settings, plant, dt):
    with native.Allocator(settings, o.native_thrusters(plant), dt) as made:
        yield made


def section7_cases(plant: o.Plant) -> list[tuple[str, o.Plant, int]]:
    heavy = o.offset_plant(plant, 120.0, (0.03, 0.0, 0.03))
    return [("100 kg, all healthy", plant, 0), ("100 kg, palm out", plant, MASK["palm out"]),
            ("100 kg, boot out", plant, MASK["boot out"]), ("120 kg, CoM +3 cm side, +3 cm fwd", heavy, 0),
            ("120 kg, CoM offset, palm out", heavy, MASK["palm out"]),
            ("120 kg, CoM offset, boot out", heavy, MASK["boot out"])]


# ---- loader and rule F1 ----------------------------------------------------------------------------

def test_loader_names_every_field_and_refuses_bad_values(settings):
    assert list(settings) == field_names("FlightControlConfig")
    for bad, why in [({**settings, "cone_facets": 12.0}, "cone_facets"), ({**settings, "regularization": math.nan},
                     "regularization"), ({**settings, "extra": 1}, "extra")]:
        with pytest.raises(FlightControlError, match=why):
            validate_flight_control(sectioned(bad))
    missing = dict(settings)
    del missing["cone_reentry_margin_rad"]
    with pytest.raises(FlightControlError, match="cone_reentry_margin_rad"):
        validate_flight_control(sectioned(missing))


def test_rule_f1_on_the_built_suit(settings, plant, dt):
    thrusters = o.native_thrusters(plant)
    native.check_flight_control(settings, thrusters, dt)
    native.check_flight_control({**settings, "cone_facets": 10, "cone_reentry_margin_rad": 0.0}, thrusters, dt)
    for refused in ({**settings, "cone_facets": 10}, {**settings, "cone_facets": 8}):
        with pytest.raises(FlightControlError, match="cone_facets"):
            native.check_flight_control(refused, thrusters, dt)
    with pytest.raises(FlightControlError, match="control period"):
        native.check_flight_control(settings, thrusters, 0.0)


# ---- authority -------------------------------------------------------------------------------------

def upper_slack_n(theirs: o.Interval) -> float:
    """How far native's maximum may read above HiGHS. Where zero thrust alone meets the target, the feasible set is the
    cones' common apex and rounding shows more: 1.46e-6 N on x86-64 Linux (step2_allocator.md, "One true degeneracy")."""
    return 1e-5 if max(abs(theirs.lower), abs(theirs.upper)) < 1e-6 else 1e-6


def check_authority(allocator, plant: o.Plant, settings, reserve: float, attitude=(1.0, 0.0, 0.0, 0.0),
                    up=o.UP, mask: int = 0) -> dict[str, o.Interval]:
    """Every interval native vs HiGHS: feasibility agrees, max within [HiGHS - bound, HiGHS], min mirrored. Native
    stops at its first infeasible target (decision 2's pruning): the targets after it read 0, infeasible, and
    the truncation flag says so; HiGHS still solves them, for the verdict."""
    result = allocator.exact_authority(o.authority_request(plant, reserve, attitude, up, mask))
    assert not native.flags(result.flags_mask) & {native.AllocationFlag.ALLOCATION_FLAG_CAPPED, native.AllocationFlag.ALLOCATION_FLAG_INVALID_INPUT}
    p = o.masked(plant, mask)
    bound = o.c5_bound(p, settings["authority_regularization"]) + 1e-6
    oracle, stopped = {}, None
    for name, axis, sign in o.TARGETS:
        mine, theirs = getattr(result, name), o.authority_lp(p, settings["cone_facets"], reserve, axis, sign, attitude, up)
        if stopped is not None:
            assert (mine.feasible, mine.lower_n, mine.upper_n) == (False, 0.0, 0.0), (name, "solved after", stopped)
            oracle[name] = theirs
            continue
        stopped = None if mine.feasible else name
        assert bool(mine.feasible) == theirs.feasible, name
        if theirs.feasible and mine.feasible:
            assert theirs.upper - bound <= mine.upper_n <= theirs.upper + upper_slack_n(theirs), (name, mine.upper_n, theirs.upper)
            assert theirs.lower - 1e-6 <= mine.lower_n <= theirs.lower + bound, (name, mine.lower_n, theirs.lower)
        oracle[name] = theirs
    truncated = native.AllocationFlag.ALLOCATION_FLAG_AUTHORITY_TRUNCATED in native.flags(result.flags_mask)
    assert truncated == (stopped is not None and stopped != o.TARGETS[-1][0]), (truncated, stopped)
    feasible = all(i.feasible for i in oracle.values())
    expected = min(i.upper for i in oracle.values()) if feasible else 0.0
    assert abs(result.vertical_authority_n - expected) <= bound, (result.vertical_authority_n, expected)
    return oracle


def test_section7_table_verdicts_unchanged_on_the_built_model(allocator, plant, settings, spec, capsys):
    rows = []
    for name, case, mask in section7_cases(plant):
        weight = case.mass_kg * spec["gravity_m_s2"]
        oracle = check_authority(allocator, case, settings, RESERVE_NM, mask=mask)
        native_verdict = o.verdict(oracle, weight)
        result = allocator.exact_authority(o.authority_request(case, RESERVE_NM, mask=mask))
        flies = result.vertical_authority_n > 0.0 and result.min_holdable_n <= weight <= result.vertical_authority_n
        assert ("fly" if flies else "land now") == native_verdict, name
        rows.append((name, result.vertical_authority_n, weight, native_verdict))
        assert native_verdict == APPROVED[name], f"STOP AND FLAG: {name} is now {native_verdict!r}"
    with capsys.disabled():
        print("\n§7 on the built model (reserve 20 N m):")
        for name, a_v, weight, verdict in rows:
            print(f"  {name:36s} A_v {a_v:8.2f} N  W {weight:7.1f} N  {verdict}")


def random_plant(rng: np.random.Generator, plant: o.Plant, tilt_rad: float = 0.25, shift_m: float = 0.05,
                 ratings: tuple[float, float] = (0.5, 1.2)) -> o.Plant:
    """N-120 moved about: axes tilted, levers shifted, ratings scaled."""
    made = []
    for t in plant.thrusters:
        tilt = rng.normal(0.0, tilt_rad, 3)
        axis = t.axis + tilt - (tilt @ t.axis) * t.axis
        made.append(replace(t, axis=axis / np.linalg.norm(axis), lever=t.lever + rng.normal(0.0, shift_m, 3),
                              max_n=t.max_n * rng.uniform(*ratings)))
    return replace(plant, thrusters=tuple(made))


def random_attitude(rng: np.random.Generator, spread: float) -> tuple[float, ...]:
    axis = rng.normal(size=3)
    angle = rng.uniform(0.0, spread)
    q = np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * axis / np.linalg.norm(axis)])
    return tuple(q / np.linalg.norm(q))


def test_only_the_zero_thrust_case_gets_the_wider_slack():
    assert upper_slack_n(o.Interval(0.0, 0.0, True)) == 1e-5
    for lower, upper in ((0.0, 1e-3), (0.0, 980.0), (-5.0, 0.0), (400.0, 400.0)):
        assert upper_slack_n(o.Interval(lower, upper, True)) == 1e-6, (lower, upper)


def test_authority_matches_highs_on_500_random_plants(allocator, plant, settings):
    rng = np.random.default_rng(SEED)
    for _ in range(RANDOM_CASES):
        up = o.rotate(random_attitude(rng, 0.3), o.UP)
        check_authority(allocator, random_plant(rng, plant), settings, rng.uniform(0.0, 60.0),
                        random_attitude(rng, 0.5), up / np.linalg.norm(up), int(rng.integers(0, 16)))


PALM_OUT = (4, 8)
PALM_OUT_POSES, PALM_OUT_HIGHS = 20_000, 150  # per spread: native alone, and against HiGHS as well
SPREADS = {"tilts to 6 deg": {"tilt_rad": math.radians(6.0), "shift_m": 0.05, "ratings": (0.8, 1.2)},
           "extreme": {"tilt_rad": 0.7, "shift_m": 0.2, "ratings": (0.2, 1.2)}}


def bounded_plant(rng: np.random.Generator, plant: o.Plant, tilt_rad: float, shift_m: float,
                  ratings: tuple[float, float]) -> o.Plant:
    """N-120 moved about within hard limits: each axis at most tilt_rad from upright, each lever component at most
    shift_m from its own (random_plant's normal spreads have tails)."""
    made = []
    for t in plant.thrusters:
        tilt, turn = rng.uniform(0.0, tilt_rad), rng.uniform(0.0, 2.0 * math.pi)
        axis = np.array([math.sin(tilt) * math.cos(turn), math.cos(tilt), math.sin(tilt) * math.sin(turn)])
        made.append(replace(t, axis=axis, lever=t.lever + rng.uniform(-shift_m, shift_m, 3), max_n=t.max_n * rng.uniform(*ratings)))
    return replace(plant, thrusters=tuple(made))


@pytest.mark.parametrize("spread", SPREADS)
def test_palm_out_never_falsely_infeasible(allocator, plant, settings, spread):
    """step4 §5.5. With every T_min 0, no thrust at all makes no torque: the zero-torque target is feasible at every
    pose, no oracle needed. The start's rounding read it infeasible; the first poses go against HiGHS too."""
    assert all(t.min_n == 0.0 for t in plant.thrusters)
    rng = np.random.default_rng(SEED + 5)
    wrong = 0
    for k in range(PALM_OUT_POSES):
        case, mask = bounded_plant(rng, plant, **SPREADS[spread]), int(rng.choice(PALM_OUT))
        wrong += not allocator.exact_authority(o.authority_request(case, RESERVE_NM, mask=mask)).zero_torque.feasible
        if k < PALM_OUT_HIGHS:
            check_authority(allocator, case, settings, RESERVE_NM, mask=mask)
    assert wrong == 0, f"{wrong} of {PALM_OUT_POSES} read infeasible"


def test_point_mass_authority_is_exact_and_any_reserve_infeasible(allocator, plant, settings):
    point = replace(plant, thrusters=tuple(replace(t, lever=np.zeros(3)) for t in plant.thrusters))
    oracle = check_authority(allocator, point, settings, 0.0)
    assert oracle["zero_torque"].upper == pytest.approx(2200.0, abs=1e-6)
    result = allocator.exact_authority(o.authority_request(point, 5.0))
    assert result.vertical_authority_n == 0.0 and not result.roll_pos.feasible and result.zero_torque.feasible


# ---- the certified deadband (step4 §4) --------------------------------------------------------------

DEADBAND_POSES = 2000
FLYABLE = {"tilt_rad": 0.05, "shift_m": 0.02, "ratings": (0.8, 1.2)}  # anchors mostly in the certified regime
SPLIT_RHO_LOW_NM = 8.0    # rho_low < rho_high: kept verified though the shipped values are equal
LEVER_STEP_M = 2e-3       # a pose's levers move up to this from the anchor's
AXIS_SHARE = 0.9          # and its axes turn up to this share of their group's delta_a
FORCED = native.AllocationFlag.ALLOCATION_FLAG_AUTHORITY_FORCED
CERTIFIED_BELOW_N = 1e-3  # a certified A_v sits at least this far under the exact one


def nearby(rng: np.random.Generator, plant: o.Plant, settings) -> o.Plant:
    """The anchor moved within its deadband's axes: each lever by up to LEVER_STEP_M, each axis turned."""
    made = []
    for k, t in enumerate(plant.thrusters):
        limit = settings["authority_deadband_boot_axis_rad" if k < 2 else "authority_deadband_palm_axis_rad"]
        side = rng.normal(size=3)
        side -= (side @ t.axis) * t.axis
        angle = rng.uniform(0.0, AXIS_SHARE * limit)
        axis = math.cos(angle) * t.axis + math.sin(angle) * side / np.linalg.norm(side)
        step = rng.normal(size=3)
        made.append(replace(t, axis=axis, lever=t.lever + step * rng.uniform(0.0, LEVER_STEP_M) / np.linalg.norm(step)))
    return replace(plant, thrusters=tuple(made))


def highs_envelope(plant: o.Plant, settings, reserve: float, attitude, up, mask: int) -> tuple[float, float]:
    """HiGHS's exact (A_v, holdable floor) at this pose: (0, 0) unless every target is feasible."""
    p = o.masked(plant, mask)
    found = [o.authority_lp(p, settings["cone_facets"], reserve, axis, sign, attitude, up) for _, axis, sign in o.TARGETS]
    if not all(i.feasible for i in found):
        return 0.0, 0.0
    return min(i.upper for i in found), max(i.lower for i in found)


def plain_epsilon(anchor: o.Plant, pose: o.Plant, mask: int) -> float:
    """step4 §4.1's plain bound, sqrt(3) sum T_max |dr|, over the healthy slots: the cone-aware one never exceeds it."""
    return math.sqrt(3.0) * sum(t.max_n * float(np.linalg.norm(p.lever - t.lever))
                                for k, (t, p) in enumerate(zip(anchor.thrusters, pose.thrusters)) if not mask >> k & 1)


def check_inside(made, anchor, request, exact: tuple[float, float], bound: float, plain: float) -> tuple[bool, bool]:
    """One pose through one allocator after its anchor: inside HiGHS's interval. Returns (the anchor was
    certified, a certificate served the pose)."""
    first = made.authority(anchor)
    # A certificate's A_v is the tightened cones' (newtons below the exact one); an exact certificate's matches the
    # exact LPs to their rounding, which the hints a solve starts from may move in the last bits.
    certified = 0.0 < first.vertical_authority_n < made.exact_authority(anchor).vertical_authority_n - CERTIFIED_BELOW_N
    served = made.authority(request)
    a_v, floor = exact
    assert served.vertical_authority_n <= a_v + bound, (served.vertical_authority_n, a_v)
    if served.vertical_authority_n > 0.0:
        assert served.min_holdable_n >= floor - 1e-6, (served.min_holdable_n, floor)
    assert served.deadband_used_nm <= plain * (1.0 + 1e-12), (served.deadband_used_nm, plain)
    return certified, FORCED not in native.flags(served.flags_mask)  # its iterations, if any, are a refresh's


def test_certified_intervals_inside_exact_on_2000_poses(plant, settings, dt):
    """Each pose follows its anchor through the shipped settings and the split rho; HiGHS solves the pose once for
    both. Every certified anchor must serve its pose, and most anchors must be certified, or nothing is proven."""
    rng = np.random.default_rng(SEED + 4)
    split = {**settings, "authority_deadband_low_torque_nm": SPLIT_RHO_LOW_NM}
    counts = {name: [0, 0] for name in ("shipped", "split")}  # certified anchors, served poses
    with native.Allocator(settings, o.native_thrusters(plant), dt) as shipped, \
            native.Allocator(split, o.native_thrusters(plant), dt) as low:
        for _ in range(DEADBAND_POSES):
            anchor, mask = random_plant(rng, plant, **FLYABLE), int(rng.choice([0, 1, 2, 4, 8]))
            reserve, attitude = rng.uniform(0.0, 30.0), random_attitude(rng, 0.3)
            up = o.rotate(random_attitude(rng, 0.1), o.UP)
            up = up / np.linalg.norm(up)
            pose = nearby(rng, anchor, settings)
            exact = highs_envelope(pose, settings, reserve, attitude, up, mask)
            bound = o.c5_bound(o.masked(pose, mask), settings["authority_regularization"]) + 1e-6
            for name, made in (("shipped", shipped), ("split", low)):
                certified, served = check_inside(made, o.authority_request(anchor, reserve, attitude, up, mask),
                                                 o.authority_request(pose, reserve, attitude, up, mask), exact, bound,
                                                 plain_epsilon(anchor, pose, mask))
                counts[name][0] += certified
                counts[name][1] += served
    assert all(c[1] >= c[0] >= DEADBAND_POSES // 2 for c in counts.values()), counts


def test_section7_verdicts_unchanged_at_r_plus_rho(plant, settings, spec):
    """step4 §4.4: a certificate spends up to rho of the reserve, so every §7 verdict must hold at R + rho too."""
    for name, case, mask in section7_cases(plant):
        rho = settings["authority_deadband_torque_nm" if mask == 0 else "authority_deadband_faulted_torque_nm"]
        found = {target: o.authority_lp(o.masked(case, mask), settings["cone_facets"], RESERVE_NM + rho, axis, sign)
                 for target, axis, sign in o.TARGETS}
        assert o.verdict(found, case.mass_kg * spec["gravity_m_s2"]) == APPROVED[name], f"STOP AND FLAG: {name} at R + rho"


# ---- the three stages ------------------------------------------------------------------------------

def hover_request(plant: o.Plant, weight: float, mask: int = 0, **demand) -> o.StageRequest:
    share = weight / sum(t.max_n for t in plant.thrusters if not mask >> plant.thrusters.index(t) & 1)
    held = [(min(t.max_n, t.max_n * share), t.axis) for t in plant.thrusters]
    return o.StageRequest(force_n=np.asarray(demand.get("force", (0.0, weight, 0.0))),
                          torque_nm=np.asarray(demand.get("torque", (0.0, 0.0, 0.0))), actual=held, previous=held,
                          mask=mask)


def oracle_chain(plant: o.Plant, request: o.StageRequest, settings, dt) -> list:
    """SLSQP stage by stage, each pinned by the last: (problem, x) per completed stage."""
    p = o.masked(plant, request.mask)
    start = o.scaled_vars(p, request.previous)
    start_force, start_torque = o.stage_wrench(p, start)
    up = np.asarray(request.up)
    torque, force, band, vertical, chain = np.zeros(3), np.zeros(3), None, 0.0, []
    for stage in range(3):
        problem = o.stage_problem(p, request, settings, dt, stage, torque, force, anchor=start if stage else None,
                                  band=band, vertical=vertical)
        x = o.solve_stage(problem, start)
        if x is None:
            break
        chain.append((problem, x))
        f, tau = o.stage_wrench(p, x)
        if stage == 0:
            unattained = np.max(np.abs(tau - np.asarray(request.torque_nm))) > settings["torque_tolerance_nm"]
            band = o.torque_band(settings, tau - start_torque, bool(unattained))
        if stage == 1:
            unattained = abs(up @ (f - np.asarray(request.force_n))) > settings["vertical_tolerance_n"]
            vertical = o.vertical_band(settings, up @ (f - start_force), bool(unattained))
        torque, force, start = (tau if stage == 0 else torque), (f if stage == 1 else force), x
    return chain


def check_stages(allocator, plant: o.Plant, request: o.StageRequest, settings, dt) -> None:
    result = allocator.allocate(o.allocation_request(plant, request, dt))
    for (thrust, _), t in zip(o.setpoints_of(result), plant.thrusters):  # the umbrella cap: |f| <= T_max
        assert thrust <= t.max_n * (1.0 + 1e-9), (thrust, t.max_n)
    chain = oracle_chain(plant, request, settings, dt)
    assert result.stages_completed == len(chain) == 3, (result.stages_completed, len(chain))
    p = o.masked(plant, request.mask)
    x = o.scaled_vars(p, o.setpoints_of(result))
    # The oracle's points are proven optimal by their KKT residual (solve_stage). The native point is
    # judged on the oracle's last problem: feasible, and its objective within 1e-6 of the oracle's. Its own
    # KKT residual cannot be taken there: its pins come from its own stages 1 and 2, which differ from the
    # oracle's by rounding, so a pin active for it may sit a hair inside the oracle's.
    problem, best = chain[-1]
    rows, value = o.snap_allowance(p, problem, x, settings)
    room = 1e-6 * (1.0 + np.abs(problem.b_ub)) + rows
    assert np.all(problem.a_ub @ x <= problem.b_ub + room)
    assert o.objective(problem, x) <= o.objective(problem, best) + 1e-6 + value


def test_stages_match_slsqp_on_the_six_cases(allocator, plant, settings, spec, dt):
    for _, case, mask in section7_cases(plant):
        weight = case.mass_kg * spec["gravity_m_s2"]
        for demand in ({}, {"torque": (5.0, -3.0, 8.0)}, {"force": (30.0, weight + 40.0, -20.0)}):
            check_stages(allocator, case, hover_request(case, weight, mask, **demand), settings, dt)


def random_request(rng: np.random.Generator, plant: o.Plant, weight: float) -> o.StageRequest:
    mask = int(rng.choice([0, 0, 1, 2, 4, 8]))
    base = hover_request(plant, weight, mask)
    actual = []
    for (thrust, _), t in zip(base.actual, plant.thrusters):
        b1, b2 = o.tangent_basis(t.axis)
        angle, turn = rng.uniform(0.0, t.cone), rng.uniform(0.0, 2.0 * math.pi)
        d = math.cos(angle) * t.axis + math.sin(angle) * (math.cos(turn) * b1 + math.sin(turn) * b2)
        actual.append((float(np.clip(thrust * rng.uniform(0.6, 1.4), 0.0, t.max_n)), d))
    return o.StageRequest(force_n=np.array([rng.normal(0, 60), weight * rng.uniform(0.7, 1.5), rng.normal(0, 60)]),
                          torque_nm=rng.normal(0.0, 25.0, 3), actual=actual, previous=actual, mask=mask)


def test_stages_match_slsqp_on_500_random_requests(allocator, plant, settings, spec, dt):
    rng = np.random.default_rng(SEED + 1)
    weight = plant.mass_kg * spec["gravity_m_s2"]
    for _ in range(RANDOM_CASES):
        check_stages(allocator, plant, random_request(rng, plant, weight), settings, dt)


def feasible_start(plant: o.Plant, request: o.StageRequest, settings, dt) -> o.StageRequest:
    """`request` with last tick's setpoints at the least the thrusters can be told: the oracle starts from a point it can use."""
    least = [o.least_force(t, a, settings["cone_facets"], dt) for t, a in zip(plant.thrusters, request.actual)]
    size = [float(np.linalg.norm(f)) for f in least]
    return replace(request, previous=[(n, f / n if n > 0.0 else np.asarray(a[1])) for n, f, a in zip(size, least, request.actual)])


def test_a_lift_limit_matches_slsqp_down_to_what_the_thrusters_can_reach(allocator, plant, settings, spec, dt):
    """Step 5 §11, touching down: 1500 to 2000 N being made and 0 to 980 N asked, or a hover asked for torque. Every stage
    keeps the limit, no problem is infeasible, and the native point is the oracle's."""
    rng, weight, held_up = np.random.default_rng(SEED + 9), plant.mass_kg * spec["gravity_m_s2"], 0
    for case in range(RANDOM_CASES // 2):
        base = random_request(rng, plant, weight)
        mask, total = int(rng.integers(0, 15)), sum(t.max_n for t in plant.thrusters)
        flare = case % 2 == 0
        made = rng.uniform(1500.0, 2000.0) / total if flare else weight / total
        actual = [(made * t.max_n, a[1]) for a, t in zip(base.actual, plant.thrusters)]
        asked = float(rng.uniform(0.0, 980.0)) if flare else weight
        request = replace(base, mask=mask, actual=actual, force_n=np.array([0.0, asked, 0.0]), lift_limit_n=asked)
        request = feasible_start(plant, request, settings, dt)
        check_stages(allocator, plant, request, settings, dt)
        limit = o.reachable_lift_limit(o.masked(plant, mask), request, settings, dt)
        lift = allocator.allocate(o.allocation_request(plant, request, dt)).force_n.y
        assert lift <= limit + 1e-3
        held_up += limit > asked
    assert held_up > RANDOM_CASES // 10   # the reachable floor was really needed


POINT_AGREES = 1e-3    # scaled (1 is T_max): the null space is held by the regularization alone, so it shows a wrong anchor
DECAY_TICKS = 60


def splayed(rng: np.random.Generator, plant: o.Plant, weight: float) -> list:
    """Hover setpoints, each direction leant up to a third of its cone: the wrench and the null space both move."""
    held = []
    for t in plant.thrusters:
        b1, b2 = o.tangent_basis(t.axis)
        angle, turn = rng.uniform(0.0, t.cone / 3.0), rng.uniform(0.0, 2.0 * math.pi)
        d = math.cos(angle) * t.axis + math.sin(angle) * (math.cos(turn) * b1 + math.sin(turn) * b2)
        held.append((weight * t.max_n / sum(q.max_n for q in plant.thrusters), d))
    return held


@pytest.mark.parametrize("lever", ["built", "point mass", "one line"])
@pytest.mark.parametrize("mask", range(16))
def test_null_space_decay_matches_svd(allocator, plant, settings, spec, dt, lever, mask):
    """step4_palm_push.md §2, every fault mask and the rank-deficient levers. The wrench the last setpoints make is
    asked again, so nothing but the anchor moves the answer: the native setpoints are the SVD's anchor, the null part
    of the thrust falls by exp(-dt / tau), masked slots give none, and a second allocator gives the same bits."""
    line = np.array([0.48, 0.6, 0.64])
    levers = {"built": [t.lever for t in plant.thrusters], "point mass": [np.zeros(3)] * 4,
              "one line": [line * k for k in (0.9, -0.4, 0.3, -1.1)]}[lever]
    case = replace(plant, thrusters=tuple(replace(t, lever=r) for t, r in zip(plant.thrusters, levers)))
    p, rng = o.masked(case, mask), np.random.default_rng(SEED + 6 + mask)
    held = splayed(rng, case, plant.mass_kg * spec["gravity_m_s2"] / 2.0)
    before = o.scaled_vars(p, held)
    force, torque = o.stage_wrench(p, before) if before.size else (np.zeros(3), np.zeros(3))
    request = o.StageRequest(force_n=force, torque_nm=torque, actual=held, previous=held, mask=mask)
    made = allocator.allocate(o.allocation_request(case, request, dt))
    points = o.setpoints_of(made)
    assert all(points[k][0] == 0.0 for k in range(4) if mask >> k & 1)
    with native.Allocator(settings, o.native_thrusters(plant), dt) as fresh, \
            native.Allocator(settings, o.native_thrusters(plant), dt) as again:
        runs = [bytes(a.allocate(o.allocation_request(case, request, dt)).setpoints) for a in (fresh, again)]
    assert runs[0] == runs[1]
    if before.size == 0:
        return
    anchor = o.null_space_anchor(p, before, settings, dt)
    now = o.scaled_vars(p, points)
    moved = np.linalg.norm(anchor - before)
    assert np.linalg.norm(now - anchor) <= POINT_AGREES * moved + 1e-8, (np.linalg.norm(now - anchor), moved)


def test_palm_push_decays_at_tau_over_many_ticks(allocator, plant, settings, spec, dt):
    """The palms pushed together in hover: over DECAY_TICKS ticks the null part follows exp(-t / tau), by SVD."""
    weight = plant.mass_kg * spec["gravity_m_s2"]
    held = splayed(np.random.default_rng(SEED + 7), plant, weight)
    start = o.scaled_vars(plant, held)
    force, torque = o.stage_wrench(plant, start)
    whole = {**settings, "null_space_decay_s": 1e-9}   # so far below a tick that the anchor is the wrench part alone
    rest = o.null_space_anchor(plant, start, whole, dt)
    for _ in range(DECAY_TICKS):
        request = o.StageRequest(force_n=force, torque_nm=torque, actual=held, previous=held)
        held = o.setpoints_of(allocator.allocate(o.allocation_request(plant, request, dt)))
    keep = math.exp(-DECAY_TICKS * dt / settings["null_space_decay_s"])
    left = np.linalg.norm(o.scaled_vars(plant, held) - rest) / np.linalg.norm(start - rest)
    assert left == pytest.approx(keep, rel=1e-2)


def test_inverted_from_zero_thrust_keeps_its_torque(allocator, plant, settings, spec, dt):
    """Decision 1: pitched 180 degrees with every thruster at zero, stage 1 can make only part of the torque in a tick.
    The relative pin keeps it through stages 2 and 3 (matched by the oracle), so the pitch torque grows tick on tick to
    what was asked instead of being traded for the vertical force inverted thrust destroys."""
    flip = np.array([1.0, -1.0, -1.0])
    inverted = replace(plant, thrusters=tuple(replace(t, lever=t.lever * flip, axis=t.axis * flip)
                                              for t in plant.thrusters))
    weight = plant.mass_kg * spec["gravity_m_s2"]
    held = [(0.0, t.axis) for t in inverted.thrusters]
    torques = []
    for _ in range(4):
        request = o.StageRequest(force_n=np.array([0.0, weight, 0.0]), torque_nm=np.array([34.0, 0.0, 0.0]),
                                 actual=held, previous=held, attitude=(0.0, 1.0, 0.0, 0.0))
        check_stages(allocator, inverted, request, settings, dt)
        result = allocator.allocate(o.allocation_request(inverted, request, dt))
        torques.append(result.torque_nm.x)
        held = o.setpoints_of(result)
    assert 0.0 < torques[0] < 0.5 * 34.0 and all(b > a for a, b in zip(torques, torques[1:]))
    assert abs(torques[-1] - 34.0) < settings["torque_tolerance_nm"]


def test_point_mass_hover_has_no_nan(allocator, plant, spec, dt):
    point = replace(plant, thrusters=tuple(replace(t, lever=np.zeros(3)) for t in plant.thrusters))
    weight = plant.mass_kg * spec["gravity_m_s2"]
    result = allocator.allocate(o.allocation_request(point, hover_request(point, weight, torque=(0.0, 0.0, 3.0)), dt))
    assert all(math.isfinite(s[0]) and np.all(np.isfinite(s[1])) for s in o.setpoints_of(result))
    assert result.force_n.y == pytest.approx(weight, abs=1.0)
    assert native.AllocationFlag.ALLOCATION_FLAG_TORQUE_UNATTAINED in native.flags(result.flags_mask)


@pytest.mark.parametrize("mask", [0, 1, 4, 5, 3, 7, 15])
def test_every_healthy_count_zeroes_masked_slots(allocator, plant, spec, dt, mask):
    weight = plant.mass_kg * spec["gravity_m_s2"]
    request = hover_request(plant, weight, mask) if mask != 15 else hover_request(plant, weight)
    request = replace(request, mask=mask)
    result = allocator.allocate(o.allocation_request(plant, request, dt))
    for i, (thrust, direction) in enumerate(o.setpoints_of(result)):
        if mask >> i & 1:
            assert thrust == 0.0 and np.allclose(direction, request.actual[i][1])
    if mask == 15:
        assert result.force_n.y == 0.0
        assert allocator.authority(o.authority_request(plant, RESERVE_NM, mask=mask)).vertical_authority_n == 0.0


def test_repeats_are_bit_identical(settings, plant, spec, dt):
    weight = plant.mass_kg * spec["gravity_m_s2"]
    rng = np.random.default_rng(SEED + 2)
    requests = [o.allocation_request(plant, random_request(rng, plant, weight), dt) for _ in range(50)]
    runs = []
    for _ in range(2):
        with native.Allocator(settings, o.native_thrusters(plant), dt) as a:
            runs.append([ctypes.string_at(ctypes.byref(a.allocate(r)), ctypes.sizeof(native.STRUCTS["AllocationResult"]))
                         for r in requests])
    assert runs[0] == runs[1]
