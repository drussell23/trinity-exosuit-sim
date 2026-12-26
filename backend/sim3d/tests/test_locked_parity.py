"""Step 4b's locked-joint parity gate (docs/specs/step4_mujoco_flight.md §5.2): MuJoCo with every hinge locked,
flown through its thruster actuators, against step 3's native reference plant (native/tests/reference_plant.*),
on the plant's own inputs as measured on the locked model. Every tolerance is config/flight_tests.yaml's.

The gate's model has its free root's frame at the rest CoM and runs MuJoCo's euler integrator (operator,
2026-12-24): those are the plant's scheme, so what is compared is the dynamics, the actuators and the levers."""
from __future__ import annotations

import math

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.allocator import SLOTS, setpoint, setpoints
from backend.sim3d.loop import LiveLoop, live_limiter
from backend.sim3d.model import INTEGRATORS, build_model
from backend.sim3d.parity import vehicle_params
from backend.sim3d.reference_plant import PlantBody, ReferencePlant, measure
from backend.sim3d.world import SuitWorld

GATE = load_flight_tests()["locked_parity"]
ALTITUDE_M = 50.0      # far from the floor: the plant has none


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """The rotation between two unit quaternions, well conditioned near zero."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    vector = a[0] * b[1:] - b[0] * a[1:] - np.cross(a[1:], b[1:])
    return 2.0 * math.atan2(float(np.linalg.norm(vector)), abs(float(a @ b)))


def _relative(have: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(have) - np.asarray(want))) / max(1.0, float(np.linalg.norm(want)))


def _locked_world(spec: dict, ideal: bool) -> SuitWorld:
    model = build_model(spec, locked=True)
    model.opt.integrator = INTEGRATORS[GATE["integrator"]]
    world = SuitWorld(spec, model, ideal_actuators=ideal, aerodynamics=False)
    world.reset_centre([0.0, ALTITUDE_M, 0.0], np.zeros(3), (1.0, 0.0, 0.0, 0.0), np.zeros(3))
    return world


def _pair(spec: dict, ideal: bool) -> tuple[SuitWorld, PlantBody]:
    """The locked world and a plant measured on it, upright and still."""
    world = _locked_world(spec, ideal)
    ground = world.state().position_m - world.centre_of_mass()
    return world, PlantBody(ReferencePlant(measure(world, ideal)), ground, world.control_dt_s)


def _in_cone(rng: np.random.Generator, axis: np.ndarray, half_angle: float) -> np.ndarray:
    across = _unit(np.cross(axis, rng.normal(size=3)))
    off = rng.uniform(0.0, GATE["one_tick"]["cone_use"] * half_angle)
    return math.cos(off) * axis + math.sin(off) * across


def _random_thrust(rng: np.random.Generator, thrusters) -> list[tuple[float, np.ndarray]]:
    """A thrust and an in-cone world direction per slot, from the thrusters as they stand."""
    out = []
    for name in SLOTS:
        t = getattr(thrusters, name)
        axis = np.array([t.neutral_axis.x, t.neutral_axis.y, t.neutral_axis.z])
        out.append((rng.uniform(0.0, t.max_thrust_n), _in_cone(rng, axis, t.cone_half_angle_rad)))
    return out


def _random_start(rng: np.random.Generator, world: SuitWorld, body: PlantBody) -> None:
    """Both at one random state, each thruster already making a random in-cone thrust."""
    centre = rng.normal(size=3) + [0.0, ALTITUDE_M, 0.0]
    velocity, attitude = rng.normal(size=3), _unit(rng.normal(size=4))
    rates = rng.normal(size=3) * GATE["one_tick"]["spin_rad_s"]
    world.reset_centre(centre, velocity, attitude, rates)
    made = [thrust * d for thrust, d in _random_thrust(rng, world.live_thrusters())]
    world.reset_centre(centre, velocity, attitude, rates, made)
    body.plant.reset(centre, velocity, attitude, rates, made)


def _tick_errors(world: SuitWorld, body: PlantBody) -> dict[str, float]:
    mine, plant = world.state(), body.state()
    return {"position": _relative(world.centre_of_mass(), body.centre_of_mass()),
            "velocity": _relative(world.centre_velocity(), body.centre_velocity()),
            "attitude": _angle(mine.attitude, plant.attitude),
            "rates": _relative(mine.angular_velocity_rps, plant.angular_velocity_rps)}


def _consistency(world: SuitWorld, body: PlantBody) -> dict[str, float]:
    """The same state read both ways: CoM (m), world inertia (relative), realized torque (N·m)."""
    j_plant = body.composite_inertia()
    return {"centre_of_mass_m": float(np.linalg.norm(world.centre_of_mass() - body.centre_of_mass())),
            "inertia_relative": float(np.linalg.norm(world.composite_inertia() - j_plant) / np.linalg.norm(j_plant)),
            "torque_n_m": float(np.linalg.norm(world.thrust_torque() - body.thrust_torque()))}


@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "lagged"])
def test_one_tick_matches_the_reference_plant(spec, ideal):
    """1000 random states and in-cone setpoints: one control tick of the locked MuJoCo model equals one of the
    native plant; the CoM, world inertia and realized torque agree every sampled tick; no cone clamp past
    rounding."""
    world, body = _pair(spec, ideal)
    rng = np.random.default_rng(int(GATE["seed"]))
    worst: dict[str, float] = {}
    for _ in range(int(GATE["one_tick"]["samples"])):
        _random_start(rng, world, body)
        before = _consistency(world, body)
        applied = setpoints([setpoint(t, d) for t, d in _random_thrust(rng, world.live_thrusters())])
        world.step_thrusters(applied)
        body.step_thrusters(applied)
        for key, value in {**_tick_errors(world, body), **before, **_consistency(world, body)}.items():
            worst[key] = max(worst.get(key, 0.0), value)
    print(f"one tick, {'ideal' if ideal else 'lagged'}: worst {worst}")
    for key in ("position", "velocity", "attitude", "rates"):
        assert worst[key] <= GATE["one_tick"]["relative"], (key, worst)
    for key in ("centre_of_mass_m", "inertia_relative", "torque_n_m"):
        assert worst[key] <= GATE[key], (key, worst)
    assert all(c < GATE["clamp_rad"] for c in world.thrusters.clamps), max(world.thrusters.clamps)


def _hold(state, mass_kg: float, gravity: float) -> np.ndarray:
    """PD on the soles' centre to (0, ALTITUDE_M, 0): the closed-loop test's brain."""
    p, v = state.position_m, state.velocity_mps
    up = gravity + (ALTITUDE_M - p[1]) - 2.0 * v[1]
    across = [float(np.clip(0.5 * (0.0 - p[i]) - 1.2 * v[i], -2.0, 2.0)) for i in (0, 2)]
    return np.array([across[0], up, across[1]]) * mass_kg


MANOEUVRES = {
    "hover": {"attitude": (1.0, 0.0, 0.0, 0.0), "heading_rad_s": 0.0, "palm_out_s": None},
    "bank_0.5_rad": {"attitude": (math.cos(0.25), 0.0, 0.0, math.sin(0.25)), "heading_rad_s": 0.0, "palm_out_s": None},
    "yaw_180": {"attitude": (1.0, 0.0, 0.0, 0.0), "heading_rad_s": 1.0, "palm_out_s": None},
    "palm_out": {"attitude": (1.0, 0.0, 0.0, 0.0), "heading_rad_s": 0.0, "palm_out_s": 1.0},
}


def _fly(loop: LiveLoop, plan: dict, vehicle: dict, tick: int) -> None:
    time_s = tick * loop.body.control_dt_s
    if plan["palm_out_s"] is not None and time_s >= plan["palm_out_s"]:
        loop.failed = frozenset({"palm_l"})
    heading = min(math.pi, plan["heading_rad_s"] * time_s)
    loop.tick(_hold(loop.body.state(), vehicle["mass_kg"], vehicle["gravity_m_s2"]), heading)


# F-4b-2 (docs/specs/step4_mujoco_flight.md §5.3): lagged hover and palm-out from exactly upright once parted by 2 cm, then
# (4c) 0.16 mm. Step 4f-0's slew window closed it: they agree to 1e-10 like the rest.
@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "lagged"])
@pytest.mark.parametrize("name", MANOEUVRES)
def test_scripted_manoeuvres_fly_like_the_reference_plant(spec, envelope, name, ideal):
    """5 s closed loop through the real LIVE limiter (one per body), from one start: the locked MuJoCo model
    and the plant stay within the manoeuvre bounds of each other on every tick."""
    plan, world, body = MANOEUVRES[name], *_pair(spec, ideal)
    world.reset_centre(world.centre_of_mass(), np.zeros(3), plan["attitude"], np.zeros(3))
    body.plant.reset(world.centre_of_mass(), np.zeros(3), plan["attitude"], np.zeros(3), [np.zeros(3)] * len(SLOTS))
    vehicle = vehicle_params(world.model)
    loops = [LiveLoop(b, live_limiter(b, envelope, vehicle)) for b in (world, body)]
    bound, worst = GATE["manoeuvre"], {"position_m": 0.0, "attitude_rad": 0.0, "rate_rad_s": 0.0}
    for tick in range(round(GATE["manoeuvre_s"] / world.control_dt_s)):
        for loop in loops:
            _fly(loop, plan, vehicle, tick)
        mine, plant = world.state(), body.state()
        worst = {"position_m": max(worst["position_m"], float(np.linalg.norm(world.centre_of_mass() - body.centre_of_mass()))),
                 "attitude_rad": max(worst["attitude_rad"], _angle(mine.attitude, plant.attitude)),
                 "rate_rad_s": max(worst["rate_rad_s"], float(np.linalg.norm(mine.angular_velocity_rps - plant.angular_velocity_rps)))}
    print(f"{name}, {'ideal' if ideal else 'lagged'}: worst {worst}")
    assert all(worst[k] <= bound[k] for k in bound), worst


def test_the_reference_plant_holds_itself_at_exactly_zero_attitude_error(spec, envelope):
    """F-4b-2's loop cause fixed (step 4c): two copies of the native plant 1e-14 apart, lagged hover from exactly
    upright, stay inside the manoeuvre bound of each other, as they do 0.005 rad of yaw off upright."""
    def gap(attitude) -> float:
        world, first = _pair(spec, ideal=False)
        second = PlantBody(ReferencePlant(measure(world, False)), first.ground_m, first.control_dt_s)
        centre, vehicle = world.centre_of_mass(), vehicle_params(world.model)
        for body, nudge in ((first, 0.0), (second, 1e-14)):
            body.plant.reset(centre + [nudge, 0.0, 0.0], np.zeros(3), attitude, np.zeros(3), [np.zeros(3)] * len(SLOTS))
        loops = [LiveLoop(b, live_limiter(b, envelope, vehicle)) for b in (first, second)]
        worst = 0.0
        for tick in range(round(GATE["manoeuvre_s"] / world.control_dt_s)):
            for loop in loops:
                _fly(loop, MANOEUVRES["hover"], vehicle, tick)
            worst = max(worst, float(np.linalg.norm(first.centre_of_mass() - second.centre_of_mass())))
        return worst
    assert gap((1.0, 0.0, 0.0, 0.0)) < GATE["manoeuvre"]["position_m"]
    assert gap((math.cos(0.0025), 0.0, 0.0, math.sin(0.0025))) < GATE["manoeuvre"]["position_m"]
