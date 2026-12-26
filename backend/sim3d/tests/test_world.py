"""The headless world: it agrees with the point-mass model where both apply, and needs no window."""
import copy
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from backend.aerodynamics.simulations.run_simulation import DEFAULT_CONFIG, SuitSimulation
from backend.safety.limiter import Limit
from backend.sim3d.loop import ClosedLoop, arm, fly
from backend.sim3d.model import build_model
from backend.sim3d.world import SuitWorld

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_free_fall_matches_the_point_mass_model(spec, world):
    """Same aerodynamics, gravity and mass; the only difference allowed is MuJoCo's integrator."""
    sim = SuitSimulation(config=copy.deepcopy(DEFAULT_CONFIG))
    seconds, start = 2.0, np.array([0.0, 30.0, 0.0, 3.0, 0.0, 0.0])
    world.reset(start[:3], start[3:])
    for _ in range(round(seconds / world.control_dt_s)):
        state = world.step([0.0, 0.0, 0.0])
    point = start
    for _ in range(round(seconds / sim.dt)):
        point = sim.flight_dynamics.step(point, {"thrust": 0.0, "alpha": 0.0}, sim.dt)
    # Semi-implicit Euler at step h falls ahead of the exact path by g h t / 2.
    lead = spec["gravity_m_s2"] * world.model.opt.timestep * seconds / 2.0
    assert np.allclose(state.velocity_mps, point[3:], atol=1e-3)
    assert np.allclose(state.position_m, point[:3], atol=1.05 * lead)


def test_hover_thrust_holds_the_suit_still(spec, world):
    """Weight-matching thrust through the centre of mass holds that centre exactly. The limbs hang on their
    servos, so the soles sag by the servos' give under their own weight (millimetres) and settle."""
    world.reset([0.0, 10.0, 0.0])
    centre = world.data.subtree_com[world.body_id].copy()
    for _ in range(500):
        state = world.step([0.0, spec["mass_kg"] * spec["gravity_m_s2"], 0.0])
    assert np.allclose(world.data.subtree_com[world.body_id], centre, atol=1e-9) and not state.on_ground
    assert np.linalg.norm(state.position_m - [0.0, 10.0, 0.0]) < 0.01 and np.linalg.norm(state.velocity_mps) < 1e-4


def test_an_attitude_round_trips_through_the_world(world):
    tilted = np.array([np.cos(0.1), 0.0, 0.0, np.sin(0.1)])  # 0.2 rad about this repo's z
    assert np.allclose(world.reset([0.0, 5.0, 0.0], attitude=tilted).attitude, tilted)


def test_each_tick_reports_how_far_the_limiter_moved_the_brain(world, envelope):
    world.reset([0.0, 10.0, 0.0])
    ticks = fly(ClosedLoop(world, arm(world, envelope)), lambda *_: np.array([0.0, 5000.0, 0.0]), 1.0)
    assert ticks[-1].status.thrust_n[1] == pytest.approx(envelope["max_thrust_n"])
    assert ticks[-1].clamped_n == pytest.approx(5000.0 - envelope["max_thrust_n"])
    assert Limit.LIMIT_MAX_THRUST in ticks[-1].status.limits


def test_the_closed_loop_runs_without_a_window():
    code = ("import sys, numpy as np\n"
            "from backend.suit_spec import load_suit_spec\n"
            "from backend.safety.envelope import load_envelope\n"
            "from backend.sim3d.world import SuitWorld\n"
            "from backend.sim3d.loop import ClosedLoop, arm, fly\n"
            "w = SuitWorld(load_suit_spec()); w.reset([0, 5, 0])\n"
            "fly(ClosedLoop(w, arm(w, load_envelope())), lambda *_: None, 0.5)\n"
            "assert 'mujoco.viewer' not in sys.modules, 'the headless loop imported the viewer'\n")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            env={"PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("height", [0.05 + 0.0137 * k for k in range(12)])  # floor crossed at varied points in a tick
def test_on_ground_describes_the_position_just_reached(spec, world, height):
    """Contact and position must come from the same instant, or touchdown is reported a step late."""
    world.reset([0.0, height, 0.0])
    for _ in range(40):
        state = world.step([0.0, 0.0, 0.0])
        sole_in_floor = state.position_m[1] < spec["ground"]["altitude_m"]
        assert state.on_ground == sole_in_floor, f"on_ground {state.on_ground} at altitude {state.position_m[1]:.6f}"


def test_with_no_thrust_it_stands_on_its_boots(world):
    """The servos hold the stack of segments up against its weight (skeleton.servo); it settles and stays."""
    world.reset([0.0, 0.0005, 0.0])
    for _ in range(3000):                                   # 30 s
        state = world.step([0.0, 0.0, 0.0])
    tilt = 2.0 * np.arcsin(min(1.0, np.linalg.norm(state.attitude[1:])))
    assert state.on_ground and tilt < np.radians(0.5) and np.linalg.norm(state.velocity_mps) < 1e-3


def _quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _about(axis, angle):
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * np.asarray(axis, float)])


def test_reported_rates_are_body_frame_when_pitched_and_rolled(world):
    """Step 3 lock 5: the limiter reads angular_velocity_rps as body rates. Pitched and rolled, the rate world.state()
    reports is the body-frame one the attitude itself moves by (q1 = q0 exp(w h / 2)), not the world-frame one."""
    from backend.sim3d.frames import quaternion_from_mujoco, to_mujoco
    attitude = _quat_multiply(_about([1.0, 0.0, 0.0], 0.5), _about([0.0, 0.0, 1.0], 0.4))
    world.reset([0.0, 50.0, 0.0], attitude=attitude)
    body_rates = np.array([0.3, -0.2, 0.5])
    world.data.qvel[3:6] = to_mujoco(body_rates)
    before = world.state()
    h = world.model.opt.timestep
    mujoco.mj_step(world.model, world.data)
    after = quaternion_from_mujoco(world.data.qpos[3:7])
    q0 = np.asarray(before.attitude, float)
    step = _quat_multiply(q0 * np.array([1.0, -1.0, -1.0, -1.0]), after)
    moved = 2.0 * step[1:] / h
    assert np.allclose(before.angular_velocity_rps, body_rates, atol=1e-12)
    assert np.allclose(moved, before.angular_velocity_rps, atol=0.02)
    rotate = lambda q, v: _quat_multiply(_quat_multiply(q, np.concatenate([[0.0], v])), q * [1, -1, -1, -1])[1:]
    assert np.linalg.norm(rotate(q0, body_rates) - moved) > 0.1  # read as world rates it would not match


def test_floor_gap_is_mujocos_own_distance(world):
    """The closed-form gap (capsule and box lowest points along the floor normal) is MuJoCo's geom distance, tilted
    and pressed in alike; upright, it is the ground point's height (the soles are the lowest geoms)."""
    rng = np.random.default_rng(7)
    for i in range(60):
        q = rng.normal(size=4) if i % 2 else np.array([1.0, *(0.05 * rng.normal(size=3))])
        state = world.reset([0.0, rng.uniform(-0.01, 1.0), 0.0], attitude=q / np.linalg.norm(q))
        frame = np.zeros(6)
        mujocos = min(mujoco.mj_geomDistance(world.model, world.data, g, world._floor, 1e3, frame)
                      for g in world._colliders)
        assert abs(state.floor_gap_m - mujocos) < 1e-12
    assert abs(world.reset([0.0, 0.3, 0.0]).floor_gap_m - 0.3) < 1e-12


def test_a_collider_with_no_closed_form_gap_is_refused(spec):
    model = build_model(spec)
    model.geom_type[[g for g in range(model.ngeom) if model.geom_contype[g] == 1][0]] = mujoco.mjtGeom.mjGEOM_SPHERE
    with pytest.raises(ValueError, match="capsules or boxes"):
        SuitWorld(spec, model)
