"""The bluff-body drag, the gust profiles, and the point the air pushes at (docs/specs/step4_mujoco_flight.md §7.2)."""
import math

import mujoco
import numpy as np
import pytest

from backend import skeleton
from backend.aerodynamics.environmental_effects.atmospheric_density import density_at_altitude
from backend.safety.allocator import SLOTS, setpoint, setpoints
from backend.sim3d.bluff_body import BluffBody
from backend.sim3d.frames import from_mujoco, to_mujoco
from backend.sim3d.model import build_model
from backend.sim3d.wind import Gust, still
from backend.sim3d.world import SuitWorld

AXES = {"front": (0.0, 0.0, 1.0), "side": (1.0, 0.0, 0.0), "top": (0.0, 1.0, 0.0)}
SEEN = {"front": [0, 1], "side": [2, 1], "top": [0, 2]}
TURNED = (math.cos(0.3), 0.6 * math.sin(0.3), 0.0, 0.8 * math.sin(0.3))


@pytest.fixture
def block(spec) -> dict:
    return spec["aerodynamics"]["bluff_body"]


@pytest.mark.parametrize("view", AXES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_flow_along_a_view_sees_that_views_area_and_centroid(block, view, sign):
    body, flow = BluffBody(block), sign * np.array(AXES[view])
    assert body.area_m2(flow) == pytest.approx(block["projected_area_m2"][view], rel=1e-15)
    np.testing.assert_allclose(body.centre_m(flow)[SEEN[view]], block["centre_of_pressure_m"][view], atol=1e-15)


def test_the_centre_moves_continuously_with_the_flow(block):
    body, front = BluffBody(block), np.array(AXES["front"])
    for other in ("side", "top"):
        nudged = front + 1e-9 * np.array(AXES[other])
        assert np.linalg.norm(body.centre_m(nudged / np.linalg.norm(nudged)) - body.centre_m(front)) < 1e-8


def test_drag_opposes_the_airspeed_at_its_size(block):
    air = np.array([0.0, 0.0, 10.0])
    drag = BluffBody(block).drag_n(air, air / 10.0, 1.225)
    np.testing.assert_allclose(drag, [0.0, 0.0, -0.5 * 1.225 * 100.0 * block["drag_coefficient"] * block["projected_area_m2"]["front"]])


@pytest.mark.parametrize("rise_s", [0.0, 1.0])
def test_a_gust_rises_holds_and_ends(rise_s):
    gust = Gust(np.array([10.0, 0.0, 0.0]), 2.0, rise_s, 5.0)
    speed = [gust(t)[0] for t in (1.999, 2.0 + rise_s, 4.5, 2.0 + rise_s + 5.0, gust.end_s + 0.001)]
    assert speed == pytest.approx([0.0, 10.0, 10.0, 10.0, 0.0], abs=1e-9)
    if rise_s:
        assert gust(2.5)[0] == pytest.approx(5.0) and gust(gust.end_s - 0.5)[0] == pytest.approx(5.0)


def locked(spec) -> SuitWorld:
    return SuitWorld(spec, build_model(spec, locked=True))


def test_the_points_speed_is_the_rigid_bodys(spec):
    """§7.2: on the locked model the centre of pressure moves at v_CoM + ω x (p_CoP - p_CoM), within 1e-12 m/s; and it
    is where the spec says, turned with the suit."""
    world, rates = locked(spec), np.array([0.7, -0.4, 1.1])
    world.reset_centre([1.0, 10.0, -2.0], [3.0, -1.0, 2.0], TURNED, rates)
    at, speed = world.point_velocity(world.bluff_body.middle_m)
    turn = np.column_stack([from_mujoco(world.data.xmat[world.body_id].reshape(3, 3) @ to_mujoco(e)) for e in np.eye(3)])
    arm = from_mujoco(at) - world.centre_of_mass()
    np.testing.assert_allclose(from_mujoco(speed), world.centre_velocity() + np.cross(turn @ rates, arm), atol=1e-12)
    joints = skeleton.joints(spec)
    soles = np.mean([joints[name] for name, _ in skeleton.ground_points(spec)], axis=0)   # 4 mm behind the origin
    np.testing.assert_allclose(from_mujoco(at), world.state().position_m + turn @ (world.bluff_body.middle_m - soles), atol=1e-12)


@pytest.mark.parametrize("lock", [True, False])
def test_the_push_turns_the_suit_about_its_centre_of_mass(spec, lock):
    """A side wind on a still suit: the wrench stepped is the one MuJoCo gives for that force at the centre of
    pressure, it turns the suit about its centre of mass, and its size is the bluff body's plus the wing model's."""
    world = locked(spec) if lock else SuitWorld(spec)
    world.reset([0.0, 10.0, 0.0])
    world.wind = lambda _t: np.array([10.0, 0.0, 0.0])
    force, centre = world._airflow()
    world._push(force, centre)
    applied, about = np.zeros(world.model.nv), world.data.subtree_com[world.body_id]
    mujoco.mj_applyFT(world.model, world.data, force, np.zeros(3), centre, world.body_id, applied)
    pushed = np.zeros(world.model.nv)
    x = world.data.xfrc_applied[world.body_id]
    mujoco.mj_applyFT(world.model, world.data, x[:3], x[3:], world.data.xipos[world.body_id], world.body_id, pushed)
    np.testing.assert_allclose(pushed, applied, atol=1e-10)
    side = spec["aerodynamics"]["bluff_body"]["projected_area_m2"]["side"]
    bluff = 0.5 * density_at_altitude(10.0) * 100.0 * side
    assert from_mujoco(force)[0] == pytest.approx(bluff, rel=0.15) and from_mujoco(force)[0] > bluff
    assert np.linalg.norm(np.cross(centre - about, force)) > 0.5


def test_a_flown_tick_turns_the_suit_as_the_wind_should(spec):
    """One real control tick, thrusters off: the rates gained are I⁻¹ (p_CoP - p_CoM) x F dt, so step_thrusters
    pushes at the centre of pressure and not at the centre of mass."""
    world = locked(spec)
    world.reset([0.0, 10.0, 0.0])
    world.wind = lambda _t: np.array([10.0, 0.0, 0.0])
    force, centre = world._airflow()
    torque = np.cross(from_mujoco(centre) - world.centre_of_mass(), from_mujoco(force))
    gained = np.linalg.solve(world.composite_inertia(), torque) * world.control_dt_s
    off = setpoints([setpoint(0.0, (0.0, 1.0, 0.0)) for _ in SLOTS])
    state = world.step_thrusters(off)
    assert np.linalg.norm(gained) > 1e-4
    np.testing.assert_allclose(state.angular_velocity_rps, gained, atol=0.01 * np.linalg.norm(gained))


def test_still_air_on_a_still_suit_pushes_nothing_and_reset_stills_it(spec):
    world = SuitWorld(spec)
    world.reset([0.0, 10.0, 0.0])
    assert np.all(world._airflow()[0] == 0.0)
    world.wind = Gust(np.ones(3), 0.0, 0.0, 1.0)
    world.reset([0.0, 10.0, 0.0])
    assert world.wind is still


def test_the_point_mass_path_feels_no_wind(spec):
    """step() is the point-mass model's twin (no attitude control): neither the wind nor the bluff body acts there."""
    ends = []
    for wind in (still, lambda _t: np.array([10.0, 0.0, 0.0])):
        world = SuitWorld(spec)
        world.reset([0.0, 50.0, 0.0], [3.0, 0.0, 0.0])
        world.wind = wind
        for _ in range(50):
            state = world.step([0.0, 900.0, 0.0])
        ends.append(state.as_array())
    assert np.array_equal(*ends)
