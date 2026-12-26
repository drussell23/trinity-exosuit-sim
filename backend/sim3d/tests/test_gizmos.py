"""Viewer gizmos: halo, arrows and tint show the limiter's work, and drawing them never changes a flight."""
import dataclasses

import mujoco
import numpy as np
import pytest

from backend.safety.abi import Barrier, Verdict
from backend.sim3d.frames import to_mujoco
from backend.sim3d.gizmos import Gizmos
from backend.sim3d.loop import ClosedLoop, arm, fly
from backend.sim3d.model import build_model
from backend.sim3d.visuals import VisualPart
from backend.sim3d.world import SuitWorld
from backend.visual_profile import load_visual_profile

BOX = "o part\n" + "".join(f"v {x} {y} {z}\n" for x in (-0.2, 0.2) for y in (-0.1, 0.1) for z in (0.0, 1.7)) + \
    "".join(f"f {a} {b} {c}\nf {a} {c} {d}\n" for a, b, c, d in
            [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)])


@pytest.fixture
def settings():
    return load_visual_profile()["viewer"]


@pytest.fixture
def drawn_world(spec, tmp_path):
    """A world drawing one dark part and one glowing part."""
    (tmp_path / "box.obj").write_text(BOX)
    parts = [VisualPart("torso", material, tmp_path / "box.obj", (0.1, 0.1, 0.1, 1.0), glow, 0.5, 0.5)
             for material, glow in (("armor", 0.0), ("seam", 1.0))]
    return SuitWorld(spec, build_model(spec, parts))


def _tick(world, envelope, thrust_up_n):
    """The first tick on which the limiter applies thrust (it slews up from zero), or the last of 2 s."""
    world.reset([0.0, 0.0, 0.0])
    loop = ClosedLoop(world, arm(world, envelope))
    brain = lambda *_: None if thrust_up_n is None else np.array([0.0, thrust_up_n, 0.0])  # noqa: E731
    for _ in range(round(2.0 / world.control_dt_s)):
        tick = fly(loop, brain, world.control_dt_s)[-1]
        if np.linalg.norm(tick.status.thrust_n) > 0.0:
            break
    return tick


def test_arrows_show_requested_and_applied_thrust_to_scale(world, envelope, settings):
    tick = _tick(world, envelope, 1.5 * world.spec["mass_kg"] * world.spec["gravity_m_s2"])
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    Gizmos(settings, world.model, shown={"braking_halo": False}).draw(scene, world, tick)
    assert scene.ngeom == 2
    weight = world.spec["mass_kg"] * world.spec["gravity_m_s2"]
    for geom, force in zip(scene.geoms[:2], (tick.requested_n, tick.status.thrust_n)):
        assert geom.type == mujoco.mjtGeom.mjGEOM_ARROW
        assert geom.size[2] == pytest.approx(np.linalg.norm(force) / weight * settings["thrust_arrows"]["metres_per_weight"])
        tip = geom.pos + geom.mat.reshape(3, 3)[:, 2] * geom.size[2]
        assert np.allclose((tip - geom.pos) / geom.size[2], to_mujoco(force) / np.linalg.norm(force), atol=1e-5)
    assert np.allclose(scene.geoms[1].rgba, settings["thrust_arrows"]["applied_color"])


def test_a_silent_brain_shows_only_what_the_limiter_applied(world, envelope, settings):
    tick = _tick(world, envelope, None)
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    Gizmos(settings, world.model, shown={"braking_halo": False}).draw(scene, world, tick)
    assert scene.ngeom == (1 if np.linalg.norm(tick.status.thrust_n) > 0 else 0)


def test_the_key_toggles_the_arrows_and_a_full_scene_is_never_overrun(world, envelope, settings):
    tick = _tick(world, envelope, world.spec["mass_kg"] * world.spec["gravity_m_s2"])
    gizmos = Gizmos(settings, world.model, shown={"braking_halo": False})
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    gizmos.key(ord(settings["keys"]["thrust"]))
    gizmos.draw(scene, world, tick)
    assert scene.ngeom == 0
    gizmos.key(ord(settings["keys"]["thrust"]))
    gizmos.key(ord("Z") if settings["keys"]["thrust"] != "Z" else ord("Y"))  # any other key changes nothing
    gizmos.draw(scene, world, tick)
    assert scene.ngeom == 2
    small = mujoco.MjvScene(world.model, maxgeom=1)
    gizmos.draw(small, world, tick)
    assert small.ngeom == 1


def test_the_seams_take_the_verdicts_colour_and_get_their_own_back(drawn_world, envelope, settings):
    tick = _tick(drawn_world, envelope, drawn_world.spec["mass_kg"] * drawn_world.spec["gravity_m_s2"])
    model = drawn_world.model
    glow = [m for m in range(model.nmat) if model.mat_emission[m] > 0]
    dark = [m for m in range(model.nmat) if model.mat_emission[m] == 0]
    before = model.mat_rgba.copy()
    gizmos = Gizmos(settings, model)
    gizmos.tint(tick)
    assert glow and all(np.allclose(model.mat_rgba[m], settings["verdict_tint"][tick.status.verdict.name]) for m in glow)
    assert all(np.array_equal(model.mat_rgba[m], before[m]) for m in dark)
    gizmos.key(ord(settings["keys"]["verdict_tint"]))
    gizmos.tint(tick)
    assert np.array_equal(model.mat_rgba, before)


def _halo_tick(world, envelope, margin_m=None):
    """A tick in flight (sinking toward the floor), with the limiter's margin replaced when given."""
    world.reset([0.0, 20.0, 0.0])
    loop = ClosedLoop(world, arm(world, envelope))
    tick = fly(loop, lambda *_: np.zeros(3), 0.5)[-1]
    if margin_m is None:
        return tick
    return dataclasses.replace(tick, status=dataclasses.replace(tick.status, braking_margin_m=margin_m))


def _halo_only(settings, model):
    return Gizmos(settings, model, shown={"thrust": False})


def test_the_halo_sits_at_the_limiters_stopping_altitude_under_the_suit(world, envelope, settings):
    tick = _halo_tick(world, envelope)
    assert tick.status.braking_toward == Barrier.BARRIER_FLOOR
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    _halo_only(settings, world.model).draw(scene, world, tick)
    assert scene.ngeom == 1
    halo = scene.geoms[0]
    assert halo.type == mujoco.mjtGeom.mjGEOM_CYLINDER
    resting = tick.status.stopping_altitude_m + 0.5 * settings["braking_halo"]["thickness_m"]  # its underside at the stop
    expected = to_mujoco([tick.state.position_m[0], resting, tick.state.position_m[2]])
    assert tick.status.braking_margin_m >= 0 and np.allclose(halo.pos, expected)
    assert halo.size[:2] == pytest.approx([settings["braking_halo"]["radius_m"]] * 2)  # a disc this wide...
    assert halo.size[2] == pytest.approx(0.5 * settings["braking_halo"]["thickness_m"])  # ...and this thin


@pytest.mark.parametrize("share", [1.0, 0.5, 0.0])
def test_the_halo_turns_from_safe_to_alert_as_the_margin_closes(world, envelope, settings, share):
    halo = settings["braking_halo"]
    for margin in ((halo["warn_margin_m"] * share,) if share else (0.0, -3.0)):
        scene = mujoco.MjvScene(world.model, maxgeom=8)
        _halo_only(settings, world.model).draw(scene, world, _halo_tick(world, envelope, margin))
        expected = np.multiply(halo["safe_color"], share) + np.multiply(halo["alert_color"], 1.0 - share)
        assert np.allclose(scene.geoms[0].rgba, expected, atol=1e-6)


@pytest.mark.parametrize("toward, sign", [(Barrier.BARRIER_FLOOR, 1.0), (Barrier.BARRIER_CEILING, -1.0)])
def test_a_stop_past_the_boundary_draws_on_the_boundary_never_behind_it(world, envelope, settings, toward, sign):
    """Past the floor the disc would be hidden under it, exactly when it matters: it rests on the boundary instead."""
    tick = _halo_tick(world, envelope)
    boundary, overshoot = 7.0, 2.5
    stop = boundary - sign * overshoot  # beyond the boundary, on the far side from the suit
    status = dataclasses.replace(tick.status, braking_toward=toward, stopping_altitude_m=stop,
                                 braking_margin_m=-overshoot)
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    _halo_only(settings, world.model).draw(scene, world, dataclasses.replace(tick, status=status))
    half = 0.5 * settings["braking_halo"]["thickness_m"]
    assert scene.geoms[0].pos[2] == pytest.approx(boundary + sign * half)
    assert np.allclose(scene.geoms[0].rgba, settings["braking_halo"]["alert_color"])


def test_no_horizon_draws_no_halo_and_the_key_hides_it(world, envelope, settings):
    tick = _halo_tick(world, envelope)
    gizmos, scene = _halo_only(settings, world.model), mujoco.MjvScene(world.model, maxgeom=8)
    none = dataclasses.replace(tick, status=dataclasses.replace(tick.status, braking_toward=Barrier.BARRIER_UNSPECIFIED))
    gizmos.draw(scene, world, none)
    assert scene.ngeom == 0
    gizmos.key(ord(settings["keys"]["braking_halo"]))
    gizmos.draw(scene, world, tick)
    assert scene.ngeom == 0


def test_every_verdict_has_a_tint(settings):
    assert set(settings["verdict_tint"]) == {verdict.name for verdict in Verdict}


def _landing(world, envelope, gizmos=None):
    world.reset([0.0, 3.0, 0.0])
    loop, states = ClosedLoop(world, arm(world, envelope)), []
    scene = mujoco.MjvScene(world.model, maxgeom=8)
    for _ in range(round(3.0 / world.control_dt_s)):
        tick = fly(loop, lambda *_: np.zeros(3), world.control_dt_s)[-1]
        if gizmos is not None:
            gizmos.tint(tick)
            gizmos.draw(scene, world, tick)
        states.append(np.concatenate([tick.state.as_array(), tick.state.attitude, tick.status.thrust_n]))
    return np.array(states)


def test_drawing_gizmos_every_tick_never_changes_the_flight(spec, envelope, settings, drawn_world):
    plain = _landing(SuitWorld(spec, drawn_world.model), envelope)
    watched_world = SuitWorld(spec, drawn_world.model)
    watched = _landing(watched_world, envelope, Gizmos(settings, watched_world.model))
    assert np.array_equal(plain, watched)


def _rest(spec, point):
    """A rest-pose point in the world after reset([0, 0, 0]): reset puts the soles' midpoint at the origin."""
    from backend import skeleton
    joints = skeleton.joints(spec)
    names = {skeleton.mirrored(j) for j in spec["skeleton"]["ground_points"]} | set(spec["skeleton"]["ground_points"])
    soles = np.mean([joints[j] for j in sorted(names)], axis=0)
    return to_mujoco(np.array(point, float) - soles)


@pytest.fixture
def harness(spec):
    from backend.electrical.layout import wiring_layout
    from backend.electrical.spec import load_electrical
    return wiring_layout(load_electrical(spec), spec)


def test_the_wiring_is_hidden_until_its_key_and_then_rides_the_rest_pose(world, envelope, settings, harness):
    tick = _tick(world, envelope, None)
    world.reset([0.0, 0.0, 0.0])                                  # rest pose, soles' centre at the origin
    off = {"braking_halo": False, "thrust": False}
    gizmos = Gizmos(settings, world.model, shown=off, wiring=harness)
    scene = mujoco.MjvScene(world.model, maxgeom=1000)
    gizmos.draw(scene, world, tick)
    assert scene.ngeom == 0                                         # hidden at start
    gizmos.key(ord(settings["keys"]["wiring"]))
    gizmos.draw(scene, world, tick)
    runs = sum(len(c["points"]) - 1 for c in harness["cables"])
    assert scene.ngeom == len(harness["parts"]) + runs
    for geom, part in zip(scene.geoms[:len(harness["parts"])], harness["parts"]):
        assert geom.type == mujoco.mjtGeom.mjGEOM_BOX
        assert np.allclose(geom.pos, _rest(world.spec, part["at"]), atol=1e-6)
        assert np.allclose(geom.rgba, settings["wiring"]["part_color"][part["kind"]])
    first = harness["cables"][0]
    start, end = _rest(world.spec, first["points"][0][1]), _rest(world.spec, first["points"][1][1])
    assert np.allclose(scene.geoms[len(harness["parts"])].pos, (start + end) / 2.0, atol=1e-6)


def test_the_wiring_moves_with_its_segment(world, envelope, settings, harness):
    tick = _tick(world, envelope, None)
    world.reset([0.0, 0.0, 0.0])
    knee = world.model.joint("shin_l_x").qposadr[0]            # the knee: the shin's hinge
    world.data.qpos[knee] = 1.0
    mujoco.mj_forward(world.model, world.data)
    gizmos = Gizmos(settings, world.model, shown={"braking_halo": False, "thrust": False, "wiring": True}, wiring=harness)
    scene = mujoco.MjvScene(world.model, maxgeom=1000)
    gizmos.draw(scene, world, tick)
    index = next(i for i, p in enumerate(harness["parts"]) if p["name"] == "node_boot_l")
    assert not np.allclose(scene.geoms[index].pos, _rest(world.spec, harness["parts"][index]["at"]), atol=1e-3)
    pack = next(i for i, p in enumerate(harness["parts"]) if p["name"] == "main_pack")
    assert np.allclose(scene.geoms[pack].pos, _rest(world.spec, harness["parts"][pack]["at"]), atol=1e-6)


def test_drawing_the_wiring_every_tick_never_changes_the_flight(spec, envelope, settings, drawn_world, harness):
    plain = _landing(SuitWorld(spec, drawn_world.model), envelope)
    watched_world = SuitWorld(spec, drawn_world.model)
    shown = Gizmos(settings, watched_world.model, shown={"wiring": True}, wiring=harness)
    assert np.array_equal(plain, _landing(watched_world, envelope, shown))
