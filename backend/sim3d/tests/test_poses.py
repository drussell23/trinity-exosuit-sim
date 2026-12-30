"""pilot.poses (docs/specs/step4_mujoco_flight.md §6.2): the shipped movements fit the skeleton, start gently, and a
bad one is refused before anything flies."""
import copy
import math

import pytest
import yaml

from backend.sim3d.poses import PoseError, joint_limits, schedule
from backend.sim3d.world import SuitWorld
from backend.stream.config import CONFIG_PATH, POSES, StreamConfigError, load_stream_config, validate_stream_config

SHIPPED = load_stream_config()["pilot"]["poses"]
TUCK, SWING = SHIPPED["legs_tucked"], SHIPPED["arm_swing_opposed"]


@pytest.mark.parametrize("name", POSES)
def test_a_shipped_pose_starts_at_rest_gently_and_stays_inside_the_limits(name, spec):
    at, limits = schedule(SHIPPED[name], spec), joint_limits(spec)
    assert set(at(0.0).values()) == {(0.0, 0.0, 0.0)} == set(at(-1.0).values())
    times = [k * 0.01 for k in range(1000)]
    assert all(limits[j][0] <= v.angle_rad <= limits[j][1] for t in times for j, v in at(t).items())


@pytest.mark.parametrize("name", POSES)
def test_rate_and_acceleration_are_the_angles_own_derivatives(name, spec):
    at, h, ramp = schedule(SHIPPED[name], spec), 1e-5, SHIPPED[name]["ramp_in_s"]
    for t in (0.3, 1.1, ramp - 0.2, ramp, ramp + 0.7):
        before, now, after = at(t - h), at(t), at(t + h)
        for joint, planned in now.items():
            assert planned.rate_rad_s == pytest.approx((after[joint][0] - before[joint][0]) / (2.0 * h), abs=1e-7)
            assert planned.acceleration_rad_s2 == pytest.approx((after[joint][1] - before[joint][1]) / (2.0 * h), abs=1e-4)


def _angles(planned):
    return {joint: p.angle_rad for joint, p in planned.items()}


def test_a_tuck_holds_its_target_and_a_swing_reaches_both_ways(spec):
    assert _angles(schedule(TUCK, spec)(TUCK["ramp_in_s"] + 5.0)) == pytest.approx(dict(zip(TUCK["joints"], TUCK["target_rad"])))
    quarter = 1.0 / (4.0 * SWING["frequency_hz"])
    at, whole = schedule(SWING, spec), math.ceil(SWING["ramp_in_s"] * SWING["frequency_hz"]) / SWING["frequency_hz"]
    for time_s, sign in ((whole + quarter, 1.0), (whole + 3.0 * quarter, -1.0)):
        assert _angles(at(time_s)) == pytest.approx({j: sign * v for j, v in zip(SWING["joints"], SWING["target_rad"])})


@pytest.mark.parametrize("change, reason", [
    ({"joints": ["tail_x", "shin_l_x"], "target_rad": [0.1, 0.1]}, "not a hinge"),
    ({"joints": ["shin_l_x"], "target_rad": [2.3]}, "outside its limits"),
    ({"joints": ["shin_l_x"], "target_rad": [0.1], "frequency_hz": 0.5}, "outside its limits"),   # a knee bends one way
    ({"joints": ["shin_l_x"], "target_rad": [math.nan]}, "outside its limits"),
    ({"joints": ["boot_l_x", "boot_r_x"], "target_rad": [0.1, 0.1]}, "held by the suit itself"),
    ({"joints": ["shin_l_x", "shin_l_x"], "target_rad": [0.1, 0.1]}, "listed once"),
    ({"joints": ["shin_l_x", "shin_r_x"], "target_rad": [0.1]}, "one target"),
])
def test_a_pose_the_skeleton_cannot_make_is_refused(spec, change, reason):
    with pytest.raises(PoseError, match=reason):
        schedule({**TUCK, **change}, spec)


@pytest.mark.parametrize("key, value", [
    ("ramp_in_s", 0.0), ("ramp_in_s", -1.0), ("ramp_in_s", math.nan), ("ramp_in_s", math.inf), ("frequency_hz", 0.0),
    ("frequency_hz", math.nan), ("target_rad", [math.nan, 0.2]), ("target_rad", [math.inf, 0.2]), ("joints", []),
    ("speed", 1.0)])
def test_the_config_refuses_a_non_finite_target_or_a_bad_duration(key, value):
    raw = copy.deepcopy(yaml.safe_load(CONFIG_PATH.read_text()))
    raw["pilot"]["poses"]["arm_swing"][key] = value
    with pytest.raises(StreamConfigError, match=r"pilot\.poses\.arm_swing"):
        validate_stream_config(raw)


def test_a_reset_clears_the_last_flights_pose_and_thrust(spec):
    world = SuitWorld(spec)
    world.reset([0.0, 10.0, 0.0])
    world.thrusters.thrust[:] = 200.0
    world.pose({"shin_l_x": 0.4})
    world.reset([0.0, 10.0, 0.0])
    fresh = SuitWorld(spec)
    fresh.reset([0.0, 10.0, 0.0])
    idle = fresh.live_thrusters().boot_l.measured_thrust_n
    now = world.live_thrusters().boot_l.measured_thrust_n
    assert (now.x, now.y, now.z) == (idle.x, idle.y, idle.z) == (0.0, 0.0, 0.0) and not world._pose.any()
