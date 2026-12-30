"""A Tick becomes Telemetry field for field: state, safety (with the limit bitmask), intent, clocks."""
from types import SimpleNamespace

import numpy as np

from backend.safety.allocator import setpoint, setpoints
from backend.safety.limiter import Barrier, Limit, Mode, SafetyStatus, Telemetry as Health, Verdict
from backend.sim3d.pilot import Goal, GoalKind
from backend.sim3d.world import BodyState
import dataclasses
import json

from backend.stream.codec import JSON, PROTO
from backend.stream.encode import MESSAGE, payload, telemetry_message
from backend.stream.hub import Frame
from backend.stream.messages import ServerMessage, enum_value

HEALTH = Health(battery_soc=0.8, max_temp_c=41.0)


def sample_frame():
    state = BodyState(1.25, np.array([1.0, 2.0, 3.0]), np.array([-0.5, 0.25, 4.0]), np.array([0.6, 0.0, 0.8, 0.0]),
                      np.array([0.1, -0.2, 0.3]), False, 1.0)
    applied = setpoints([setpoint(300.0 + i, (0.0, 1.0, 0.0)) for i in range(4)])
    status = SafetyStatus(np.array([10.0, 950.0, -5.0]), Verdict.VERDICT_LIMITED,
                          frozenset({Limit.LIMIT_SLEW, Limit.LIMIT_TILT}), 42, Mode.MODE_NOMINAL,
                          Barrier.BARRIER_FLOOR, 1.75, -0.125, 37.5, applied, np.array([1.5, -2.0, 0.25]), 4, 1796.0, 6.5, 12.25,
                          native=None)
    goal = Goal(GoalKind.WAYPOINT, 7, np.array([30.0, 12.0, -20.0]))
    return Frame(125, 1_250_000_000, SimpleNamespace(state=state, status=status), goal)


def test_every_field_is_carried():
    t = telemetry_message(sample_frame(), HEALTH).telemetry
    assert (t.frame, t.sim_time_ns, t.state.sim_time_s) == (125, 1_250_000_000, 1.25)
    assert [t.state.position_m.x, t.state.position_m.y, t.state.position_m.z] == [1.0, 2.0, 3.0]
    assert [t.state.velocity_mps.x, t.state.velocity_mps.y, t.state.velocity_mps.z] == [-0.5, 0.25, 4.0]
    assert [t.state.attitude.w, t.state.attitude.x, t.state.attitude.y, t.state.attitude.z] == [0.6, 0.0, 0.8, 0.0]
    assert [t.state.angular_velocity_rps.x, t.state.angular_velocity_rps.y, t.state.angular_velocity_rps.z] == [0.1, -0.2, 0.3]
    assert (t.state.on_ground, t.state.battery_soc, t.state.max_temp_c) == (False, 0.8, 41.0)
    assert [t.safety.thrust_n.x, t.safety.thrust_n.y, t.safety.thrust_n.z] == [10.0, 950.0, -5.0]
    assert t.safety.verdict == enum_value("Verdict", "VERDICT_LIMITED")
    assert t.safety.mode == enum_value("Mode", "MODE_NOMINAL") and t.safety.command_sequence == 42
    assert t.safety.limits_hit_mask == (1 << enum_value("Limit", "LIMIT_SLEW")) | (1 << enum_value("Limit", "LIMIT_TILT"))
    assert t.safety.braking_toward == enum_value("Barrier", "BARRIER_FLOOR")
    assert (t.safety.stopping_altitude_m, t.safety.braking_margin_m, t.safety.clamped_thrust_delta_n) == (1.75, -0.125, 37.5)
    assert [t.safety.applied.boot_l.thrust_n, t.safety.applied.palm_r.thrust_n] == [300.0, 303.0]
    assert t.safety.applied.palm_l.direction.y == 1.0
    assert [t.safety.torque_nm.x, t.safety.torque_nm.y, t.safety.torque_nm.z] == [1.5, -2.0, 0.25]
    assert (t.safety.thruster_fault_mask, t.safety.vertical_authority_n) == (4, 1796.0)
    assert (t.safety.authority_deadband_used_nm, t.safety.thruster_residual_n) == (6.5, 12.25)
    assert t.intent.sequence == 7 and t.intent.kind == enum_value("IntentKind", "INTENT_KIND_WAYPOINT")
    assert [t.intent.target_m.x, t.intent.target_m.y, t.intent.target_m.z] == [30.0, 12.0, -20.0]


def test_a_goal_without_a_target_sends_none():
    frame = sample_frame()
    frame.goal = Goal(GoalKind.ABORT, 9, None)
    t = telemetry_message(frame, HEALTH).telemetry
    assert not t.intent.HasField("target_m") and t.intent.kind == enum_value("IntentKind", "INTENT_KIND_ABORT")


def test_each_codec_carries_the_same_message_built_once():
    frame = sample_frame()
    binary, text = payload(frame, PROTO, HEALTH), payload(frame, JSON, HEALTH)
    assert ServerMessage.FromString(binary) == JSON.decode(text, ServerMessage) == telemetry_message(frame, HEALTH)
    assert frame.encoded(MESSAGE, lambda _: None) is not None          # built once, kept for the next codec
    assert payload(frame, PROTO, HEALTH) is binary and payload(frame, JSON, HEALTH) is text


def test_json_is_the_canonical_mapping_with_every_field_and_enum_names():
    frame = sample_frame()
    frame.tick.status = dataclasses.replace(frame.tick.status, braking_margin_m=0.0)   # a default: still printed
    t = json.loads(payload(frame, JSON, HEALTH))["telemetry"]
    assert t["safety"]["verdict"] == "VERDICT_LIMITED" and t["safety"]["brakingToward"] == "BARRIER_FLOOR"
    assert t["safety"]["brakingMarginM"] == 0 and t["state"]["onGround"] is False
    assert t["frame"] == 125 and t["simTimeNs"] == 1_250_000_000      # 64-bit counts as numbers while exact
