"""
encode.py -- a simulation frame as suit.proto Telemetry. The one place a Tick becomes wire bytes.
"""
from __future__ import annotations

from typing import Any, Sequence

from .codec import Codec, Payload
from .hub import Frame
from .messages import ServerMessage, enum_value


def _vector(target: Any, values: Sequence[float]) -> None:
    target.x, target.y, target.z = (float(v) for v in values)


def _state(target: Any, state: Any, health: Any) -> None:
    target.sim_time_s = float(state.time_s)
    _vector(target.position_m, state.position_m)
    _vector(target.velocity_mps, state.velocity_mps)
    target.on_ground = bool(state.on_ground)
    target.attitude.w, target.attitude.x, target.attitude.y, target.attitude.z = (float(q) for q in state.attitude)
    _vector(target.angular_velocity_rps, state.angular_velocity_rps)
    target.battery_soc, target.max_temp_c = float(health.battery_soc), float(health.max_temp_c)


def _safety(target: Any, status: Any) -> None:
    _vector(target.thrust_n, status.thrust_n)
    target.verdict = int(status.verdict)
    target.limits_hit_mask = sum(1 << int(limit) for limit in status.limits)
    target.command_sequence = status.command_sequence
    target.mode = int(status.mode)
    target.braking_toward = int(status.braking_toward)
    target.stopping_altitude_m = status.stopping_altitude_m
    target.braking_margin_m = status.braking_margin_m
    target.clamped_thrust_delta_n = status.clamped_thrust_delta_n
    for slot, _ in type(status.applied)._fields_:  # step 3: each thruster's setpoint, as the limiter applied it
        told = getattr(status.applied, slot)
        getattr(target.applied, slot).thrust_n = float(told.thrust_n)
        _vector(getattr(target.applied, slot).direction, (told.direction.x, told.direction.y, told.direction.z))
    _vector(target.torque_nm, status.torque_nm)
    target.thruster_fault_mask = int(status.thruster_fault_mask)
    target.vertical_authority_n = float(status.vertical_authority_n)
    target.authority_deadband_used_nm = float(status.authority_deadband_used_nm)
    target.thruster_residual_n = float(status.thruster_residual_n)


def _intent(target: Any, goal: Any) -> None:
    target.sequence = goal.sequence
    target.kind = enum_value("IntentKind", f"INTENT_KIND_{goal.kind.name}")
    if goal.target_m is not None:
        _vector(target.target_m, goal.target_m)


def telemetry_message(frame: Frame, health: Any) -> Any:
    message = ServerMessage()
    telemetry = message.telemetry
    telemetry.sim_time_ns, telemetry.frame = frame.sim_time_ns, frame.number
    _state(telemetry.state, frame.tick.state, health)
    _safety(telemetry.safety, frame.tick.status)
    _intent(telemetry.intent, frame.goal)
    return message


MESSAGE = "message"  # the Frame form holding the built ServerMessage, shared by every codec


def payload(frame: Frame, codec: Codec, health: Any) -> Payload:
    """The frame as one codec's payload; the message is built once, each codec encodes it once."""
    message = frame.encoded(MESSAGE, lambda f: telemetry_message(f, health))
    return frame.encoded(codec, lambda _: codec.encode(message))
