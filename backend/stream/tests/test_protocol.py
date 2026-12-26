"""suit.proto on the wire: classes come from the committed schema, and released numbers never change."""
import copy
import importlib.util
import json
import sys

import pytest
from google.protobuf import descriptor_pb2

from backend.safety.abi import REPO_ROOT
from backend.stream.messages import DESCRIPTOR_SET, ServerMessage, Telemetry

_spec = importlib.util.spec_from_file_location("codegen", REPO_ROOT / "protocol" / "codegen.py")
codegen = importlib.util.module_from_spec(_spec)
sys.modules["codegen"] = codegen  # dataclasses look their module up while it executes
_spec.loader.exec_module(codegen)

PROTO = descriptor_pb2.FileDescriptorSet.FromString(DESCRIPTOR_SET.read_bytes()).file[0]
LEDGER = json.loads(codegen.LEDGER.read_text())


def test_the_committed_ledger_matches_the_committed_schema():
    assert codegen.ledger_problems(LEDGER, codegen.released(PROTO), codegen.retired(PROTO)) == []
    gone = {name for name in LEDGER if f"{name}:{LEDGER[name][0]}" in codegen.retired(PROTO)}
    assert set(codegen.released(PROTO)) | gone == set(LEDGER)


def test_a_retired_field_stays_in_the_ledger():
    assert LEDGER["FlightControlConfig.authority_cache_geom_tol"] == [26, "TYPE_DOUBLE", "LABEL_OPTIONAL"]
    assert "FlightControlConfig.authority_cache_geom_tol" not in codegen.released(PROTO)


def test_fields_released_before_the_stream_are_unchanged():
    assert LEDGER["Telemetry.state"] == [1, "SuitState", "LABEL_OPTIONAL"]
    assert LEDGER["Telemetry.safety"] == [5, "SafetyStatus", "LABEL_OPTIONAL"]
    assert LEDGER["Command.emergency_stop"] == [4, "EmergencyStop", "LABEL_OPTIONAL"]
    assert LEDGER["Limit.LIMIT_ATTITUDE"] == [16]


def _edited(change):
    proto = copy.deepcopy(PROTO)
    message = next(m for m in proto.message_type if m.name == "Telemetry")
    change(message)
    return codegen.ledger_problems(LEDGER, codegen.released(proto), codegen.retired(proto))


def _field(message, name):
    return next(f for f in message.field if f.name == name)


def _remove(message, name):
    message.field.remove(_field(message, name))


@pytest.mark.parametrize("change, what", [
    (lambda m: setattr(_field(m, "sim_time_ns"), "number", 60), "renumbered"),
    (lambda m: setattr(_field(m, "frame"), "type", descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE), "retyped"),
    (lambda m: setattr(_field(m, "frame"), "label", descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED), "relabelled"),
    (lambda m: _remove(m, "state"), "removed"),
])
def test_changing_a_released_field_is_refused(change, what):
    assert any(name.startswith("Telemetry.") for name in (p.split()[0] for p in _edited(change))), what


def _retire(message, name, reserve_name=True, reserve_number=True):
    number = _field(message, name).number
    _remove(message, name)
    if reserve_number:
        message.reserved_range.add(start=number, end=number + 1)
    if reserve_name:
        message.reserved_name.append(name)


def _retired(**reserve):
    proto = copy.deepcopy(PROTO)
    _retire(next(m for m in proto.message_type if m.name == "Telemetry"), "state", **reserve)
    return codegen.ledger_problems(LEDGER, codegen.released(proto), codegen.retired(proto))


def test_a_field_may_leave_only_retired_with_its_name_and_number_reserved():
    assert _retired() == []
    assert _retired(reserve_name=False) != []
    assert _retired(reserve_number=False) != []


def test_adding_a_field_is_allowed():
    def add(message):
        message.field.add(name="new_thing", number=99, type=descriptor_pb2.FieldDescriptorProto.TYPE_BOOL,
                          label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL)
    assert _edited(add) == []


def test_render_refuses_a_schema_that_breaks_the_ledger():
    proto = copy.deepcopy(PROTO)
    message = next(m for m in proto.message_type if m.name == "Telemetry")
    _field(message, "frame").number = 77
    with pytest.raises(codegen.SchemaError, match="Telemetry.frame"):
        codegen.render_ledger(proto)


def test_wire_classes_are_the_schema():
    assert Telemetry.DESCRIPTOR.fields_by_name["sim_time_ns"].number == 6
    assert set(ServerMessage.DESCRIPTOR.oneofs_by_name["kind"].fields) == {
        ServerMessage.DESCRIPTOR.fields_by_name[n] for n in ("hello", "telemetry", "ack", "closed")}
