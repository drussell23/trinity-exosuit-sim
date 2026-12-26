"""
messages.py -- suit.proto message classes, built at runtime from the committed descriptor set.

protocol/codegen.py writes protocol/gen/exosuit_v1.desc from suit.proto (and
`--check` fails if it is stale), so these classes are the schema itself: no
hand-written mirror, and no generated module tying the protobuf runtime to the
protoc that made it.
"""
from __future__ import annotations

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from ..safety.abi import REPO_ROOT

DESCRIPTOR_SET = REPO_ROOT / "protocol" / "gen" / "exosuit_v1.desc"
PACKAGE = "exosuit.v1"
PROTOCOL_VERSION = 1


def _pool() -> descriptor_pool.DescriptorPool:
    pool = descriptor_pool.DescriptorPool()
    for file in descriptor_pb2.FileDescriptorSet.FromString(DESCRIPTOR_SET.read_bytes()).file:
        pool.Add(file)
    return pool


_POOL = _pool()


def message_class(name: str) -> type:
    """The class of exosuit.v1.<name>."""
    return message_factory.GetMessageClass(_POOL.FindMessageTypeByName(f"{PACKAGE}.{name}"))


def enum_table() -> dict[str, dict[str, int]]:
    """Every suit.proto enum as {enum: {value name: number}}, read from the descriptor (for clients' display)."""
    files = descriptor_pb2.FileDescriptorSet.FromString(DESCRIPTOR_SET.read_bytes()).file
    return {enum.name: {value.name: value.number for value in enum.value}
            for file in files if file.package == PACKAGE for enum in file.enum_type}


def enum_value(enum: str, name: str) -> int:
    return _POOL.FindEnumTypeByName(f"{PACKAGE}.{enum}").values_by_name[name].number


ServerMessage = message_class("ServerMessage")
ClientMessage = message_class("ClientMessage")
Telemetry = message_class("Telemetry")
Intent = message_class("Intent")

ROLE_VIEWER = enum_value("StreamRole", "STREAM_ROLE_VIEWER")
ROLE_BRAIN = enum_value("StreamRole", "STREAM_ROLE_BRAIN")


def stream_role(name: str) -> int:
    """A role's number from its config name (viewer, brain)."""
    return enum_value("StreamRole", f"STREAM_ROLE_{name.upper()}")


STREAM_ROLES = frozenset(v.number for v in _POOL.FindEnumTypeByName(f"{PACKAGE}.StreamRole").values if v.number)
