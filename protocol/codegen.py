#!/usr/bin/env python3
"""
codegen.py -- one schema, two languages, no drift.

Reads protocol/exosuit/v1/suit.proto (compiled by protoc into a descriptor set)
and writes, for every message whose leading comment carries [abi]:

  native/include/exosuit/protocol_v1.h   C structs, enums and field numbers
  protocol/gen/exosuit_v1_abi.json       the same layout for Python (ctypes)

and, for every message, protocol/gen/exosuit_v1.desc: the schema as a binary
FileDescriptorSet, from which Python builds the message classes at runtime
(backend/stream/messages.py), so no generated module ties the protobuf runtime
to the protoc version.

It also keeps protocol/gen/exosuit_v1_released.json, an append-only ledger of
every message field (number, type, label) and enum value. A schema edit that
removes, renumbers or retypes anything in it is refused, in both modes: a
released field number never changes meaning (protocol/README.md).

Both outputs are committed. `--check` regenerates in memory and fails if either
file differs, so a schema edit without regeneration cannot pass the tests.

protoc is found on PATH or through the EXOSUIT_PROTOC environment variable.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from google.protobuf import descriptor_pb2

ROOT = Path(__file__).resolve().parent.parent
PROTO_ROOT = ROOT / "protocol"
PROTO = Path("exosuit/v1/suit.proto")
HEADER = ROOT / "native/include/exosuit/protocol_v1.h"
MANIFEST = PROTO_ROOT / "gen/exosuit_v1_abi.json"
DESCRIPTOR_SET = PROTO_ROOT / "gen/exosuit_v1.desc"
LEDGER = PROTO_ROOT / "gen/exosuit_v1_released.json"  # append-only: every field and enum value ever released
ABI_MARK = "[abi]"
EXIT_NO_PROTOC = 3

FDP = descriptor_pb2.FieldDescriptorProto
SCALARS = {FDP.TYPE_DOUBLE: ("double", "double"), FDP.TYPE_UINT64: ("uint64", "uint64_t"),
           FDP.TYPE_BOOL: ("bool", "bool")}


class SchemaError(Exception):
    """The schema breaks a rule an [abi] message must keep."""


@dataclass(frozen=True)
class Schema:
    package: str
    enums: dict[str, list[tuple[str, int]]]
    messages: dict[str, list[dict]]  # [abi] messages only, in file order


def find_protoc() -> str:
    found = os.environ.get("EXOSUIT_PROTOC") or shutil.which("protoc")
    if not found:
        raise FileNotFoundError("protoc not found: install it (brew install protobuf) or set EXOSUIT_PROTOC")
    return found


def compile_descriptor(protoc: str) -> descriptor_pb2.FileDescriptorProto:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "suit.desc"
        subprocess.run([protoc, f"--proto_path={PROTO_ROOT}", "--include_source_info",
                        f"--descriptor_set_out={out}", str(PROTO)], check=True)
        files = descriptor_pb2.FileDescriptorSet.FromString(out.read_bytes()).file
    return next(f for f in files if f.name == PROTO.as_posix())


def leading_comments(proto: descriptor_pb2.FileDescriptorProto) -> dict[int, str]:
    """Top-level message index -> its leading comment (path [4, index] in source info)."""
    return {loc.path[1]: loc.leading_comments for loc in proto.source_code_info.location
            if len(loc.path) == 2 and loc.path[0] == 4}


def abi_field(field: FDP, abi_names: set[str], enum_names: set[str], owner: str) -> dict:
    if field.label == FDP.LABEL_REPEATED or field.HasField("oneof_index"):
        raise SchemaError(f"{owner}.{field.name}: [abi] fields cannot be repeated or in a oneof")
    entry = {"name": field.name, "number": field.number}
    short = field.type_name.rsplit(".", 1)[-1]
    if field.type in SCALARS:
        return {**entry, "kind": SCALARS[field.type][0]}
    if field.type == FDP.TYPE_ENUM and short in enum_names:
        return {**entry, "kind": "enum", "type": short}
    if field.type == FDP.TYPE_MESSAGE and short in abi_names:
        return {**entry, "kind": "message", "type": short}
    raise SchemaError(f"{owner}.{field.name}: type not allowed in an [abi] message")


def read_schema(proto: descriptor_pb2.FileDescriptorProto) -> Schema:
    comments = leading_comments(proto)
    abi = [m for i, m in enumerate(proto.message_type) if ABI_MARK in comments.get(i, "")]
    enums = {e.name: [(v.name, v.number) for v in e.value] for e in proto.enum_type}
    names, messages = {m.name for m in abi}, {}
    for message in abi:
        fields = [abi_field(f, names, set(enums), message.name) for f in message.field]
        for f in fields:
            if f["kind"] == "message" and f["type"] not in messages:
                raise SchemaError(f"{message.name}.{f['name']}: declare {f['type']} before its user")
        messages[message.name] = fields
    return Schema(proto.package, enums, messages)


def snake(name: str) -> str:
    return "".join(f"_{c.lower()}" if c.isupper() and i else c.lower() for i, c in enumerate(name))


def c_type(field: dict) -> str:
    if field["kind"] == "message":
        return f"exosuit_{snake(field['type'])}"
    if field["kind"] == "enum":
        return f"exosuit_{snake(field['type'])}"
    return {"double": "double", "uint64": "uint64_t", "bool": "bool"}[field["kind"]]


def c_enum(name: str, values: list[tuple[str, int]]) -> list[str]:
    lines = [f"typedef int32_t exosuit_{snake(name)};", "enum {"]
    lines += [f"    EXOSUIT_{value} = {number}," for value, number in values]
    return lines + ["};", ""]


def c_struct(name: str, fields: list[dict]) -> list[str]:
    tag = f"exosuit_{snake(name)}"
    lines = [f"typedef struct {tag} {{"]
    lines += [f"    {c_type(f)} {f['name']}; /* field {f['number']} */" for f in fields]
    lines += [f"}} {tag};", "enum {"]
    lines += [f"    EXOSUIT_{snake(name).upper()}_{f['name'].upper()}_FIELD = {f['number']}," for f in fields]
    lines += [f"    EXOSUIT_{snake(name).upper()}_FIELD_COUNT = {len(fields)},", "};", ""]
    return lines


def render_header(schema: Schema) -> str:
    head = [
        f"/* GENERATED by protocol/codegen.py from protocol/{PROTO.as_posix()}. Do not edit:",
        " * change the .proto and run `python protocol/codegen.py`. */",
        "#ifndef EXOSUIT_PROTOCOL_V1_H", "#define EXOSUIT_PROTOCOL_V1_H", "",
        "#include <stdbool.h>", "#include <stdint.h>", "",
        "/* NOLINTBEGIN(modernize-use-using,cppcoreguidelines-use-enum-class,performance-enum-size,cppcoreguidelines-macro-usage) */", "",
    ]
    body = [line for name, values in schema.enums.items() for line in c_enum(name, values)]
    body += [line for name, fields in schema.messages.items() for line in c_struct(name, fields)]
    body += ["/* Every [abi] struct, for layout checks across the ABI (X(type_name)). */",
             "#define EXOSUIT_PROTOCOL_V1_STRUCTS(X) \\"]
    body += [f"    X(exosuit_{snake(name)}) \\" for name in schema.messages] + ["", ""]
    tail = ["/* NOLINTEND(modernize-use-using,cppcoreguidelines-use-enum-class,performance-enum-size,cppcoreguidelines-macro-usage) */", "",
            "#endif /* EXOSUIT_PROTOCOL_V1_H */", ""]
    return "\n".join(head + body + tail)


def render_manifest(schema: Schema) -> str:
    data = {"generated_from": f"protocol/{PROTO.as_posix()}", "package": schema.package,
            "enums": {name: dict(values) for name, values in schema.enums.items()},
            "messages": {name: {"c_name": f"exosuit_{snake(name)}", "fields": fields}
                         for name, fields in schema.messages.items()}}
    return json.dumps(data, indent=2) + "\n"


def render_descriptor_set(proto: descriptor_pb2.FileDescriptorProto) -> bytes:
    """The schema without comments or source positions, serialised deterministically."""
    bare = descriptor_pb2.FileDescriptorProto()
    bare.CopyFrom(proto)
    bare.ClearField("source_code_info")
    return descriptor_pb2.FileDescriptorSet(file=[bare]).SerializeToString(deterministic=True)


def released(proto: descriptor_pb2.FileDescriptorProto) -> dict[str, list]:
    """Every top-level message field and enum value, keyed by its full name."""
    entries: dict[str, list] = {}
    for message in proto.message_type:
        for field in message.field:
            type_name = field.type_name.rsplit(".", 1)[-1] or FDP.Type.Name(field.type)
            entries[f"{message.name}.{field.name}"] = [field.number, type_name, FDP.Label.Name(field.label)]
    for enum in proto.enum_type:
        for value in enum.value:
            entries[f"{enum.name}.{value.name}"] = [value.number]
    return entries


def retired(proto: descriptor_pb2.FileDescriptorProto) -> set[str]:
    """Every field a message retired: its name and its number both reserved, so neither can come back."""
    names = set()
    for message in proto.message_type:
        numbers = {n for r in message.reserved_range for n in range(r.start, r.end)}
        names |= {f"{message.name}.{name}:{number}" for name in message.reserved_name for number in numbers}
    return names


def ledger_problems(old: dict[str, list], current: dict[str, list], gone: set[str] = frozenset()) -> list[str]:
    """A released entry must stay as it was; a field may leave only retired (name and number reserved)."""
    def kept(name: str, spec: list) -> bool:
        return current.get(name) == spec or (name not in current and f"{name}:{spec[0]}" in gone)
    return [f"{name} was released as {spec}, now {current.get(name, 'removed')}"
            for name, spec in old.items() if not kept(name, spec)]


def render_ledger(proto: descriptor_pb2.FileDescriptorProto) -> bytes:
    old = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    current = released(proto)
    problems = ledger_problems(old, current, retired(proto))
    if problems:
        raise SchemaError("released fields changed: " + "; ".join(problems))
    return (json.dumps({**old, **current}, indent=2, sort_keys=True) + "\n").encode()


def outputs(proto: descriptor_pb2.FileDescriptorProto) -> dict[Path, bytes]:
    schema = read_schema(proto)
    return {HEADER: render_header(schema).encode(), MANIFEST: render_manifest(schema).encode(),
            DESCRIPTOR_SET: render_descriptor_set(proto), LEDGER: render_ledger(proto)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the C header and Python manifest from suit.proto.")
    parser.add_argument("--check", action="store_true", help="fail if the committed outputs are stale")
    args = parser.parse_args(argv)
    try:
        generated = outputs(compile_descriptor(find_protoc()))
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return EXIT_NO_PROTOC
    except SchemaError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    stale = [path for path, data in generated.items()
             if not path.exists() or path.read_bytes() != data]
    if args.check:
        for path in stale:
            print(f"stale: {path.relative_to(ROOT)} (run python protocol/codegen.py)", file=sys.stderr)
        return 1 if stale else 0
    for path, data in generated.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
