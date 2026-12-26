"""
abi.py -- the protocol's [abi] structs and enums as ctypes types.

Built at import from protocol/gen/exosuit_v1_abi.json, which protocol/codegen.py
writes from suit.proto alongside the C header the native library compiles
against. So Python, C++ and the wire schema share one definition, and the
limiter checks every struct's size against the loaded library before use.
"""
from __future__ import annotations

import ctypes
import enum
import json
from pathlib import Path
from typing import Any, Mapping, cast

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "protocol" / "gen" / "exosuit_v1_abi.json"

_SCALARS = {"double": ctypes.c_double, "uint64": ctypes.c_uint64, "bool": ctypes.c_bool}
_ENUM_STORAGE = ctypes.c_int32  # every protocol enum crosses the C ABI as int32_t


def _load_manifest() -> dict:
    with MANIFEST_PATH.open() as handle:
        return json.load(handle)


def _build_enums(manifest: dict) -> dict[str, type[enum.IntEnum]]:
    return {name: cast(type[enum.IntEnum], enum.IntEnum(name, values))
            for name, values in manifest["enums"].items()}


def _ctype(field: dict, structs: Mapping[str, type]) -> Any:
    if field["kind"] == "message":
        return structs[field["type"]]
    if field["kind"] == "enum":
        return _ENUM_STORAGE
    return _SCALARS[field["kind"]]


def _build_structs(manifest: dict) -> dict[str, type[ctypes.Structure]]:
    structs: dict[str, type[ctypes.Structure]] = {}
    for name, message in manifest["messages"].items():  # file order: dependencies first
        fields = [(f["name"], _ctype(f, structs)) for f in message["fields"]]
        structs[name] = type(message["c_name"], (ctypes.Structure,), {"_fields_": fields})
    return structs


MANIFEST = _load_manifest()
ENUMS = _build_enums(MANIFEST)
STRUCTS = _build_structs(MANIFEST)

Verdict = ENUMS["Verdict"]
Limit = ENUMS["Limit"]
Mode = ENUMS["Mode"]
Barrier = ENUMS["Barrier"]


def field_names(message: str) -> list[str]:
    """Field names of an [abi] message, in proto order."""
    return [f["name"] for f in MANIFEST["messages"][message]["fields"]]


def field_name(message: str, number: int) -> str:
    """Name of the field with proto field `number` in `message`."""
    for field in MANIFEST["messages"][message]["fields"]:
        if field["number"] == number:
            return field["name"]
    raise KeyError(f"{message} has no field number {number}")


def c_name(message: str) -> str:
    return MANIFEST["messages"][message]["c_name"]
