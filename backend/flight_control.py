"""
flight_control.py -- load the thrust allocator's settings and fail closed.

config/flight_control.yaml's `allocation` and `attitude` sections together must name every
FlightControlConfig field of suit.proto and no other key: the attitude_* fields live in
`attitude` with the prefix dropped, the rest in `allocation`. Everything else here speaks the
proto's full names. The schema comes from the ABI manifest, so its
keys and types cannot drift from the C struct: a uint64 field is an integer (2.0 is
refused), a double a finite number, a Vector3 three of them. The ranges and rule F1 are
not checked here: they live only in native/src/envelope.cpp, which refuses to create an
allocator when any fails (docs/specs/step2_allocator.md §5).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from backend.config_schema import FINITE, Check, integer, validate, vector
from backend.safety.abi import MANIFEST, REPO_ROOT

FLIGHT_CONTROL_PATH = REPO_ROOT / "config" / "flight_control.yaml"
MESSAGE = "FlightControlConfig"
ATTITUDE_PREFIX = "attitude_"
SECTIONS = ("allocation", "attitude")
_UINT64_MAX = 2**64 - 1


class FlightControlError(ValueError):
    """The allocator's settings are incomplete or malformed: no allocator may be created."""


def _check(field: dict) -> Check:
    if field["kind"] == "uint64":
        return integer(0, _UINT64_MAX)
    if field["kind"] == "double":
        return FINITE
    if field["kind"] == "message" and field["type"] == "Vector3":
        return vector(3)
    raise FlightControlError(f"{MESSAGE}.{field['name']}: no YAML form for {field['kind']} {field.get('type', '')}")


def _place(name: str) -> tuple[str, str]:
    """The YAML section and key of a FlightControlConfig field."""
    if name.startswith(ATTITUDE_PREFIX):
        return "attitude", name[len(ATTITUDE_PREFIX):]
    return "allocation", name


def schema() -> dict[str, Any]:
    """{section: {key: check}} for every FlightControlConfig field, in proto order."""
    found: dict[str, Any] = {section: {} for section in SECTIONS}
    for field in MANIFEST["messages"][MESSAGE]["fields"]:
        section, key = _place(field["name"])
        found[section][key] = _check(field)
    return found


def sectioned(settings: Any) -> dict[str, Any]:
    """Full-name settings ({field: value}) in the file's sections, for validation."""
    found: dict[str, Any] = {section: {} for section in SECTIONS}
    for name, value in dict(settings).items():
        section, key = _place(name)
        found[section][key] = value
    return found


def validate_flight_control(values: Any) -> dict[str, Any]:
    """The file's sections as {full field name: value}, or FlightControlError naming the key."""
    checked = validate(values, schema(), FlightControlError, what="flight_control.yaml")
    found = {}
    for field in MANIFEST["messages"][MESSAGE]["fields"]:  # proto order
        section, key = _place(field["name"])
        found[field["name"]] = checked[section][key]
    return found


def load_flight_control(path: Optional[Path] = None) -> dict[str, Any]:
    """Read and validate the settings file (default config/flight_control.yaml)."""
    source = Path(path) if path is not None else FLIGHT_CONTROL_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise FlightControlError(f"cannot read {source}: {error}") from error
    return validate_flight_control(values)
