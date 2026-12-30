"""
envelope.py -- load the safety envelope and fail closed.

config/safety_envelope.yaml must name every SafetyEnvelope field of suit.proto,
no other key, each a finite number, or true/false for a switch. A section (`balance:`) holds the fields whose names
start with its own, without that prefix. Anything else raises EnvelopeError before a
limiter is ever created; the native library then applies the range and
consistency rules (native/src/envelope.cpp, the one place they live) and refuses
to arm if any fails.

Vehicle parameters (mass, gravity) come from the flight model, never from the
envelope file, so the limiter and the physics cannot disagree about the suit.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from .abi import MANIFEST, REPO_ROOT

ENVELOPE_PATH = REPO_ROOT / "config" / "safety_envelope.yaml"


class EnvelopeError(ValueError):
    """The envelope is incomplete, malformed or unsafe: the limiter must not arm."""


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnvelopeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise EnvelopeError(f"{name} must be finite, got {value!r}")
    return float(value)


def _switch(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise EnvelopeError(f"{name} must be true or false, got {value!r}")
    return value


def validate_envelope(values: Any) -> dict[str, float | bool]:
    """The envelope as {field: value}, or EnvelopeError naming what is wrong."""
    if not isinstance(values, Mapping):
        raise EnvelopeError(f"the envelope must be a mapping of bounds, got {type(values).__name__}")
    required = {f["name"]: f["kind"] for f in MANIFEST["messages"]["SafetyEnvelope"]["fields"]}
    missing = [name for name in required if name not in values]
    unknown = sorted(set(values) - set(required))
    if missing or unknown:
        raise EnvelopeError(f"envelope fields missing: {missing or 'none'}; unknown: {unknown or 'none'}")
    return {name: (_switch if kind == "bool" else _finite_number)(name, values[name]) for name, kind in required.items()}


def _flat(values: Any) -> Any:
    """The file's sections as the flat fields they stand for: `balance: {capture_gain: 1}` is balance_capture_gain."""
    if not isinstance(values, Mapping):
        return values
    flat: dict[Any, Any] = {}
    for name, value in values.items():
        rows = {f"{name}_{key}": v for key, v in value.items()} if isinstance(value, Mapping) else {name: value}
        repeated = sorted(set(flat) & set(rows))
        if repeated:
            raise EnvelopeError(f"envelope fields given twice: {repeated}")
        flat |= rows
    return flat


def load_envelope(path: Optional[Path] = None) -> dict[str, float | bool]:
    """Read and validate the envelope file (default config/safety_envelope.yaml)."""
    source = Path(path) if path is not None else ENVELOPE_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise EnvelopeError(f"cannot read {source}: {error}") from error
    return validate_envelope(_flat(values))


def vehicle_from_model(model: Any) -> dict[str, float]:
    """Mass and gravity of a FlightDynamics model, as VehicleParams."""
    return {"mass_kg": float(model.mass), "gravity_m_s2": float(model.g)}
