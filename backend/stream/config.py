"""
config.py -- config/telemetry.yaml, checked before the stream starts.

Every port, rate cap, buffer depth, timeout and pilot gain the stream uses is
here; nothing in backend/stream keeps its own copy.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Optional
from urllib.parse import urlsplit

import yaml

from ..config_schema import FINITE, POSITIVE, boolean, choice, integer, list_of, number, optional, text, validate
from ..safety.abi import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "config" / "telemetry.yaml"
ROLES = ("viewer", "brain")
ON_BRAIN_LOST = ("continue", "abort")

ORIGIN_SCHEMES = ("http", "https")
POSES = ("arm_swing", "arm_swing_opposed", "legs_tucked")


def _is_origin(value: str) -> bool:
    """What a browser sends as Origin: scheme://host[:port], nothing after it."""
    parts = urlsplit(value)
    try:
        parts.port  # noqa: B018 -- raises on a port that is not a number in range
    except ValueError:
        return False
    return (parts.scheme in ORIGIN_SCHEMES and bool(parts.hostname) and not parts.path
            and not parts.query and not parts.fragment and value == value.strip().lower())


def _is_repo_relative(value: str) -> bool:
    path = PurePosixPath(value)
    return bool(value.strip()) and not path.is_absolute() and ".." not in path.parts and "\\" not in value


# A limb movement; backend/sim3d/poses.py checks it against the skeleton before it flies.
POSE = {"joints": list_of(text("a joint name", lambda v: bool(v.strip())), min_len=1),
        "target_rad": list_of(FINITE, min_len=1), "frequency_hz": optional(POSITIVE), "ramp_in_s": POSITIVE}

SCHEMA: dict[str, Any] = {
    "stream": {
        "host": text("a host name or address", lambda v: bool(v.strip())),
        "port": integer(0, 65535),
        "max_subscribers": integer(1, 1024),
        "queue_depth": integer(1, 100_000),
        "max_frame_bytes": integer(64, 16 * 1024 * 1024),
        "handshake_timeout_s": POSITIVE,
        "stall_timeout_s": POSITIVE,
        "realtime_factor": number(">= 0", lambda v: v >= 0.0),
        "max_rate_hz": {role: POSITIVE for role in ROLES},
        "brain_from_remote": boolean,
    },
    "websocket": {
        "enabled": boolean,
        "host": text("a host name or address", lambda v: bool(v.strip())),
        "port": integer(0, 65535),
        "path": text("an absolute URL path", lambda v: v.startswith("/") and " " not in v),
        "allowed_origins": list_of(text("an origin: scheme://host[:port], no path", _is_origin), max_len=64),
        "allow_missing_origin": boolean,
        "roles": list_of(choice(ROLES), min_len=1, max_len=len(ROLES)),
        "ping_interval_s": POSITIVE,
        "ping_timeout_s": POSITIVE,
        "compression": boolean,
        "discovery_file": text("a path inside the repo", _is_repo_relative),
    },
    "hud": {
        "reconnect_initial_s": POSITIVE,
        "reconnect_max_s": POSITIVE,
        "stale_after_periods": number(">= 1", lambda v: v >= 1.0),
        "stale_min_s": POSITIVE,
    },
    "intents": {
        "max_per_s": POSITIVE,
        "burst": integer(1, 10_000),
        "max_waypoint_range_m": POSITIVE,
        "on_brain_lost": choice(ON_BRAIN_LOST),
    },
    "pilot": {
        "natural_frequency_rad_s": POSITIVE,
        "damping_ratio": POSITIVE,
        "integral_ratio": number(">= 0", lambda v: v >= 0.0),
        "tilt_fraction": number("in (0, 1]", lambda v: 0.0 < v <= 1.0),
        "turn_rate_fraction": number("in (0, 1)", lambda v: 0.0 < v < 1.0),
        "landing": {"floor_penetration_m": number(">= 0", lambda v: v >= 0.0), "max_drift_m_s": POSITIVE},
        "poses": {name: POSE for name in POSES},
    },
}


class StreamConfigError(ValueError):
    """config/telemetry.yaml is incomplete or out of range: the stream does not start."""


def _distinct(items: list, name: str) -> None:
    if len(set(items)) != len(items):
        raise StreamConfigError(f"{name} lists an entry twice: {items}")


def _consistent(config: dict[str, Any]) -> dict[str, Any]:
    """What no single key can check: duplicates, and settings that only make sense together."""
    socket, hud = config["websocket"], config["hud"]
    _distinct(socket["allowed_origins"], "websocket.allowed_origins")
    _distinct(socket["roles"], "websocket.roles")
    if hud["reconnect_max_s"] < hud["reconnect_initial_s"]:
        raise StreamConfigError("hud.reconnect_max_s must be >= hud.reconnect_initial_s")
    same_host = socket["host"] == config["stream"]["host"]
    if socket["enabled"] and same_host and socket["port"] != 0 and socket["port"] == config["stream"]["port"]:
        raise StreamConfigError(f"websocket.port {socket['port']} is also stream.port on the same host")
    return config


def validate_stream_config(values: Any) -> dict[str, Any]:
    return _consistent(validate(values, SCHEMA, StreamConfigError, what="the telemetry config"))


def load_stream_config(path: Optional[Path] = None) -> dict[str, Any]:
    source = Path(path) if path is not None else CONFIG_PATH
    try:
        values = yaml.safe_load(source.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise StreamConfigError(f"cannot read {source}: {error}") from error
    return validate_stream_config(values)


