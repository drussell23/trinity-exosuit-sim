"""
discovery.py -- the running stream's own description, published for clients that must find it.

A browser cannot read config/telemetry.yaml, and a configured port of 0 is only
known once bound. So the process that owns the stream (scripts/serve_suit.py)
publishes this document at websocket.discovery_file, and the HUD dev server
(frontend/web/server.js) serves it to the page. It carries everything a client
would otherwise have to hard-code:
- where to connect (the bound WebSocket URL and subprotocols; the TCP address);
- what is flying (the same digests as StreamHello, so a client can tell a stale
  document from a restarted stream);
- how to read it: the frame (up axis, the way the suit faces), every suit.proto
  enum's names (limits_hit_mask is a bitmask of Limit numbers), the envelope's
  bounds, and the HUD's reconnect and staleness policy from the config.
The file is replaced atomically (a reader never sees half a document) and
withdrawn on shutdown only by the process that wrote it.
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from ..aerodynamics.utils.constants import UP_AXIS
from ..safety.abi import REPO_ROOT
from ..sim3d.frames import BODY_FRONT
from .messages import PACKAGE, PROTOCOL_VERSION, enum_table

SCHEMA_VERSION = 1


def discovery_path(config: Mapping[str, Any]) -> Path:
    return REPO_ROOT / config["websocket"]["discovery_file"]


def _transports(server: Any, tcp: tuple[str, int]) -> dict[str, Any]:
    endpoint = server.websocket
    socket = None if endpoint is None else {
        "url": endpoint.url, "host": endpoint.host, "port": endpoint.port, "path": endpoint.path,
        "subprotocols": {name.rsplit(".", 1)[1]: name for name in endpoint.subprotocols}}
    return {"tcp": {"host": tcp[0], "port": tcp[1]}, "websocket": socket}


def document(server: Any, tcp: tuple[str, int], hud: Mapping[str, Any]) -> dict[str, Any]:
    """The description of a started StreamServer listening at `tcp`."""
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": {"package": PACKAGE, "version": PROTOCOL_VERSION},
        **_transports(server, tcp),
        "facts": dataclasses.asdict(server.facts),
        "frame": {"units": "SI", "up": [float(v) for v in UP_AXIS], "front": list(BODY_FRONT)},
        "enums": enum_table(),
        "envelope": dict(server.envelope),
        "hud": dict(hud),
        "pid": os.getpid(),
        "published_unix_s": time.time(),
    }


def publish(path: Path, values: Mapping[str, Any]) -> None:
    """Write atomically: a reader sees the old document or the new one, never a torn one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as out:
            json.dump(values, out, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def withdraw(path: Path, pid: Optional[int] = None) -> bool:
    """Remove the document if this process (or `pid`) published it; a newer stream's stays."""
    try:
        owner = json.loads(path.read_text()).get("pid")
    except (OSError, ValueError, AttributeError):
        return False
    if owner != (os.getpid() if pid is None else pid):
        return False
    path.unlink(missing_ok=True)
    return True
