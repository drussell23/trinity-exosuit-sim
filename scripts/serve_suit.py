#!/usr/bin/env python3
"""
serve_suit.py -- fly the suit headless and stream it over suit.proto (config/telemetry.yaml).

Unity and AI brains connect to the printed TCP address; browsers (the HUD)
and other WebSocket clients to the printed WebSocket URL, found through the
discovery file. Viewers read Telemetry. One brain at a time may send intents
(hover, waypoint, land, abort), which a pilot flies through the safety limiter,
but not yet: while the stream flies the point-mass suit, every brain is refused.
Every value comes from config/telemetry.yaml; --host, --port, --ws-port and
--discovery-file override it for one run.

    .venv/bin/python scripts/serve_suit.py [--port 0] [--ws-port 0] [--discovery-file PATH] [--altitude 0]

Exits 0 on Ctrl-C (clients are told the stream is shutting down), 1 if the
simulation stops on an error, 2 if the configuration or model is refused.
"""
from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.safety.envelope import EnvelopeError, load_envelope  # noqa: E402
from backend.sim3d.parity import ParityError  # noqa: E402
from backend.stream.config import StreamConfigError, load_stream_config, validate_stream_config  # noqa: E402
from backend.stream.discovery import discovery_path, document, publish, withdraw  # noqa: E402
from backend.stream.service import SuitStream, build_stream  # noqa: E402
from backend.suit_spec import SuitSpecError, load_suit_spec  # noqa: E402

EXIT_SIM_FAILED, EXIT_REFUSED = 1, 2


def parse(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream the simulated suit over suit.proto.")
    parser.add_argument("--host", help="override stream.host for this run")
    parser.add_argument("--port", type=int, help="override stream.port for this run (0: any free port)")
    parser.add_argument("--ws-port", type=int, help="override websocket.port for this run (0: any free port)")
    parser.add_argument("--discovery-file", type=Path,
                        help="publish the discovery document here instead of websocket.discovery_file")
    parser.add_argument("--altitude", type=float, default=0.0, help="start this high (m); airborne starts hold")
    return parser.parse_args(argv)


def configured(args: argparse.Namespace) -> dict:
    """The config file with this run's overrides, checked by the same rules as the file."""
    config = load_stream_config()
    for key in ("host", "port"):
        if getattr(args, key) is not None:
            config["stream"][key] = getattr(args, key)
    if args.ws_port is not None:
        config["websocket"]["port"] = args.ws_port
    return validate_stream_config(config)


def banner(stream: SuitStream, host: str, port: int) -> str:
    facts, socket = stream.server.facts, stream.server.websocket
    lines = [f"suit stream on {host}:{port}"]
    if socket is not None:
        lines.append(f"  websocket       {socket.url}  ({', '.join(socket.subprotocols)})")
    lines += [f"  envelope sha256 {facts.envelope_sha256}", f"  model sha256    {facts.model_sha256}",
              f"  spec sha256     {facts.suit_spec_sha256}"]
    return "\n".join(lines)


def announce(stream: SuitStream, address: tuple[str, int], config: dict, path: Path) -> Optional[Path]:
    """Publish the discovery document; the stream runs without it (said on stderr) if it cannot be written."""
    if stream.server.websocket is None:
        return None
    try:
        publish(path, document(stream.server, address, config["hud"]))
    except OSError as error:
        print(f"warning: discovery file not written ({error}); browsers will not find the stream", file=sys.stderr)
        return None
    print(f"  discovery       {path}", flush=True)
    return path


async def serve(stream: SuitStream, until: asyncio.Event, config: dict, discovery: Path) -> int:
    address = await stream.start()
    print(banner(stream, *address), flush=True)
    published = announce(stream, address, config, discovery)
    try:
        while not until.is_set() and stream.runner.error is None:
            try:
                await asyncio.wait_for(until.wait(), 0.25)
            except asyncio.TimeoutError:
                pass
    finally:
        if published is not None:
            withdraw(published)
        await stream.stop()
    if stream.runner.error is not None:
        print(f"the simulation stopped: {stream.runner.error}", file=sys.stderr)
        return EXIT_SIM_FAILED
    return 0


async def run(args: argparse.Namespace) -> int:
    try:
        config = configured(args)
        stream = build_stream(load_suit_spec(), load_envelope(), config, (0.0, args.altitude, 0.0))
    except (StreamConfigError, SuitSpecError, EnvelopeError, ParityError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    until = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(signum, until.set)
        except (NotImplementedError, RuntimeError):  # Windows: Ctrl-C arrives as KeyboardInterrupt instead
            pass
    return await serve(stream, until, config, args.discovery_file or discovery_path(config))


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        return asyncio.run(run(parse(argv)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
