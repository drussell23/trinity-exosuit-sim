"""
websocket.py -- the suit stream for browsers and WebSocket clients: same server, same hub, other bytes.

Every WebSocket connection becomes a WebSocketChannel handed to
StreamServer.serve(), so it gets the TCP stream's handshake, rate grants,
subscriber limit, brain seat, intent gate and refusals unchanged. What differs is
only how bytes travel: one suit.proto message per WebSocket message, in the codec
the client chose by subprotocol (codec.py), with no varint lengths.

What the transport adds is checked before a session exists, from
config/telemetry.yaml's websocket section:
- the request path (any other: HTTP 404);
- the Origin: a browser page not on the allow-list gets HTTP 403, so no other
  web page open on this machine can read or steer the suit through localhost;
- the subprotocol: a client that names no codec, or an unknown one, gets HTTP
  400 (fail closed: a client must say which protocol version it speaks);
- the roles this transport offers (viewer only, unless the config adds brain);
- message size (max_frame_bytes), the incoming queue (the intent burst) and
  keepalive pings, which end half-open connections TCP alone never notices.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK
from websockets.frames import CloseCode

from .codec import CODECS, Codec, Payload
from .framing import FrameError
from .messages import stream_role

MAX_CLOSE_REASON_BYTES = 123  # RFC 6455 5.5: a control frame's 125-byte payload, minus the close code


@dataclass(frozen=True)
class WebSocketEndpoint:
    """Where the WebSocket stream listens, as bound (port 0 resolved)."""

    host: str
    port: int
    path: str
    subprotocols: tuple[str, ...]

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"ws://{host}:{self.port}{self.path}"


def close_reason(reason: str) -> str:
    """The reason cut to what a close frame can carry, never splitting a UTF-8 character."""
    return reason.encode()[:MAX_CLOSE_REASON_BYTES].decode(errors="ignore")


class WebSocketChannel:
    """One WebSocket connection as a Channel."""

    def __init__(self, connection: ServerConnection, codec: Codec, roles: frozenset[int]):
        self.connection, self.codec, self.roles = connection, codec, roles
        self.peer = connection.remote_address

    async def receive(self, message_class: type) -> Optional[Any]:
        try:
            data = await self.connection.recv()
        except ConnectionClosedOK:
            return None
        except ConnectionClosed as closed:
            raise FrameError(f"connection failed: {closed}") from None
        return self.codec.decode(data, message_class)

    async def send(self, payloads: Sequence[Payload], timeout_s: float) -> bool:
        try:
            await asyncio.wait_for(self._send_all(payloads), timeout_s)
        except (asyncio.TimeoutError, ConnectionClosed):
            return False  # stalled or gone: drop the client, never the loop
        return True

    async def _send_all(self, payloads: Sequence[Payload]) -> None:
        for payload in payloads:  # one suit.proto message per WebSocket message
            await self.connection.send(payload)

    async def finish(self, reason: str, refused: bool) -> None:
        code = CloseCode.POLICY_VIOLATION if refused else CloseCode.NORMAL_CLOSURE
        await self.connection.close(code, close_reason(reason))


class WebSocketListener:
    def __init__(self, server: Any, config: Mapping[str, Any], incoming_burst: int):
        self.server, self.config = server, config
        self.roles = frozenset(stream_role(name) for name in config["roles"])
        self.incoming_burst = incoming_burst
        self._server: Optional[Server] = None

    def _origins(self) -> list[Optional[str]]:
        allowed: list[Optional[str]] = list(self.config["allowed_origins"])
        return allowed + [None] if self.config["allow_missing_origin"] else allowed

    def _wrong_path(self, connection: ServerConnection, request: Any) -> Any:
        if urlsplit(request.path).path != self.config["path"]:
            return connection.respond(HTTPStatus.NOT_FOUND, f"the suit stream is at {self.config['path']}\n")
        return None

    async def start(self) -> WebSocketEndpoint:
        stream = self.server.stream
        self._server = await serve(
            self._connection, self.config["host"], self.config["port"],
            origins=self._origins(), subprotocols=list(CODECS), process_request=self._wrong_path,
            max_size=stream["max_frame_bytes"], max_queue=self.incoming_burst,
            ping_interval=self.config["ping_interval_s"], ping_timeout=self.config["ping_timeout_s"],
            close_timeout=stream["stall_timeout_s"], compression="deflate" if self.config["compression"] else None)
        host, port = self._server.sockets[0].getsockname()[:2]  # type: ignore[union-attr]
        return WebSocketEndpoint(host, port, self.config["path"], tuple(CODECS))

    async def _connection(self, connection: ServerConnection) -> None:
        codec = CODECS[connection.subprotocol]  # type: ignore[index]  # negotiation refused any other
        await self.server.serve(WebSocketChannel(connection, codec, self.roles))

    def stop_accepting(self) -> None:
        """Stop listening; open sessions end through the hub, each telling its client why."""
        if self._server is not None:
            self._server.close(close_connections=False)

    async def wait_closed(self) -> None:
        if self._server is not None:
            self._server.close()  # any connection a stalled sender left open: going away
            await self._server.wait_closed()
