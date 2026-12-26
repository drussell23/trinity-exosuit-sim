"""
channel.py -- the one seam between a stream session and the bytes it travels on.

A Session (server.py) speaks in suit.proto messages; a Channel carries them.
Each transport supplies one:
- TcpChannel: varint-delimited protobuf on a raw socket (framing.py);
- WebSocketChannel (websocket.py): one message per WebSocket frame, in the
  codec its subprotocol names (codec.py).
Every channel keeps the same promises: receive() returns None at a clean end and
raises FrameError for anything malformed or over the size cap; send() writes a
batch of payloads (already in the channel's codec) in order and reports False,
never blocking past its deadline, when the peer takes nothing; finish() ends
the connection, saying why where the transport can carry a reason.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional, Protocol, Sequence

from .codec import PROTO, Codec, Payload
from .framing import FrameError, delimit, read_body
from .messages import STREAM_ROLES


class Channel(Protocol):
    codec: Codec
    peer: Any                  # (host, port, ...) as the socket reports it, or None
    roles: frozenset[int]      # StreamRole values a client may take on this transport

    async def receive(self, message_class: type) -> Optional[Any]: ...

    async def send(self, payloads: Sequence[Payload], timeout_s: float) -> bool: ...

    async def finish(self, reason: str, refused: bool) -> None: ...


class TcpChannel:
    """suit.proto as protobuf's delimited format (C#: ParseDelimitedFrom)."""

    codec = PROTO
    roles = STREAM_ROLES

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, max_bytes: int):
        self.reader, self.writer, self.max_bytes = reader, writer, max_bytes
        self.peer = writer.get_extra_info("peername")

    async def receive(self, message_class: type) -> Optional[Any]:
        try:
            body = await read_body(self.reader, self.max_bytes)
        except ConnectionError as error:
            raise FrameError(f"connection failed: {error}") from None
        return None if body is None else self.codec.decode(body, message_class)

    async def send(self, payloads: Sequence[Payload], timeout_s: float) -> bool:
        if not payloads:
            return True
        try:
            self.writer.write(b"".join(delimit(p) for p in payloads))  # type: ignore[arg-type]
            await asyncio.wait_for(self.writer.drain(), timeout_s)
        except (asyncio.TimeoutError, ConnectionError, RuntimeError):
            return False  # stalled or gone: drop the client, never the loop
        return True

    async def finish(self, reason: str, refused: bool) -> None:
        self.writer.close()
