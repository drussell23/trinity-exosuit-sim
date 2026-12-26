"""
client.py -- a Python client for the suit stream (brains, tests, tools).

connect() sends Subscribe and returns once StreamHello has arrived, so callers
can check envelope_sha256 / model_sha256 before trusting a frame. Telemetry
lands in a bounded drop-oldest queue (the client, too, never lets a slow
consumer build a backlog); acks resolve the future of the intent they answer.
"""
from __future__ import annotations

import asyncio
from collections import deque
from typing import Any, Optional

from .framing import frame, read_frame
from .messages import ClientMessage, Intent, ServerMessage


class StreamEnded(Exception):
    """The suit closed the stream (the reason is the message) or the connection dropped."""


class SuitClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, max_frame_bytes: int,
                 queue_depth: int):
        self.reader, self.writer, self.max_frame_bytes = reader, writer, max_frame_bytes
        self.hello: Any = None
        self.closed_reason: Optional[str] = None
        self.dropped = 0
        self._frames: deque = deque(maxlen=queue_depth)
        self._arrived = asyncio.Event()
        self._acks: dict[int, asyncio.Future] = {}
        self._pump: Optional[asyncio.Task] = None

    @classmethod
    async def connect(cls, host: str, port: int, name: str, role: int, max_rate_hz: float = 0.0,
                      max_frame_bytes: int = 65536, queue_depth: int = 64, timeout_s: float = 5.0) -> "SuitClient":
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout_s)
        client = cls(reader, writer, max_frame_bytes, queue_depth)
        request = ClientMessage()
        request.subscribe.client_name, request.subscribe.role = name, role
        request.subscribe.max_rate_hz = max_rate_hz
        writer.write(frame(request))
        first = await asyncio.wait_for(read_frame(reader, ServerMessage, max_frame_bytes), timeout_s)
        if first is None or first.WhichOneof("kind") != "hello":
            writer.close()
            raise StreamEnded(first.closed.reason if first is not None and first.HasField("closed") else "no hello")
        client.hello = first.hello
        client._pump = asyncio.create_task(client._read())
        return client

    async def _read(self) -> None:
        try:
            while (message := await read_frame(self.reader, ServerMessage, self.max_frame_bytes)) is not None:
                self._dispatch(message)
            self._end("the suit closed the connection")
        except Exception as error:  # noqa: BLE001 -- any failure ends the stream with its reason
            self._end(f"connection failed: {error}")

    def _dispatch(self, message: Any) -> None:
        kind = message.WhichOneof("kind")
        if kind == "telemetry":
            if len(self._frames) == self._frames.maxlen:
                self.dropped += 1
            self._frames.append(message.telemetry)
            self._arrived.set()
        elif kind == "ack":
            future = self._acks.pop(message.ack.sequence, None)
            if future is not None and not future.done():
                future.set_result(message.ack)
        elif kind == "closed":
            self._end(message.closed.reason)

    def _end(self, reason: str) -> None:
        if self.closed_reason is None:
            self.closed_reason = reason
        self._arrived.set()
        for future in self._acks.values():
            if not future.done():
                future.set_exception(StreamEnded(self.closed_reason))
        self._acks.clear()

    async def telemetry(self, timeout_s: float = 5.0) -> Any:
        """The oldest unread frame; waits for one. StreamEnded once the stream is over and drained."""
        while not self._frames:
            if self.closed_reason is not None:
                raise StreamEnded(self.closed_reason)
            self._arrived.clear()
            await asyncio.wait_for(self._arrived.wait(), timeout_s)
        return self._frames.popleft()

    async def send_intent(self, intent: Any, timeout_s: float = 5.0) -> Any:
        """Send and wait for its IntentAck."""
        if self.closed_reason is not None:
            raise StreamEnded(self.closed_reason)
        future = asyncio.get_running_loop().create_future()
        self._acks[intent.sequence] = future
        message = ClientMessage()
        message.intent.CopyFrom(intent)
        self.writer.write(frame(message))
        return await asyncio.wait_for(future, timeout_s)

    async def close(self) -> None:
        self.writer.close()
        if self._pump is not None:
            self._pump.cancel()
            await asyncio.gather(self._pump, return_exceptions=True)


def intent(sequence: int, **kind: Any) -> Any:
    """Intent(sequence, hover={"altitude_m": 10}) and so on; exactly one kind."""
    if len(kind) != 1:
        raise ValueError("an intent has exactly one kind")
    (name, fields), = kind.items()
    message = Intent(sequence=sequence)
    getattr(message, name).SetInParent()
    for key, value in (fields or {}).items():
        target = getattr(getattr(message, name), key)
        if isinstance(value, (tuple, list)):
            target.x, target.y, target.z = value
        else:
            setattr(getattr(message, name), key, value)
    return message
