"""
framing.py -- protobuf's delimited format: each message is a varint length, then its bytes.

Any protobuf library reads it (C#: ParseDelimitedFrom, Java: parseDelimitedFrom).
Reading fails closed: a length over the cap, a varint longer than ten bytes, or
bytes that do not parse raise FrameError before anything is acted on.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from google.protobuf.message import DecodeError

MAX_VARINT_BYTES = 10  # a 64-bit varint never needs more


class FrameError(ValueError):
    """The peer sent something that is not a well-formed frame within the limits."""


def varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint lengths are non-negative")
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def delimit(body: bytes) -> bytes:
    """One payload as a delimited frame: its length, then its bytes."""
    return varint(len(body)) + body


def frame(message: Any) -> bytes:
    return delimit(message.SerializeToString())


async def _read_length(reader: asyncio.StreamReader, max_bytes: int) -> Optional[int]:
    length, shift = 0, 0
    for index in range(MAX_VARINT_BYTES):
        byte = await reader.read(1)
        if not byte:
            if index == 0:
                return None  # clean end of stream between frames
            raise FrameError("stream ended inside a frame length")
        length |= (byte[0] & 0x7F) << shift
        if length > max_bytes:
            raise FrameError(f"frame of {length} bytes is over the {max_bytes}-byte limit")
        if not byte[0] & 0x80:
            return length
        shift += 7
    raise FrameError("frame length varint is longer than ten bytes")


async def read_body(reader: asyncio.StreamReader, max_bytes: int) -> Optional[bytes]:
    """The next frame's bytes, unparsed, or None at a clean end of stream."""
    length = await _read_length(reader, max_bytes)
    if length is None:
        return None
    try:
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as error:
        raise FrameError("stream ended inside a frame") from error


async def read_frame(reader: asyncio.StreamReader, message_class: type, max_bytes: int) -> Optional[Any]:
    """The next message, or None at a clean end of stream."""
    body = await read_body(reader, max_bytes)
    if body is None:
        return None
    try:
        return message_class.FromString(body)
    except DecodeError as error:
        raise FrameError(f"frame does not parse as {message_class.DESCRIPTOR.full_name}: {error}") from error
