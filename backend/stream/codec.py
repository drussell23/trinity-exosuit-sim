"""
codec.py -- how one suit.proto message becomes one payload, and back.

Both codecs come from the committed descriptor (messages.py), so neither keeps a
copy of the schema:
- PROTO: protobuf's binary encoding, for Unity and every native client;
- JSON: protobuf's canonical proto3 JSON mapping (lowerCamelCase fields, enum
  names, every field printed even at its default), for the browser HUD, which
  then needs no protobuf library.
A WebSocket client picks one by subprotocol (`exosuit.v1.proto`, `exosuit.v1.json`);
the TCP stream is always PROTO, varint-delimited (framing.py). Decoding fails
closed: a payload of the wrong kind or one that does not parse raises FrameError.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Union

from google.protobuf import json_format
from google.protobuf.message import DecodeError

from .framing import FrameError
from .messages import PACKAGE

Payload = Union[bytes, str]


@dataclass(frozen=True)
class Codec:
    name: str                                  # the subprotocol suffix: exosuit.v1.<name>
    text: bool                                 # payloads are str (WebSocket text frames), else bytes
    encode: Callable[[Any], Payload]
    _parse: Callable[[Payload, type], Any]

    @property
    def subprotocol(self) -> str:
        return f"{PACKAGE}.{self.name}"

    def decode(self, payload: Payload, message_class: type) -> Any:
        if isinstance(payload, str) != self.text:
            wanted = "text" if self.text else "binary"
            raise FrameError(f"{self.subprotocol} carries {wanted} messages only")
        try:
            return self._parse(payload, message_class)
        except (DecodeError, json_format.ParseError, ValueError) as error:
            raise FrameError(f"message does not parse as {message_class.DESCRIPTOR.full_name}: {error}") from None


def _json(message: Any) -> str:
    return json_format.MessageToJson(message, indent=None, always_print_fields_with_no_presence=True,
                                     unquote_int64_if_possible=True)


PROTO = Codec("proto", False, lambda message: message.SerializeToString(),
              lambda payload, cls: cls.FromString(payload))
JSON = Codec("json", True, _json, lambda payload, cls: json_format.Parse(payload, cls()))
CODECS: dict[str, Codec] = {codec.subprotocol: codec for codec in (PROTO, JSON)}
