# Protocol

The messages exchanged between the brain (Trinity), the body (suit simulation or
hardware) and the HUD. One schema, versioned, so each side can run on a different
machine (for example the simulation or RL training on a GPU box, Trinity on the Mac).

- `exosuit/v1/suit.proto`: version 1, **draft**. The safety limiter uses its `[abi]`
  messages; the live stream (`backend/stream`, `scripts/serve_suit.py`) speaks its
  `ServerMessage` / `ClientMessage`.

## The live stream

TCP, each message a varint length then its bytes (protobuf's delimited format:
`ParseDelimitedFrom` in C#). Host, port, rate caps and buffers are in
`config/telemetry.yaml`; by default only this machine can connect.

1. The client sends `ClientMessage.subscribe` (role viewer or brain, wanted rate).
2. The suit answers `StreamHello`: `envelope_sha256`, `model_sha256`,
   `suit_spec_sha256`, physics and control periods, the granted rate and queue depth.
   Check the hashes before trusting a frame.
3. `Telemetry` follows at the granted rate, each with `sim_time_ns` (exact) and
   `frame` (the control tick: a gap is a frame your queue dropped, oldest first).
4. A brain (one at a time) sends `Intent`s: hover, waypoint, land, abort. Each gets an
   `IntentAck` (accepted, or the reason it was refused). A pilot on the suit side
   flies accepted goals, and its thrust always passes the safety limiter.
5. The suit ends a stream with `StreamClosed(reason)`.

A slow or paused client never slows the simulation: its frames wait in a bounded
queue that drops the oldest, and a client that takes no bytes for
`stall_timeout_s` is disconnected.

## `[abi]` messages and code generation

A message whose leading comment contains `[abi]` is also a plain C struct, used by
the native safety limiter and its Python binding, so neither keeps its own copy:

```bash
python protocol/codegen.py          # regenerate (needs protoc: brew install protobuf)
python protocol/codegen.py --check  # exit 1 if the committed outputs are stale
```

It writes committed files: `native/include/exosuit/protocol_v1.h` (C structs,
enums, field numbers and an X-macro of every struct), `gen/exosuit_v1_abi.json`
(the same layout, from which `backend/safety/abi.py` builds ctypes structs),
`gen/exosuit_v1.desc` (the whole schema, from which `backend/stream/messages.py`
builds the message classes) and `gen/exosuit_v1_released.json` (an append-only
ledger of every field and enum value). The library reports each struct's size and
the binding refuses to load on a mismatch.
`[abi]` messages may hold only double, uint64, bool, enums and other `[abi]`
messages, and no repeated or oneof fields.

`codegen.py` reads the descriptor set protoc writes, using only the protobuf
runtime's own descriptor types, so any runtime version works with any protoc: no
generated `suit_pb2` module is ever loaded.

## Rules

- A field number, once released, is never reused or changed in meaning. `codegen.py`
  enforces it: an edit that removes, renumbers or retypes a ledger entry is refused.
- Breaking changes go in a new package version (`exosuit.v2`), never in place.
- Units are SI and stated in every field's comment. Frame: Y is up (matches `UP_AXIS`).
- The HUD only reads. Commands come from the brain or an operator, and every
  command passes the safety limiter on the suit side before it reaches the physics.
