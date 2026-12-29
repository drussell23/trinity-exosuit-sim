"""The stream over WebSocket: the TCP stream's handshake, limits and refusals, plus origin, path and codec checks."""
import asyncio
import json
import time

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from backend.stream import websocket as websocket_module
from backend.stream.client import StreamEnded, SuitClient
from backend.stream.codec import JSON, PROTO
from backend.stream.messages import ROLE_BRAIN, ROLE_VIEWER, ClientMessage, ServerMessage, enum_value
from backend.stream.testing import live_stream, run
from backend.stream.websocket import MAX_CLOSE_REASON_BYTES, WebSocketEndpoint, close_reason

ORIGIN = "http://localhost:8080"


def url(stream, path=None):
    endpoint = stream.server.websocket
    return f"ws://{endpoint.host}:{endpoint.port}{path or endpoint.path}"


def subscribe(codec, role=ROLE_VIEWER, rate=0.0):
    message = ClientMessage()
    message.subscribe.client_name, message.subscribe.role, message.subscribe.max_rate_hz = "hud", role, rate
    return codec.encode(message)


async def opened(stream, codec=JSON, origin=ORIGIN, **kwargs):
    return await connect(url(stream), subprotocols=[codec.subprotocol], origin=origin, **kwargs)


async def receive(socket, codec=JSON):
    return codec.decode(await asyncio.wait_for(socket.recv(), 10), ServerMessage)


async def until_closed(socket, codec=JSON):
    """Every message until the server closes: (kinds received, StreamClosed reason, close code)."""
    kinds, reason = [], None
    try:
        while True:
            message = await receive(socket, codec)
            kinds.append(message.WhichOneof("kind"))
            if message.HasField("closed"):
                reason = message.closed.reason
    except ConnectionClosed:
        pass
    return kinds, reason, socket.close_code


@pytest.mark.parametrize("codec", [JSON, PROTO], ids=["json", "proto"])
def test_each_codec_gets_the_attested_hello_then_telemetry(spec, envelope, config, codec):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            tcp = await SuitClient.connect(host, port, "unity", ROLE_VIEWER, max_rate_hz=20)
            socket = await opened(stream, codec)
            await socket.send(subscribe(codec, rate=20))
            hello, telemetry = await receive(socket, codec), await receive(socket, codec)
            await socket.close()
            await tcp.close()
            return hello.hello, tcp.hello, telemetry
    hello, tcp_hello, telemetry = run(go())
    assert hello == tcp_hello                                   # one server: the same facts, grant and depth
    assert telemetry.WhichOneof("kind") == "telemetry" and telemetry.telemetry.frame > 0


def test_json_is_text_and_proto_is_binary_on_the_wire(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            frames = []
            for codec in (JSON, PROTO):
                socket = await opened(stream, codec)
                await socket.send(subscribe(codec))
                frames.append(await asyncio.wait_for(socket.recv(), 10))
                await socket.close()
            return frames
    text, binary = run(go())
    assert isinstance(text, str) and json.loads(text)["hello"]["role"] == "STREAM_ROLE_VIEWER"
    assert isinstance(binary, bytes) and ServerMessage.FromString(binary).hello.role == ROLE_VIEWER


@pytest.mark.parametrize("change, status", [
    ({"origin": "http://evil.example"}, 403),                  # another web page on this machine
    ({"origin": "http://localhost:9999"}, 403),                # right host, wrong port: not the HUD
    ({"path": "/other"}, 404),
    ({"subprotocols": []}, 400),                               # a client must name the protocol it speaks
    ({"subprotocols": ["exosuit.v2.json"]}, 400),
])
def test_the_transport_refuses_before_any_session(spec, envelope, config, change, status):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            with pytest.raises(InvalidStatus) as refused:
                await connect(url(stream, change.get("path")), origin=change.get("origin", ORIGIN),
                              subprotocols=change.get("subprotocols", [JSON.subprotocol]))
            return refused.value.response.status_code, stream.hub.count
    assert run(go()) == (status, 0)


@pytest.mark.parametrize("allow_missing, admitted", [(True, True), (False, False)])
def test_a_client_without_an_origin_is_admitted_only_when_allowed(spec, envelope, config, allow_missing, admitted):
    config["websocket"]["allow_missing_origin"] = allow_missing

    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            try:
                socket = await opened(stream, origin=None)
            except InvalidStatus as refused:
                return refused.response.status_code
            await socket.close()
            return "open"
    assert run(go()) == ("open" if admitted else 403)


def test_a_brain_is_refused_over_websocket_unless_the_config_offers_it(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            socket = await opened(stream)
            await socket.send(subscribe(JSON, ROLE_BRAIN))
            return await until_closed(socket), stream.server.brain
    (kinds, reason, code), brain = run(go())
    assert kinds == ["closed"] and reason == "the brain role is not offered on this transport"
    assert code == 1008 and brain is None


def test_an_offered_brain_flies_a_hover_from_json(spec, envelope, config):
    config["websocket"]["roles"] = ["viewer", "brain"]
    config["stream"]["realtime_factor"] = 0.0

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, _, __):
            socket = await opened(stream)
            await socket.send(subscribe(JSON, ROLE_BRAIN))
            await receive(socket)                                       # hello
            await socket.send(json.dumps({"intent": {"sequence": "1", "hover": {"altitudeM": 4.0}}}))
            while (message := await receive(socket)).WhichOneof("kind") != "ack":
                pass
            last = await receive(socket)
            while last.telemetry.state.sim_time_s < 20.0:              # past what the socket buffered early on
                last = await receive(socket)
            await socket.close()
            return message.ack, last.telemetry
    ack, last = run(go())
    assert ack.accepted and ack.sequence == 1
    assert last.intent.kind == enum_value("IntentKind", "INTENT_KIND_HOVER") and abs(last.state.position_m.y - 4.0) < 0.3


def test_the_subscriber_limit_and_the_brain_seat_are_shared_by_both_transports(spec, envelope, config):
    config["stream"]["max_subscribers"] = 2
    config["websocket"]["roles"] = ["viewer", "brain"]

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, host, port):
            brain = await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            socket = await opened(stream)
            await socket.send(subscribe(JSON, ROLE_BRAIN))
            seat = await until_closed(socket)
            viewer = await opened(stream)
            await viewer.send(subscribe(JSON))
            await receive(viewer)
            with pytest.raises(StreamEnded, match="already has 2 subscribers"):
                await SuitClient.connect(host, port, "third", ROLE_VIEWER)
            await viewer.close()
            await brain.close()
            return seat
    kinds, reason, _ = run(go())
    assert kinds == ["closed"] and reason == "a brain is already connected"


@pytest.mark.parametrize("codec, first, reason", [
    (JSON, b"\x0a\x00", "bad handshake frame: exosuit.v1.json carries text messages only"),
    (PROTO, "{}", "bad handshake frame: exosuit.v1.proto carries binary messages only"),
    (JSON, "{not json", "bad handshake frame: message does not parse"),
    (JSON, json.dumps({"subscribe": {"role": "STREAM_ROLE_PILOT"}}), "bad handshake frame: message does not parse"),
    (JSON, json.dumps({"intent": {"sequence": "1", "land": {}}}), "the first message must be Subscribe"),
], ids=["binary-on-json", "text-on-proto", "not-json", "unknown-enum", "intent-first"])
def test_a_bad_handshake_is_refused_with_the_reason(spec, envelope, config, codec, first, reason):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            socket = await opened(stream, codec)
            await socket.send(first)
            return await until_closed(socket, codec), stream.hub.count
    (kinds, said, code), count = run(go())
    assert kinds == ["closed"] and said.startswith(reason) and code == 1008 and count == 0


def test_a_malformed_message_after_subscribe_ends_the_stream_saying_why(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            socket = await opened(stream)
            await socket.send(subscribe(JSON))
            await socket.send(b"\x0a\x00")                              # binary on the JSON subprotocol
            return await until_closed(socket)
    kinds, reason, code = run(go())
    assert kinds[0] == "hello" and code == 1000
    assert reason == "bad frame from client: exosuit.v1.json carries text messages only"


def test_silence_after_connecting_is_refused_at_the_handshake_timeout(spec, envelope, config):
    config["stream"]["handshake_timeout_s"] = 0.3

    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            return await until_closed(await opened(stream))
    assert run(go()) == (["closed"], "no Subscribe within the handshake timeout", 1008)


def test_an_oversized_message_ends_the_session_and_frees_its_seat(spec, envelope, config):
    config["websocket"]["roles"] = ["viewer", "brain"]

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, _, __):
            socket = await opened(stream)
            await socket.send(subscribe(JSON, ROLE_BRAIN))
            await receive(socket)
            await socket.send("x" * (config["stream"]["max_frame_bytes"] + 1))
            _, __, code = await until_closed(socket)
            for _ in range(300):
                if stream.hub.count == 0 and stream.server.brain is None:
                    break
                await asyncio.sleep(0.01)
            return code, stream.hub.count, stream.server.brain
    code, count, brain = run(go())
    assert code == 1009 and count == 0 and brain is None       # 1009: message too big


def test_after_subscribe_only_intents_are_accepted(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            socket = await opened(stream)
            await socket.send(subscribe(JSON))
            await socket.send(subscribe(JSON))
            return await until_closed(socket)
    kinds, reason, code = run(go())
    assert kinds[0] == "hello" and kinds[-1] == "closed" and code == 1000
    assert reason == "after Subscribe, a client may send only intents"


def test_a_stalled_websocket_client_is_dropped_and_never_slows_the_simulation(spec, envelope, config, monkeypatch):
    config["stream"]["realtime_factor"] = 0.0
    config["stream"]["stall_timeout_s"] = 0.5
    real_send_all = websocket_module.WebSocketChannel._send_all

    async def stalled(self, payloads):
        if self.peer[1] in stalled_ports:
            await asyncio.sleep(3600)                       # a peer whose socket takes nothing
        await real_send_all(self, payloads)
    stalled_ports: set = set()
    monkeypatch.setattr(websocket_module.WebSocketChannel, "_send_all", stalled)

    async def rate(stream, seconds=0.6):
        before, start = stream.runner.loop.ticks, time.monotonic()
        await asyncio.sleep(seconds)
        return (stream.runner.loop.ticks - before) / (time.monotonic() - start)

    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            baseline = await rate(stream)
            socket = await opened(stream)
            stalled_ports.add(socket.local_address[1])
            await socket.send(subscribe(JSON))
            during = await rate(stream)
            for _ in range(300):
                if stream.hub.count == 0:
                    break
                await asyncio.sleep(0.01)
            await socket.close()
            return baseline, during, stream.hub.count
    baseline, during, count = run(go())
    assert during > 0.5 * baseline, (baseline, during)
    assert count == 0


def test_shutdown_tells_every_websocket_client_why(spec, envelope, config):
    async def go():
        manager = live_stream(spec, envelope, config)
        stream, _, __ = await manager.__aenter__()
        socket = await opened(stream)
        await socket.send(subscribe(JSON))
        await receive(socket)
        closing = asyncio.create_task(until_closed(socket))
        await manager.__aexit__(None, None, None)
        return await closing
    kinds, reason, code = run(go())
    assert kinds[-1] == "closed" and reason == "the suit stream is shutting down" and code == 1000


def test_websocket_can_be_turned_off(spec, envelope, config):
    config["websocket"]["enabled"] = False

    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            client = await SuitClient.connect(host, port, "unity", ROLE_VIEWER)
            await client.close()
            return stream.server.websocket, len(stream.server.listeners)
    assert run(go()) == (None, 1)


def test_close_reasons_fit_a_close_frame_without_splitting_a_character():
    long = "é" * 100                                                  # 200 bytes
    cut = close_reason(long)
    assert len(cut.encode()) <= MAX_CLOSE_REASON_BYTES and long.startswith(cut) and cut
    assert close_reason("short") == "short"


def test_endpoint_urls_bracket_ipv6_hosts():
    assert WebSocketEndpoint("127.0.0.1", 1, "/s", ()).url == "ws://127.0.0.1:1/s"
    assert WebSocketEndpoint("::1", 2, "/s", ()).url == "ws://[::1]:2/s"
