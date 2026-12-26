"""Channels keep one contract whatever the transport; a session always finishes its channel, saying why."""
import asyncio

import pytest
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from backend.stream.codec import JSON, PROTO
from backend.stream.framing import FrameError
from backend.stream.messages import ROLE_VIEWER, ClientMessage, ServerMessage, STREAM_ROLES
from backend.stream.testing import live_stream, run
from backend.stream.websocket import WebSocketChannel


class FakeConnection:
    """What WebSocketChannel uses of a websockets ServerConnection."""

    def __init__(self, incoming=(), send_delay_s=0.0):
        self.remote_address = ("127.0.0.1", 50000)
        self.incoming, self.sent, self.closed = list(incoming), [], None
        self.send_delay_s = send_delay_s

    async def recv(self):
        item = self.incoming.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, payload):
        await asyncio.sleep(self.send_delay_s)
        self.sent.append(payload)

    async def close(self, code, reason):
        self.closed = (code, reason)


def ended(code, reason=""):
    return Close(code, reason)


def test_a_normal_close_is_the_end_of_the_stream_and_an_abnormal_one_is_an_error():
    channel = WebSocketChannel(FakeConnection([ConnectionClosedOK(ended(1000), ended(1000), True)]), JSON, STREAM_ROLES)
    assert run(channel.receive(ClientMessage)) is None
    broken = WebSocketChannel(FakeConnection([ConnectionClosedError(None, None)]), JSON, STREAM_ROLES)
    with pytest.raises(FrameError, match="connection failed"):
        run(broken.receive(ClientMessage))


def test_payloads_go_one_per_message_in_order_and_a_stall_reports_false():
    connection = FakeConnection()
    channel = WebSocketChannel(connection, PROTO, STREAM_ROLES)
    assert run(channel.send([b"a", b"b", b"c"], 1.0)) and connection.sent == [b"a", b"b", b"c"]
    slow = WebSocketChannel(FakeConnection(send_delay_s=10.0), PROTO, STREAM_ROLES)
    assert run(channel.send([], 1.0)) and run(slow.send([b"x"], 0.05)) is False


def test_refusals_close_with_policy_violation_and_endings_normally():
    for refused, code in ((True, 1008), (False, 1000)):
        connection = FakeConnection()
        run(WebSocketChannel(connection, JSON, STREAM_ROLES).finish("why", refused))
        assert connection.closed == (code, "why")


class ScriptedChannel:
    """A transport whose receive() follows a script: messages, then an exception the server did not expect."""

    codec, roles, peer = PROTO, STREAM_ROLES, ("127.0.0.1", 1)

    def __init__(self, script):
        self.script, self.sent, self.finished = list(script), [], None

    async def receive(self, message_class):
        item = self.script.pop(0) if self.script else asyncio.Event()
        if isinstance(item, asyncio.Event):
            await item.wait()                              # silence: never returns
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, payloads, timeout_s):
        self.sent += [ServerMessage.FromString(p) for p in payloads]
        return True

    async def finish(self, reason, refused):
        self.finished = (reason, refused)


def subscribe():
    message = ClientMessage()
    message.subscribe.client_name, message.subscribe.role = "t", ROLE_VIEWER
    return message


def test_an_unexpected_failure_in_the_receiver_ends_the_session_with_its_reason(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            channel = ScriptedChannel([subscribe(), RuntimeError("socket library bug")])
            await asyncio.wait_for(stream.server.serve(channel), 10)
            return channel, stream.hub.count
    channel, count = run(go())
    assert channel.finished == ("the stream failed: RuntimeError: socket library bug", False)
    assert channel.sent[0].HasField("hello") and channel.sent[-1].closed.reason.startswith("the stream failed")
    assert count == 0


def test_the_channel_finishes_even_when_the_session_is_cancelled(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, _, __):
            channel = ScriptedChannel([subscribe()])
            task = asyncio.create_task(stream.server.serve(channel))
            while not channel.sent:
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return channel, stream.server.sessions
    channel, sessions = run(go())
    assert channel.finished is not None and not sessions
