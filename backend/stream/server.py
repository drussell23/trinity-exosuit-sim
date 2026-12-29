"""
server.py -- the suit's stream: Subscribe -> StreamHello -> Telemetry (+ intents for the brain).

One StreamServer owns admission (roles, rate grants, the subscriber limit, the
single brain seat) and every Session; transports only carry bytes. The TCP
listener is here; websocket.py adds the WebSocket listener for browsers. Both
hand a Channel (channel.py) to serve(), so a client gets the same handshake,
limits and refusals whichever way it connected, and all share one hub.

Per session, two tasks share nothing with the simulation thread but the
subscription's bounded queue:
- the sender drains the queue (oldest first) and any control messages (acks,
  StreamClosed) and hands them to the channel in one batch, which gives up after
  stall_timeout_s: a client that takes nothing for that long is disconnected;
- the receiver reads the brain's intents, passes each through its IntentGate,
  hands accepted goals to the runner and queues the ack.
Every refusal says why: the client gets StreamClosed(reason) or IntentAck(reason).
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol

from ..sim3d.export import spec_digest
from ..sim3d.loop import LiveLoop
from ..sim3d.model import to_xml
from ..sim3d.pilot import GoalKind, GoalRequest
from .channel import Channel, TcpChannel
from .codec import Payload
from .encode import payload
from .framing import FrameError
from .hub import Hub, Subscription
from .intents import IntentGate
from .messages import PROTOCOL_VERSION, ROLE_BRAIN, ROLE_VIEWER, ClientMessage, ServerMessage
from .runner import SuitRunner

ROLE_NAMES = {ROLE_VIEWER: "viewer", ROLE_BRAIN: "brain"}


@dataclass(frozen=True)
class SuitFacts:
    """What is flying, sent in every StreamHello."""

    envelope_sha256: str
    model_sha256: str
    suit_spec_sha256: str
    physics_period_ns: int
    control_period_ns: int


def suit_facts(spec: Mapping[str, Any], envelope: Mapping[str, float]) -> SuitFacts:
    timing = spec["simulation_3d"]
    return SuitFacts(spec_digest(envelope), hashlib.sha256(to_xml(spec).encode()).hexdigest(), spec_digest(spec),
                     round(timing["physics_dt_s"] * 1e9), round(timing["control_dt_s"] * 1e9))


class Refused(Exception):
    """End this connection; the message is sent to the client as StreamClosed.reason."""


def is_loopback(peer: Any) -> bool:
    try:
        address = ipaddress.ip_address(peer[0])
    except (TypeError, ValueError, IndexError):
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return (mapped or address).is_loopback


def closed_message(reason: str) -> Any:
    message = ServerMessage()
    message.closed.reason = reason
    return message


class Listener(Protocol):
    """A transport's accept loop: stop taking connections, then wait until it is fully down."""

    def stop_accepting(self) -> None: ...

    async def wait_closed(self) -> None: ...


class TcpListener:
    def __init__(self, server: "StreamServer"):
        self.server = server
        self._server: Optional[asyncio.base_events.Server] = None

    async def start(self, host: str, port: int) -> tuple[str, int]:
        self._server = await asyncio.start_server(self._connection, host, port)
        return self._server.sockets[0].getsockname()[:2]

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await self.server.serve(TcpChannel(reader, writer, self.server.stream["max_frame_bytes"]))

    def stop_accepting(self) -> None:
        if self._server is not None:
            self._server.close()

    async def wait_closed(self) -> None:
        if self._server is not None:
            await self._server.wait_closed()


class StreamServer:
    def __init__(self, config: Mapping[str, Any], envelope: Mapping[str, float], runner: SuitRunner,
                 hub: Hub, facts: SuitFacts, *, brain_on_point_mass: bool = False):
        self.config = config
        self.brain_may_fly = brain_on_point_mass or isinstance(runner.loop, LiveLoop)
        self.stream, self.intents = config["stream"], config["intents"]
        self.envelope, self.runner, self.hub, self.facts = envelope, runner, hub, facts
        self.control_rate_hz = 1e9 / facts.control_period_ns
        self.brain: Optional["Session"] = None
        self.sessions: set[asyncio.Task] = set()
        self.listeners: list[Listener] = []
        self.websocket: Any = None  # websocket.WebSocketEndpoint once listening, else None

    async def start(self) -> tuple[str, int]:
        """Listen on every configured transport; the TCP address (the WebSocket one is self.websocket)."""
        tcp = TcpListener(self)
        address = await tcp.start(self.stream["host"], self.stream["port"])
        self.listeners.append(tcp)
        if self.config["websocket"]["enabled"]:
            from .websocket import WebSocketListener  # the websockets library loads only when used
            listener = WebSocketListener(self, self.config["websocket"], self.intents["burst"])
            self.websocket = await listener.start()
            self.listeners.append(listener)
        return address

    async def close(self, reason: str = "the suit stream is shutting down") -> None:
        """Stop accepting, tell every client why, give their senders the stall timeout, then close."""
        for listener in self.listeners:
            listener.stop_accepting()
        self.hub.close_all(reason)
        if self.sessions:
            await asyncio.wait(self.sessions, timeout=self.stream["stall_timeout_s"])
        for listener in self.listeners:
            await listener.wait_closed()

    async def serve(self, channel: Channel) -> None:
        """One client, from its Subscribe to its last byte, on any transport; the channel always finishes."""
        task = asyncio.current_task()
        self.sessions.add(task)  # type: ignore[arg-type]
        reason, refused = "the stream ended unexpectedly", False
        try:
            reason, refused = await self._serve(channel)
        finally:
            self.sessions.discard(task)  # type: ignore[arg-type]
            await channel.finish(reason, refused)

    async def _serve(self, channel: Channel) -> tuple[str, bool]:
        """Why the stream ended, and whether it was a refusal (before any StreamHello)."""
        try:
            session = await self._admit(channel)
        except Refused as refusal:
            reason = str(refusal)
            await channel.send([channel.codec.encode(closed_message(reason))], self.stream["stall_timeout_s"])
            return reason, True
        return await session.run(), False

    async def _subscribe_message(self, channel: Channel) -> Any:
        try:
            message = await asyncio.wait_for(channel.receive(ClientMessage), self.stream["handshake_timeout_s"])
        except asyncio.TimeoutError:
            raise Refused("no Subscribe within the handshake timeout") from None
        except FrameError as error:
            raise Refused(f"bad handshake frame: {error}") from None
        if message is None or message.WhichOneof("kind") != "subscribe":
            raise Refused("the first message must be Subscribe")
        return message.subscribe

    def _grant(self, subscribe: Any, channel: Channel) -> tuple[int, float]:
        role = subscribe.role
        if role not in ROLE_NAMES:
            raise Refused(f"unknown role {role}")
        if role not in channel.roles:
            raise Refused(f"the {ROLE_NAMES[role]} role is not offered on this transport")
        if self.hub.count >= self.stream["max_subscribers"]:
            raise Refused(f"the suit already has {self.stream['max_subscribers']} subscribers")
        if role == ROLE_BRAIN and not self.brain_may_fly:  # a goal safe for one ideal push may not be for four thrusters
            raise Refused("no brain may connect: this stream flies the simplified point-mass suit, not the four thrusters")
        if role == ROLE_BRAIN and not (self.stream["brain_from_remote"] or is_loopback(channel.peer)):
            raise Refused("brains may connect only from this machine")
        if role == ROLE_BRAIN and self.brain is not None:
            raise Refused("a brain is already connected")
        wanted = subscribe.max_rate_hz
        if not math.isfinite(wanted) or wanted < 0:
            raise Refused(f"max_rate_hz must be a finite number >= 0, got {wanted}")
        cap = min(self.stream["max_rate_hz"][ROLE_NAMES[role]], self.control_rate_hz)
        return role, min(wanted, cap) if wanted > 0 else cap

    async def _admit(self, channel: Channel) -> "Session":
        subscribe = await self._subscribe_message(channel)
        role, rate_hz = self._grant(subscribe, channel)
        session = Session(self, channel, role, rate_hz)
        if role == ROLE_BRAIN:
            self.brain = session
        return session

    def hello(self, session: "Session") -> Any:
        message = ServerMessage()
        hello, facts = message.hello, self.facts
        hello.protocol_version = PROTOCOL_VERSION
        hello.envelope_sha256, hello.model_sha256 = facts.envelope_sha256, facts.model_sha256
        hello.suit_spec_sha256 = facts.suit_spec_sha256
        hello.physics_period_ns, hello.control_period_ns = facts.physics_period_ns, facts.control_period_ns
        hello.rate_hz, hello.role, hello.queue_depth = session.rate_hz, session.role, self.stream["queue_depth"]
        return message

    def brain_left(self, session: "Session") -> None:
        if self.brain is not session:
            return
        self.brain = None
        if self.intents["on_brain_lost"] == "abort":
            self.runner.submit(GoalRequest(GoalKind.ABORT))


class Session:
    def __init__(self, server: StreamServer, channel: Channel, role: int, rate_hz: float):
        self.server, self.channel, self.codec = server, channel, channel.codec
        self.role, self.rate_hz = role, rate_hz
        self.gate = IntentGate(server.envelope, server.intents) if role == ROLE_BRAIN else None
        self._event = asyncio.Event()
        self._control: deque[Any] = deque([server.hello(self)])
        self._event.set()
        loop = asyncio.get_running_loop()
        wake = lambda: loop.call_soon_threadsafe(self._event.set)  # noqa: E731
        self.subscription: Subscription = server.hub.subscribe(server.stream["queue_depth"], rate_hz, wake)

    def push(self, message: Any) -> None:
        self._control.append(message)
        self._event.set()

    async def run(self) -> str:
        """The session lasts as long as its sender; the receiver ends it by closing the subscription.

        Returns why it ended."""
        receiver = asyncio.create_task(self._receive())
        try:
            return await self._send()
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            self.server.hub.unsubscribe(self.subscription)
            self.server.brain_left(self)

    def _outgoing(self) -> tuple[list[Payload], Optional[str]]:
        """Everything due now, in order, in this session's codec, and the reason the stream ends after it."""
        encode, health = self.codec.encode, self.server.runner.loop.health
        parts = [encode(self._control.popleft()) for _ in range(len(self._control))]
        parts += [payload(f, self.codec, health) for f in self.subscription.take()]
        reason = self.subscription.close_reason
        if reason is not None:
            parts.append(encode(closed_message(reason)))
        return parts, reason

    async def _send(self) -> str:
        stall = self.server.stream["stall_timeout_s"]
        while True:
            await self._event.wait()
            self._event.clear()
            parts, reason = self._outgoing()
            if not await self.channel.send(parts, stall):
                return "the client stopped taking telemetry"
            if reason is not None:
                return reason

    async def _receive(self) -> None:
        """Whatever ends the reading, the sender is told why and ends the session (never a silent dead reader)."""
        try:
            reason = await self._read_intents()
        except Exception as error:  # noqa: BLE001 -- a transport failure the channel did not translate
            reason = f"the stream failed: {type(error).__name__}: {error}"
        self.subscription.close(reason)

    async def _read_intents(self) -> str:
        """Ack every intent until the client stops; the reason the stream ends."""
        while True:
            try:
                message = await self.channel.receive(ClientMessage)
            except FrameError as error:
                return f"bad frame from client: {error}"
            if message is None:
                return "the client closed the stream"
            if message.WhichOneof("kind") != "intent":
                return "after Subscribe, a client may send only intents"
            self.push(self._ack(message.intent))

    def _ack(self, intent: Any) -> Any:
        message = ServerMessage()
        message.ack.sequence = intent.sequence
        if self.gate is None:
            message.ack.reason = "viewers cannot send intents"
            return message
        latest = self.server.runner.latest  # the published frame: never the world the simulation thread is stepping
        if latest is None:
            message.ack.reason = "the suit has not flown its first tick yet"
            return message
        result = self.gate.check(intent, latest.tick.state.position_m)
        if isinstance(result, str):
            message.ack.reason = result
        else:
            self.server.runner.submit(result)
            message.ack.accepted = True
        return message
