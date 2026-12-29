"""The live stream over real sockets: attested handshake, typed intents, refusals with reasons, no stalls."""
import asyncio
import hashlib
import socket
import time

import pytest

from backend.sim3d.export import spec_digest
from backend.sim3d.model import to_xml
from backend.stream import server as server_module
from backend.stream.client import StreamEnded, SuitClient, intent
from backend.stream.framing import frame, read_frame, varint
from backend.stream.messages import PROTOCOL_VERSION, ROLE_BRAIN, ROLE_VIEWER, ClientMessage, ServerMessage, enum_value
from backend.stream.server import is_loopback

from backend.stream.testing import live_stream, run


async def raw(host, port, payload: bytes, limit=65536):
    """Send raw bytes; the first message back (or None)."""
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(payload)
    try:
        return await asyncio.wait_for(read_frame(reader, ServerMessage, limit), 10)
    finally:
        writer.close()


def subscribe(role=ROLE_VIEWER, rate=0.0):
    message = ClientMessage()
    message.subscribe.client_name, message.subscribe.role, message.subscribe.max_rate_hz = "t", role, rate
    return frame(message)


def test_the_hello_attests_exactly_what_is_flying(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (_, host, port):
            client = await SuitClient.connect(host, port, "unity", ROLE_VIEWER, max_rate_hz=60)
            hello = client.hello
            await client.close()
            return hello
    hello = run(go())
    assert hello.protocol_version == PROTOCOL_VERSION
    assert hello.envelope_sha256 == spec_digest(envelope) and hello.suit_spec_sha256 == spec_digest(spec)
    assert hello.model_sha256 == hashlib.sha256(to_xml(spec).encode()).hexdigest()
    assert hello.control_period_ns == round(spec["simulation_3d"]["control_dt_s"] * 1e9)
    assert hello.physics_period_ns == round(spec["simulation_3d"]["physics_dt_s"] * 1e9)
    assert hello.rate_hz == 60 and hello.role == ROLE_VIEWER and hello.queue_depth == config["stream"]["queue_depth"]


@pytest.mark.parametrize("wanted, role, granted", [
    (0.0, ROLE_VIEWER, 60.0),        # 0 asks for the cap
    (500.0, ROLE_VIEWER, 60.0),      # never above the role's cap
    (15.0, ROLE_VIEWER, 15.0),
    (1000.0, ROLE_BRAIN, 100.0),     # never above the control rate
])
def test_rates_are_granted_within_the_caps(spec, envelope, config, wanted, role, granted):
    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (_, host, port):
            client = await SuitClient.connect(host, port, "c", role, max_rate_hz=wanted)
            await client.close()
            return client.hello.rate_hz
    assert run(go()) == granted


@pytest.mark.parametrize("payload, reason", [
    (b"", "no Subscribe within the handshake timeout"),
    (varint(10 ** 9), "bad handshake frame"),
    (varint(3) + b"\xff\xff\xff", "bad handshake frame"),
    (frame(ClientMessage(intent=intent(1, land={}))), "the first message must be Subscribe"),
    (subscribe(role=7), "unknown role"),
    (subscribe(rate=float("nan")), "max_rate_hz must be a finite number"),
    (subscribe(rate=-5.0), "max_rate_hz must be a finite number"),
])
def test_a_bad_handshake_is_refused_with_the_reason(spec, envelope, config, payload, reason):
    config["stream"]["handshake_timeout_s"] = 0.3

    async def go():
        async with live_stream(spec, envelope, config) as (_, host, port):
            return await raw(host, port, payload)
    reply = run(go())
    assert reply.WhichOneof("kind") == "closed" and reason in reply.closed.reason


def test_the_server_survives_abuse_and_serves_the_next_client(spec, envelope, config):
    config["stream"]["handshake_timeout_s"] = 0.3

    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            for junk in (b"\xff" * 64, varint(10 ** 9), b"\x00"):
                await raw(host, port, junk)
            client = await SuitClient.connect(host, port, "after", ROLE_VIEWER)
            telemetry = await client.telemetry()
            await client.close()
            return telemetry, stream.hub.count
    telemetry, _ = run(go())
    assert telemetry.frame > 0


def test_no_brain_flies_the_point_mass_suit_and_viewers_still_watch(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            viewer = await SuitClient.connect(host, port, "hud", ROLE_VIEWER)
            with pytest.raises(StreamEnded, match="no brain may connect: this stream flies the simplified point-mass suit"):
                await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            telemetry = await viewer.telemetry()
            await viewer.close()
            return telemetry, stream.server.brain, stream.runner.goal.sequence
    telemetry, brain, sequence = run(go())
    assert telemetry.frame > 0 and brain is None and sequence == 0


def test_one_brain_at_a_time_and_the_seat_frees_when_it_leaves(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, host, port):
            first = await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            with pytest.raises(StreamEnded, match="a brain is already connected"):
                await SuitClient.connect(host, port, "imposter", ROLE_BRAIN)
            await first.close()
            for _ in range(200):
                if stream.server.brain is None:
                    break
                await asyncio.sleep(0.01)
            second = await SuitClient.connect(host, port, "brain-two", ROLE_BRAIN)
            await second.close()
    run(go())


def test_brains_from_other_machines_are_refused_unless_allowed():
    assert is_loopback(("127.0.0.1", 1)) and is_loopback(("::1", 1, 0, 0)) and is_loopback(("::ffff:127.0.0.1", 1))
    assert not is_loopback(("192.168.1.20", 1)) and not is_loopback(("10.0.0.1", 1)) and not is_loopback(None)


def test_a_remote_peer_gets_no_brain_seat(spec, envelope, config, monkeypatch):
    monkeypatch.setattr(server_module, "is_loopback", lambda peer: False)

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (_, host, port):
            with pytest.raises(StreamEnded, match="only from this machine"):
                await SuitClient.connect(host, port, "remote", ROLE_BRAIN)
            viewer = await SuitClient.connect(host, port, "remote-hud", ROLE_VIEWER)   # viewers may watch
            await viewer.close()
    run(go())


def test_subscribers_beyond_the_limit_are_refused(spec, envelope, config):
    config["stream"]["max_subscribers"] = 2

    async def go():
        async with live_stream(spec, envelope, config) as (_, host, port):
            clients = [await SuitClient.connect(host, port, f"c{i}", ROLE_VIEWER) for i in range(2)]
            with pytest.raises(StreamEnded, match="already has 2 subscribers"):
                await SuitClient.connect(host, port, "c3", ROLE_VIEWER)
            for client in clients:
                await client.close()
    run(go())


def test_a_brain_flies_a_hover_and_telemetry_shows_it(spec, envelope, config):
    config["stream"]["realtime_factor"] = 0.0

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, host, port):
            brain = await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            ack = await brain.send_intent(intent(1, hover={"altitude_m": 6.0}))
            refused = await brain.send_intent(intent(2, hover={"altitude_m": -3.0}))
            while stream.runner.loop.ticks < 2500:
                await asyncio.sleep(0.05)
            last = None
            for _ in range(5):
                last = await brain.telemetry()
            await brain.close()
            return ack, refused, last
    ack, refused, last = run(go())
    assert ack.accepted and ack.sequence == 1
    assert not refused.accepted and "outside the envelope" in refused.reason
    assert last.intent.sequence == 1 and last.intent.kind == enum_value("IntentKind", "INTENT_KIND_HOVER")
    assert abs(last.state.position_m.y - 6.0) < 0.2 and abs(last.intent.target_m.y - 6.0) < 1e-12
    assert last.safety.mode == enum_value("Mode", "MODE_NOMINAL")


def test_viewers_cannot_steer(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            viewer = await SuitClient.connect(host, port, "hud", ROLE_VIEWER)
            ack = await viewer.send_intent(intent(1, abort={"reason": "click"}))
            await viewer.close()
            return ack, stream.runner.goal.kind
    ack, kind = run(go())
    assert not ack.accepted and "viewers cannot send intents" in ack.reason
    assert kind.name == "PARKED"


def test_frames_arrive_in_order_and_gaps_are_drops(spec, envelope, config):
    config["stream"]["realtime_factor"] = 0.0

    async def go():
        async with live_stream(spec, envelope, config) as (_, host, port):
            client = await SuitClient.connect(host, port, "unity", ROLE_VIEWER, queue_depth=100_000)
            received = [await client.telemetry() for _ in range(60)]
            await client.close()
            return received
    received = run(go())
    numbers = [t.frame for t in received]
    times = [t.sim_time_ns for t in received]
    assert numbers == sorted(set(numbers)) and times == sorted(set(times))
    assert all(t.sim_time_ns == t.frame * 10_000_000 for t in received)


def stall_writes_to(monkeypatch, ports: set) -> None:
    """Writers whose peer port is in `ports` never drain: a socket that accepts no more bytes."""
    real_drain = asyncio.StreamWriter.drain

    async def drain(self):
        if self.get_extra_info("peername")[1] in ports:
            await asyncio.sleep(3600)
        return await real_drain(self)
    monkeypatch.setattr(asyncio.StreamWriter, "drain", drain)


async def tick_rate(stream, seconds=0.6):
    before, start = stream.runner.loop.ticks, time.monotonic()
    await asyncio.sleep(seconds)
    return (stream.runner.loop.ticks - before) / (time.monotonic() - start)


def test_a_stalled_client_is_dropped_and_never_slows_the_simulation(spec, envelope, config, monkeypatch):
    """The stalled client's socket never accepts bytes: its sender gives up; the loop keeps its pace."""
    config["stream"]["realtime_factor"] = 0.0
    config["stream"]["stall_timeout_s"] = 0.5
    stalled_ports = set()
    stall_writes_to(monkeypatch, stalled_ports)
    rate = tick_rate

    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (stream, host, port):
            baseline = await rate(stream)
            reader, writer = await asyncio.open_connection(host, port)
            stalled_ports.add(writer.get_extra_info("sockname")[1])
            writer.write(subscribe(ROLE_BRAIN))
            during = await rate(stream)
            for _ in range(300):
                if stream.hub.count == 0 and stream.server.brain is None:
                    break
                await asyncio.sleep(0.01)
            writer.close()
            return baseline, during, stream.hub.count, stream.server.brain
    baseline, during, count, brain = run(go())
    assert during > 0.5 * baseline, (baseline, during)
    assert count == 0 and brain is None                  # dropped, and the brain seat freed


def test_brain_loss_policy_abort_hands_the_suit_to_the_failsafe(spec, envelope, config):
    config["intents"]["on_brain_lost"] = "abort"

    async def go():
        async with live_stream(spec, envelope, config, start=(0.0, 10.0, 0.0), brain_on_point_mass=True) as (stream, host, port):
            brain = await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            ack = await brain.send_intent(intent(1, hover={"altitude_m": 10.0}))
            assert ack.accepted, ack.reason
            await brain.close()
            for _ in range(300):
                if stream.runner.goal.kind.name == "ABORT":
                    break
                await asyncio.sleep(0.01)
            return stream.runner.goal.kind.name
    assert run(go()) == "ABORT"


def test_brain_loss_policy_continue_keeps_flying_the_last_goal(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config, start=(0.0, 10.0, 0.0), brain_on_point_mass=True) as (stream, host, port):
            brain = await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
            ack = await brain.send_intent(intent(1, land={}))
            assert ack.accepted, ack.reason
            await brain.close()
            for _ in range(100):
                if stream.server.brain is None:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            return stream.runner.goal
    goal = run(go())
    assert goal.kind.name == "LAND" and goal.sequence == 1


def test_a_client_sending_junk_after_subscribe_is_told_why(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config, brain_on_point_mass=True) as (_, host, port):
            reader, writer = await asyncio.open_connection(host, port)
            writer.write(subscribe(ROLE_BRAIN) + frame(ClientMessage(subscribe=ClientMessage().subscribe)))
            reasons = []
            while (message := await asyncio.wait_for(read_frame(reader, ServerMessage, 65536), 10)) is not None:
                if message.WhichOneof("kind") == "closed":
                    reasons.append(message.closed.reason)
                    break
            writer.close()
            return reasons
    assert run(go()) == ["after Subscribe, a client may send only intents"]


def test_shutdown_tells_every_client(spec, envelope, config):
    async def go():
        stream_cm = live_stream(spec, envelope, config)
        stream, host, port = await stream_cm.__aenter__()
        client = await SuitClient.connect(host, port, "hud", ROLE_VIEWER)
        await stream_cm.__aexit__(None, None, None)
        for _ in range(200):
            if client.closed_reason:
                break
            await asyncio.sleep(0.01)
        await client.close()
        return client.closed_reason
    assert run(go()) == "the suit stream is shutting down"
