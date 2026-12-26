"""config/telemetry.yaml fails closed; frames are protobuf-delimited and read fail-closed."""
import asyncio
import copy

import pytest

from backend.stream.config import StreamConfigError, load_stream_config, validate_stream_config
from backend.stream.framing import FrameError, frame, read_frame, varint
from backend.stream.messages import ClientMessage, ServerMessage

SHIPPED = load_stream_config()


def changed(path, value):
    values = copy.deepcopy(SHIPPED)
    *parents, key = path
    target = values
    for parent in parents:
        target = target[parent]
    if value is KeyError:
        del target[key]
    else:
        target[key] = value
    return values


@pytest.mark.parametrize("path, value, reason", [
    (("stream", "port"), 70000, "stream.port"),
    (("stream", "port"), 1.5, "stream.port"),
    (("stream", "brain_from_remote"), 1, "true or false"),       # 1 == True in Python: refused anyway
    (("stream", "brain_from_remote"), "yes", "true or false"),
    (("stream", "queue_depth"), 0, "stream.queue_depth"),
    (("stream", "realtime_factor"), -1.0, "realtime_factor"),
    (("stream", "max_rate_hz", "viewer"), 0.0, "max_rate_hz.viewer"),
    (("stream", "max_rate_hz", "viewer"), float("nan"), "finite"),
    (("stream", "host"), "  ", "stream.host"),
    (("intents", "on_brain_lost"), "panic", "on_brain_lost"),
    (("pilot", "tilt_fraction"), 0.0, "tilt_fraction"),
    (("pilot", "turn_rate_fraction"), 1.0, "turn_rate_fraction"),    # at the limit itself, the failsafe
    (("pilot", "damping_ratio"), KeyError, "missing"),
    (("stream", "colour"), "blue", "unknown"),
    (("websocket", "path"), "exosuit", "websocket.path"),
    (("websocket", "allowed_origins"), ["http://localhost:8080/"], r"allowed_origins\[0\]"),     # a path: not an origin
    (("websocket", "allowed_origins"), ["localhost:8080"], r"allowed_origins\[0\]"),
    (("websocket", "allowed_origins"), ["http://LOCALHOST:8080"], r"allowed_origins\[0\]"),      # browsers send lower case
    (("websocket", "allowed_origins"), ["http://localhost:99999"], r"allowed_origins\[0\]"),
    (("websocket", "allowed_origins"), ["ftp://localhost"], r"allowed_origins\[0\]"),
    (("websocket", "allowed_origins"), ["http://a.test", "http://a.test"], "twice"),
    (("websocket", "roles"), [], "websocket.roles"),
    (("websocket", "roles"), ["pilot"], r"websocket.roles\[0\]"),
    (("websocket", "roles"), ["viewer", "viewer"], "twice"),
    (("websocket", "discovery_file"), "/tmp/endpoint.json", "discovery_file"),
    (("websocket", "discovery_file"), "../outside.json", "discovery_file"),
    (("websocket", "port"), SHIPPED["stream"]["port"], "also stream.port"),
    (("websocket", "ping_timeout_s"), 0.0, "ping_timeout_s"),
    (("hud", "reconnect_max_s"), 0.1, "reconnect_max_s must be >="),
    (("hud", "stale_after_periods"), 0.5, "stale_after_periods"),
])
def test_a_bad_config_is_refused_naming_the_key(path, value, reason):
    with pytest.raises(StreamConfigError, match=reason):
        validate_stream_config(changed(path, value))


def test_an_unreadable_config_is_refused(tmp_path):
    (tmp_path / "t.yaml").write_text("stream: [unclosed")
    with pytest.raises(StreamConfigError, match="cannot read"):
        load_stream_config(tmp_path / "t.yaml")


def _read(data: bytes, message_class=ClientMessage, limit=1024):
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await read_frame(reader, message_class, limit)
    return asyncio.run(go())


@pytest.mark.parametrize("value", [0, 1, 127, 128, 300, 16383, 16384, 2 ** 35, 2 ** 64 - 1])
def test_varints_match_protobufs_own_encoding(value):
    from google.protobuf.internal.encoder import _VarintBytes
    assert varint(value) == _VarintBytes(value)


def test_a_frame_round_trips():
    message = ServerMessage()
    message.telemetry.sim_time_ns = 123456789
    assert _read(frame(message), ServerMessage).telemetry.sim_time_ns == 123456789


def test_a_clean_end_between_frames_is_not_an_error():
    assert _read(b"") is None


@pytest.mark.parametrize("data, reason", [
    (varint(5000) + b"x", "over the 1024-byte limit"),       # refused from the length alone
    (b"\xff" * 11, "over the|longer than ten"),
    (b"\x80", "inside a frame length"),
    (varint(10) + b"abc", "inside a frame"),
    (varint(3) + b"\xff\xff\xff", "does not parse"),
])
def test_bad_frames_are_refused(data, reason):
    with pytest.raises(FrameError, match=reason):
        _read(data)


def test_an_eleven_byte_varint_is_refused_even_under_a_huge_limit():
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(b"\x80" * 10 + b"\x01")
        reader.feed_eof()
        return await read_frame(reader, ClientMessage, 2 ** 80)
    with pytest.raises(FrameError, match="longer than ten bytes"):
        asyncio.run(go())


def test_a_shared_port_is_fine_when_either_side_picks_a_free_one_or_websocket_is_off():
    for path, value in ((("stream", "port"), 0), (("websocket", "enabled"), False)):
        values = changed(path, value)
        values["websocket"]["port"] = values["stream"]["port"]
        assert validate_stream_config(values)["websocket"]["port"] == values["stream"]["port"]
