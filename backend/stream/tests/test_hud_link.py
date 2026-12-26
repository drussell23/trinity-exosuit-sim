"""The HUD's js/suit-link.js, run in Node against the real stream: discovery, handshake, JSON telemetry, view maths."""
import asyncio
import contextlib
import json
import shutil

import pytest

from backend.safety.abi import REPO_ROOT
from backend.stream.discovery import document, publish
from backend.stream.testing import live_stream, run

NODE = shutil.which("node")
DRIVER = REPO_ROOT / "frontend" / "web" / "tests" / "link-driver.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


@contextlib.asynccontextmanager
async def driver(discovery, frames):
    """The Node driver as a child that is always ended and reaped on the way out: pass, fail or deadline."""
    process = await asyncio.create_subprocess_exec(NODE, str(DRIVER), str(discovery), str(frames),
                                                   stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


async def drive(discovery, frames, timeout_s=30.0):
    async with driver(discovery, frames) as process:
        out, err = await asyncio.wait_for(process.communicate(), timeout_s)
    assert process.returncode == 0, err.decode()
    return [json.loads(line) for line in out.decode().splitlines()]


def test_the_hud_link_finds_the_stream_and_reads_it(spec, envelope, config, tmp_path):
    discovery = tmp_path / "endpoint.json"

    async def go():
        async with live_stream(spec, envelope, config, start=(0.0, 5.0, 0.0)) as (stream, host, port):
            publish(discovery, document(stream.server, (host, port), config["hud"]))
            return await drive(discovery, 5), stream.server.facts
    events, facts = run(go())
    kinds = [e["kind"] for e in events]
    assert kinds[:4] == ["state", "hello", "state", "telemetry"] and kinds.count("telemetry") == 5
    assert [e["detail"]["state"] for e in events if e["kind"] == "state"][:2] == ["connecting", "live"]
    hello = next(e["detail"] for e in events if e["kind"] == "hello")
    assert hello["envelopeSha256"] == facts.envelope_sha256 and hello["rateHz"] == 50
    views = [e["detail"] for e in events if e["kind"] == "telemetry"]
    frames = [int(v["frame"]) for v in views]
    assert frames == sorted(set(frames))
    level = views[-1]
    assert 4.0 < level["altitudeM"] < 5.5 and abs(level["pitchDeg"]) < 1 and abs(level["rollDeg"]) < 1
    assert level["mode"] in {"MODE_NOMINAL", "MODE_FAILSAFE"} and isinstance(level["limits"], list)


def test_the_hud_link_waits_for_a_stream_that_is_not_running_yet(tmp_path):
    """No discovery file: the link keeps searching (the driver is stopped by the deadline, never by an error)."""
    async def go():
        async with driver(tmp_path / "missing.json", 1) as process:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(process.communicate(), 1.5)
        return process
    assert run(go()).returncode is not None, "the driver outlived its test"
