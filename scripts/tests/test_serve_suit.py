"""serve_suit.py: serves, attests, shuts down cleanly on SIGTERM, refuses a bad config."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "serve_suit.py"
sys.path.insert(0, str(REPO))

from backend.stream.client import StreamEnded, SuitClient  # noqa: E402
from backend.stream.messages import ROLE_BRAIN, ROLE_VIEWER  # noqa: E402
from backend.stream.testing import run  # noqa: E402


def start(*extra):
    """serve_suit.py on free ports; never the configured ones, which a running stream may hold."""
    return subprocess.Popen([sys.executable, str(SCRIPT), "--port", "0", "--ws-port", "0", *map(str, extra)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO)


def banner(process, count=6):
    return [process.stdout.readline() for _ in range(count)]


def test_it_serves_prints_the_attestation_and_exits_cleanly_on_sigterm(tmp_path):
    if os.name == "nt":
        pytest.skip("SIGTERM delivery differs on Windows")
    discovery = tmp_path / "endpoint.json"
    process = start("--discovery-file", discovery)
    try:
        lines = banner(process)
        assert lines[0].startswith("suit stream on ") and lines[1].split()[0] == "websocket"
        assert lines[1].split()[1].startswith("ws://127.0.0.1:") and "exosuit.v1.json" in lines[1]
        assert "envelope sha256" in lines[2] and all(len(line.split()[-1]) == 64 for line in lines[2:5])
        assert lines[5].split()[-1] == str(discovery)
        published = json.loads(discovery.read_text())
        assert published["websocket"]["url"] == lines[1].split()[1] and published["pid"] == process.pid
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 0
        assert not discovery.exists()                          # withdrawn: browsers see "not running"
    finally:
        process.kill()


def test_the_stream_it_starts_refuses_a_brain_and_admits_a_viewer(tmp_path):
    process = start("--discovery-file", tmp_path / "endpoint.json")

    async def go(host, port):
        with pytest.raises(StreamEnded, match="no brain may connect"):
            await SuitClient.connect(host, port, "brain-one", ROLE_BRAIN)
        viewer = await SuitClient.connect(host, port, "hud", ROLE_VIEWER)
        telemetry = await viewer.telemetry()
        await viewer.close()
        return telemetry.frame
    try:
        host, port = banner(process)[0].split()[-1].rsplit(":", 1)
        assert run(go(host, int(port))) > 0
    finally:
        process.kill()


def test_an_unwritable_discovery_file_is_reported_and_the_stream_still_serves(tmp_path):
    if os.name == "nt":
        pytest.skip("SIGTERM delivery differs on Windows")
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    process = start("--discovery-file", blocker / "endpoint.json")       # its parent is a file: cannot be made
    try:
        lines = banner(process, 5)
        assert lines[0].startswith("suit stream on ")
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 0
        assert "discovery file not written" in process.stderr.read()
    finally:
        process.kill()


def test_a_bad_override_is_refused_before_anything_listens():
    result = subprocess.run([sys.executable, str(SCRIPT), "--port", "70000"], capture_output=True, text=True,
                            cwd=REPO, timeout=120)
    assert result.returncode == 2 and "stream.port" in result.stderr
