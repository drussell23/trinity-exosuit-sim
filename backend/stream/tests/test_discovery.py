"""The discovery document: what a browser needs to find and read the stream, published atomically, withdrawn by its owner."""
import json
import os
import re

import pytest

from backend.safety.abi import REPO_ROOT
from backend.stream.client import SuitClient
from backend.stream.discovery import SCHEMA_VERSION, discovery_path, document, publish, withdraw
from backend.stream.messages import ROLE_VIEWER, enum_value
from backend.stream.testing import live_stream, run


def test_the_document_describes_the_running_stream(spec, envelope, config):
    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            doc = document(stream.server, (host, port), config["hud"])
            client = await SuitClient.connect(host, port, "check", ROLE_VIEWER)
            await client.close()
            return doc, client.hello, stream.server.websocket
    doc, hello, endpoint = run(go())
    assert doc["schema_version"] == SCHEMA_VERSION and doc["protocol"] == {"package": "exosuit.v1", "version": 1}
    assert doc["websocket"]["url"] == endpoint.url and doc["websocket"]["port"] == endpoint.port != 0
    assert doc["websocket"]["subprotocols"] == {"proto": "exosuit.v1.proto", "json": "exosuit.v1.json"}
    assert doc["facts"]["envelope_sha256"] == hello.envelope_sha256 and doc["facts"]["model_sha256"] == hello.model_sha256
    assert doc["frame"] == {"units": "SI", "up": [0.0, 1.0, 0.0], "front": [0.0, 0.0, 1.0]}
    assert doc["enums"]["Limit"]["LIMIT_SLEW"] == enum_value("Limit", "LIMIT_SLEW")
    assert set(doc["enums"]) >= {"Verdict", "Limit", "Mode", "Barrier", "IntentKind", "StreamRole"}
    assert doc["envelope"] == envelope and doc["hud"] == config["hud"] and doc["pid"] == os.getpid()
    json.dumps(doc, allow_nan=False)                                  # strict JSON: a browser parses it


def test_without_websocket_the_document_says_so(spec, envelope, config):
    config["websocket"]["enabled"] = False

    async def go():
        async with live_stream(spec, envelope, config) as (stream, host, port):
            return document(stream.server, (host, port), config["hud"])
    assert run(go())["websocket"] is None


def test_publish_replaces_atomically_and_leaves_nothing_behind(tmp_path):
    path = tmp_path / "deep" / "endpoint.json"
    publish(path, {"pid": 1, "n": 1})
    publish(path, {"pid": 1, "n": 2})
    assert json.loads(path.read_text()) == {"pid": 1, "n": 2}
    assert [p.name for p in path.parent.iterdir()] == ["endpoint.json"]


def test_a_failed_publish_keeps_the_old_document_and_cleans_up(tmp_path):
    path = tmp_path / "endpoint.json"
    publish(path, {"pid": 1, "n": 1})
    with pytest.raises(ValueError):
        publish(path, {"pid": 1, "n": float("nan")})                  # not strict JSON: refused mid-write
    assert json.loads(path.read_text()) == {"pid": 1, "n": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["endpoint.json"]


def test_only_the_publisher_withdraws(tmp_path):
    path = tmp_path / "endpoint.json"
    publish(path, {"pid": os.getpid() + 1})
    assert not withdraw(path) and path.exists()                       # a newer stream's document stays
    assert withdraw(path, os.getpid() + 1) and not path.exists()
    assert not withdraw(path)                                         # nothing there: nothing to do
    path.write_text("{torn")
    assert not withdraw(path) and path.exists()


def test_the_hud_server_reads_the_file_the_config_names(config):
    """frontend/web/server.js cannot read YAML: its default must be the configured discovery_file."""
    server_js = (REPO_ROOT / "frontend" / "web" / "server.js").read_text()
    default = re.search(r"EXOSUIT_DISCOVERY_FILE \|\| '([^']+)'", server_js)
    assert default and default.group(1) == config["websocket"]["discovery_file"]
    assert discovery_path(config) == REPO_ROOT / default.group(1)
