"""Fixtures for the stream tests: shipped spec, envelope and config, and a live stream on a free port."""
import copy

import pytest

from backend.safety.envelope import load_envelope
from backend.stream.config import load_stream_config
from backend.suit_spec import load_suit_spec


@pytest.fixture
def spec() -> dict:
    return load_suit_spec()


@pytest.fixture
def envelope() -> dict:
    return load_envelope()


@pytest.fixture
def config() -> dict:
    loaded = copy.deepcopy(load_stream_config())
    loaded["stream"]["port"] = 0
    loaded["websocket"]["port"] = 0     # never the configured port: a running serve_suit.py may hold it
    return loaded
