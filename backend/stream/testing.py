"""testing.py -- helpers for tests that need a live suit stream (this suite and any client's)."""
from __future__ import annotations

import asyncio
import contextlib
from typing import Any, Mapping, Sequence

from .service import build_stream


@contextlib.asynccontextmanager
async def live_stream(spec: Mapping[str, Any], envelope: Mapping[str, float], config: Mapping[str, Any],
                      start: Sequence[float] = (0.0, 0.0, 0.0), *, brain_on_point_mass: bool = False):
    """A started stream on the configured host/port (use port 0 for a free one); stopped on exit.

    Ready means the suit has flown its first tick: before that it refuses every intent, which a slow machine shows.
    A brain is refused, as on the real stream, unless the test sets brain_on_point_mass."""
    stream = build_stream(spec, envelope, config, start, brain_on_point_mass=brain_on_point_mass)
    host, port = await stream.start()
    try:
        while stream.runner.latest is None and stream.runner.error is None:
            await asyncio.sleep(0.001)
        yield stream, host, port
    finally:
        await stream.stop()


def run(coroutine: Any, timeout_s: float = 60.0) -> Any:
    """Run under a deadline: a hang is a failure, never a stuck suite."""
    return asyncio.run(asyncio.wait_for(coroutine, timeout_s))
