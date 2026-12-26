"""
service.py -- assemble the stream: world -> parity-checked limiter -> pilot -> runner -> hub -> server.

The one place the pieces are wired, for scripts/serve_suit.py and the tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..sim3d.loop import ClosedLoop, arm
from ..sim3d.pilot import Pilot
from ..sim3d.world import SuitWorld
from .hub import Hub
from .runner import SuitRunner
from .server import StreamServer, suit_facts


@dataclass
class SuitStream:
    runner: SuitRunner
    hub: Hub
    server: StreamServer

    async def start(self) -> tuple[str, int]:
        address = await self.server.start()
        self.runner.start()
        return address

    async def stop(self) -> None:
        self.runner.stop()
        await self.server.close()


def build_stream(spec: Mapping[str, Any], envelope: Mapping[str, float], config: Mapping[str, Any],
                 start_position_m: Sequence[float] = (0.0, 0.0, 0.0)) -> SuitStream:
    """Fails closed: parity and the limiter's own envelope checks run before anything listens."""
    world = SuitWorld(spec)
    world.reset(list(start_position_m))
    loop = ClosedLoop(world, arm(world, envelope))
    hub = Hub()
    runner = SuitRunner(loop, Pilot(spec, envelope, config["pilot"]), hub, config["stream"]["realtime_factor"])
    return SuitStream(runner, hub, StreamServer(config, envelope, runner, hub, suit_facts(spec, envelope)))
