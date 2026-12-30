"""
runner.py -- the simulation thread: pilot -> safety limiter -> MuJoCo, published every tick.

Each control tick: take the newest goal from the mailbox (only the newest
matters: an older pending goal is superseded, never flown late), ask the pilot
for thrust, pass it through ClosedLoop (so through the limiter), publish the
frame to the hub, and pace against the wall clock by realtime_factor (0: as fast
as possible). Nothing here waits on a client.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

from ..sim3d.loop import ClosedLoop
from ..sim3d.pilot import Goal, GoalRequest, Pilot
from .hub import Frame, Hub

log = logging.getLogger(__name__)


class SuitRunner:
    def __init__(self, loop: ClosedLoop, pilot: Pilot, hub: Hub, realtime_factor: float,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.loop, self.pilot, self.hub = loop, pilot, hub
        self.realtime_factor, self._clock, self._sleep = realtime_factor, clock, sleep
        self.control_period_ns = round(loop.world.control_dt_s * 1e9)
        self._pending: Optional[GoalRequest] = None
        self._mailbox = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.latest: Optional[Frame] = None
        self.error: Optional[BaseException] = None
        pilot.start(loop.world.state())

    def submit(self, request: GoalRequest) -> None:
        """Any thread: fly this goal from the next tick (replaces a goal not yet taken)."""
        with self._mailbox:
            self._pending = request

    def _take_request(self) -> Optional[GoalRequest]:
        with self._mailbox:
            request, self._pending = self._pending, None
        return request

    def step(self) -> Frame:
        """One control tick (the thread calls this; tests may too)."""
        state = self.loop.world.state()
        request = self._take_request()
        if request is not None:
            self.pilot.set_goal(request, state)
        tick = self.loop.tick(self.pilot.thrust(state, self.loop.world.control_dt_s))
        self.pilot.observe(tick.status)
        frame = Frame(self.loop.ticks, self.loop.ticks * self.control_period_ns, tick, self.pilot.goal)
        self.latest = frame
        self.hub.publish(frame)
        return frame

    def run(self, ticks: Optional[int] = None) -> None:
        """Step until stopped (or for `ticks`), paced to realtime_factor."""
        start, done = self._clock(), 0
        while not self._stop.is_set() and (ticks is None or done < ticks):
            self.step()
            done += 1
            if self.realtime_factor > 0:
                start = self._pace(start, done)

    def _pace(self, start: float, done: int) -> float:
        """Sleep until tick `done` is due; after a stall (lag over one tick) re-anchor instead of racing."""
        period = self.loop.world.control_dt_s / self.realtime_factor
        lag = self._clock() - (start + done * period)
        if lag > period:
            return start + lag
        self._sleep(max(0.0, -lag))
        return start

    def _guarded_run(self) -> None:
        try:
            self.run()
        except Exception as error:  # every stream is told why; the owner reads runner.error
            self.error = error
            log.exception("the suit simulation stopped")
            self.hub.close_all(f"the simulation stopped: {type(error).__name__}: {error}")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._guarded_run, name="suit-sim", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)

    @property
    def goal(self) -> Goal:
        return self.pilot.goal
