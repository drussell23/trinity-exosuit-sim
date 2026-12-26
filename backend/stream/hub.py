"""
hub.py -- fan-out from the simulation thread to every subscriber, never blocking it.

publish() runs on the simulation thread once per control tick. For each
subscriber it only compares a clock against that subscriber's next due time and
appends to a bounded deque: no I/O, no encoding, no waiting on any client. A
full deque drops its oldest frame and counts the drop, so a paused Unity editor
or a backgrounded browser costs the loop nothing and holds at most queue_depth
frames. Encoding happens later, once per frame, on the network side.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Optional

Clock = Callable[[], int]  # monotonic nanoseconds


@dataclass
class Frame:
    """One control tick's snapshot; built and encoded at most once per form, by the first sender that needs it."""

    number: int
    sim_time_ns: int
    tick: Any                 # loop.Tick
    goal: Any                 # pilot.Goal
    _forms: dict = field(default_factory=dict, repr=False)

    def encoded(self, form: Hashable, encode: Callable[["Frame"], Any]) -> Any:
        """This frame in `form` (the message, or one codec's payload): computed once, then shared.

        Only the event loop's senders call this, so the cache needs no lock."""
        if form not in self._forms:
            self._forms[form] = encode(self)
        return self._forms[form]


class Subscription:
    """One subscriber's bounded queue, filled by the simulation thread, emptied by its sender."""

    def __init__(self, depth: int, period_ns: int, wake: Callable[[], object]):
        self._frames: deque = deque(maxlen=depth)
        self._lock = threading.Lock()
        self._wake = wake
        self.period_ns, self.next_due_ns = period_ns, 0
        self.dropped = 0
        self.closed = False
        self.close_reason: Optional[str] = None

    def offer(self, frame: Frame, now_ns: int) -> None:
        """Simulation thread: queue the frame if this subscriber is due one."""
        if self.closed or now_ns < self.next_due_ns:
            return
        # Keep the average rate exact (due times step by one period), but carry at most one
        # period of lag: after a stall, or for the first frame, the schedule restarts from now.
        base = self.next_due_ns if self.next_due_ns >= now_ns - self.period_ns else now_ns
        self.next_due_ns = base + self.period_ns
        with self._lock:
            was_empty = not self._frames
            if len(self._frames) == self._frames.maxlen:
                self.dropped += 1
            self._frames.append(frame)
        if was_empty:
            self._notify()

    def _notify(self) -> None:
        try:
            self._wake()
        except RuntimeError:  # the subscriber's event loop is gone
            self.closed = True

    def close(self, reason: str) -> None:
        """Any thread: end this subscription; its sender sends the reason and stops."""
        self.close_reason, self.closed = reason, True
        self._notify()

    def take(self) -> list[Frame]:
        """Sender side: every queued frame, oldest first."""
        with self._lock:
            frames = list(self._frames)
            self._frames.clear()
        return frames


class Hub:
    def __init__(self, clock: Clock = time.monotonic_ns):
        self._clock = clock
        self._subscriptions: tuple[Subscription, ...] = ()  # replaced, never mutated: publish needs no lock
        self._lock = threading.Lock()

    def subscribe(self, depth: int, rate_hz: float, wake: Callable[[], object]) -> Subscription:
        subscription = Subscription(depth, round(1e9 / rate_hz), wake)
        with self._lock:
            self._subscriptions = (*self._subscriptions, subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        subscription.closed = True
        with self._lock:
            self._subscriptions = tuple(s for s in self._subscriptions if s is not subscription)

    @property
    def count(self) -> int:
        return len(self._subscriptions)

    def close_all(self, reason: str) -> None:
        for subscription in self._subscriptions:
            subscription.close(reason)

    def publish(self, frame: Frame) -> None:
        now = self._clock()
        for subscription in self._subscriptions:
            subscription.offer(frame, now)
