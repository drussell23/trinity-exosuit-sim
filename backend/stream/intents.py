"""
intents.py -- the gate every brain intent passes before the pilot sees it.

Refused, with the reason sent back: a non-increasing sequence, an empty or
unknown kind, a non-finite number, an altitude outside the safety envelope's
floor and ceiling, a waypoint farther than max_waypoint_range_m, or a brain
sending faster than its token bucket allows (refused, never queued: a flood
cannot build a backlog of stale goals). An accepted intent is only a goal: the
pilot flies it, and every thrust it makes still passes the safety limiter.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np

from ..sim3d.pilot import LATERAL, UP_INDEX, GoalKind, GoalRequest

KINDS = {"hover": GoalKind.HOVER, "waypoint": GoalKind.WAYPOINT, "land": GoalKind.LAND, "abort": GoalKind.ABORT}


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int, clock: Callable[[], float]):
        self.rate, self.burst, self._clock = rate_per_s, float(burst), clock
        self._tokens, self._last = float(burst), clock()

    def take(self) -> bool:
        now = self._clock()
        self._tokens = min(self.burst, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens < 1.0:
            return False
        self._tokens -= 1.0
        return True


class IntentGate:
    """One per brain connection: its sequence and its rate are its own."""

    def __init__(self, envelope: Mapping[str, float], limits: Mapping[str, Any],
                 clock: Callable[[], float] = time.monotonic):
        self.floor_m, self.ceiling_m = envelope["min_altitude_m"], envelope["max_altitude_m"]
        self.max_range_m = limits["max_waypoint_range_m"]
        self._bucket = TokenBucket(limits["max_per_s"], limits["burst"], clock)
        self.last_sequence = 0

    def check(self, intent: Any, position_m: np.ndarray) -> Union[GoalRequest, str]:
        """The goal to fly, or the reason the intent is refused."""
        if not self._bucket.take():
            return "too many intents: over the configured rate"
        if intent.sequence <= self.last_sequence:
            return f"sequence {intent.sequence} is not after {self.last_sequence}"
        request = self._request(intent, position_m)
        if isinstance(request, GoalRequest):
            self.last_sequence = intent.sequence
        return request

    def _request(self, intent: Any, position_m: np.ndarray) -> Union[GoalRequest, str]:
        kind = intent.WhichOneof("kind")
        if kind not in KINDS:
            return "the intent names no kind"
        if kind == "hover":
            problem = self._altitude(intent.hover.altitude_m)
            return problem or GoalRequest(GoalKind.HOVER, intent.sequence, altitude_m=intent.hover.altitude_m)
        if kind == "waypoint":
            p = intent.waypoint.position_m
            target = (p.x, p.y, p.z)
            problem = self._waypoint(np.array(target), position_m)
            return problem or GoalRequest(GoalKind.WAYPOINT, intent.sequence, position_m=target)
        return GoalRequest(KINDS[kind], intent.sequence)

    def _altitude(self, altitude_m: float) -> Optional[str]:
        if not math.isfinite(altitude_m):
            return f"altitude {altitude_m} is not a finite number"
        if not self.floor_m <= altitude_m <= self.ceiling_m:
            return f"altitude {altitude_m} m is outside the envelope [{self.floor_m}, {self.ceiling_m}] m"
        return None

    def _waypoint(self, target: np.ndarray, position_m: np.ndarray) -> Optional[str]:
        if not np.all(np.isfinite(target)):
            return "waypoint has a non-finite coordinate"
        distance = float(np.linalg.norm(target[LATERAL] - position_m[LATERAL]))
        if distance > self.max_range_m:
            return f"waypoint is {distance:.1f} m away, over the {self.max_range_m} m limit"
        return self._altitude(float(target[UP_INDEX]))
