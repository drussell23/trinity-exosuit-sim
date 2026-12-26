"""wind.py -- the air's velocity over time (world, Y-up, m/s): still, or a gust that rises, holds and ends."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

Wind = Callable[[float], np.ndarray]   # simulation time (s) -> the air's velocity


def still(_time_s: float) -> np.ndarray:
    return np.zeros(3)


@dataclass(frozen=True)
class Gust:
    """From `start_s` the air rises to `peak_mps`, holds it for `hold_s`, then falls the way it rose. `rise_s` 0 is a
    step; otherwise the rise is 1-cosine: (1 - cos(pi t / rise)) / 2."""

    peak_mps: np.ndarray
    start_s: float
    rise_s: float
    hold_s: float

    @property
    def end_s(self) -> float:
        return self.start_s + 2.0 * self.rise_s + self.hold_s

    def __call__(self, time_s: float) -> np.ndarray:
        return self._share(min(time_s - self.start_s, self.end_s - time_s)) * self.peak_mps

    def _share(self, inside_s: float) -> float:
        """The share of the peak, `inside_s` from the gust's nearer end (negative: outside it)."""
        if inside_s < 0.0:
            return 0.0
        return 1.0 if inside_s >= self.rise_s else (1.0 - math.cos(math.pi * inside_s / self.rise_s)) / 2.0
