"""
body_fit.py -- fit the bare body chains' sections to target outline extents (scripts/fit_body.py).

A body chain is lofted through stations [z, half_width, front, back, cx, cy, n, harmonics] (geometry.py).
Seen orthographically, each row of a chain has two outline extents per view: its leftmost and rightmost
image column (front: x, back: -x, side: y). Given target extents (the sketch's outline, already inset by
the armour that stands off the body there), least_squares solves the free columns of every station:

- free columns are any of half_width, front, back and b1 (the first harmonic's out/in term); cx, cy and n
  are never free, so every chain's centre line, and with it every rig joint's centre, stays exactly put;
- a second difference along the stations of each free column's change keeps the correction smooth (the
  anatomy's own curves, a V-taper or a calf, are the start, not a roughness to iron out); a prior keeps
  each value near where it started, and bounds cap how far it may move: every weight in sketch_fit.yaml. A chain
  whose top station is a lid (`lid`, a dome's closing pole) leaves that station out of the smoothing: it is solved
  from its own targets, as the smoothing would tie the cap's closing curve to the body under it.
  A column of a station that fewer than min_targets targets read (from a view that measures it: widths
  from the front and back, depths from the side) is not solved at all: it keeps its value.

Pure Python + numpy + scipy: no Blender, no rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

import geometry as g

COLUMNS = {"half_width": 0, "front": 1, "back": 2, "b1": 7}   # index into a flattened station's values
CAMERA_AXIS = {"front": (0, 1.0), "back": (0, -1.0), "left": (1, 1.0)}   # (x or y, sign): image u
SEEN_BY = {"half_width": ("front", "back"), "b1": ("front", "back"), "front": ("left",), "back": ("left",)}


@dataclass(frozen=True)
class Sample:
    """One target: in `camera`, the chain's (twin's) extent on `side` ("lo" or "hi") at height z is `u` m."""
    chain: str
    camera: str
    twin: bool          # the left twin of a mirrored chain (x negated)
    z: float
    side: str
    u: float


def stations(chain: Mapping[str, Any]) -> list[tuple[float, list[float]]]:
    """A chain's stations, each (z, flattened values) as geometry.Profile1D reads them."""
    return [(z, list(values)) for z, values in sorted(g._station(row) for row in chain["sections"])]


def rows(flat: Sequence[tuple[float, Sequence[float]]]) -> list[list[Any]]:
    """Flattened stations back to section rows [z, hw, front, back, cx, cy, n, [[a, b], ...]]."""
    out = []
    for z, values in flat:
        pairs = [[values[k], values[k + 1]] for k in range(6, len(values), 2)]
        while pairs and pairs[-1] == [0.0, 0.0]:
            pairs.pop()
        out.append([z, *values[:6]] + ([pairs] if pairs else []))
    return out


def extents(flat: Sequence[tuple[float, Sequence[float]]], heights: np.ndarray, camera: str, twin: bool,
            thetas: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """The chain's lowest and highest image u at each height, from its outline at `thetas`."""
    profile = g.Profile1D(rows(flat))
    axis, sign = CAMERA_AXIS[camera]
    sign = -sign if (twin and axis == 0) else sign
    low, high = np.empty(len(heights)), np.empty(len(heights))
    for k, z in enumerate(heights):
        section = profile(float(z))
        u = [sign * g.section_point(section, t)[axis] for t in thetas]
        low[k], high[k] = min(u), max(u)
    return low, high


@dataclass(frozen=True)
class Problem:
    """What is solved: the chains' starting stations, which columns are free, and the targets."""
    start: Mapping[str, list[tuple[float, list[float]]]]
    free: Mapping[str, Sequence[str]]
    samples: Sequence[Sample]
    spec: Mapping[str, Any]
    solve_z: Mapping[str, Sequence[float]] = field(default_factory=dict)   # per chain: only stations in [lo, hi] move
    lids: Sequence[str] = ()   # chains whose top station is a lid closing a dome: solved from its targets, not smoothed

    @cached_property
    def solved(self) -> list[tuple[str, int, int]]:
        """Every solved parameter: (chain, station index, value index), free and seen by enough targets."""
        span = {name: self.solve_z.get(name, (-np.inf, np.inf)) for name in self.free}
        return [(name, i, COLUMNS[c]) for name in self.free for c in self.free[name] for i in range(len(self.start[name]))
                if span[name][0] <= self.start[name][i][0] <= span[name][1] and self.seen(name, i, c) >= self.spec["min_targets"]]

    def seen(self, name: str, index: int, column: str) -> int:
        """How many targets read station `index`'s column directly: from a view that measures it, between the
        stations either side (not only through the spline's tangents further out)."""
        heights = [z for z, _ in self.start[name]]
        low, high = heights[max(index - 1, 0)], heights[min(index + 1, len(heights) - 1)]
        return sum(1 for s in self.samples if s.chain == name and s.camera in SEEN_BY[column] and low <= s.z <= high)

    def keys(self) -> list[tuple[str, int, int]]:
        return self.solved

    def x0(self) -> np.ndarray:
        return np.array([self.start[name][i][1][j] for name, i, j in self.keys()])

    def unpack(self, x: np.ndarray) -> dict[str, list[tuple[float, list[float]]]]:
        out = {name: [(z, list(v)) for z, v in flat] for name, flat in self.start.items()}
        for (name, i, j), value in zip(self.keys(), x):
            out[name][i][1][j] = float(value)
        return out


def _groups(samples: Sequence[Sample]) -> dict[tuple[str, str, bool], list[int]]:
    groups: dict[tuple[str, str, bool], list[int]] = {}
    for index, s in enumerate(samples):
        groups.setdefault((s.chain, s.camera, s.twin), []).append(index)
    return groups


def misfit(problem: Problem, chains: Mapping[str, Sequence[tuple[float, Sequence[float]]]]) -> np.ndarray:
    """Model extent minus target, m, for every sample."""
    out, thetas = np.empty(len(problem.samples)), np.linspace(0.0, 360.0, problem.spec["thetas"], endpoint=False)
    for (name, camera, twin), picks in _groups(problem.samples).items():
        heights = np.array([problem.samples[k].z for k in picks])
        low, high = extents(chains[name], heights, camera, twin, thetas)
        for k, lo, hi in zip(picks, low, high):
            out[k] = (lo if problem.samples[k].side == "lo" else hi) - problem.samples[k].u
    return out


def _runs(keys: Sequence[tuple[str, int, int]], name: str, column: int) -> list[list[int]]:
    """The positions in `keys` of one chain column's solved stations, cut into runs of consecutive stations."""
    runs: list[list[int]] = []
    for k, (n, i, j) in enumerate(keys):
        if n != name or j != column:
            continue
        if runs and keys[runs[-1][-1]][1] == i - 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    return runs


def regularizer(problem: Problem, x: np.ndarray) -> np.ndarray:
    """Second differences of each free column's change along each run of solved stations, and the pull back
    to the start."""
    spec, start, keys, terms = problem.spec, problem.x0(), problem.keys(), []
    for name in problem.free:
        for column in problem.free[name]:
            for run in _runs(keys, name, COLUMNS[column]):
                if name in problem.lids and run and keys[run[-1]][1] == len(problem.start[name]) - 1:
                    run = run[:-1]     # a lid is no section of the curve under it: smoothing into it pinches the cap
                change = x[run] - start[run]
                terms.append(spec["smooth_weight"] * (change[:-2] - 2.0 * change[1:-1] + change[2:]))
    terms.append(spec["prior_weight"] * (x - start))
    return np.concatenate(terms)


def residuals(x: np.ndarray, problem: Problem) -> np.ndarray:
    return np.concatenate([misfit(problem, problem.unpack(x)), regularizer(problem, x)])


def _support(heights: Sequence[float], z: float) -> set[int]:
    """The stations a Catmull-Rom profile reads at height z: the interval's two ends and one either side."""
    i = int(np.clip(np.searchsorted(heights, z, side="right") - 1, 0, len(heights) - 2))
    return set(range(max(i - 1, 0), min(i + 3, len(heights))))


def sparsity(problem: Problem) -> np.ndarray:
    """Which parameters each residual can depend on, so least_squares differences them in groups."""
    keys = problem.keys()
    misfit_rows = np.zeros((len(problem.samples), len(keys)), bool)
    for row, s in enumerate(problem.samples):
        near = _support([z for z, _ in problem.start[s.chain]], s.z)
        misfit_rows[row] = [name == s.chain and i in near for name, i, _ in keys]
    start = problem.x0()
    probe = [regularizer(problem, start + np.eye(len(keys))[k] * 1e-3) - regularizer(problem, start) for k in range(len(keys))]
    return np.vstack([misfit_rows, np.abs(np.array(probe)).T > 0])


def _bounds(problem: Problem) -> tuple[np.ndarray, np.ndarray]:
    spec, x0 = problem.spec, problem.x0()
    reach = np.array([spec["max_harmonic"] if j == COLUMNS["b1"] else spec["max_change_m"] for _, _, j in problem.keys()])
    floor = np.array([-np.inf if j == COLUMNS["b1"] else spec["min_size_m"] for _, _, j in problem.keys()])
    low = np.maximum(x0 - reach, np.minimum(floor, x0))   # nothing shrinks past min_size_m, nor below where it starts
    # when that is smaller (a dome's closing pole): the floor never forces a size up
    return low, np.maximum(x0 + reach, low + 1e-9)


def solve(problem: Problem) -> dict[str, Any]:
    """least_squares over the free columns: the fitted chains and the misfit (m) before and after."""
    if not problem.samples:
        raise ValueError("body fit: no targets")
    x0 = problem.x0()
    found = least_squares(residuals, x0, bounds=_bounds(problem), args=(problem,), x_scale=problem.spec["max_change_m"],
                          max_nfev=problem.spec["max_evaluations"], jac_sparsity=sparsity(problem))
    before, after = misfit(problem, problem.unpack(x0)), misfit(problem, problem.unpack(found.x))
    return {"chains": problem.unpack(found.x), "before_m": before, "after_m": after, "status": found.message}
