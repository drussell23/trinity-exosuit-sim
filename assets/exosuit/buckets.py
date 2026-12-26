"""
buckets.py -- which parts may share a selected-to-active bake pass (pure Python; Blender measures distance).

A ray from a texel starts the cage's reach outside it and stops at the first high surface it meets among
the pass's selected parts. A part within reach of another (a shingle over the tier below, a plate over the
undersuit, decal ink on its plate, a thigh plate under the hip skirt) would catch rays meant for it, so the
two must bake in different passes. Only parts in one group are compared (the bake passes one group for the
whole suit). Parts of different classes (a floater's host, which needs the tall floater cage, and a plain
part, which needs almost none) never share a bucket, since one bake call has one cage. Within a class, the
parts that come near nothing (graph degree 0) all bake in its first bucket; greedy colouring takes the rest.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def cage_classes(count: int, hosts: set[int], profile: Mapping[str, Any]) -> tuple[list[int], list[float], list[float]]:
    """Each part's class (0: plain, 1: hosts a floater), each class's cage, and how near two parts of a class
    may come and still share a bucket. A plain part's cage is floaters.plain_cage_m: a taller one starts its
    rays above its own crevices (under a bolt's head) and shades them as open. Apart: twice the cage (the ray's
    reach), never under surface.edge_wear_width_m (how far edge wear sees other parts of one object)."""
    spec = profile["floaters"]
    cages = [spec["plain_cage_m"], spec["max_height_m"] + spec["ray_margin_m"]]
    apart = [max(2 * cage, profile["surface"]["edge_wear_width_m"]) for cage in cages]
    return [int(p in hosts) for p in range(count)], cages, apart


def candidate_pairs(low: np.ndarray, high: np.ndarray, groups: Sequence[str], reach: float) -> list[tuple[int, int]]:
    """Pairs (i < j) in one group whose bounding boxes, grown by `reach`, overlap: only these can be near."""
    pairs = []
    order = np.array(groups)
    for group in sorted(set(groups)):
        members = np.nonzero(order == group)[0]
        lo, hi = low[members] - reach, high[members] + reach
        apart = ((lo[:, None, :] > hi[None, :, :]) | (lo[None, :, :] > hi[:, None, :])).any(axis=2)
        rows, cols = np.nonzero(~apart)
        pairs += [(int(members[r]), int(members[c])) for r, c in zip(rows, cols) if r < c]
    return pairs


def colour(count: int, graph: Mapping[int, set[int]]) -> list[int]:
    """Each part's bucket, all parts one class (colour_apart)."""
    return colour_apart([0] * count, graph)


def colour_apart(classes: Sequence[int], graph: Mapping[int, set[int]]) -> list[int]:
    """Each part's bucket, class by class in ascending order, each class's buckets numbered after the last
    class's: most-connected first, a part takes its class's lowest bucket none of its neighbours holds."""
    bucket, start = [-1] * len(classes), 0
    for kind in sorted(set(classes)):
        members = [p for p, c in enumerate(classes) if c == kind]
        for part in sorted(members, key=lambda p: (-len(graph.get(p, ())), p)):
            taken = {bucket[n] for n in graph.get(part, ())}
            bucket[part] = next(b for b in range(start, start + len(members) + 1) if b not in taken)
        start = max(bucket) + 1
    return bucket


def summary(bucket: Sequence[int], graph: Mapping[int, set[int]]) -> dict[str, object]:
    """For the build report: how many buckets, how many parts in each, and the share that is alone."""
    sizes = np.bincount(np.array(bucket, dtype=np.int64)) if bucket else np.zeros(0, np.int64)
    alone = sum(1 for part in range(len(bucket)) if not graph.get(part))
    return {"buckets": int(len(sizes)), "parts_per_bucket": sizes.tolist(),
            "degree0_share": round(alone / max(len(bucket), 1), 4),
            "max_degree": max((len(n) for n in graph.values()), default=0)}
