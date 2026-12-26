"""Bake buckets: near parts never share a pass; lone parts all share bucket 0."""
import numpy as np

import buckets


def test_only_boxes_in_one_group_within_reach_are_candidates():
    low = np.array([[0, 0, 0], [0.105, 0, 0], [0.3, 0, 0], [0.105, 0, 0]], float)
    high = low + 0.1
    groups = ["a", "a", "a", "b"]
    assert buckets.candidate_pairs(low, high, groups, 0.007) == [(0, 1)]   # 5 mm apart; part 3 is another group
    assert buckets.candidate_pairs(low, high, ["suit"] * 4, 0.007) == [(0, 1), (0, 3), (1, 3)]


def test_neighbours_never_share_a_bucket_and_lone_parts_take_bucket_0():
    graph = {0: {1, 2}, 1: {0}, 2: {0}, 3: set(), 4: {5}, 5: {4}}
    bucket = buckets.colour(7, graph)
    assert all(bucket[a] != bucket[b] for a, near in graph.items() for b in near)
    assert bucket[3] == bucket[6] == 0
    assert max(bucket) == 1, "a star and a pair need two buckets, no more"


def test_classes_never_share_a_bucket_and_each_starts_after_the_last():
    graph = {0: {1}, 1: {0}, 2: set(), 3: set()}
    bucket = buckets.colour_apart([1, 1, 0, 0], graph)
    assert bucket[2] == bucket[3] == 0 and sorted(bucket[:2]) == [1, 2]


def test_hosts_get_the_floater_cage_and_plain_parts_the_plain_cage_kept_apart_by_wear():
    profile = {"floaters": {"plain_cage_m": 0.0001, "max_height_m": 0.003, "ray_margin_m": 0.0005},
               "surface": {"edge_wear_width_m": 0.0016}}
    classes, cages, apart = buckets.cage_classes(3, {1}, profile)
    assert classes == [0, 1, 0] and cages == [0.0001, 0.0035]
    assert apart == [0.0016, 0.007], "plain parts within edge-wear width must not share an object"


def test_the_summary_counts_buckets_and_lone_parts():
    graph = {0: {1}, 1: {0}}
    found = buckets.summary(buckets.colour(4, graph), graph)
    assert found == {"buckets": 2, "parts_per_bucket": [3, 1], "degree0_share": 0.5, "max_degree": 1}
