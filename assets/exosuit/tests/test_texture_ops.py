"""The bake's map checks and dilation, on small synthetic maps."""
import numpy as np
import pytest

import texture_ops as ops


def _islands():
    ids = np.zeros((16, 16), np.int64)
    ids[2:6, 2:6] = 1      # a plain island
    ids[2:6, 10:14] = 2    # a glowing one, 4 texels to its right
    return ids


def test_dilation_fills_the_gutter_from_the_nearest_island_within_reach_only():
    ids = _islands()
    pixels = np.zeros((16, 16, 3))
    pixels[ids == 1], pixels[ids == 2] = 0.2, 0.9
    near = ops.nearest_island(ids > 0, 2)
    out = ops.dilate(pixels, near)
    assert out[3, 6, 0] == pytest.approx(0.2) and out[3, 7, 0] == pytest.approx(0.2)    # 1-2 texels right of island 1
    assert out[3, 9, 0] == pytest.approx(0.9) and out[3, 8, 0] == pytest.approx(0.9)    # 1-2 texels left of island 2
    assert out[12, 12, 0] == 0.0, "beyond reach stays as it was"
    assert np.array_equal(out[ids > 0], pixels[ids > 0]), "islands are never changed"


def test_a_glowing_island_claims_only_its_own_gutter_and_plain_islands_the_rest():
    ids = np.zeros((1, 12), np.int64)
    ids[0, 0:3], ids[0, 7:12] = 1, 2          # plain island, a 4 texel gap, glowing island
    glowing = np.array([False, False, True])
    r, c = ops.gutter_owners(ids, glowing, 16, 1)
    assert ids[r[0, 3:7], c[0, 3:7]].tolist() == [1, 1, 1, 2], "glow keeps 1 texel; the plain island gets 3"
    r, c = ops.nearest_island(ids > 0, 16)
    assert ids[r[0, 3:7], c[0, 3:7]].tolist() == [1, 1, 2, 2], "without it the gap splits at its middle"


def test_jump_flooding_finds_the_true_nearest_island():
    rng = np.random.default_rng(3)
    island = rng.random((40, 40)) > 0.97
    near_r, near_c = ops.nearest_island(island, 6)
    seeds = np.argwhere(island)
    for r, c in [(5, 5), (20, 31), (33, 8), (0, 39)]:
        best = ((seeds - (r, c)) ** 2).sum(1).min()
        if best <= 36:
            assert (near_r[r, c] - r) ** 2 + (near_c[r, c] - c) ** 2 == best
        else:
            assert near_r[r, c] == ops.NONE


def test_interior_drops_every_border_texel():
    ids = _islands()
    inside = ops.interior(ids)
    assert inside.sum() == 4 + 4 and inside[3, 3] and not inside[2, 3]


def test_mismatches_name_both_parts_and_count_their_texels():
    low = _islands()
    high = low.copy()
    high[3:5, 3:5] = 2          # part 1's texels landed on part 2
    found = ops.mismatches(low, high, ops.interior(low))
    assert found == {(1, 2): 4}


def test_identity_channels_decode_to_whole_ids():
    assert ops.decode(np.array([0.0, 1.0000001, 41.99999])).tolist() == [0, 1, 42]


def test_coverage_counts_each_floaters_texels_and_zero_for_one_that_landed_nowhere():
    floaters = np.zeros((8, 8), np.int64)
    floaters[1:3, 1:3] = 1
    floaters[5, 5] = 3
    assert ops.coverage(floaters, 3).tolist() == [4, 0, 1]


def test_mip_bleed_is_the_glow_a_plain_islands_mip_texel_picks_up_from_glowing_gutter_only():
    ids = np.zeros((16, 16), np.int64)
    ids[0:4, 0] = 1             # plain, black, in mip-2 block columns 0-3
    ids[0:4, 4:8] = 2           # glowing, starting at the next block
    glowing = np.array([False, False, True])
    owner = ops.owners(ids, ops.nearest_island(ids > 0, 16))
    assert owner[0, 3] == 2 and owner[0, 1] == 1, "column 3 is filled from the glow, column 1 from the plain island"
    pixels = np.zeros((16, 16, 3))
    pixels[ids == 2] = 1.0
    pixels[0:4, 3] = 1.0        # the glow's gutter, inside the plain island's mip-2 block
    found = ops.bleed(pixels, ids, glowing, owner, 2, 0.01)
    assert found["max_excess"] == pytest.approx(4 / 16) and found["over"] == 1
    pixels[0:4, 3], pixels[0:4, 1] = 0.0, 1.0   # bright plain gutter instead: the gap's own matter, not glow
    assert ops.bleed(pixels, ids, glowing, owner, 2, 0.01)["over"] == 0


def test_parity_and_part_means():
    a, b = np.zeros((4, 4)), np.zeros((4, 4))
    b[0, 0] = 0.5
    mask = np.ones((4, 4), bool)
    assert ops.parity(a, b, mask)["max"] == 0.5
    ids = np.array([[1, 1], [2, 2]])
    means = ops.part_means(np.array([[0.2, 0.4], [1.0, 1.0]]), ids, ids > 0)
    assert means == {1: pytest.approx(0.3), 2: pytest.approx(1.0)}
    assert ops.worst_part_gap(means, {1: 0.25, 2: 1.0}, ["one", "two"]) == ("one", 0.05)


def test_a_hole_takes_its_own_parts_nearest_value_never_a_neighbours():
    ids = np.zeros((6, 6), int)
    ids[1:5, 1:3], ids[1:5, 3:5] = 1, 2
    pixels = np.where(ids[..., None] == 1, 0.25, np.where(ids[..., None] == 2, 0.75, 0.0))
    hole = np.zeros((6, 6), bool)
    hole[2, 2] = hole[2, 3] = True          # each beside the other part
    pixels[hole] = 0.0
    filled, left = ops.fill_holes(pixels, ids, hole, 1)
    assert filled[2, 2, 0] == 0.25 and filled[2, 3, 0] == 0.75 and not left.any()
    assert np.array_equal(filled[~hole], pixels[~hole]), "texels that landed are never touched"


def test_a_hole_with_no_donor_in_reach_is_counted():
    ids = np.ones((5, 5), int)
    hole = np.ones((5, 5), bool)
    hole[0, 0] = False                       # the only donor, 4 texels from the far corner
    _, left = ops.fill_holes(np.zeros((5, 5, 1)), ids, hole, 2)
    assert left.any() and not left[0, 0] and left[4, 4]


def _strip_beside_a_plate(strip_id=1):
    """A 10 mm plate on texels 0-10, and apart on the map a strip 0.3 texels high between two rows of centres,
    which on the body runs along the plate's edge."""
    plate = [[[0, 0], [10, 0], [10, 10]], [[0, 0], [10, 10], [0, 10]]]
    strip = [[[20, 5.6], [30, 5.6], [30, 5.9]]]
    flat = [[(x / 1000.0, y / 1000.0, 0.0) for x, y in tri] for tri in plate]
    edge = [[(0.010, 0.0, 0.0), (0.010, 0.010, 0.0), (0.0103, 0.010, 0.0)]]
    return ops.Surface(np.array(plate + strip, float), np.array(flat + edge, float), np.array([1, 1, strip_id]))


def test_a_hole_far_from_its_part_on_the_map_finds_its_neighbour_on_the_body():
    """The strip's texel (row 5, col 24) lies 4.5 mm up the plate's edge: its donor is the plate's texel there,
    14 texels off on the map, and half a texel (0.5 mm) off on the body."""
    donor = np.zeros((40, 40), bool)
    donor[:10, :10] = True
    row, col, gap = ops.surface_donor(_strip_beside_a_plate(), donor, 5, 24, 0.002)
    assert (row, col) == (4, 9) and gap == pytest.approx(0.0005, abs=1e-6)


def test_a_surface_donor_must_have_landed_lie_in_reach_and_be_of_the_same_part():
    donor = np.zeros((40, 40), bool)
    donor[:10, :10] = True
    surface = _strip_beside_a_plate()
    assert ops.surface_donor(surface, donor, 5, 24, 0.0004) is None
    donor[:, 8:] = False
    assert ops.surface_donor(surface, donor, 5, 24, 0.002) is None, "the texels beside it were holes too"
    assert len(_strip_beside_a_plate(strip_id=2).of(2).ids) == 1, "another part's triangles offer no donor"
