"""The polygon plate engine (polygon_plate.py): seam-free charts, a mesh that conforms to its outline and
grooves, a C2 dome, and a closed, manifold, outward, non-degenerate, self-intersection-free solid that
clears the body and never folds over a hollow."""
import dataclasses
from collections import Counter

import numpy as np
import pytest

import geometry as g
import polygon_plate as pp

TUNING = pp.Tuning(0.012, 0.005, 0.003, 0.3, 0.8, 300.0, 12, 3, 0.01, 0.0010, 1.4, 0.0002, 0.015, 0.017)
TORSO = g.Profile1D([[1.00, 0.14, 0.11, 0.10, 0.0, 0.0, 2.6], [1.10, 0.13, 0.12, 0.09, 0.0, 0.0, 2.7],
                     [1.20, 0.15, 0.14, 0.11, 0.0, 0.0, 2.8], [1.30, 0.17, 0.15, 0.12, 0.0, 0.0, 2.8]])
CONCAVE = pp.PolygonPlate(((10, 1.15), (45, 1.12), (55, 1.22), (35, 1.26), (30, 1.20), (15, 1.24)), 0.010, 0.008, 0.004,
                          0.02, 0.006, 0.55, (pp.Groove(((20, 1.16), (40, 1.21)), 0.004, 0.003),
                                              pp.Groove(((18, 1.21), (27, 1.17)), 0.003, 0.002)))
ACROSS_SEAM = pp.PolygonPlate(((160, 1.05), (-160, 1.05), (-165, 1.20), (165, 1.20)), 0.012, 0.010, 0.003, 0.02, 0.006, 0.55, ())


def edges_of(mesh):
    out = []
    for face in mesh.faces:
        out += [(face[k], face[(k + 1) % len(face)]) for k in range(len(face))]
    return out


def triangles_of(mesh):
    v = np.asarray(mesh.vertices)
    return v, np.array([(f[0], f[k], f[k + 1]) for f in mesh.faces for k in range(1, len(f) - 1)])


def crossings(mesh, other=None):
    """Edges of `mesh` piercing triangles of `other` (itself if None) that share no vertex with them."""
    v, tri = triangles_of(other or mesh)
    w = np.asarray(mesh.vertices)
    found = 0
    for a, b in {tuple(sorted(e)) for e in edges_of(mesh)}:
        p, d = w[a], w[b] - w[a]
        e1, e2 = v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-15
        s = p - v[tri[:, 0]]
        u = (s * h).sum(1) / np.where(ok, det, 1)
        q = np.cross(s, e1)
        vv = (q @ d) / np.where(ok, det, 1)
        t = (q * e2).sum(1) / np.where(ok, det, 1)
        hit = ok & (u > 1e-9) & (vv > 1e-9) & (u + vv < 1 - 1e-9) & (t > 1e-9) & (t < 1 - 1e-9)
        if other is None:
            hit &= ~np.isin(tri, [a, b]).any(axis=1)
        found += int(hit.sum())
    return found


def assert_sound(mesh):
    """Closed and manifold (every edge in exactly two faces, once each way), outward, no zero-area
    triangle, no self-intersection."""
    directed = Counter(edges_of(mesh))
    undirected = Counter(tuple(sorted(e)) for e in directed.elements())
    assert set(undirected.values()) == {2} and max(directed.values()) == 1
    assert g.signed_volume(mesh) > 0
    v, tri = triangles_of(mesh)
    assert np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1).min() > 1e-12
    assert crossings(mesh) == 0


def test_a_contour_across_the_back_seam_is_one_continuous_chart():
    ch = pp.chart(TORSO, ACROSS_SEAM.contour, 300.0)
    assert abs(abs(ch.centre) - 180.0) < 1e-6
    assert sorted(np.round(ch.flat(ACROSS_SEAM.contour)[:, 0] / ch.scale, 6)) == [-20.0, -15.0, 15.0, 20.0]
    mesh = pp.build(TORSO, ACROSS_SEAM, TUNING)
    assert_sound(mesh)
    x = np.asarray(mesh.vertices)[:, 0]
    assert x.min() == pytest.approx(-x.max(), abs=2e-3) and np.asarray(mesh.vertices)[:, 1].min() > 0.09   # whole, behind


def test_a_concave_grooved_plate_is_a_sound_solid():
    assert_sound(pp.build(TORSO, CONCAVE, TUNING))


def test_the_mesh_conforms_to_its_outline_and_every_groove_line():
    """Every densified outline, groove centre and shoulder segment is an edge of the kept triangles: no
    sawtooth along a cut line."""
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    flat = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    kept = pp._edges(flat.triangles)
    ring = flat.outline
    assert {(min(a, b), max(a, b)) for a, b in zip(ring, ring[1:] + ring[:1])} <= kept
    for centre in flat.grooves:
        on_line = np.nonzero(pp.segment_distance(flat.points, centre, False) < 1e-9)[0]
        assert len(on_line) >= 4
        ordered = on_line[np.argsort(flat.points[on_line] @ (centre[-1] - centre[0]))]
        assert {(min(a, b), max(a, b)) for a, b in zip(ordered[:-1], ordered[1:])} <= kept


def test_the_ease_is_c2_and_the_groove_cuts_its_full_depth_on_its_centre_line():
    t, h = np.array([0.0, 1.0]), 1e-4
    assert list(pp.ease(t)) == [0.0, 1.0]
    for x in (0.0, 1.0):
        first = (pp.ease(np.array([x + h])) - pp.ease(np.array([x - h])))[0] / (2 * h)
        second = (pp.ease(np.array([x + h])) - 2 * pp.ease(np.array([x])) + pp.ease(np.array([x - h])))[0] / h ** 2
        assert abs(first) < 1e-6 and abs(second) < 1e-3
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    flat = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    height = pp.face_height(CONCAVE, flat, TUNING)
    on = pp.segment_distance(flat.points, flat.grooves[0], False) < 1e-9
    deep = pp.segment_distance(flat.points, flat.loop, True) > CONCAVE.crown_reach
    plateau = CONCAVE.thickness + CONCAVE.crown
    assert np.allclose(height[on & deep], max(plateau - CONCAVE.grooves[0].depth, TUNING.min_wall_ratio * CONCAVE.thickness))


def test_no_flat_underside_triangle_comes_nearer_the_body_than_the_standoff():
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    flat = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    feet = pp.footings(TORSO, ch, flat.points)
    inner, _ = pp.offsets(CONCAVE, flat, feet[2], TUNING)
    lift = pp.lifted(TORSO, ch, flat, feet, inner, TUNING)
    base, normal, _ = feet
    assert lift > 0
    assert pp._deficit(TORSO, ch, flat, base + normal * (inner + lift)[:, None], inner) <= 1e-9


PEANUT = g.Profile1D([[0.4, 0.10, 0.10, 0.10, 0.0, 0.0, 2.0, [[0.0, 0.0], [0.3, 0.0]]],
                      [0.6, 0.10, 0.10, 0.10, 0.0, 0.0, 2.0, [[0.0, 0.0], [0.3, 0.0]]]])


def test_a_hollow_caps_the_offsets_and_a_too_tight_one_is_refused():
    section = PEANUT(0.5)
    radius = pp.concave_radius(section, 90.0)
    assert np.isfinite(radius) and pp.concave_radius(section, 0.0) == np.inf
    tight = pp.PolygonPlate(((75, 0.45), (105, 0.45), (105, 0.55), (75, 0.55)), radius, 0.01, 0.0, 0.02, 0.0, 1.0, ())
    with pytest.raises(pp.PlateError, match="too tight"):
        pp.build(PEANUT, tight, TUNING)
    easy = pp.PolygonPlate(tight.contour, 0.002, 0.004, 0.0, 0.02, 0.0, 1.0, ())
    assert_sound(pp.build(PEANUT, easy, TUNING))


def test_a_fold_a_groove_outside_or_too_wide_a_contour_is_refused():
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    flat = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    mesh = pp.build(TORSO, CONCAVE, TUNING)
    turned = g.Mesh(mesh.vertices, [tuple(reversed(mesh.faces[0]))] + mesh.faces[1:])
    with pytest.raises(pp.PlateError, match="folds"):
        pp.check_folds(turned, flat, pp.footings(TORSO, ch, flat.points)[1])
    outside = pp.PolygonPlate(CONCAVE.contour, 0.01, 0.008, 0.0, 0.02, 0.006, 0.55, (pp.Groove(((5, 1.18), (40, 1.18)), 0.004, 0.002),))
    with pytest.raises(pp.PlateError, match="groove"):
        pp.build(TORSO, outside, TUNING)
    with pytest.raises(pp.PlateError, match="crosses itself"):
        pp.build(TORSO, pp.PolygonPlate(((10, 1.1), (40, 1.2), (40, 1.1), (10, 1.2)), 0.01, 0.01, 0.0, 0.02, 0.0, 1.0, ()), TUNING)
    with pytest.raises(pp.PlateError, match="winds"):
        pp.chart(TORSO, ((0, 1.1), (120, 1.1), (240, 1.1)), 300.0)
    # every point at one angle (a trace held at the view's horizon throughout): no area, refused by name, not a crash
    with pytest.raises(pp.PlateError, match="nothing to mesh"):
        pp.build(TORSO, pp.PolygonPlate(((20, 1.1), (20, 1.15), (20, 1.2), (20, 1.12)), 0.01, 0.01, 0.0, 0.02, 0.0, 1.0, ()), TUNING)
    with pytest.raises(pp.PlateError, match="spans"):
        pp.build(TORSO, pp.PolygonPlate(((-170, 1.1), (0, 1.1), (170, 1.1), (170, 1.2), (0, 1.2), (-170, 1.2)),
                                        0.01, 0.01, 0.0, 0.02, 0.0, 1.0, ()), dataclasses.replace(TUNING, max_span_deg=200.0))


def test_a_wide_front_plate_is_centred_on_its_edges_not_its_vertices():
    """Vertices at -170, 0, 170 average to the back; the edges between them run through the front."""
    wide = ((-170, 1.1), (0, 1.1), (170, 1.1), (170, 1.2), (0, 1.2), (-170, 1.2))
    ch = pp.chart(TORSO, wide, 350.0)
    assert abs(ch.centre) < 1e-6
    assert sorted(set(np.round(ch.flat(wide)[:, 0] / ch.scale, 6))) == [-170.0, 0.0, 170.0]


def test_crossing_grooves_share_a_vertex_and_cut_no_deeper_than_the_deeper():
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    flat = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    first, second = flat.grooves
    on_both = (pp.segment_distance(flat.points, first, False) < 1e-9) & (pp.segment_distance(flat.points, second, False) < 1e-9)
    assert on_both.sum() == 1
    plateau = CONCAVE.thickness + CONCAVE.crown
    assert pp.face_height(CONCAVE, flat, TUNING)[on_both][0] == pytest.approx(plateau - CONCAVE.grooves[0].depth)


def test_each_spacing_buys_vertices_where_it_is_asked_for():
    """interior_spacing thickens the open face, max_straight_step the outline, groove_spacing the cut lines."""
    def flat(**change):
        return pp.flatten(CONCAVE, pp.chart(TORSO, CONCAVE.contour, 300.0), dataclasses.replace(TUNING, **change), TORSO)

    def on_grooves(f):
        return sum(int((pp.segment_distance(f.points, c, False) < 1e-9).sum()) for c in f.grooves)

    base = flat()
    assert len(flat(interior_spacing=0.006).triangles) > len(base.triangles)
    assert len(flat(max_straight_step=0.0075).outline) > 1.5 * len(base.outline)
    assert on_grooves(flat(groove_spacing=0.0015)) > 1.8 * on_grooves(base)


def test_rings_sample_the_rolled_edge_and_the_crown():
    """Vertices stand at graded depths under the outline, so the C2 edge roll and dome are drawn, not jumped."""
    f = pp.flatten(CONCAVE, pp.chart(TORSO, CONCAVE.contour, 300.0), TUNING, TORSO)
    depth = pp.segment_distance(f.points, f.loop, True)
    depths = [d for d, _ in pp.ring_depths(max(CONCAVE.edge, CONCAVE.crown_reach), TUNING)]
    assert depths[0] == TUNING.ring_first and len([d for d in depths if d < CONCAVE.edge]) >= 3
    for d in depths:
        assert (np.abs(depth - d) < 0.25 * TUNING.ring_first).sum() >= 8


def test_the_outline_is_split_by_the_bodys_curve_under_it_not_by_a_fixed_step():
    """Every outline piece is no longer than max_straight_step and sags at most max_chord_error off its chord
    on the body, unless it is already at boundary_spacing; the lean outline has fewer points than a fixed
    boundary_spacing walk round it."""
    ch = pp.chart(TORSO, CONCAVE.contour, 300.0)
    f = pp.flatten(CONCAVE, ch, TUNING, TORSO)
    ring = f.points[f.outline]
    ends = np.roll(ring, -1, axis=0)
    length = np.hypot(*(ends - ring).T)
    body = [pp.on_body(TORSO, ch, pts) for pts in (ring, 0.5 * (ring + ends), ends)]
    sag = np.hypot.reduce(body[1] - 0.5 * (body[0] + body[2]), axis=1)
    assert (length <= TUNING.max_straight_step + 1e-9).all()
    assert ((sag <= TUNING.max_chord_error) | (length <= TUNING.boundary_spacing + 1e-9)).all()
    assert len(ring) < 0.6 * len(pp.densify(f.loop, TUNING.boundary_spacing, closed=True))


def test_a_tighter_chord_error_buys_outline_points_where_the_body_curves():
    def count(error):
        f = pp.flatten(CONCAVE, pp.chart(TORSO, CONCAVE.contour, 300.0), dataclasses.replace(TUNING, max_chord_error=error), TORSO)
        return len(f.outline)
    assert count(0.00002) > count(0.0002)


def test_only_the_wall_may_crease():
    """The creases a plate allows are its wall's two loops and its uprights, all edges of the solid; nothing
    on the rolled face or the grooves."""
    built = pp.solid(TORSO, CONCAVE, TUNING)
    assert set(map(frozenset, built.creases)) <= set(map(frozenset, edges_of(built.mesh)))
    flat = pp.flatten(CONCAVE, pp.chart(TORSO, CONCAVE.contour, 300.0), TUNING, TORSO)
    count, ring = len(flat.points), set(flat.outline)
    assert len(built.creases) == 3 * len(flat.outline)
    assert all(a % count in ring and b % count in ring for a, b in built.creases)


def test_a_plate_hovering_off_its_body_is_refused_and_one_resting_on_a_plate_is_not():
    """An underside further than max_surface_gap off what the plate sits on is a shell hovering off its limb;
    the same height on top of a plate that fills the space is seated."""
    high = dataclasses.replace(ACROSS_SEAM, standoff=0.020)
    with pytest.raises(pp.PlateError, match="max_surface_gap_m"):
        pp.build(TORSO, high, TUNING)
    assert pp.build(TORSO, dataclasses.replace(high, host=0.018), TUNING).faces
    with pytest.raises(pp.PlateError, match="max_surface_gap_m"):   # a lift counts: what matters is where it ends up
        pp.check_gap(ACROSS_SEAM, TUNING.max_surface_gap + 0.0001, TUNING)


def test_a_plate_s_map_is_its_chart_flat_as_drawn_in_three_islands():
    """Every face triangle has the area in the map it has in the chart, the underside is the same map seen from
    below, the wall is a strip of the outline's length; the three lie apart."""
    built = pp.solid(TORSO, CONCAVE, TUNING)
    n, v = len(built.flat.triangles), np.asarray(built.mesh.vertices)
    uv = [np.array(f) for f in built.uv]
    assert [len(f) for f in uv] == [len(f) for f in built.mesh.faces]
    area = lambda c: 0.5 * float(np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(np.roll(c[:, 0], -1), c[:, 1]))  # noqa: E731
    flat = [abs(area(built.flat.points[t])) for t in built.flat.triangles]
    for part in (uv[:n], uv[n:2 * n]):   # both wound as their faces are: no island is mirrored
        assert np.array([area(c) for c in part]) == pytest.approx(np.array(flat), abs=1e-12)
    wall = uv[2 * n:]
    assert all(area(c) > 0 for c in wall)
    around = sum(abs(np.ptp(c[:, 0])) for c in wall)
    ring = built.flat.outline
    assert around == pytest.approx(sum(np.linalg.norm(v[a] - v[b]) for a, b in zip(ring, ring[1:] + ring[:1])))
    spans = sorted((min(c[:, 0].min() for c in p), max(c[:, 0].max() for c in p)) for p in (uv[:n], uv[n:2 * n], wall))
    assert spans[0][1] < spans[1][0] and spans[1][1] < spans[2][0]


def test_a_hairline_follows_its_hosts_edge_and_sits_on_its_real_face():
    """width_m wide, inset_m inside the outline all along; seated on the host's face under it (the rolled edge
    stands lower than the dome), and refused where it would leave the host."""
    host = dataclasses.replace(ACROSS_SEAM, crown=0.004)
    built = pp.solid(TORSO, host, TUNING)
    line = pp.ribbon(built, (160, 1.05), (165, 1.20), 0.004, 0.003)
    band = built.chart.flat(line)
    depth = pp.segment_distance(pp.densify(band, 0.0005, closed=True), built.flat.loop, closed=True)
    assert depth.min() == pytest.approx(0.004, abs=1e-6) and depth.max() <= 0.007 + 1e-6
    under = pp.face_under(host, built, line, TUNING)
    assert built.underside + host.thickness * host.edge_ratio < under < built.underside + host.thickness + host.crown - 0.001
    with pytest.raises(pp.PlateError, match="leaves the plate"):
        pp.ribbon(built, (160, 1.05), (165, 1.20), 0.004, 0.5)
    with pytest.raises(pp.PlateError, match="does not lie over"):
        pp.face_under(host, built, ((60, 1.1), (90, 1.1), (90, 1.2)), TUNING)


def test_an_undercut_plate_shows_the_same_shell_and_sits_on_the_body():
    """A shell proud of the body: its rim and face stand where the hovering one's did, its middle comes down to
    the body; hovering, it is refused."""
    proud = dataclasses.replace(ACROSS_SEAM, standoff=0.028, thickness=0.009, edge_ratio=0.55)
    seated = dataclasses.replace(ACROSS_SEAM, standoff=0.014, thickness=0.023, edge_ratio=(0.014 + 0.55 * 0.009) / 0.023,
                                 undercut=0.014, undercut_reach=0.012)
    with pytest.raises(pp.PlateError, match="max_surface_gap_m"):
        pp.solid(TORSO, proud, TUNING)
    free = pp.solid(TORSO, proud, dataclasses.replace(TUNING, max_surface_gap=1.0))
    built = pp.solid(TORSO, seated, TUNING)
    a, b, n = np.asarray(free.mesh.vertices), np.asarray(built.mesh.vertices), len(built.flat.points)
    assert np.abs(a[n:] - b[n:]).max() < 3e-4                                        # the face
    rim = built.flat.outline
    assert np.abs(a[rim] - b[rim]).max() < 3e-4                                      # the rim's underside
    assert np.linalg.norm(a[:n] - b[:n], axis=1).max() == pytest.approx(0.014, abs=3e-4)   # the middle, seated
    with pytest.raises(pp.PlateError, match="thinner there"):
        pp.solid(TORSO, dataclasses.replace(seated, edge_ratio=0.62), TUNING)


SQUARE = np.array([(0.0, 0.0), (0.10, 0.0), (0.10, 0.10), (0.0, 0.10)])   # counter-clockwise
TABBED = np.array([(0.0, 0.0), (0.10, 0.0), (0.10, 0.10), (0.053, 0.10), (0.053, 0.115), (0.047, 0.115),
                   (0.047, 0.10), (0.0, 0.10)])   # a tab 6 mm wide, 15 mm tall on the top edge: under twice a 6 mm inset


def test_an_offset_is_the_mitred_inset_where_that_already_clears_every_edge():
    way = np.arange(len(SQUARE))
    assert np.array_equal(pp.offset(SQUARE, way, 0.006), pp.inset(SQUARE, 0.006)[way])


def test_an_offset_bridges_a_tab_narrower_than_twice_its_depth_and_never_steps_back():
    way = np.array([2, 3, 4, 5, 6, 7])                 # along the top edge, over the tab, right to left
    mitred, line = pp.inset(TABBED, 0.006)[way], pp.offset(TABBED, way, 0.006)
    gaps = lambda p: np.hypot(*(p - pp._nearest_on(p, TABBED)).T)  # noqa: E731
    assert gaps(mitred).min() < 0.001 and (np.diff(mitred[:, 0]) > 0).any()   # the mitre folds across the tab
    assert gaps(line).min() == pytest.approx(0.006, abs=1e-6) and pp.inside(line, TABBED).all()
    assert (np.diff(line[:, 0]) < 0).all()             # it keeps walking the way the edge does


def test_an_offset_keeps_a_sharp_spikes_mitre_its_depth_inside():
    """A thin spike: its tip's mitre lands inside the spike, nearer its sides than the depth (the traced slivers)."""
    spike = np.array([(0.0, 0.0), (0.10, 0.0), (0.10, 0.05), (0.16, 0.052), (0.10, 0.054), (0.10, 0.10), (0.0, 0.10)])
    way = np.array([1, 2, 3, 4, 5])
    mitred = pp.inset(spike, 0.006)[way]
    assert np.hypot(*(mitred - pp._nearest_on(mitred, spike)).T).min() < 0.001
    line = pp.offset(spike, way, 0.006)
    assert pp.inside(line, spike).all() and np.hypot(*(line - pp._nearest_on(line, spike)).T).min() > 0.006 - 1e-6


def test_a_pocket_clips_a_contour_to_its_band_and_refuses_an_empty_one():
    contour = ((10.0, 0.30), (40.0, 0.30), (40.0, 0.50), (10.0, 0.50))
    kept = np.array(pp.pocketed(contour, (0.0, 0.42)))
    assert kept[:, 1].max() == pytest.approx(0.42) and kept[:, 1].min() == pytest.approx(0.30)
    assert {round(t, 6) for t in kept[:, 0]} == {10.0, 40.0}
    with pytest.raises(pp.PlateError):
        pp.pocketed(contour, (0.60, 0.70))
    with pytest.raises(pp.PlateError):
        pp.pocketed(contour, (0.42, 0.40))


def test_a_solid_that_lost_a_triangle_is_refused(monkeypatch):
    """A chart mesh that drops a triangle (a hook in a traced contour once did) leaves the solid open: refused."""
    build = pp._solid
    monkeypatch.setattr(pp, "_solid", lambda *a: (lambda m: g.Mesh(m.vertices, m.faces[:-1]))(build(*a)))
    with pytest.raises(pp.PlateError, match="not closed"):
        pp.solid(TORSO, CONCAVE, TUNING)


def test_a_hairline_band_that_crosses_itself_round_a_hook_drops_the_crossing_points():
    """Round a hook the far path can swap sides with the near one: the band drops points until it is simple (and
    loses no more than that); with too little left on one path it is refused."""
    near = np.array([[0.0, 0.0], [0.01, 0.0], [0.02, 0.0], [0.03, 0.0]])
    far = np.array([[0.0, 0.003], [0.01, 0.003], [0.02, -0.002], [0.03, 0.003]])
    band = pp._untangled(near, far)
    assert pp.crossing(band) is None and len(band) == 7
    assert not any(np.allclose(p, [0.02, -0.002]) for p in band)
    with pytest.raises(pp.PlateError, match="crosses itself all along"):
        pp._untangled(near[:2], np.array([[0.01, -0.003], [0.0, 0.003]]))
