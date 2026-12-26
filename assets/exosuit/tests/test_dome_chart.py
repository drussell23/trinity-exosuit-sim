"""The tangent chart (dome_chart.py): a plate over a dome's pole, where (theta, z) pinch, laid without pinching."""
import dataclasses
import math

import numpy as np
import pytest

import dome_chart as dc
import geometry as g
import polygon_plate as pp
TUNING = pp.Tuning(0.012, 0.005, 0.003, 0.3, 0.8, 300.0, 12, 3, 0.01, 0.0010, 1.4, 0.0002, 0.015, 0.017)   # test_polygon_plate's

RADIUS = 0.1
# A sphere of RADIUS about z = 0 (a station every 5 degrees of latitude, closing to 0.1 mm at the pole): a crown, plainly.
DOME = g.Profile1D([[RADIUS * math.sin(math.radians(lat)), r, r, r, 0.0, 0.0, 2.0]
                    for lat, r in [(lat, max(RADIUS * math.cos(math.radians(lat)), 1e-4)) for lat in range(-60, 91, 5)]])
DOME_TUNING = dataclasses.replace(TUNING, dome=dc.DomeTuning(0.0005, 0.4, 0.001, 30, 0.002, 70.0))
OVER_THE_POLE = tuple((0.03 * math.cos(a), 0.05 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False))
CROWN = pp.PolygonPlate(OVER_THE_POLE, 0.003, 0.004, 0.002, 0.012, 0.004, 0.6, (), tangent=dc.Tangent(0.0, (0.0, 90.0)))


def test_a_plate_over_the_pole_is_laid_without_pinching():
    """Every face edge on the body is as long as in the chart, stretched only by the dome's slope under it (at
    most 1 / cos of the steepest tilt), never shrunk toward a point: (theta, z) would crush every edge at the pole."""
    built = pp.solid(DOME, CROWN, DOME_TUNING)
    assert not g.open_edges(built.mesh)
    v, flat = np.asarray(built.mesh.vertices), built.flat
    reach = np.hypot(*flat.points.T).max() + 0.004
    steepest = 1.0 / math.cos(math.asin(min(reach / RADIUS, 1.0)))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ends = flat.triangles[:, [a, b]]
        chart = np.hypot(*(flat.points[ends[:, 0]] - flat.points[ends[:, 1]]).T)
        under = np.linalg.norm(v[ends[:, 0]] - v[ends[:, 1]], axis=1)
        assert (under / chart).min() > 0.99 and (under / chart).max() < steepest * 1.1


def test_the_same_plate_cannot_be_charted_round_its_chain():
    """Its outline in (theta, z) jumps a half turn across the pole: the round chart refuses what the tangent one lays."""
    body = pp.solid(DOME, CROWN, DOME_TUNING).chart.points(DOME, np.array(OVER_THE_POLE))
    theta = np.degrees(np.arctan2(-body[:, 0], -body[:, 1]))
    with pytest.raises(pp.PlateError):
        pp.chart(DOME, list(zip(theta, body[:, 2])), 300.0)


def test_a_chart_point_lies_on_the_body_straight_under_it():
    ch = pp.plate_chart(DOME, CROWN, DOME_TUNING)
    flat = np.array(OVER_THE_POLE)
    body = ch.points(DOME, flat)
    back = np.column_stack([(body - ch.centre) @ ch.e1, (body - ch.centre) @ ch.e2])
    assert back == pytest.approx(flat, abs=1e-9)
    assert np.linalg.norm(body, axis=1) == pytest.approx(np.full(len(flat), RADIUS), abs=2e-4)


def test_the_plane_is_square_to_the_surface_and_u_runs_toward_the_suits_right():
    ch = pp.plate_chart(DOME, dataclasses.replace(CROWN, tangent=dc.Tangent(0.0, (20.0, 30.0))), DOME_TUNING)
    assert ch.normal == pytest.approx(dc.direction(20.0, 30.0), abs=2e-3)   # a sphere's normal is its radius
    assert [ch.e1 @ ch.e2, ch.e1 @ ch.normal, ch.e2 @ ch.normal] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    front = pp.plate_chart(DOME, dataclasses.replace(CROWN, tangent=dc.Tangent(0.0, (0.0, 0.0))), DOME_TUNING)
    assert front.e1 == pytest.approx([-1.0, 0.0, 0.0], abs=2e-3) and front.e2 == pytest.approx([0.0, 0.0, 1.0], abs=2e-3)


def test_a_plate_wrapping_too_far_round_the_dome_or_off_it_is_refused():
    wide = tuple((0.2 * x / 0.03, 0.2 * y / 0.05) for x, y in OVER_THE_POLE)
    with pytest.raises(pp.PlateError, match="misses the chain's surface|wraps too far"):
        pp.solid(DOME, dataclasses.replace(CROWN, contour=wide), DOME_TUNING)
    steep = tuple((x * 3.15, y * 1.9) for x, y in OVER_THE_POLE)   # 95 mm out on a 100 mm dome: 72 deg of tilt
    with pytest.raises(pp.PlateError, match="wraps too far"):
        pp.solid(DOME, dataclasses.replace(CROWN, contour=steep), DOME_TUNING)
    with pytest.raises(pp.PlateError, match="no tangent settings"):
        pp.solid(DOME, CROWN, TUNING)


def test_how_head_on_a_view_sees_the_dome_is_its_true_normal_and_nothing_off_it():
    """facing's lattice normals match the stencil normals body gives (to the lattice's interpolation), and a chart
    point off the dome reads -1: nothing sees it."""
    chart = dc.tangent_chart(DOME, dc.Tangent(0.0, (0.0, 60.0)), DOME_TUNING.dome)
    flat = np.array([[u, v] for u in np.linspace(-0.05, 0.05, 5) for v in np.linspace(-0.05, 0.05, 5)])
    for toward in (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), dc.direction(0.0, 60.0)):
        assert np.allclose(chart.facing(flat, toward), chart.body(DOME, flat)[1] @ toward, atol=1e-2)   # two 2 mm finite differences
    assert chart.facing(np.array([[0.5, 0.0]]), np.array([0.0, -1.0, 0.0]))[0] == -1.0


BAND = tuple((0.03 * x, 0.13 * y) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)))   # forehead to nape over the top
CREST = dataclasses.replace(CROWN, contour=BAND, tangent=dc.Tangent(0.0, (0.0, 90.0), "ring"))


def test_a_band_over_the_head_lies_on_a_ring_where_no_plane_holds_it():
    """A band 148 degrees long over the pole: the plane refuses it (13 cm each way off its touch point, past the
    10 cm sphere: its casts miss); the ring round
    the level axis lays it with every edge true to within the band's own width off the ring (its arcs at
    sqrt(R^2 - u^2) of R) and the plate's thickness outward."""
    with pytest.raises(pp.PlateError, match="misses the chain's surface"):
        pp.solid(DOME, dataclasses.replace(CREST, tangent=dc.Tangent(0.0, (0.0, 90.0))), DOME_TUNING)
    built = pp.solid(DOME, CREST, DOME_TUNING)
    assert not g.open_edges(built.mesh)
    v, flat = np.asarray(built.mesh.vertices), built.flat
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ends = flat.triangles[:, [a, b]]
        chart = np.hypot(*(flat.points[ends[:, 0]] - flat.points[ends[:, 1]]).T)
        under = np.linalg.norm(v[ends[:, 0]] - v[ends[:, 1]], axis=1)
        assert (under / chart).min() > math.sqrt(1.0 - (0.03 / RADIUS) ** 2) - 0.01 and (under / chart).max() < 1.15


def test_a_ring_chart_point_lies_on_the_body_under_it_and_is_symmetric_on_the_centre_plane():
    ch = pp.plate_chart(DOME, CREST, DOME_TUNING)
    flat = np.array(BAND) * 0.9
    body = ch.points(DOME, flat)
    assert ch.laid(body) == pytest.approx(flat, abs=1e-9)
    assert np.linalg.norm(body, axis=1) == pytest.approx(np.full(len(flat), RADIUS), abs=2e-4)
    assert ch.symmetric(1e-9) and ch.axis == pytest.approx([-1.0, 0.0, 0.0]) and ch.along == pytest.approx([0.0, 1.0, 0.0])
    with pytest.raises(dc.DomeError, match="plane or ring"):
        dc.tangent_chart(DOME, dc.Tangent(0.0, (0.0, 90.0), "cone"), DOME_TUNING.dome)
