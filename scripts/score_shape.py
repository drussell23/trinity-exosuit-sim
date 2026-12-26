#!/usr/bin/env python3
"""
score_shape.py -- how closely the generated suit matches the reference line art, per view and region.

Generates the suit from config/suit_visual_profile.yaml (pure Python, no Blender), draws it
orthographically at each sheet's own scale and floor (assets/exosuit/ortho.py), and scores it against
the sheet's line art (assets/exosuit/sketch_fit.py) as config/sketch_fit.yaml says:

- landmarks: each landmark's height in every view against the suit's (the rig's joints win; a view
  further than landmark_tolerance_m from the suit is flagged);
- the suit pinned, never searched: front and back on the drawing's mirror axis, the side view on a
  plumb column measured on the sheet (the best-fit shift is printed only as a diagnostic);
- a read-only scoring pose: each forearm turned about its elbow to the sketch's lean, so A-pose splay
  is not scored as forearm thickness, and in the side view the legs turned to the sheet's leaning axis;
- per view and region: silhouette IoU; the oriented chamfer distance between the suit's visible part
  boundaries and the sketch's thinned ink as precision (suit to ink) and recall (ink to suit), with p95;
  and the signed boundary error: protrusion (suit outside the sketch) against deficit (inside it), mm;
- an overlay per view in --out: shared silhouette grey, sketch-only blue, suit-only red, ink dark
  grey, suit edges green (on a line) to red (far from any).

Usage: python scripts/score_shape.py [--out build/shape_fit] [--json scores.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assets" / "exosuit"))

import design  # noqa: E402
import ortho  # noqa: E402
import sketch_fit as fit  # noqa: E402
from backend import skeleton  # noqa: E402
from backend.sketch_fit_config import load_sketch_fit, suit_height  # noqa: E402
from backend.suit_spec import load_suit_spec  # noqa: E402
from backend.visual_profile import load_visual_profile  # noqa: E402

VIEW_KEYS = {"front": "front_m", "back": "back_m", "side": "side_m"}


def landmark_rows(cfg: Mapping[str, Any], spec: Mapping[str, Any], profile: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every landmark: its height in each view, on the suit, and which views are off the suit by more
    than the tolerance."""
    rows = []
    for mark in cfg["landmarks"]:
        suit = suit_height(mark["suit"], spec, profile)
        views = {view: mark[key] for view, key in VIEW_KEYS.items()}
        seen = [h for h in views.values() if h is not None]
        off = {view: h - suit for view, h in views.items() if h is not None and abs(h - suit) > cfg["landmark_tolerance_m"]}
        rows.append({"name": mark["name"], "views": views, "suit_m": suit, "off_m": off,
                     "spread_m": (max(seen) - min(seen)) if seen else 0.0})
    return rows


def sketch_view(view: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The view's crop of its sheet: ruler, frame for the suit (x = 0 still unplaced), its ink, the ink lines
    thinned, the silhouette, and where the crop starts on the sheet."""
    gray = np.asarray(Image.open(ROOT / cfg["sheets"][view["sheet"]]).convert("L"), float)
    found = fit.ruler(gray, cfg["ruler"])
    top = (cfg["ruler"]["ticks"] - 1) * cfg["ruler"]["step_m"]
    rows, cols = fit.window(found, tuple(int(c) for c in view["columns_px"]), top, cfg["sketch"]["margin_m"], gray.shape)
    crop = gray[rows, cols]
    ink = fit.ink(crop, cfg["sketch"]["ink_max"], cfg["sketch"]["min_island_px"])
    frame = ortho.Frame(found.px_per_m, found.floor_row - rows.start, crop.shape[1] / 2.0, crop.shape)
    return {"frame": frame, "ink": ink, "lines": fit.thin(ink), "silhouette": fit.silhouette(ink, cfg["sketch"]["seal_px"]),
            "mm_per_px": 1000.0 / found.px_per_m, "first_col": cols.start}


def anchored(view: Mapping[str, Any], sketch: Mapping[str, Any], suit: Any, cfg: Mapping[str, Any]) -> ortho.Frame:
    """The frame with the suit pinned: its plumb bone end on the measured sheet column, or (no plumb) its
    x = 0 on the drawing's own mirror axis. Never searched against the suit."""
    frame, plumb = sketch["frame"], view["plumb"]
    if plumb is None:
        axis = fit.symmetry_axis(sketch["silhouette"], int(round(cfg["render"]["symmetry_search_m"] * frame.px_per_m)))
        return ortho.Frame(frame.px_per_m, frame.floor_row, axis, frame.shape)
    bone = next(b for b in suit.bones if b.name == plumb["bone"])
    point = np.asarray(getattr(bone, plumb["end"]), float)
    at = ortho.project(point, view["camera"], ortho.Frame(frame.px_per_m, frame.floor_row, 0.0, frame.shape))[0]
    return ortho.Frame(frame.px_per_m, frame.floor_row, plumb["column_px"] - sketch["first_col"] - at, frame.shape)


def best_shift(ids: np.ndarray, silhouette: np.ndarray, search_px: int) -> int:
    """Diagnostic only: the horizontal shift (px) of the pinned suit that would best overlap the sketch."""
    everywhere = np.ones(ids.shape, bool)
    scores = {s: fit.iou(ortho.shift(ids, s) >= 0, silhouette, everywhere) for s in range(-search_px, search_px + 1)}
    return max(scores, key=lambda s: scores[s])


def _turned(corners: np.ndarray, moving: np.ndarray, elbow: np.ndarray, degrees: float) -> np.ndarray:
    """Corners of the moving triangles turned about the y axis through the elbow (front view's plane): a
    positive angle swings the limb toward the image's right below the elbow."""
    beta = -np.radians(degrees)
    turn = np.array([[np.cos(beta), 0.0, np.sin(beta)], [0.0, 1.0, 0.0], [-np.sin(beta), 0.0, np.cos(beta)]])
    out = corners.copy()
    out[moving] = (corners[moving] - elbow) @ turn.T + elbow
    return out


def _leans(silhouette: np.ndarray, frame: ortho.Frame, pose: Mapping[str, Any]) -> list[float]:
    """Each posed limb's lean (degrees) in a front silhouette over pose.rows_m."""
    rows = sorted(int(frame.floor_row - h * frame.px_per_m) for h in pose["rows_m"])
    return [float(np.degrees(fit.limb_angle(silhouette, slice(*rows), limb["side"]))) for limb in pose["limbs"]]


def _under(bones: Mapping[str, Any], name: str) -> list[str]:
    """The bone and every bone hanging from it."""
    out = [name]
    for bone in bones.values():
        if bone.parent in out and bone.name not in out:
            out += _under(bones, bone.name)
    return out


class _Posing:
    """The scoring pose being built: corners, where each bone's head now is, and the turns made, in order."""

    def __init__(self, suit: Any, corners: tuple):
        self.points, self.owners = corners
        self.names, self.bones = [p.segment for p in suit.parts], {b.name: b for b in suit.bones}
        self.heads = {b.name: np.asarray(b.head, float) for b in suit.bones}
        self.heads |= {f"{b.name}.tail": np.asarray(b.tail, float) for b in suit.bones}
        self.report: list[dict[str, Any]] = []

    def turn(self, bone: str, degrees: float, **facts: Any) -> None:
        """The bone and all below it turned about its head (where it now is)."""
        moves, pivot = _under(self.bones, bone), self.heads[bone].copy()
        moving = np.isin(self.owners, [i for i, n in enumerate(self.names) if n in moves])
        self.points = _turned(self.points, moving, pivot, degrees)
        for key in [k for k in self.heads if k.split(".")[0] in moves]:
            self.heads[key] = _turned(self.heads[key][None, :], np.array([True]), pivot, degrees)[0]
        self.report.append({"bone": bone, "pivot": pivot.tolist(), "moves": moves, "turned_deg": degrees, **facts})



def scoring_pose(cfg: Mapping[str, Any], sketches: Mapping[str, Any], suit: Any, corners: tuple) -> dict[str, Any]:
    """Read-only scoring pose: each forearm turned rigidly about its elbow by the difference between the
    sketch's lean and the suit's (both read the same way from their front silhouettes; at most max_turn_deg),
    so splay is not scored as thickness. The look's own pose is untouched. The report lists every turn in
    order: bone, pivot, the bones it moved, degrees."""
    pose = cfg["pose"]
    if cfg["views"][pose["view"]]["camera"] != "front":
        raise SystemExit(f"pose.view {pose['view']}: the scoring pose is measured in a front-camera view")
    sketch, frame = sketches[pose["view"]], sketches[pose["view"]]["anchored"]
    posing = _Posing(suit, corners)
    target = _leans(sketch["silhouette"], frame, pose)
    start = _leans(ortho.raster(posing.points, posing.owners, "front", frame) >= 0, frame, pose)
    for limb, want, have in zip(pose["limbs"], target, start):
        posing.turn(limb["bone"], float(np.clip(want - have, -pose["max_turn_deg"], pose["max_turn_deg"])),
                    sketch_deg=want, suit_deg=have)
    return {"corners": (posing.points, posing.owners), "report": posing.report}


def _about_x(points: np.ndarray, moving: np.ndarray, pivot: np.ndarray, degrees: float) -> np.ndarray:
    """Points of the moving triangles turned about the x axis through the pivot (the side view's plane): a
    positive angle swings what hangs below the pivot toward the back (+y)."""
    a = np.radians(degrees)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    out = points.copy()
    out[moving] = (points[moving] - pivot) @ turn.T + pivot
    return out


def leg_turns(cfg: Mapping[str, Any], frame: ortho.Frame, bones: Sequence[Any]) -> list[dict[str, Any]]:
    """The side view's leg turns (leg_pose.axis_px), in order: each segment about its top joint (where the
    turns before it left it) so it leans as the sheet's axis does; about: x, the side view's plane."""
    pose, axis = cfg["leg_pose"], cfg["leg_pose"]["axis_px"]
    ends = {b.name: np.array([b.head, b.tail], float) for b in bones}
    report = []
    for (top, bottom), segment in zip(zip(axis, axis[1:]), pose["segments"]):
        head, tail = ends[segment["pivot"]]
        want = np.degrees(np.arctan2((bottom[1] - top[1]) / frame.px_per_m, top[0] - bottom[0]))
        turn = float(want - np.degrees(np.arctan2(tail[1] - head[1], head[2] - tail[2])))
        for bone in segment["bones"]:
            ends[bone] = _about_x(ends[bone], np.ones(2, bool), head, turn)
        report.append({"bone": segment["pivot"], "pivot": head.tolist(), "moves": list(segment["bones"]),
                       "sketch_deg": float(want), "turned_deg": turn, "about": "x"})
    carried = pose["carried"]
    start = next(np.asarray(b.tail, float) for b in bones if b.name == carried["with"])
    report.append({"slide_m": float(ends[carried["with"]][1][1] - start[1]), "moves": list(carried["bones"]), "about": "slide"})
    return report


def turned_by(points: np.ndarray, moving: np.ndarray, turn: Mapping[str, Any]) -> np.ndarray:
    """Points of the moving rows moved by one scoring-pose turn: about y (the front view's plane), about x
    (the side view's) or slid front to back (the carried boots)."""
    if turn.get("about") == "slide":
        out = points.copy()
        out[moving, ..., 1] += turn["slide_m"]
        return out
    about = _about_x if turn.get("about") == "x" else _turned
    return about(points, moving, np.asarray(turn["pivot"], float), turn["turned_deg"])


def leg_pose(cfg: Mapping[str, Any], frame: ortho.Frame, suit: Any, corners: tuple) -> dict[str, Any]:
    """Read-only side-view pose: each leg segment turned about its top joint so it leans as the sheet's
    axis does (leg_turns), the segments below carried along; the carried bones (the boots) only slid
    front-to-back with their joint, so they stay flat on the floor as the sheet draws them."""
    points, owners = corners
    names = [p.segment for p in suit.parts]
    report = leg_turns(cfg, frame, suit.bones)
    for turn in report:
        points = turned_by(points, np.isin(owners, [i for i, n in enumerate(names) if n in turn["moves"]]), turn)
    return {"corners": (points, owners), "report": [t for t in report if t["about"] == "x"]}


def region_scores(drawn: Mapping[str, Any], sketch: Mapping[str, Any], area: np.ndarray, names: list[str],
                  edges: Mapping[str, float]) -> dict[str, Any]:
    """Whole-view and per-region scores: IoU, oriented chamfer (precision, recall) and signed boundary."""
    sigma = edges["orientation_sigma_px"]
    angles = (fit.tangents(drawn["edges"], sigma), fit.tangents(sketch["lines"], sigma))
    out = {}
    for index, name in [(-2, "whole")] + list(enumerate(names)):
        where = np.ones(area.shape, bool) if index == -2 else area == index
        out[name] = {"iou": fit.iou(drawn["silhouette"], sketch["silhouette"], where),
                     **fit.edge_scores(drawn["edges"], sketch["lines"], where, angles, edges, sketch["mm_per_px"]),
                     **fit.boundary_scores(drawn["silhouette"], sketch["silhouette"], where, sketch["mm_per_px"])}
    return out


def score_view(view: Mapping[str, Any], cfg: Mapping[str, Any], suit: Any, corners: tuple,
               sketch: Mapping[str, Any]) -> dict[str, Any]:
    """One view: the suit drawn pinned over the sketch (posed), the region map, the scores, the overlay."""
    frame = sketch["anchored"]
    ids = ortho.raster(*corners, view["camera"], frame)
    drawn = {"silhouette": ids >= 0, "edges": ortho.boundaries(ids)}
    bones = ortho.nearest_bone([(b.head, b.tail) for b in suit.bones], view["camera"], frame)
    area = fit.regions(bones, [b.name for b in suit.bones], frame, cfg["regions"])
    scores = region_scores(drawn, sketch, area, [r["name"] for r in cfg["regions"]], cfg["edges"])
    picture = fit.overlay(sketch["silhouette"], drawn["silhouette"], sketch["lines"], drawn["edges"],
                          fit.nearest_ink(sketch["lines"]), cfg["overlay"], sketch["mm_per_px"])
    search = int(round(cfg["render"]["shift_search_m"] * frame.px_per_m))
    return {"anchor": "mirror axis" if view["plumb"] is None else f"plumb {view['plumb']['bone']}.{view['plumb']['end']}",
            "shift_mm": 0.0, "best_fit_shift_mm": best_shift(ids, sketch["silhouette"], search) * sketch["mm_per_px"],
            "scores": scores, "picture": picture}


def _print_landmarks(rows: list[dict[str, Any]]) -> None:
    show = lambda h: "   -  " if h is None else f"{h:6.3f}"   # noqa: E731
    print(f"{'landmark':14s} {'front':>6s} {'back':>6s} {'side':>6s} {'suit':>6s} {'spread':>6s}  views off the suit (m)")
    for row in rows:
        off = ", ".join(f"{v} {d:+.3f}" for v, d in row["off_m"].items()) or "agree"
        print(f"{row['name']:14s} {show(row['views']['front'])} {show(row['views']['back'])} {show(row['views']['side'])} "
              f"{row['suit_m']:6.3f} {row['spread_m']:6.3f}  {off}")


def _print_scores(results: Mapping[str, Mapping[str, Any]], pose: list[Mapping[str, Any]]) -> None:
    print(f"\n{'view':6s} {'region':10s} {'IoU':>6s} {'prec mm':>8s} {'recall mm':>9s} {'p95 mm':>7s} "
          f"{'protrude':>8s} {'deficit':>8s} {'signed':>7s}")
    for view, result in results.items():
        for region, s in result["scores"].items():
            print(f"{view:6s} {region:10s} {s['iou']:6.3f} {s['precision_mm']:8.1f} {s['recall_mm']:9.1f} {s['p95_mm']:7.1f} "
                  f"{s['protrusion_mm']:8.1f} {s['deficit_mm']:8.1f} {s['signed_boundary_error_mm']:+7.1f}")
        print(f"{view:6s} pinned on {result['anchor']}; best-fit shift would be {result['best_fit_shift_mm']:+.1f} mm (diagnostic)")
    for limb in pose:
        print(f"pose   {limb['bone']}: sketch {limb['sketch_deg']:+.1f} deg, suit {limb['suit_deg']:+.1f}, "
              f"turned {limb['turned_deg']:+.1f} about the elbow (scoring only)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "shape_fit")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    cfg, spec, profile = load_sketch_fit(), load_suit_spec(), load_visual_profile()
    suit = design.generate(profile, skeleton.rig(spec))
    corners = ortho.triangles([part.mesh for part in suit.parts])
    rows = landmark_rows(cfg, spec, profile)
    sketches = {name: sketch_view(view, cfg) for name, view in cfg["views"].items()}
    for name, view in cfg["views"].items():
        sketches[name]["anchored"] = anchored(view, sketches[name], suit, cfg)
    posed = scoring_pose(cfg, sketches, suit, corners)
    legs = leg_pose(cfg, sketches[cfg["leg_pose"]["view"]]["anchored"], suit, posed["corners"])
    drawn = {name: legs["corners"] if name == cfg["leg_pose"]["view"] else posed["corners"] for name in cfg["views"]}
    results = {name: score_view(view, cfg, suit, drawn[name], sketches[name]) for name, view in cfg["views"].items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        Image.fromarray(result.pop("picture")).save(args.out / f"{name}_overlay.png")
    _print_landmarks(rows)
    _print_scores(results, posed["report"])
    for leg in legs["report"]:
        print(f"pose   {leg['bone']}: sheet leans {leg['sketch_deg']:+.1f} deg back, turned {leg['turned_deg']:+.1f} (side view, scoring only)")
    if args.json:
        args.json.write_text(json.dumps({"landmarks": rows, "pose": posed["report"], "leg_pose": legs["report"],
                                         "views": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
