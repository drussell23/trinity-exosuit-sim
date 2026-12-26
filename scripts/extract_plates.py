#!/usr/bin/env python3
"""
extract_plates.py -- polygon plate seeds traced off the reference sheets, checked by a round trip.

For each seed (x,z metres, in the view as score_shape.py pins it): the ink-closed region there is traced,
simplified and inverted onto its chain (assets/exosuit/contour_extract.py), built as a polygon plate with the
visual profile's polygon_plate defaults, and drawn back through ortho.py over the region. A seed that fails
extract.round_trip's dual gate (IoU under the region's perimeter-aware floor, or edges farther apart than the
edge limits), or that grazed past the horizon, is reported, not written as good. Prints the passing plates as
polygon_plates YAML (or writes it to --out); --preview writes, per view, every region (blue) under its plate
(red).

Two ways to name seeds:
  --view front --chain torso --segment torso --seed x,z [--seed ...]   plates with extract.seed_plate
  --block torso_4a                                                     sketch_fit.yaml plate_blocks.torso_4a:
                                                                       each seed with its own view, chain,
                                                                       name, standoff, thickness, crown, material
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_shape as shape  # noqa: E402  (puts the repo and assets/exosuit on the path)
import contour_extract as ce  # noqa: E402
import design  # noqa: E402
import limb_frame  # noqa: E402


def _twin(spec: Mapping[str, Any], camera: str, seed: Sequence[float], turns: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a seed on a mirrored limb lies on its left twin: the side view sees only the left; front and
    back, the seed's side of the sheet against the right limb's."""
    if camera == "left":
        return True
    middle = 0.5 * (min(r[0] for r in spec["sections"]) + max(r[0] for r in spec["sections"]))
    right = limb_frame.axis_line(spec, np.array([middle]), False, turns)[0] @ np.array(ce.ortho.CAMERAS[camera][0], float)
    return (seed[0] > 0) != (right > 0)


def limb_view(job: Mapping[str, Any], seed: Sequence[float], ctx: Mapping[str, Any]) -> dict[str, Any]:
    """For a seed on a chain placed by an origin or pose (an arm): the view straightened along the axis of the
    limb it lies on (limb_frame), the chain in its own frame, the seed's pixel there and the twin it is on."""
    spec = next(c for c in ctx["profile"]["chains"] if c["name"] == job["chain"])
    frame, camera, turns = ctx["sketch"]["anchored"], ctx["view"]["camera"], ctx["turns"]
    twin = _twin(spec, camera, seed, turns)
    span = (min(r[0] for r in spec["sections"]), max(r[0] for r in spec["sections"]))
    straight = limb_frame.straight(frame, camera, spec, span, twin, turns, ctx["cfg"]["body_fit"]["axis_reach_m"])
    pixel = straight.pixel_of(frame.centre_col + seed[0] * frame.px_per_m, frame.floor_row - seed[1] * frame.px_per_m)
    sketch = {"ink": straight.sample(ctx["sketch"]["ink"], False), "silhouette": straight.sample(ctx["sketch"]["silhouette"], False),
              "anchored": straight.frame}
    own = shape.design.Chain({**spec, "origin": [0.0, 0.0, 0.0], "pose_deg": 0.0})
    return {"sketch": sketch, "chain": own, "pixel": pixel, "placement": (twin, True)}


def _leaning(spec: Mapping[str, Any], ctx: Mapping[str, Any]) -> bool:
    """Whether the view's scoring pose turns this chain's bones (the side view's legs lean with the sheet)."""
    bones = {seg["segment"] for seg in spec["segments"]}
    bones |= {shape.design.mirrored_name(b) for b in bones}
    return any(bones & set(turn["moves"]) for turn in ctx["turns"])


def _seen(job: Mapping[str, Any], seed: Sequence[float], ctx: Mapping[str, Any]) -> dict[str, Any]:
    """The sketch, chain, seed pixel and placement a seed is traced with (straightened along a placed or
    leaning limb)."""
    spec = next(c for c in ctx["profile"]["chains"] if c["name"] == job["chain"])
    if limb_frame.is_placed(spec) or _leaning(spec, ctx):
        return limb_view(job, seed, ctx)
    frame = ctx["sketch"]["anchored"]
    return {"sketch": ctx["sketch"], "chain": ctx["chains"][job["chain"]], "pixel": ce.seed_pixel(seed, frame), "placement": None}


def tuned(job: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
    """The extract settings for a seed: the sheet's, with the tracing its own `trace` sets (never the gate)."""
    return {**ctx["cfg"]["extract"], **{k: v for k, v in (job.get("trace") or {}).items() if v is not None}}


def traced(job: Mapping[str, Any], seed: Sequence[float], ctx: Mapping[str, Any], start: Optional[float] = None,
           shared: Optional[tuple[Any, dict[str, Any]]] = None, centre: bool = False,
           fuse: Optional[tuple[Callable[[list[list[float]]], list[list[float]]], Any]] = None) -> dict[str, Any]:
    """One view's trace of a seed: its region, placement and contour (refined against its own drawn plate, or
    with `fuse`, (contour to fused contour, its zone's band), against the whole plate it is fused into, judged
    only in the view's zone as the round trip is); with `start`, only what lies further round the chain than
    that angle, refined as cut there."""
    cfg, geometry, camera = tuned(job, ctx), ctx["profile"]["geometry"], ctx["view"]["camera"]
    seen = _seen(job, seed, ctx)
    sketch, chain = seen["sketch"], seen["chain"]
    frame = sketch["anchored"]
    sheet = (sketch["silhouette"], sketch["ink"])
    mask = ce.on_chain(ce.region(sketch["ink"], sketch["silhouette"], seen["pixel"], cfg), frame, chain.profile.span,
                       ce.outline(sheet, cfg["dome_outline_stroke_px"]))
    if job.get("split") and job["split"]["view"] == ctx["name"]:
        mask = ce.split_region(mask, frame, job["split"]["line"], job["split"]["keep"])
    sided = centre and camera == "left"    # a centre plate's side view: its flank as seen, standing for both
    mirrored, mirror = (False, False) if sided else seen["placement"] or ce.placement(mask, frame, camera)
    if job["plate"].get("tangent_from") and not (mirror or sided):    # a centre plate head on: the suit's symmetry
        mask = ce.symmetric(mask, frame)
    cut = (lambda found: found) if start is None else (lambda found: ce.behind(found, start, not mirror))  # noqa: E731
    at, tangent = _viewed(job, chain, (camera, mirrored, not mirror), (mask, sheet), frame, cfg, geometry, shared)
    draw = lambda found: ce.drawn(spec_of(job, cut(found), mirror, tangent), chain, geometry, camera, frame, mirrored)  # noqa: E731
    zone = None if fuse is None else draw(fuse[1])        # outside its zone the region stands for the drawing
    whole = draw if fuse is None else (lambda found: (draw(fuse[0](cut(found))) & zone) | (mask & ~zone))  # noqa: E731
    found = ce.contour(mask, frame, at, ce.rim(geometry, job["plate"]), cfg, whole)
    contour = found["contour"] if tangent else [[round(t, 2), round(z, 4)] for t, z in cut(found["contour"])]
    return {"view": ctx["name"], "mask": mask, "silhouette": sketch["silhouette"], "mirrored": mirrored, "mirror": mirror, "draw": draw,
            "surface": ce.Symmetric(at) if sided else at, "cut": start is not None,
            **found, "contour": contour, "tangent": tangent}


def _viewed(job: Mapping[str, Any], chain: Any, seen: tuple[str, bool, bool], drawn: tuple[Any, Any], frame: Any, cfg: Mapping[str, Any],
            geometry: Mapping[str, Any], shared: Optional[tuple[Any, dict[str, Any]]]) -> tuple[Any, Optional[dict[str, Any]]]:
    """What a region is solved onto: its chain round its axis, or (a seed whose plate names `tangent_from`, a
    joint) a tangent chart toward the region's middle (its first view's chart, `shared`, in its second); `seen`
    is (camera, solved mirrored, a centre plate), `drawn` (the region's mask, the sheet's (silhouette, ink))."""
    joint = job["plate"].get("tangent_from")
    if joint is None:
        return ce.surface(chain, *seen[:2]), None
    if job.get("cut"):
        raise ce.ExtractError("a tangent-chart seed is not cut (its chart has no angle round the chain to cut at)")
    return ce.dome_view(chain, *seen[:2], drawn[0], frame, joint, cfg, design._dome(geometry["polygon_plate"]["tangent"]), shared, seen[2],
                        (job["plate"]["tangent_shape"], job["plate"]["tangent_axis_deg"]), drawn[1])


def spec_of(job: Mapping[str, Any], found: list[list[float]], mirror: bool, tangent: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    return ce.seed_spec(job["name"], job["chain"], job["segment"], found, job["plate"], mirror, tangent)


def _traces(job: Mapping[str, Any], views: Callable[[str], Mapping[str, Any]], start: Optional[float]) -> list[dict[str, Any]]:
    """A seed traced in its view, and in its `also` view on the first one's chart."""
    traces = [traced(job, job["seed"], views(job["view"]), start)]
    if job.get("also"):
        first = traces[0]
        traces.append(traced(job, job["also"]["seed"], views(job["also"]["view"]),
                             shared=(first["surface"].chart, first["tangent"]) if first["tangent"] else None,
                             centre=first["tangent"] is not None and not first["mirror"]))
    if len({t["mirror"] for t in traces}) > 1:
        raise ce.ExtractError("its two views disagree on whether it is a centre plate")
    return traces if len(traces) == 1 else _refined(job, views, start, traces)


def _fusion(job: Mapping[str, Any], views: Callable[[str], Mapping[str, Any]],
            traces: Sequence[Mapping[str, Any]]) -> Callable[[Sequence[list[list[float]]]], list[list[float]]]:
    """The views' contours to the one plate they fuse into (ce.fused, a centre plate kept symmetric: one view's
    alone is averaged with its mirror the same way)."""
    shared = views(job["view"])
    profile, cfg = shared["chains"][job["chain"]].profile, shared["cfg"]["extract"]
    surfaces, centre = [t["surface"] for t in traces], traces[0]["tangent"] is not None and not traces[0]["mirror"]
    return lambda contours: ce.fused(list(contours), surfaces, profile, cfg, centre)


def _refined(job: Mapping[str, Any], views: Callable[[str], Mapping[str, Any]], start: Optional[float],
             traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each view traced again, refined against the plate fused from its contour and the other view's: the
    round trip judges the fused plate, and one plate built whole is no two halves built apart (the crown
    lifted off its sag as one: its nape edge drawn 0.6 mm higher than the back's half alone, over the gate)."""
    fuse, first = _fusion(job, views, traces), traces[0]
    calls = [(job["seed"], job["view"], {"start": start}),
             (job["also"]["seed"], job["also"]["view"], {"shared": (first["surface"].chart, first["tangent"]) if first["tangent"] else None,
                                                         "centre": first["tangent"] is not None and not first["mirror"]})]
    for _ in range(views(job["view"])["cfg"]["extract"]["fuse_refine_rounds"]):
        for k, (seed, view, extra) in enumerate(calls):
            held = [t["contour"] for t in traces]
            whole = lambda found, k=k, held=held: fuse([found if i == k else c for i, c in enumerate(held)])  # noqa: E731
            traces[k] = traced(job, seed, views(view), fuse=(whole, _bands(job, views, traces)[k]), **extra)
    return traces


def _bands(job: Mapping[str, Any], views: Callable[[str], Mapping[str, Any]], traces: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Each view's zone of a fused plate (ce.zones): where the round trip judges it."""
    shared = views(job["view"])
    return ce.zones([t["contour"] for t in traces], [t["surface"] for t in traces], shared["chains"][job["chain"]].profile, shared["cfg"]["extract"])


def _cleared(job: Mapping[str, Any], contour: list[list[float]], trace: Mapping[str, Any], shared: Mapping[str, Any]) -> list[list[float]]:
    """The contour cut back from the plates its seed's `clear_of` names (already in the visual profile), with
    seam_m of gap round each: two shells meeting over a dome where neither view saw the seam do not overlap."""
    clear = job["plate"]["clear_of"]
    if clear is None:
        return contour
    named = {p["name"]: p for p in shared["profile"]["polygon_plates"]}
    if missing := sorted(set(clear["plates"]) - set(named)):
        raise ce.ExtractError(f"clear_of names {missing}, not in the visual profile's polygon_plates")
    chain = shared["chains"][job["chain"]]
    test = ce.footprints([named[n] for n in clear["plates"]], chain, shared["profile"]["geometry"], clear["seam_m"])
    return ce.cleared(contour, trace["surface"].shared_chart([contour]), chain.profile, test, shared["cfg"]["extract"])


def extract(job: Mapping[str, Any], views: Callable[[str], Mapping[str, Any]]) -> dict[str, Any]:
    """One plate: traced in its view (and its `also` view, the two fused), cut clear of the plates it names,
    then drawn back in every view it was traced in and held to the round trip's gate there. A single trace
    must not graze; a fused one may, where the other view saw what this one could not."""
    shared = views(job["view"])
    start = None
    if job.get("cut"):
        start = ce.front_angle(traced(job, job["cut"]["seed"], views(job["cut"]["view"]))["contour"], shared["cfg"]["body_fit"]["thetas"])
    traces = _traces(job, views, start)
    centre = traces[0]["tangent"] is not None and not traces[0]["mirror"]
    contour = _fusion(job, views, traces)([t["contour"] for t in traces]) if len(traces) > 1 or centre else traces[0]["contour"]
    contour = _cleared(job, contour, traces[0], shared)
    bands = _bands(job, views, traces) if len(traces) > 1 else [None]
    guard_views = job["plate"]["silhouette_guard_views"]
    checks = [_check(t, contour, band, shared, guard_views) for t, band in zip(traces, bands)]
    grazing = len(traces) == 1 and traces[0]["grazed"] > 0 and start is None   # cut: its far edge is the other view's
    spec = {**spec_of(job, contour, traces[0]["mirror"], traces[0]["tangent"]), "pocket_z": job["plate"].get("pocket_z")}   # judged whole, cut after
    checks += [guarded(job, spec, views(name)) for name in guard_views]
    return {"spec": spec, "checks": checks, "ok": all(c["ok"] for c in checks) and not grazing}


def _check(trace: Mapping[str, Any], contour: list[list[float]], band: Optional[list[list[float]]],
           shared: Mapping[str, Any], guard_views: Sequence[str]) -> dict[str, Any]:
    """A view's round trip: the plate drawn and its region held to extract.round_trip, both cut to the view's
    zone (the band drawn) when the plate was fused from two views. Fail closed: a view whose zone judges under
    min_view_coverage of its own region (it sees the plate edge on) is refused, unless the seed names it in
    silhouette_guard_views, whose own check (guarded) then speaks for it."""
    spec = shared["cfg"]["extract"]["round_trip"]
    mask = trace["mask"]
    where = trace["draw"](band) if band is not None else np.ones_like(mask)
    drawn, judged = trace["draw"](contour) & where, mask & where
    coverage = float(judged.sum()) / max(float(mask.sum()), 1.0)
    gate = (ce.extent_gate if trace["cut"] else ce.gate)(drawn, judged, spec)
    ok = gate["ok"] if coverage >= spec["min_view_coverage"] else trace["view"] in guard_views
    return {"view": trace["view"], "mask": judged, "drawn": drawn, "grazed": trace["grazed"], "gate": gate,
            "coverage": coverage, "guard": None, "ok": ok}


def guarded(job: Mapping[str, Any], spec: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
    """A silhouette guard view's check: the finished plate (and its mirror twin) drawn whole in that view must
    stand nowhere more than max_edge_px outside the sheet's outline (an edge-on view checks protrusion only)."""
    chain_spec = next(c for c in ctx["profile"]["chains"] if c["name"] == job["chain"])
    if limb_frame.is_placed(chain_spec) or _leaning(chain_spec, ctx):
        raise ce.ExtractError(f"a silhouette guard view ({ctx['name']}) is drawn unposed: not for a placed or leaning limb")
    chain, frame, camera = ctx["chains"][job["chain"]], ctx["sketch"]["anchored"], ctx["view"]["camera"]
    geometry = ctx["profile"]["geometry"]
    whole = ce.drawn(spec, chain, geometry, camera, frame, False)
    if spec["mirror"]:
        whole = whole | ce.drawn(spec, chain, geometry, camera, frame, True)
    guard = ce.protrusion(whole, ctx["sketch"]["silhouette"], ctx["cfg"]["extract"]["round_trip"])
    return {"view": ctx["name"], "gate": None, "coverage": None, "guard": guard, "grazed": 0, "ok": guard["ok"]}


def view_context(name: str, shared: Mapping[str, Any]) -> dict[str, Any]:
    """A view's sketch, pinned to the generated suit; in the leg pose's view, the legs' leaning turns too."""
    cfg = shared["cfg"]
    view = cfg["views"][name]
    sketch = shape.sketch_view(view, cfg)
    sketch["anchored"] = shape.anchored(view, sketch, shared["suit"], cfg)
    legs = shape.leg_turns(cfg, sketch["anchored"], shared["suit"].bones) if name == cfg["leg_pose"]["view"] else []
    return {**shared, "name": name, "view": view, "sketch": sketch, "turns": [*shared["turns"], *legs]}


def shared_context() -> dict[str, Any]:
    """The configs, the generated suit, its chains, and the scoring pose's turns (the forearms, read only)."""
    cfg, spec, profile = shape.load_sketch_fit(), shape.load_suit_spec(), shape.load_visual_profile()
    suit = shape.design.generate(profile, shape.skeleton.rig(spec))
    chains = {c["name"]: shape.design.Chain(c) for c in profile["chains"]}
    pose = cfg["pose"]["view"]
    sketch = shape.sketch_view(cfg["views"][pose], cfg)
    sketch["anchored"] = shape.anchored(cfg["views"][pose], sketch, suit, cfg)
    turns = shape.scoring_pose(cfg, {pose: sketch}, suit, ce.ortho.triangles([p.mesh for p in suit.parts]))["report"]
    return {"cfg": cfg, "profile": profile, "suit": suit, "chains": chains, "turns": turns}


def jobs(args: argparse.Namespace, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The seeds to trace, each {name, view, chain, segment, seed, also, plate}."""
    if args.block:
        if args.block not in cfg["plate_blocks"]:
            raise SystemExit(f"no plate block {args.block!r} (sketch_fit.yaml plate_blocks has {sorted(cfg['plate_blocks'])})")
        only = set(args.only.split(",")) if args.only else None
        return [{**{k: s[k] for k in ("name", "view", "chain", "segment", "seed", "also", "cut", "split", "trace")}, "plate": s}
                for s in cfg["plate_blocks"][args.block] if only is None or s["name"] in only]
    if not (args.view and args.chain and args.segment and args.seed):
        raise SystemExit("give --block, or --view, --chain, --segment and at least one --seed")
    return [{"name": f"{args.name}_{k}", "view": args.view, "chain": args.chain, "segment": args.segment, "also": None, "cut": None, "split": None, "trace": None,
             "seed": [float(v) for v in text.split(",")], "plate": cfg["extract"]["seed_plate"]} for k, text in enumerate(args.seed)]


def _preview(checks: Sequence[Mapping[str, Any]], shape_: tuple[int, int], path: Path) -> None:
    image = np.full(shape_ + (3,), 255, np.uint8)
    for c in checks:
        image[c["mask"]] = (150, 190, 255)
        image[c["drawn"] & ~c["mask"]] = (255, 150, 150)
        image[c["drawn"] & c["mask"]] = (120, 120, 200)
    Image.fromarray(image).save(path)


def _previews(results: Sequence[Mapping[str, Any]], views: Mapping[str, Any], folder: Path) -> None:
    """<view>.png: every plate traced in the view as drawn on it; <view>_<plate>.png: one traced along a limb's
    axis, in its own straightened frame."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, ctx in views.items():
        shape_ = ctx["sketch"]["silhouette"].shape
        checks = [(r["spec"]["name"], c) for r in results for c in r["checks"] if c["view"] == name and c["gate"] is not None]
        _preview([c for _, c in checks if c["mask"].shape == shape_], shape_, folder / f"{name}.png")
        for plate, c in checks:
            if c["mask"].shape != shape_:
                _preview([c], c["mask"].shape, folder / f"{name}_{plate}.png")


def run(todo: list[dict[str, Any]], shared: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    """Every job traced: the results, whether any seed failed outright, and the view contexts used."""
    views: dict[str, Any] = {}

    def get(name: str) -> Mapping[str, Any]:
        if name not in views:
            views[name] = view_context(name, shared)
        return views[name]

    results, failed = [], False
    for job in todo:
        try:
            results.append(extract(job, get))
        except (ce.ExtractError, ce.pp.PlateError, ce.pp.dc.DomeError, shape.design.DesignError) as error:
            print(f"# {job['name']} (seed {job['seed']}): {error}")
            failed = True
    return results, failed, views


def _line(name: str, c: Mapping[str, Any], fused: bool, ok: bool) -> str:
    """One check's report line: its round trip and view coverage, or a guard view's protrusion."""
    if c["gate"] is None:
        g = c["guard"]
        return (f"# {name} ({c['view']}, outline guard): {g['protruding_px']} px past the outline (worst {g['worst_px']:.2f} px): "
                f"{'ok' if ok else 'REFUSED'}")
    v = c["gate"]
    return (f"# {name} ({c['view']}{', fused' if fused else ''}): round trip IoU {v['iou']:.3f} (floor {v['floor']:.3f}), "
            f"edge p95 {v['p95_edge_px']:.3f} px, max {v['max_edge_px']:.3f} px, "
            + (f"extents within {v['extent_px']:.0f} px, " if "extent_px" in v else "") +
            f"coverage {c['coverage']:.2f}, {c['grazed']} points past the horizon: {'ok' if ok else 'REFUSED'}")


def report(results: Sequence[Mapping[str, Any]]) -> str:
    for r in results:
        traced_ = [c for c in r["checks"] if c["gate"] is not None]
        for c in r["checks"]:
            print(_line(r["spec"]["name"], c, len(traced_) > 1, r["ok"]))
    return yaml.safe_dump({"polygon_plates": [r["spec"] for r in results if r["ok"]]},
                          sort_keys=False, default_flow_style=None, width=140)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--block", help="a sketch_fit.yaml plate_blocks entry")
    parser.add_argument("--view")
    parser.add_argument("--chain")
    parser.add_argument("--segment")
    parser.add_argument("--name", default="traced")
    parser.add_argument("--seed", action="append", help="x,z in metres in the view")
    parser.add_argument("--only", help="with --block: trace only these seeds (comma-separated names)")
    parser.add_argument("--preview", type=Path, help="a folder: <view>.png per view traced")
    parser.add_argument("--out", type=Path, help="write the passing plates' YAML here instead of printing it")
    args = parser.parse_args(argv)
    shared = shared_context()
    results, failed, views = run(jobs(args, shared["cfg"]), shared)
    text = report(results)
    if args.out:
        args.out.write_text(text)
    else:
        print(text)
    if args.preview:
        _previews(results, views, args.preview)
    return 0 if not failed and all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
