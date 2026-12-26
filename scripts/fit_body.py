#!/usr/bin/env python3
"""
fit_body.py -- fit the bare body chains (torso, legs, arms) to the reference line art's outline (Phase 2).

Draws the suit pinned and posed over each sheet exactly as scripts/score_shape.py scores it, reads per
row and side where the sketch's outline lies against the suit's, insets it by the armour standing off
the body there, and solves the chains' station widths and depths (assets/exosuit/body_fit.py) as
config/sketch_fit.yaml's body_fit says. A chain hung at an angle (along_axis: the arms, placed by their origin
and pose_deg, the forearms turned by the scoring pose) is read in each view resampled along its own axis, so
its rows are its stations and its columns run across it. Prints the misfit before and after and every station that moved;
--write puts the solved rows into config/suit_visual_profile.yaml (their comments kept).

Usage: python scripts/fit_body.py [--chains torso] [--write]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_shape as shape  # noqa: E402  (puts the repo and assets/exosuit on the path)
import body_fit  # noqa: E402
import limb_frame  # noqa: E402
import ortho  # noqa: E402

PROFILE_PATH = ROOT / "config" / "suit_visual_profile.yaml"


def standoffs(profile: Mapping[str, Any], suit: Any) -> list[Optional[tuple[str, float]]]:
    """Per part, the body chain under it and how far its outline stands off it (m): a body chain's own
    surface 0, a plate or panel its gap + thickness + crown; anything else None (it says nothing of the body)."""
    armour = {item["name"]: (item["chain"], item["gap"] + item["thickness"] + item.get("crown", 0.0))
              for item in list(profile["plates"]) + list(profile["panels"])}
    chains = {c["name"]: shape.design.Chain(c) for c in profile["chains"]}
    armour |= {name: (made.chain, made.plate.standoff + made.plate.thickness + made.plate.crown)
               for name, made in shape.design.polygon_plates_built(profile, chains).items()}
    out: list[Optional[tuple[str, float]]] = []
    for part in suit.parts:
        kind, _, name = part.origin.partition(":")
        out.append((name, 0.0) if kind == "body" else armour.get(name) if kind in ("plate", "panel", "polyplate") else None)
    return out


def edges(row: np.ndarray, side: str) -> np.ndarray:
    """Outline positions (pixel-edge columns) in a mask row: its right ends (hi) or left ends (lo)."""
    padded = np.concatenate([[False], row, [False]])
    step = np.diff(padded.astype(int))
    return np.nonzero(step == (-1 if side == "hi" else 1))[0].astype(float)


def _nearest(found: np.ndarray, at: float, reach: float) -> Optional[float]:
    if not len(found):
        return None
    best = found[np.argmin(np.abs(found - at))]
    return float(best) if abs(best - at) <= reach else None


def _target(view: Mapping[str, Any], chain: str, z: float, side: str, body_col: float,
            spec: Mapping[str, Any]) -> Optional[float]:
    """The chain's target image u (m) on one side of one row, or None when the row's side says nothing of it:
    no suit outline near, one drawn by a part of another chain (or by no body at all), or no sketch outline near."""
    frame, ppm = view["frame"], view["frame"].px_per_m
    r = int(frame.floor_row - z * ppm)
    if not 0 <= r < frame.shape[0]:
        return None
    suit_edge = _nearest(edges(view["ids"][r] >= 0, side), body_col, spec["search_mm"] / 1000.0 * ppm)
    if suit_edge is None:
        return None
    inside = int(suit_edge) - 1 if side == "hi" else int(suit_edge)
    owner = view["standoffs"][view["ids"][r, inside]]
    if owner is None or owner[0] != chain:
        return None
    standoff, outward = owner[1], (1.0 if side == "hi" else -1.0)
    if abs(suit_edge - (body_col + outward * standoff * ppm)) > spec["attach_mm"] / 1000.0 * ppm:
        return None
    sketch_edge = _nearest(edges(view["silhouette"][r], side), suit_edge, spec["search_mm"] / 1000.0 * ppm)
    return None if sketch_edge is None else (sketch_edge - frame.centre_col) / ppm - outward * standoff


def _lean(pose: Mapping[str, Any], plumb_col: float, ppm: float) -> Any:
    """The side sheet's leg axis offset (m, + toward the back) from its plumb, by height."""
    axis = sorted(pose["axis_px"])
    return lambda z: (np.interp(z, [h for h, _ in axis], [c for _, c in axis]) - plumb_col) / ppm


def straightened(view: Mapping[str, Any], chain: Mapping[str, Any], span: Sequence[float], twin: bool,
                 spec: Mapping[str, Any]) -> dict[str, Any]:
    """The view's suit ids and sketch silhouette resampled along the chain's axis (limb_frame.straight)."""
    straight = limb_frame.straight(view["frame"], view["camera"], chain, span, twin, view["turns"], spec["axis_reach_m"])
    return {**view, "frame": straight.frame, "lean": lambda z: 0.0, "ids": straight.sample(view["ids"], -1),
            "silhouette": straight.sample(view["silhouette"], False)}


def registered(found: Mapping[float, Mapping[str, tuple[float, float]]]) -> dict[float, dict[str, float]]:
    """An along_axis chain's targets row by row, shifted so the sheet's centre falls on the chain's: the rig's
    joints stay, so where the sheet hangs the limb elsewhere (the arms, about 20 mm wider) only its width is
    read. A row with one edge read says nothing of its centre and is dropped."""
    out = {}
    for z, sides in found.items():
        if len(sides) == 2:
            shift = sum(target - model for target, model in sides.values()) / 2.0
            out[z] = {side: target - shift for side, (target, _) in sides.items()}
    return out


def _view_targets(entry: Mapping[str, Any], seen: Mapping[str, Any], start: Sequence, heights: np.ndarray, twin: bool,
                  spec: Mapping[str, Any]) -> dict[float, dict[str, float]]:
    """One view's targets for one side of a chain, by height and edge (registered when entry.along_axis)."""
    thetas = np.linspace(0.0, 360.0, spec["thetas"], endpoint=False)
    low, high = body_fit.extents(start, heights, seen["camera"], twin, thetas)
    found: dict[float, dict[str, tuple[float, float]]] = {}
    spans = entry["edge_spans"].get(seen["name"], {})
    for z, lo, hi in zip(heights, low, high):
        for side, u in (("lo", lo), ("hi", hi)):
            if side in spans and not spans[side][0] <= z <= spans[side][1]:
                continue      # this view's outline there is another chain's (the collar under the helmet's back)
            col = seen["frame"].centre_col + u * seen["frame"].px_per_m
            target = _target(seen, entry["chain"], float(z), side, col, spec)
            if target is not None:
                found.setdefault(float(z), {})[side] = (target, float(u))
    if entry["along_axis"]:
        return registered(found)
    return {z: {side: target for side, (target, _) in sides.items()} for z, sides in found.items()}


def shelled(view: Mapping[str, Any], shell_m: float) -> Mapping[str, Any]:
    """The view with its sketch silhouette shrunk by `shell_m` all round (its outline moved in along its own normal):
    a chain fitted for the shells it will carry is fitted to that, so its targets stay shell_m off the outline over a
    dome's cap too, where moving each row's edge in sideways would leave the top a flat lid (rows cannot see a cap)."""
    if shell_m <= 0.0:
        return view
    inside = ndimage.distance_transform_edt(np.pad(view["silhouette"].astype(bool), 1))[1:-1, 1:-1]
    return {**view, "silhouette": inside > shell_m * view["frame"].px_per_m}


def own_drawing(view: Mapping[str, Any], chain: str, bare: bool = False) -> Mapping[str, Any]:
    """The view with only the chain's own parts drawn (its body and the armour standing off it, or with `bare` its
    body alone): where another chain's part covers this one's edge (the neck rings round the helmet's jaw), its
    outline is still read."""
    corners, owners = view["posed"]
    keep = np.array([held is not None and held[0] == chain and (not bare or held[1] == 0.0) for held in view["standoffs"]])[owners]
    return {**view, "ids": ortho.raster(corners[keep], owners[keep], view["camera"], view["frame"])}


def chain_samples(entry: Mapping[str, Any], name: str, view: Mapping[str, Any], start: Sequence, spec: Mapping[str, Any],
                  chain: Mapping[str, Any]) -> list[body_fit.Sample]:
    """Every target one view gives one chain (read along its axis when entry.along_axis)."""
    camera, span = view["camera"], entry["views"][name]
    heights = np.arange(*span, entry["spacing_m"] or spec["spacing_m"])
    spec = {**spec, "search_mm": entry["search_mm"] or spec["search_mm"]}
    # a chain fitted for its shells (shell_m) reads its bare body: shell_m stands for those shells, so drawing them
    # too would count them twice, and fitting again once they are made leaves the body where it is
    bare = entry["shell_m"] > 0.0
    view = shelled(own_drawing(view, entry["chain"], bare) if entry["own_drawing"] or bare else view, entry["shell_m"])
    lean = view["lean"] if (entry["straighten"] and camera == "left") else (lambda z: 0.0)
    out = []
    for twin in ([False, True] if (chain["mirror"] and camera != "left") else [False]):
        seen = straightened(view, chain, span, twin, spec) if entry["along_axis"] else view
        for z, sides in _view_targets(entry, seen, start, heights, twin, spec).items():
            out += [body_fit.Sample(entry["chain"], camera, twin, z, side, target - lean(z)) for side, target in sides.items()]
    return out


def views(cfg: Mapping[str, Any], suit: Any, profile: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each view as score_shape draws it: pinned frame, posed suit's id buffer, sketch silhouette."""
    corners = ortho.triangles([part.mesh for part in suit.parts])
    sketches = {name: shape.sketch_view(view, cfg) for name, view in cfg["views"].items()}
    for name, view in cfg["views"].items():
        sketches[name]["anchored"] = shape.anchored(view, sketches[name], suit, cfg)
    scored = shape.scoring_pose(cfg, sketches, suit, corners)   # the arms only: the legs stay on the rig
    posed, turns = scored["corners"], scored["report"]
    out, held = {}, standoffs(profile, suit)
    for name, view in cfg["views"].items():
        frame = sketches[name]["anchored"]
        plumb = view["plumb"]
        lean = _lean(cfg["leg_pose"], plumb["column_px"], frame.px_per_m) if plumb else (lambda z: 0.0)
        out[name] = {"name": name, "camera": view["camera"], "frame": frame, "ids": ortho.raster(*posed, view["camera"], frame), "posed": posed,
                     "silhouette": sketches[name]["silhouette"], "standoffs": held, "lean": lean, "turns": turns}
    return out


def problem(cfg: Mapping[str, Any], profile: Mapping[str, Any], drawn: Mapping[str, Any],
            only: Optional[Sequence[str]] = None) -> body_fit.Problem:
    """The fit of body_fit.chains (only those named in `only`, when given: the others keep their rows)."""
    spec, chains = cfg["body_fit"], {c["name"]: c for c in profile["chains"]}
    entries = [e for e in spec["chains"] if only is None or e["chain"] in only]
    if only is not None and {e["chain"] for e in entries} != set(only):
        raise SystemExit(f"--chains {sorted(only)}: body_fit.chains has only {[e['chain'] for e in spec['chains']]}")
    start = {e["chain"]: body_fit.stations(chains[e["chain"]]) for e in entries}
    samples = [s for e in entries for name in e["views"]
               for s in chain_samples(e, name, drawn[name], start[e["chain"]], spec, chains[e["chain"]])]
    return body_fit.Problem(start, {e["chain"]: e["free"] for e in entries}, samples, spec,
                            {e["chain"]: e["solve_z"] for e in entries if e["solve_z"] is not None},
                            tuple(e["chain"] for e in entries if e["lid"]))


def _number(value: float) -> str:
    return f"{value:.3f}"


def row_text(row: Sequence[Any]) -> str:
    """A section row as the profile writes it: lengths in mm steps, n as given, harmonics if any."""
    z, hw, front, back, cx, cy, n = row[:7]
    head = ", ".join([_number(v) for v in (z, hw, front, back, cx, cy)] + [f"{round(n, 3)}"])
    if len(row) > 7:
        head += ", [" + ", ".join(f"[{_number(a)}, {_number(b)}]" for a, b in row[7]) + "]"
    return f"[{head}]"


def rewrite(text: str, chain: str, new_rows: Sequence[Sequence[Any]]) -> str:
    """The profile text with one chain's section rows replaced in place, each line's comment kept:
    a row goes to the line of its own height (the arm's are written top down, the fit's rows run bottom up)."""
    lines = text.split("\n")
    at = lines.index(f"  - name: {chain}")
    first = next(k for k in range(at, len(lines)) if lines[k].strip() == "sections:" or lines[k].strip().startswith("sections:"))
    rows_at = [k for k in range(first + 1, len(lines)) if lines[k].startswith("      - [")][:len(new_rows)]
    if len(rows_at) != len(new_rows) or rows_at[-1] - rows_at[0] != len(rows_at) - 1:
        raise SystemExit(f"fit_body: chain {chain}'s sections are not {len(new_rows)} consecutive rows")
    solved = {round(float(row[0]), 6): row for row in new_rows}
    heights = [round(float(yaml.safe_load(lines[k].split("#")[0])[0][0]), 6) for k in rows_at]
    if sorted(heights) != sorted(solved):
        raise SystemExit(f"fit_body: chain {chain}'s rows stand at {heights}, the solved ones at {sorted(solved)}")
    for k, height in zip(rows_at, heights):
        row = solved[height]
        hash_at = lines[k].find("#")
        tail = "" if hash_at < 0 else "   " + lines[k][hash_at:]
        lines[k] = "      - " + row_text(row) + tail
    return "\n".join(lines)


def _report(found: Mapping[str, Any], fit: body_fit.Problem) -> None:
    before, after = found["before_m"] * 1000.0, found["after_m"] * 1000.0
    print(f"{len(fit.samples)} targets; misfit mean |mm| {np.abs(before).mean():.1f} -> {np.abs(after).mean():.1f}, "
          f"rms {np.sqrt((before ** 2).mean()):.1f} -> {np.sqrt((after ** 2).mean()):.1f}  ({found['status']})")
    for name, flat in found["chains"].items():
        for (z, old), (_, new) in zip(fit.start[name], flat):
            moved = {c: (old[j], new[j]) for c, j in body_fit.COLUMNS.items() if abs(new[j] - old[j]) >= 0.0005}
            if moved:
                print(f"  {name} z {z:.3f}: " + ", ".join(f"{c} {a:.3f}->{b:.3f}" for c, (a, b) in moved.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the solved rows into the visual profile")
    parser.add_argument("--chains", help="comma-separated body_fit chains to solve (default: all of them)")
    args = parser.parse_args(argv)
    cfg, spec, profile = shape.load_sketch_fit(), shape.load_suit_spec(), shape.load_visual_profile()
    suit = shape.design.generate(profile, shape.skeleton.rig(spec))
    fit = problem(cfg, profile, views(cfg, suit, profile), args.chains.split(",") if args.chains else None)
    found = body_fit.solve(fit)
    _report(found, fit)
    if args.write:
        text = PROFILE_PATH.read_text()
        for name, flat in found["chains"].items():
            text = rewrite(text, name, body_fit.rows(flat))
        PROFILE_PATH.write_text(text)
        print(f"wrote {', '.join(found['chains'])} into {PROFILE_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
