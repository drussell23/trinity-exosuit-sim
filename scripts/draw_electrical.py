#!/usr/bin/env python3
"""
Draw N-120's proposed electrical system from config/suit_electrical.yaml: where every part sits and how
the harness runs on the suit (front and side), the one-line power diagram, the data and e-stop topology,
and the power budget. Every number is computed by backend/electrical; colours come from the visual
profile's viewer.wiring section, so the figures match what the 3D viewer draws (key 6).

  .venv/bin/python scripts/draw_electrical.py [--out docs/specs/fig]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend import skeleton  # noqa: E402
from backend.electrical import analysis as a  # noqa: E402
from backend.electrical.layout import wiring_layout  # noqa: E402
from backend.electrical.spec import load_electrical  # noqa: E402
from backend.safety.envelope import load_envelope  # noqa: E402
from backend.suit_spec import load_suit_spec  # noqa: E402
from backend.visual_profile import load_visual_profile  # noqa: E402

OUT = REPO_ROOT / "docs" / "specs" / "fig"
BODY_GREY, INK = "#9aa0a6", "#202124"
TAG = "PROPOSED: N-120 has no electrical hardware; every load, cell and wire figure is an assumption"
VIEWS = {"back": (0, "x (m), seen from behind: the suit's left on the left"), "side": (2, "z (m), front to the right")}


def _rgb(rgba: Sequence[float]) -> tuple[float, float, float]:
    return (rgba[0], rgba[1], rgba[2])


def _body(ax: Any, spec: Mapping[str, Any], h: int) -> None:
    joints = skeleton.joints(spec)
    for s in skeleton.segments(spec):
        a0, b0 = joints[s.head], joints[s.tail]
        width = 2.0 * (s.capsule_radius_m or 0.04)
        ax.plot([a0[h], b0[h]], [a0[1], b0[1]], color=BODY_GREY, lw=width * 260, alpha=0.35, solid_capstyle="round")


def _layout_view(ax: Any, spec: Mapping[str, Any], wiring: Mapping[str, Any], style: Mapping[str, Any],
                 view: str) -> None:
    h, label = VIEWS[view]
    _body(ax, spec, h)
    for cable in wiring["cables"]:
        xs, ys = [p[h] for _, p in cable["points"]], [p[1] for _, p in cable["points"]]
        ax.plot(xs, ys, color=_rgb(style["cable_color"][cable["class"]]), lw=1.6, zorder=3)
    for part in wiring["parts"]:
        w, t = part["size_m"][h], part["size_m"][1]
        ax.add_patch(Rectangle((part["at"][h] - w / 2, part["at"][1] - t / 2), w, t, zorder=4, lw=0.5,
                               facecolor=_rgb(style["part_color"][part["kind"]]), edgecolor=INK))
    ax.set_aspect("equal")
    if view == "back":
        ax.invert_xaxis()                      # from behind, the suit's left (+x) is on the viewer's left
    ax.set_xlabel(label)
    ax.set_ylabel("y (m), up")
    ax.set_title(f"{view} view, rest pose")


def _legend(fig: Any, style: Mapping[str, Any]) -> None:
    handles = [plt.Line2D([], [], color=_rgb(c), lw=2, label=f"{k} cable") for k, c in style["cable_color"].items()]
    handles += [Rectangle((0, 0), 1, 1, facecolor=_rgb(c), edgecolor=INK, label=k) for k, c in style["part_color"].items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False)


def draw_layout(e: Mapping[str, Any], spec: Mapping[str, Any], style: Mapping[str, Any], out: Path) -> Path:
    wiring = wiring_layout(e, spec)
    fig, axes = plt.subplots(1, 2, figsize=(10, 8.5))
    for ax, view in zip(axes, VIEWS):
        _layout_view(ax, spec, wiring, style, view)
    _labels(axes[0], wiring)
    _legend(fig, style)
    fig.suptitle("N-120 electrical layout: parts on the shell, harness through the joints\n" + TAG, fontsize=9)
    fig.subplots_adjust(bottom=0.12)
    return _save(fig, out, "n120_electrical_layout")


LABEL_GAP_M = 0.055


def _labels(ax: Any, wiring: Mapping[str, Any]) -> None:
    """Every left-side and centre part named in a column beside the body, a leader line to each."""
    parts = sorted((p for p in wiring["parts"] if not p["name"].endswith(skeleton.RIGHT)), key=lambda p: -p["at"][1])
    y = parts[0]["at"][1] + LABEL_GAP_M
    for part in parts:
        y = min(y - LABEL_GAP_M, part["at"][1])
        ax.annotate(part["name"], (part["at"][0], part["at"][1]), xytext=(0.55, y), fontsize=6, color=INK,
                    va="center", ha="right", zorder=5, arrowprops={"arrowstyle": "-", "lw": 0.4, "color": INK})
    ax.set_xlim(0.85, -0.45)


def _box(ax: Any, xy: tuple[float, float], text: str, colour: Any, w: float = 1.7, h: float = 0.55) -> None:
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.03",
                                facecolor=colour, edgecolor=INK, lw=0.8))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=6.5, color=INK)


def _wire(ax: Any, start: tuple[float, float], end: tuple[float, float], text: str, colour: Any) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, color=colour, lw=1.2))
    ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, text, ha="center", fontsize=5.5, color=INK)


def _power_rows(e: Mapping[str, Any], spec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = {r["cable"]: r for r in a.power_circuits(e, spec)}
    return [rows[n] for n in sorted(rows) if n not in ("pack_feed", "backup_feed")]


def draw_power(e: Mapping[str, Any], spec: Mapping[str, Any], style: Mapping[str, Any], out: Path) -> Path:
    """One-line diagram: packs, the PDU's bus and fuses, every branch with its gauge, fuse, current and drop."""
    fig, ax = plt.subplots(figsize=(11, 7))
    main, backup = a.pack_figures(e, "main_pack"), a.pack_figures(e, "backup_pack")
    feed = next(r for r in a.power_circuits(e, spec) if r["cable"] == "pack_feed")
    pack_c, safety_c = _rgb(style["part_color"]["pack"]), _rgb(style["part_color"]["safety"])
    _box(ax, (1.0, 5.0), f"main pack 6S2P\n{main['nominal_v']:.1f} V, {main['energy_wh']:.0f} Wh", pack_c)
    _box(ax, (1.0, 1.0), f"backup pack 2S1P\n{backup['nominal_v']:.1f} V, {backup['energy_wh']:.0f} Wh", pack_c)
    _box(ax, (4.0, 5.0), f"PDU: contactor,\n{feed['fuse_a']:.0f} A main fuse, bus", _rgb(style["part_color"]["power"]))
    _wire(ax, (1.85, 5.0), (3.15, 5.0), f"{feed['awg']} x2 pairs, {feed['peak_a']:.0f} A peak", _rgb(style["cable_color"]["power"]))
    _box(ax, (4.0, 1.0), "ideal-diode OR\nsafety rail 5 V:\nlimiter, IMUs", safety_c, h=0.75)
    _wire(ax, (1.85, 1.0), (3.15, 1.0), "holdup", _rgb(style["cable_color"]["holdup"]))
    _wire(ax, (4.0, 4.7), (4.0, 1.4), "r5 from the bus", _rgb(style["cable_color"]["power"]))
    rows, colour = _power_rows(e, spec), _rgb(style["cable_color"]["power"])
    top, step = 7.4, 0.8
    ax.plot([5.4, 5.4], [top, top - step * (len(rows) - 1)], color=colour, lw=2.5)
    ax.plot([4.85, 5.4], [5.0, 5.0], color=colour, lw=2.5)
    for i, row in enumerate(rows):
        y = top - i * step
        _box(ax, (10.0, y), f"{row['feeds']}", _rgb(style["part_color"][_kind(e, row["feeds"])]), w=1.9, h=0.5)
        _wire(ax, (5.4, y), (9.05, y), f"{row['fuse_a']:.0f} A fuse, {row['awg']}, {_amps(row['peak_a'])} A peak, "
              f"{100 * row['drop_fraction']:.1f} % drop, {row['length_m']:.2f} m", colour)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.3, 8.0)
    ax.axis("off")
    ax.set_title("N-120 one-line power diagram (peak currents at the pack's lowest voltage)\n" + TAG, fontsize=9)
    return _save(fig, out, "n120_electrical_power")


def _amps(current: float) -> str:
    return f"{current:.2f}" if current < 1.0 else f"{current:.1f}"


def _kind(e: Mapping[str, Any], name: str) -> str:
    return a.part(e, name).get("kind", "pack")


TOPOLOGY = {"brain": (1.0, 4.0), "radio": (1.0, 5.4), "bms": (1.0, 2.6), "limiter": (4.0, 4.0),
            "imu_a": (3.1, 5.6), "imu_b": (4.9, 5.6), "node_boot_l": (7.0, 5.0), "node_boot_r": (9.4, 5.0),
            "node_palm_l": (7.0, 3.0), "node_palm_r": (9.4, 3.0)}


def _bus_links(e: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    return [(b["name"], m, n) for b in e["buses"] for m, n in zip(b["members"], b["members"][1:])]


def draw_data(e: Mapping[str, Any], spec: Mapping[str, Any], style: Mapping[str, Any], out: Path) -> Path:
    """The data buses (the brain reaches thrust only through the limiter) and the hard-wired e-stop loop."""
    fig, ax = plt.subplots(figsize=(11, 7))
    lengths = a.bus_lengths(e, spec)
    named: set[str] = set()
    for name, m, n in _bus_links(e):
        bus = next(b for b in e["buses"] if b["name"] == name)
        text = "" if name in named else f"{name}\n{bus['data_bps'] / 1e6:g} Mbit/s, {lengths[name]:.1f} m"
        named.add(name)
        _wire(ax, TOPOLOGY[m], TOPOLOGY[n], text, _rgb(style["cable_color"]["data"]))
    for name, xy in TOPOLOGY.items():
        _box(ax, xy, name, _rgb(style["part_color"][_kind(e, name)]), w=1.4, h=0.45)
    _estop(ax, e, spec, style)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(-0.6, 6.2)
    ax.axis("off")
    ax.set_title("N-120 data and e-stop: no bus joins the brain to a thruster node\n" + TAG, fontsize=9)
    return _save(fig, out, "n120_electrical_data")


def _estop(ax: Any, e: Mapping[str, Any], spec: Mapping[str, Any], style: Mapping[str, Any]) -> None:
    loop, colour = a.estop_loop(e, spec), _rgb(style["cable_color"]["estop"])
    members = e["estop"]["members"]
    xs = [1.0 + 2.2 * i for i in range(len(members))] + [1.0 + 2.2 * len(members)]
    for i, name in enumerate(members):
        _box(ax, (xs[i], 0.6), name, _rgb(style["part_color"][_kind(e, name)]), w=1.5, h=0.45)
        _wire(ax, (xs[i] + 0.75, 0.6), (xs[i + 1] - 0.75, 0.6), "", colour)
    _box(ax, (xs[-1], 0.6), "relay coil:\nfuel valves", _rgb(style["part_color"]["estop"]), w=1.5, h=0.55)
    ax.plot([xs[-1], xs[-1], xs[0], xs[0]], [0.32, -0.2, -0.2, 0.37], color=colour, lw=1.2)
    ax.text((xs[0] + xs[-1]) / 2, -0.38, "return to the PDU's r12 rail", ha="center", fontsize=6, color=INK)
    ax.text(5.2, 1.25, f"normally closed series loop, {loop['length_m']:.1f} m of {e['estop']['awg']}: the coil sees "
            f"{loop['coil_v']:.2f} of {loop['rail_v']:.0f} V; any button or a broken wire opens it and the valves close",
            ha="center", fontsize=6.5, color=INK)


def draw_budget(e: Mapping[str, Any], style: Mapping[str, Any], envelope: Mapping[str, float], out: Path) -> Path:
    rows = {k: v for k, v in a.budget(e).items() if k != "total" and v["peak_w"] > 0}
    names = list(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    ys = range(len(names))
    ax.barh([y + 0.2 for y in ys], [rows[n]["peak_w"] for n in names], 0.4, label="peak",
            color=_rgb(style["cable_color"]["power"]), alpha=0.5)
    ax.barh([y - 0.2 for y in ys], [rows[n]["nominal_w"] for n in names], 0.4, label="nominal",
            color=_rgb(style["cable_color"]["power"]))
    ax.set_yticks(list(ys), names, fontsize=7)
    total, r = a.budget(e)["total"], a.reserve(e, envelope)
    ax.set_xlabel("watts drawn from the pack (converter losses included)")
    ax.set_title(f"N-120 power budget: {total['nominal_w']:.0f} W nominal, {total['peak_w']:.0f} W peak; "
                 f"the {envelope['min_battery_soc']:.0%} reserve ({r['have_wh']:.1f} Wh) covers the "
                 f"{r['descent_s']:.0f} s failsafe descent ({r['need_wh']:.1f} Wh)\n" + TAG, fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out, "n120_electrical_budget")


def _save(fig: Any, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=200, metadata={"CreationDate": None} if suffix == "pdf" else None)
    plt.close(fig)
    return out / f"{name}.pdf"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    spec, envelope = load_suit_spec(), load_envelope()
    e, style = load_electrical(spec), load_visual_profile()["viewer"]["wiring"]
    wrong = a.problems(e, spec, envelope)
    if wrong:
        print("refused: the design does not hold together: " + "; ".join(wrong), file=sys.stderr)
        return 1
    for made in (draw_layout(e, spec, style, args.out), draw_power(e, spec, style, args.out),
                 draw_data(e, spec, style, args.out), draw_budget(e, style, envelope, args.out)):
        print(f"wrote {made.relative_to(REPO_ROOT) if made.is_relative_to(REPO_ROOT) else made}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
