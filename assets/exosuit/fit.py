"""
fit.py -- does the armour clear itself through the joints' bends (pure Python, from the visual profile)?

The suit is rigid plates, each weighted to one bone. A pose box (fit.pose_boxes) holds a bone to every corner of
a range of turns at once -- each axis's ends and zero, every combination -- the way a head nods while it turns. A sweep turns a bone and every bone below it about the
bone's head by `deg` round `axis` (suit coordinates) and counts the hard parts' vertices (every
fit.sample_every-th) that end up inside a hard part on the other side of the joint, both ways. Pairs that already meet at rest
are designed overlaps (a trim on its plate) and are left out, as are parts the profile names in fit.ignore
(pistons telescope across their joint; the rig does not drive them). At rest, armour may sit into the
fabric, or meet armour across a joint, only where fit.seated says so (a collar on the shoulders, a boot cuff over the shin): any other is
armour sunk by accident, clipping in the idle stance. Visual only, like the parts: the physics never sees
any of it.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

import geometry as g
from collar import corner_poses
from design import LEFT, RIGHT, Part, Suit, bones_below, hard_parts

Clashes = dict[tuple[str, str], int]


def _turned(part: Part, head: g.Vec, turn: g.Matrix, every: int) -> list[g.Vec]:
    away = tuple(-c for c in head)
    return [g.translate_point(g.apply(turn, g.translate_point(v, away)), head) for v in part.mesh.vertices[::every]]


def _apart(points: list[g.Vec], part: Part) -> bool:
    (lx, ly, lz), (hx, hy, hz) = g.bounds(part.mesh)
    low, high = [min(c) for c in zip(*points)], [max(c) for c in zip(*points)]
    return any(a > h or b < l for a, b, l, h in zip(low, high, (lx, ly, lz), (hx, hy, hz)))


def _hard(suit: Suit, fit: Mapping[str, Any]) -> list[Part]:
    return hard_parts(suit.parts, fit)


def _inside(points: list[g.Vec], part: Part, others: Iterable[Part]) -> Clashes:
    """(part, other): how many of `points` (part's vertices, moved or not) lie inside each other part."""
    found: Clashes = {}
    for other in (o for o in others if not _apart(points, o)):
        inside = sum(g.Caster(other.mesh).inside(points))
        if inside:
            found[(part.name, other.name)] = inside
    return found


def _meeting(moved: Part, still: Part, every: int) -> int:
    """Vertices of each inside the other: both ways, so a still part poking into a moving one (none of the
    moving part's vertices inside it) is a meeting too."""
    count = sum(g.Caster(still.mesh).inside(moved.mesh.vertices[::every]))
    return count + sum(g.Caster(moved.mesh).inside(still.mesh.vertices[::every]))


def clashes(suit: Suit, fit: Mapping[str, Any], bone: str, axis: Any, deg: float) -> Clashes:
    """Hard parts that move with `bone` against those that do not, after the turn: vertices inside, by pair."""
    return turned(suit, fit, bone, g.euler(*(deg * a for a in axis)))


def turned(suit: Suit, fit: Mapping[str, Any], bone: str, turn: g.Matrix) -> Clashes:
    """Hard parts that move with `bone` against those that do not, after `turn` about its head."""
    moving_bones, head = bones_below(suit.bones, bone), next(b.head for b in suit.bones if b.name == bone)
    hard = _hard(suit, fit)
    found: Clashes = {}
    for part in (p for p in hard if p.segment in moving_bones):
        moved = Part(part.name, part.segment, part.material, g.Mesh(_turned(part, head, turn, 1), part.mesh.faces))
        for still in (p for p in hard if p.segment not in moving_bones and not _apart(moved.mesh.vertices, p)):
            count = _meeting(moved, still, fit["sample_every"])
            if count:
                found[(part.name, still.name)] = count
    return found


def tucked(suit: Suit, fit: Mapping[str, Any]) -> Clashes:
    """Hard parts seated into soft ones (fit.soft_materials) at rest: vertices inside, by pair."""
    soft = [p for p in suit.parts if p.material in fit["soft_materials"]]
    found: Clashes = {}
    for part in _hard(suit, fit):
        found.update(_inside(part.mesh.vertices[::fit["sample_every"]], part, soft))
    return found


def resting(suit: Suit, fit: Mapping[str, Any]) -> Clashes:
    """Hard parts of different bones meeting at rest, both ways: what a pose would pull apart or push in."""
    hard = _hard(suit, fit)
    found: Clashes = {}
    for index, part in enumerate(hard):
        for other in hard[index + 1:]:
            if other.segment != part.segment and not _apart(part.mesh.vertices, other):
                count = _meeting(part, other, fit["sample_every"])
                if count:
                    found[(part.name, other.name)] = count
    return found


def _told(pair: tuple[str, str], seated: list[Mapping[str, Any]]) -> bool:
    """Whether fit.seated names the pair, either way round: an entry's names are names or the start of
    names (`hand_` for every finger plate over its knuckle), given for the right or centre part."""
    a, b = pair
    if not any(n.endswith(RIGHT) for n in pair):   # a left pair (or left with centre) is its right twin's
        a, b = (n[: -len(LEFT)] + RIGHT if n.endswith(LEFT) else n for n in pair)
    return any((a.startswith(s["part"]) and b.startswith(s["into"])) or (b.startswith(s["part"]) and a.startswith(s["into"]))
               for s in seated)


def unseated(suit: Suit, fit: Mapping[str, Any]) -> Clashes:
    """Armour sunk into the fabric or into armour across a joint at rest, but not listed in fit.seated: an
    accident, clipping in the idle stance."""
    found = {**tucked(suit, fit), **resting(suit, fit)}
    return {pair: count for pair, count in found.items() if not _told(pair, fit["seated"])}


def new_clashes(suit: Suit, fit: Mapping[str, Any], sweep: Mapping[str, Any]) -> Clashes:
    """What a sweep makes meet that did not meet at rest."""
    rest = clashes(suit, fit, sweep["bone"], sweep["axis"], 0.0)
    bent = clashes(suit, fit, sweep["bone"], sweep["axis"], sweep["deg"])
    return {pair: count for pair, count in bent.items() if pair not in rest}


def box_clashes(suit: Suit, fit: Mapping[str, Any], box: Mapping[str, Any]) -> dict[tuple[float, ...], Clashes]:
    """What each corner of a pose box (collar.corner_poses: the cardinal turns and the compound corners) makes
    meet that did not meet at rest, for the poses where anything does."""
    rest = turned(suit, fit, box["bone"], g.euler(0.0, 0.0, 0.0))
    found = {}
    for pose in corner_poses(box):
        new = {pair: n for pair, n in turned(suit, fit, box["bone"], g.euler(*pose)).items() if pair not in rest}
        if new:
            found[pose] = new
    return found
