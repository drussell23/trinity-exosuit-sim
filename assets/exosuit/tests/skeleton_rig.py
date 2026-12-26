"""The suit spec's skeleton as the look's rig (backend.skeleton.rig), at its own height or scaled to another."""
from typing import Any, Optional

from backend import skeleton
from backend.suit_spec import load_suit_spec


def rig_at(height_m: Optional[float] = None) -> dict[str, Any]:
    """The spec's rig, every bone scaled about the soles' centre to `height_m` (default: the spec's height)."""
    rig = skeleton.rig(load_suit_spec())
    factor = 1.0 if height_m is None else height_m / rig["height_m"]
    bones = [{**bone, "head": [c * factor for c in bone["head"]], "tail": [c * factor for c in bone["tail"]]}
             for bone in rig["bones"]]
    thrusters = [{**t, "exit": [c * factor for c in t["exit"]], "radius_m": t["radius_m"] * factor} for t in rig["thrusters"]]
    return {"height_m": rig["height_m"] * factor, "bones": bones, "thrusters": thrusters}
