"""
limb_frame.py -- a view resampled along a hanging limb's own axis (scripts/fit_body.py, scripts/extract_plates.py).

A chain placed by an origin and pose_deg (the arms), its forearm turned further by the scoring pose, does not
stand upright in a view: its local heights are not the sheet's rows. Resampled along its axis, row r is the
chain's local height (floor - r - 0.5) / ppm and column c lies (c + 0.5 - centre) / ppm across the axis toward
the image's right, at the same pixels per metre: there the chain stands upright at u = 0 in its own frame, as
a torso does in the sheet, and the body fit and the plate tracer read it as they read the torso.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import score_shape as shape   # puts the repo and assets/exosuit on the path
import geometry as g
import ortho


def _bone_at(chain: Mapping[str, Any], placed: Any, heights: np.ndarray, twin: bool) -> np.ndarray:
    """Each local height's bone: the lowest segment whose top joint is at or above it (above them all, the top one)."""
    tops = sorted(((max(placed.joint(seg["from"]), placed.joint(seg["to"])), seg["segment"]) for seg in chain["segments"]),
                  reverse=True)
    names = [shape.design.mirrored_name(name) if twin else name for _, name in tops]
    out = np.full(len(heights), names[0], dtype=object)
    for (top, _), name in zip(tops[1:], names[1:]):
        out[heights <= top] = name
    return out


def axis_line(chain: Mapping[str, Any], heights: np.ndarray, twin: bool, turns: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """The chain's axis (local x = y = 0) at each local height, in suit coordinates as the scoring pose draws
    it: placed by its origin and pose, x negated for the left twin, then every turn of the scoring pose's
    report (and, in the side view, the legs' leaning turns), in order, applied to the heights whose bone it moved."""
    placed = shape.design.Chain(chain)
    points = np.array([g.translate_point(g.apply(placed.matrix, (0.0, 0.0, float(h))), placed.origin) for h in heights])
    points[:, 0] *= -1.0 if twin else 1.0
    bones = _bone_at(chain, placed, heights, twin)
    for turn in turns:
        moving = np.isin(bones, turn["moves"])
        if moving.any():
            points = shape.turned_by(points, moving, turn)
    return points


def sample_at(image: np.ndarray, cols: np.ndarray, rows: np.ndarray, empty: Any) -> np.ndarray:
    """image at continuous pixel positions (nearest pixel), `empty` off the image."""
    c, r = np.floor(cols).astype(int), np.floor(rows).astype(int)
    inside = (c >= 0) & (c < image.shape[1]) & (r >= 0) & (r < image.shape[0])
    out = np.full(cols.shape, empty, dtype=image.dtype)
    out[inside] = image[r[inside], c[inside]]
    return out


@dataclass(frozen=True)
class Straight:
    """Where each pixel of the straightened image comes from in the view (continuous pixel positions)."""
    frame: ortho.Frame
    cols: np.ndarray
    rows: np.ndarray

    def sample(self, image: np.ndarray, empty: Any) -> np.ndarray:
        return sample_at(image, self.cols, self.rows, empty)

    def pixel_of(self, col: float, row: float) -> tuple[int, int]:
        """The straightened pixel (row, col) whose source is nearest a view position."""
        at = np.argmin((self.cols - col) ** 2 + (self.rows - row) ** 2)
        return tuple(int(v) for v in np.unravel_index(at, self.cols.shape))   # type: ignore[return-value]


def straight(frame: ortho.Frame, camera: str, chain: Mapping[str, Any], span: Sequence[float], twin: bool,
             turns: Sequence[Mapping[str, Any]], reach_m: float) -> Straight:
    """The resampling of a view along the chain's axis between local heights span, within reach_m of it."""
    ppm = frame.px_per_m
    rows, cols = int(np.ceil((span[1] - span[0]) * ppm)) + 2, 2 * int(np.ceil(reach_m * ppm))
    out = ortho.Frame(ppm, span[1] * ppm + 1.0, cols / 2.0, (rows, cols))
    points = axis_line(chain, out.height_of_rows(), twin, turns)
    right = np.array(ortho.CAMERAS[camera][0], float)
    line = np.column_stack([frame.centre_col + points @ right * ppm, frame.floor_row - points[:, 2] * ppm])
    tangent = np.gradient(line, axis=0)
    across = np.column_stack([-tangent[:, 1], tangent[:, 0]]) / np.hypot(*tangent.T)[:, None]
    across *= np.where(across[:, 0] < 0, -1.0, 1.0)[:, None]          # toward the image's right
    offset = (np.arange(cols) + 0.5 - out.centre_col)[None, :]
    return Straight(out, *(line[:, k, None] + offset * across[:, k, None] for k in (0, 1)))


def is_placed(chain: Mapping[str, Any]) -> bool:
    """Whether the chain is placed by an origin or a pose (read along its axis) rather than standing at the origin."""
    return any(chain.get("origin", (0.0, 0.0, 0.0))) or bool(chain.get("pose_deg", 0.0))
