"""fit_body --write: solved rows go back to their own lines."""
import numpy as np
import pytest

import fit_body

TEXT = """chains:
  - name: arm
    sections:
      - [0.030, 0.058, 0.058, 0.058, 0.0, 0.0, 2.3]   # shoulder
      - [-0.525, 0.032, 0.030, 0.028, 0.0, 0.0, 2.3]   # wrist
    segments: []"""
SOLVED = [[-0.525, 0.031, 0.030, 0.028, 0.0, 0.0, 2.3], [0.030, 0.058, 0.058, 0.058, 0.0, 0.0, 2.3]]


def test_rows_solved_bottom_up_keep_a_chain_written_top_down_and_its_comments():
    lines = fit_body.rewrite(TEXT, "arm", SOLVED).split("\n")
    assert lines[3].startswith("      - [0.030, 0.058") and lines[3].endswith("# shoulder")
    assert lines[4].startswith("      - [-0.525, 0.031") and lines[4].endswith("# wrist")


def test_a_solved_row_at_a_height_the_profile_lacks_is_refused():
    with pytest.raises(SystemExit, match="stand at"):
        fit_body.rewrite(TEXT, "arm", [[-0.5, *SOLVED[0][1:]], SOLVED[1]])


def test_an_edge_span_keeps_a_views_side_to_the_heights_it_belongs_to(monkeypatch):
    """Outside its edge span a view's side gives no target (the collar's outline under the helmet's back)."""
    monkeypatch.setattr(fit_body, "_target", lambda seen, chain, z, side, col, spec: 1.0)
    monkeypatch.setattr(fit_body.body_fit, "extents", lambda start, heights, camera, twin, thetas: (heights * 0, heights * 0))
    entry = {"chain": "helmet", "along_axis": False, "edge_spans": {"side": {"hi": [1.58, 1.80]}}}
    seen = {"name": "side", "camera": "left", "frame": type("F", (), {"centre_col": 0.0, "px_per_m": 1.0})()}
    found = fit_body._view_targets(entry, seen, [], np.array([1.55, 1.60]), False, {"thetas": 8})
    assert found[1.55] == {"lo": 1.0} and found[1.60] == {"lo": 1.0, "hi": 1.0}
