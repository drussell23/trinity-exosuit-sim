"""The electrical figures: drawn from the proposed spec, and refused when the design does not hold together."""
import draw_electrical

NAMES = ("layout", "power", "data", "budget")


def test_draws_every_figure(tmp_path, capsys):
    assert draw_electrical.main(["--out", str(tmp_path)]) == 0
    for name in NAMES:
        for suffix in ("pdf", "png"):
            assert (tmp_path / f"n120_electrical_{name}.{suffix}").stat().st_size > 10_000
    assert capsys.readouterr().out.count("wrote") == len(NAMES)


def test_refuses_a_design_that_fails_its_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(draw_electrical.a, "problems", lambda *args: ["arm_l: 3.4 % drop over 3 %"])
    assert draw_electrical.main(["--out", str(tmp_path)]) == 1
    assert "arm_l" in capsys.readouterr().err and not list(tmp_path.iterdir())
