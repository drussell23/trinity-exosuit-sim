"""The 3D demo flight, headless: it takes off, holds altitude and lands through the limiter."""
from pathlib import Path

import view_suit_3d


def test_demo_flight_lands_softly(capsys):
    assert view_suit_3d.main(["--headless"]) == 0
    report = capsys.readouterr().out
    assert "landed True" in report and "LIMIT_FLOOR" in report
    touchdown = float(report.split("touchdown ")[1].split(" m/s")[0])
    assert touchdown <= view_suit_3d.load_envelope()["max_touchdown_speed_m_s"] * 1.01


def test_export_writes_the_model_then_reports_unchanged(tmp_path, capsys):
    target = tmp_path / "exosuit.xml"
    assert view_suit_3d.main(["--export-xml", str(target)]) == 0
    assert view_suit_3d.main(["--export-xml", str(target)]) == 0
    assert [line.split(" ", 1)[0] for line in capsys.readouterr().out.splitlines()] == ["wrote", "unchanged"]
    assert target.read_text().startswith("<!-- Generated from config/suit_spec.yaml")


def test_export_to_a_folder_fails_with_a_reason(tmp_path, capsys):
    assert view_suit_3d.main(["--export-xml", str(tmp_path)]) == 1
    assert "is a directory" in capsys.readouterr().err


def test_only_a_macos_window_outside_mjpython_relaunches(monkeypatch):
    monkeypatch.setattr(view_suit_3d.sys, "platform", "darwin")
    monkeypatch.delenv(view_suit_3d.MJPYTHON_MARKER, raising=False)
    assert view_suit_3d.needs_mjpython(view_suit_3d.parse([]))
    assert not view_suit_3d.needs_mjpython(view_suit_3d.parse(["--headless"]))
    assert not view_suit_3d.needs_mjpython(view_suit_3d.parse(["--export-xml"]))
    monkeypatch.setenv(view_suit_3d.MJPYTHON_MARKER, "set by the launcher")  # already relaunched: no loop
    assert not view_suit_3d.needs_mjpython(view_suit_3d.parse([]))
    monkeypatch.setattr(view_suit_3d.sys, "platform", "linux")
    monkeypatch.delenv(view_suit_3d.MJPYTHON_MARKER)
    assert not view_suit_3d.needs_mjpython(view_suit_3d.parse([]))


def test_the_relaunch_starts_the_launcher_with_this_interpreter(monkeypatch, tmp_path):
    """Not through the launcher's #! line, which breaks on a space in the path (like 'Trinity AI')."""
    scripts = tmp_path / "bin with space"
    scripts.mkdir()
    (scripts / "mjpython").write_text("#!/broken path/python\n")
    monkeypatch.setattr(view_suit_3d.sysconfig, "get_path", lambda name: str(scripts))
    monkeypatch.setattr(view_suit_3d.sys, "platform", "darwin")
    monkeypatch.delenv(view_suit_3d.MJPYTHON_MARKER, raising=False)
    started = []
    monkeypatch.setattr(view_suit_3d.os, "execv", lambda path, command: started.append((path, command)))
    view_suit_3d.main(["--altitude", "5"])
    path, command = started[0]
    assert path == view_suit_3d.sys.executable
    assert command[1:] == [str(scripts / "mjpython"), str(Path(view_suit_3d.__file__).resolve()), "--altitude", "5"]


def test_a_missing_launcher_is_reported(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(view_suit_3d.sysconfig, "get_path", lambda name: str(tmp_path))
    monkeypatch.setattr(view_suit_3d.sys, "platform", "darwin")
    monkeypatch.delenv(view_suit_3d.MJPYTHON_MARKER, raising=False)
    assert view_suit_3d.main([]) == 2 and "mjpython launcher is missing" in capsys.readouterr().err


def test_the_suit_is_drawn_when_built_and_the_box_otherwise(tmp_path, capsys):
    plain = view_suit_3d.suit_world(view_suit_3d.parse(["--visuals-dir", str(tmp_path)]))
    assert "drawing the physics shapes" in capsys.readouterr().err and plain.model.nmesh == 0
    assert view_suit_3d.suit_world(view_suit_3d.parse(["--headless"])).model.nmesh == 0


def test_the_built_suit_is_drawn(capsys):
    """Uses the model scripts/build_suit_model.py made, when it is there."""
    import pytest
    try:
        view_suit_3d.load_visuals(view_suit_3d.load_suit_spec())
    except view_suit_3d.VisualsError:
        pytest.skip("the suit model has not been built here")
    assert view_suit_3d.suit_world(view_suit_3d.parse([])).model.nmesh > 0
