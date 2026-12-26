"""The MJCF export: faithful (it compiles back to a model that passes parity), traceable, atomic, fail-closed."""
import copy

import mujoco
import pytest

from backend.sim3d.export import XML_PRECISION, export_xml, render, spec_digest
from backend.sim3d.parity import ParityError, parity_errors


def test_the_file_compiles_back_to_the_same_model(spec, envelope, tmp_path):
    target = tmp_path / "deep" / "exosuit.xml"  # missing folders are created
    assert export_xml(spec, envelope, target) is True
    assert parity_errors(mujoco.MjModel.from_xml_path(str(target)), spec, envelope, tolerance=XML_PRECISION) == []


def test_non_default_contact_survives_the_round_trip(spec, envelope, tmp_path):
    """MJCF leaves out defaults; values that differ from them must still reach the file."""
    changed = copy.deepcopy(spec)
    changed["contact"].update(time_constant_s=0.013, damping_ratio=3.5)
    changed["simulation_3d"].update(physics_dt_s=0.001, control_dt_s=0.01)
    target = tmp_path / "exosuit.xml"
    export_xml(changed, envelope, target)
    assert parity_errors(mujoco.MjModel.from_xml_path(str(target)), changed, envelope, tolerance=XML_PRECISION) == []


def test_the_file_names_its_spec_and_the_hash_tracks_the_values(spec, envelope):
    assert spec_digest(spec) in render(spec, envelope)
    heavier = copy.deepcopy(spec)
    heavier["mass_kg"] += 1.0
    assert spec_digest(heavier) != spec_digest(spec)


def test_an_unchanged_file_is_left_alone_and_a_stale_or_unreadable_one_replaced(spec, envelope, tmp_path):
    target = tmp_path / "exosuit.xml"
    export_xml(spec, envelope, target)
    before = target.stat().st_mtime_ns
    assert export_xml(spec, envelope, target) is False and target.stat().st_mtime_ns == before
    target.write_bytes(b"\xff\xfe not utf-8")
    assert export_xml(spec, envelope, target) is True and target.read_text().startswith("<!-- Generated")


def test_a_model_that_fails_parity_is_never_written(spec, envelope, tmp_path):
    target = tmp_path / "exosuit.xml"
    with pytest.raises(ParityError):
        export_xml(spec, {**envelope, "min_altitude_m": 1.0}, target)
    assert not target.exists() and list(tmp_path.iterdir()) == []


def test_a_directory_target_is_refused_and_no_temporary_file_is_left(spec, envelope, tmp_path):
    with pytest.raises(IsADirectoryError):
        export_xml(spec, envelope, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary(spec, envelope, tmp_path, monkeypatch):
    target = tmp_path / "exosuit.xml"
    target.write_text("previous export")

    def refuse(*_):
        raise OSError("disk full")
    monkeypatch.setattr("backend.atomic_file.os.replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        export_xml(spec, envelope, target)
    assert target.read_text() == "previous export" and list(tmp_path.iterdir()) == [target]
