"""workspace_guard: a synced folder is named loudly; a *.nosync folder opts out."""
import sys
from pathlib import Path

import pytest

import workspace_guard as guard

REPO = Path(__file__).resolve().parents[2]


def test_dropbox_marker_in_an_ancestor_is_detected_on_any_os(tmp_path):
    (tmp_path / ".dropbox").write_text("")
    deep = tmp_path / "work" / "suit"
    deep.mkdir(parents=True)
    assert guard.cloud_sync_of(deep) == "Dropbox"
    assert guard.main(["workspace_guard.py", str(deep)]) == guard.EXIT_SYNCED


def test_nosync_folder_opts_out(tmp_path):
    (tmp_path / ".dropbox").write_text("")
    deep = tmp_path / "work.nosync" / "suit"
    deep.mkdir(parents=True)
    assert guard.cloud_sync_of(deep) is None


def test_plain_folder_is_clean(tmp_path):
    assert guard.cloud_sync_of(tmp_path) is None
    assert guard.main(["workspace_guard.py", str(tmp_path)]) == 0


def test_warning_names_the_path_and_the_service(tmp_path, capsys):
    (tmp_path / ".dropbox").write_text("")
    assert guard.warn_if_synced(tmp_path)
    err = capsys.readouterr()
    assert str(tmp_path) in err.out + err.err and "Dropbox" in err.out + err.err


@pytest.mark.skipif(sys.platform != "darwin", reason="iCloud Drive exists only on macOS")
def test_icloud_drive_folder_is_detected():
    icloud = Path.home() / "Library" / "Mobile Documents"
    if not icloud.is_dir():
        pytest.skip("no iCloud Drive on this Mac")
    assert guard.cloud_sync_of(icloud) is not None


def test_this_checkout_is_not_synced():
    assert guard.cloud_sync_of(REPO) is None, "move the repo out of the synced folder"
