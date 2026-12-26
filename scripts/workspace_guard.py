#!/usr/bin/env python3
"""
workspace_guard.py -- is this tree inside a folder a cloud service syncs?

Builds and git inside iCloud Drive, OneDrive or Dropbox make the sync client
churn through every object file, and offloaded ("dataless") git objects stall
git outright. This finds the syncing service from evidence on disk:

  macOS    an ancestor carries the File Provider xattr com.apple.file-provider-domain-id
           (iCloud Drive's Desktop & Documents, and File Provider OneDrive/Dropbox),
           or sits under ~/Library/Mobile Documents; a *.nosync ancestor opts out.
  Windows  an ancestor is the folder named by OneDrive / OneDriveConsumer / OneDriveCommercial.
  any OS   an ancestor holds the .dropbox marker file Dropbox keeps in its root.

Usage: workspace_guard.py [PATH]   exit 0 = not synced, 2 = synced (message on stderr).
Import: cloud_sync_of(path) -> name of the service, or None.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

EXIT_SYNCED = 2
FILE_PROVIDER_XATTR = b"com.apple.file-provider-domain-id"
ONEDRIVE_VARIABLES = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
OPT_OUT_SUFFIX = ".nosync"


def _macos_xattr(path: Path, name: bytes) -> Optional[str]:
    """Value of extended attribute `name` on `path` (not following links), or None."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    getxattr = libc.getxattr
    getxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_uint32, ctypes.c_int]
    getxattr.restype = ctypes.c_ssize_t
    no_follow = 0x0001  # XATTR_NOFOLLOW
    size = getxattr(os.fsencode(path), name, None, 0, 0, no_follow)
    if size <= 0:
        return None
    buffer = ctypes.create_string_buffer(size)
    if getxattr(os.fsencode(path), name, buffer, size, 0, no_follow) <= 0:
        return None
    return buffer.raw.decode("utf-8", "replace")


def _macos_service(folder: Path) -> Optional[str]:
    if folder == Path.home() / "Library" / "Mobile Documents":
        return "iCloud Drive"
    domain = _macos_xattr(folder, FILE_PROVIDER_XATTR)
    if domain is None:
        return None
    return "iCloud Drive" if "CloudDocs" in domain else f"File Provider ({domain.split('/')[0]})"


def _windows_service(folder: Path) -> Optional[str]:
    roots = {Path(os.environ[v]).resolve() for v in ONEDRIVE_VARIABLES if os.environ.get(v)}
    return "OneDrive" if folder in roots else None


def _dropbox_service(folder: Path) -> Optional[str]:
    return "Dropbox" if (folder / ".dropbox").is_file() else None


def _checks() -> list[Callable[[Path], Optional[str]]]:
    platform_check = {"darwin": _macos_service, "win32": _windows_service}.get(sys.platform)
    return [check for check in (platform_check, _dropbox_service) if check is not None]


def _ancestors(path: Path) -> Iterable[Path]:
    resolved = path.resolve()
    yield resolved
    yield from resolved.parents


def cloud_sync_of(path: Path) -> Optional[str]:
    """The cloud service syncing `path`, or None (also None under a *.nosync folder)."""
    checks = _checks()
    for folder in _ancestors(path):
        if folder.name.endswith(OPT_OUT_SUFFIX):
            return None
        for check in checks:
            service = check(folder)
            if service:
                return service
    return None


def warning(path: Path, service: str) -> str:
    return (f"\n{'!' * 72}\n!! {path} is synced by {service}.\n"
            f"!! Builds and git here stall or corrupt (offloaded .git objects, sync churn).\n"
            f"!! Move the tree outside the synced folder, or into a folder named *{OPT_OUT_SUFFIX}.\n"
            f"{'!' * 72}\n")


def warn_if_synced(path: Path) -> bool:
    """Prints the warning to stderr; True when the tree is synced."""
    service = cloud_sync_of(path)
    if service:
        print(warning(path, service), file=sys.stderr)
    return service is not None


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else Path.cwd()
    return EXIT_SYNCED if warn_if_synced(path) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
