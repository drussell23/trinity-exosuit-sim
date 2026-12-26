"""
atomic_file.py -- replace a file so a reader sees the old text or the new, never half of either.

The text goes to a temporary file in the same folder, is flushed to disk, then
renamed over the target (a rename within one folder is atomic on every OS this
repo runs on). On any failure the old file stays and the temporary is removed.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def write_text_atomically(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
