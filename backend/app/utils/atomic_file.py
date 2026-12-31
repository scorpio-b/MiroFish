"""Publish complete UTF-8 snapshots without truncating the previous checkpoint."""
import os
from pathlib import Path
import tempfile


def atomic_write(path, text):
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
