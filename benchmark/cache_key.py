"""Content identity for the transcript cache, shared by everything that reads it.

Two files with the same stem in different directories must not collide, so the
key is resolved path + size + mtime rather than the name. This existed as two
near-identical copies in `run_benchmark` and `derive_truth_from_edit`; a cache
key that depends on which module you happened to import is a cache bug with a
long fuse — the transcripts are minutes of GPU time each.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def video_id(path: str) -> str:
    """Cache key for *path*: first 16 hex of sha1(resolved path, size, mtime).

    A file that cannot be stat'd still gets a stable key from its path alone.
    The caller is about to fail on the missing file anyway, and raising from
    the cache layer would bury a plain "no such file" under a traceback.
    """
    p = Path(path)
    h = hashlib.sha1()
    h.update(p.resolve().as_posix().encode())
    try:
        stat = p.stat()
    except OSError:
        return h.hexdigest()[:16]
    h.update(str(stat.st_size).encode())
    h.update(str(stat.st_mtime_ns).encode())
    return h.hexdigest()[:16]
