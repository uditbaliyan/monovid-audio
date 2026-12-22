"""Advisory inter-process (and inter-thread) file lock, stdlib only."""
from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Block until `path` is exclusively locked. The OS releases the lock if the process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if sys.platform == "win32":
            import msvcrt
            import time
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            yield       # closing the file releases it
