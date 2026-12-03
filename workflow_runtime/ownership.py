"""A local store's lock lives on an open descriptor, not in the lock file's contents."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path

from .contracts import StoreUnavailable, WorkflowError

if os.name == 'nt':
    import msvcrt

    def _try_lock(file):
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
else:
    import fcntl

    def _try_lock(file):
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def own_directory(directory: Path):
    try:
        directory.mkdir(parents=True, exist_ok=True)
        lock = (directory / 'workflows.lock').open('a+b')
    except OSError as exc:
        raise StoreUnavailable() from exc
    # Closing releases the OS lock, including on process death. Never unlink this
    # file: a competing opener might then lock a different inode for the same store.
    with lock:
        try:
            _try_lock(lock)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise WorkflowError('STORE_IN_USE') from exc
            raise StoreUnavailable() from exc
        yield
