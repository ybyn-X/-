"""Initialize and recover the store before exposing a new writer epoch."""
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
from uuid import uuid4

from .journal import Event, RunContext, prepare_event_write
from .ownership import own_directory
from .sqlite_store import SQLiteStore


EvaluationRecovery = Callable[[sqlite3.Connection, str], None]


def _recover(db: sqlite3.Connection, epoch: str, recover_evaluations: EvaluationRecovery | None):
    unfinished = db.execute("SELECT task_id FROM tasks WHERE owner_epoch<>? AND status IN ('accepted','running')",
                            (epoch,)).fetchall()
    for task_id, in unfinished:
        def interrupt(db, at):
            db.execute("UPDATE tasks SET status='interrupted', ended_at=? WHERE task_id=?", (at, task_id))

        write = prepare_event_write(RunContext(task_id), Event('task.interrupted'), transition=interrupt)
        write(db)
    if recover_evaluations is not None:
        # Runs in the same takeover transaction; repair receipts, never invoke plugins.
        recover_evaluations(db, epoch)


@asynccontextmanager
async def open_host_store(data_dir: Path, *, recover_evaluations: EvaluationRecovery | None = None):
    with own_directory(data_dir):
        store = SQLiteStore(data_dir)
        try:
            await store.open()
            epoch = uuid4().hex
            await store.write(lambda db: _recover(db, epoch, recover_evaluations))
            yield store, epoch
        finally:
            await store.close()
