"""Assign a task-local sequence in the same transaction as the state change."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import sqlite3
from threading import Event as ThreadEvent

from .contracts import StoreUnavailable
from .definition import encode_json
from .sqlite_store import SQLiteStore


@dataclass(frozen=True)
class RunContext:
    task_id: str
    node_run_id: str | None = None
    node_key: str | None = None


@dataclass(frozen=True)
class Event:
    kind: str
    payload: dict = field(default_factory=dict)
    source: str = 'program'
    layer: str = 'workflow'
    program: bool = True
    model: bool = False
    round_id: int | None = None
    work_id: str | None = None
    call_ref: str | None = None


Transition = Callable[[sqlite3.Connection, str], None]


def prepare_event_write(context: RunContext, event: Event, *related: Event,
                        transition: Transition | None = None) -> Callable[[sqlite3.Connection], int]:
    entries = [(item, encode_json(item.payload)) for item in (event, *related)]

    def append(db):
        at = datetime.now(timezone.utc).isoformat()
        if transition is not None:
            transition(db, at)
        seq, = db.execute('UPDATE tasks SET next_seq=next_seq+? WHERE task_id=? RETURNING next_seq-?',
                          (len(entries), context.task_id, len(entries))).fetchone()
        db.executemany('''INSERT INTO events(task_id,seq,node_run_id,round_id,work_id,call_ref,
                       source,layer,program,model,kind,at,payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                       ((context.task_id, seq + i, context.node_run_id, item.round_id, item.work_id, item.call_ref,
                         item.source, item.layer, item.program, item.model, item.kind, at, payload)
                        for i, (item, payload) in enumerate(entries)))
        return seq

    return append


_write_failed: ContextVar[ThreadEvent | None] = ContextVar('write_failed', default=None)


@contextmanager
def require_committed_writes() -> Iterator[None]:
    """Surface failed writes even when a client's callback runner swallows the exception."""
    failed = ThreadEvent()
    token = _write_failed.set(failed)
    try:
        yield
    finally:
        _write_failed.reset(token)
        if failed.is_set():
            raise StoreUnavailable()


class Journal:
    def __init__(self, store: SQLiteStore):
        self.store = store

    async def emit(self, context: RunContext, event: Event, *related: Event, transition: Transition | None = None):
        """Commit related observations together; never expose part of one request."""
        try:
            return await self.store.write(prepare_event_write(context, event, *related, transition=transition))
        except StoreUnavailable:
            failed = _write_failed.get()
            if failed is not None:
                failed.set()
            raise
