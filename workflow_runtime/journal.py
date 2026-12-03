"""Assign a task-local sequence in the same transaction as the state change."""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import sqlite3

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


def prepare_event_write(context: RunContext, event: Event, *,
                        transition: Transition | None = None) -> Callable[[sqlite3.Connection], int]:
    payload = encode_json(event.payload)

    def append(db):
        at = datetime.now(timezone.utc).isoformat()
        if transition is not None:
            transition(db, at)
        seq, = db.execute('UPDATE tasks SET next_seq=next_seq+1 WHERE task_id=? RETURNING next_seq-1',
                          (context.task_id,)).fetchone()
        db.execute('''INSERT INTO events(task_id,seq,node_run_id,round_id,work_id,call_ref,
                   source,layer,program,model,kind,at,payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                   (context.task_id, seq, context.node_run_id, event.round_id, event.work_id, event.call_ref,
                    event.source, event.layer, event.program, event.model, event.kind, at, payload))
        return seq

    return append


class Journal:
    def __init__(self, store: SQLiteStore):
        self.store = store

    async def emit(self, context: RunContext, event: Event, *, transition: Transition | None = None):
        return await self.store.write(prepare_event_write(context, event, transition=transition))
