"""One serialized writer independent of business work; read-only snapshot queries."""
import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing, contextmanager
import json
from pathlib import Path
import sqlite3

from .contracts import EventPage, EventRecord, NodeRecord, StoreUnavailable, TaskRecord, WorkflowError

DATABASE = 'workflows.sqlite3'
SCHEMA = '''
BEGIN;
CREATE TABLE tasks (
 task_id TEXT PRIMARY KEY, topic TEXT NOT NULL, owner_epoch TEXT NOT NULL, status TEXT NOT NULL,
 accepted_at TEXT NOT NULL, started_at TEXT, ended_at TEXT, result TEXT, failure TEXT,
 evaluation_status TEXT NOT NULL DEFAULT 'not_configured', evaluation_receipt TEXT,
 next_seq INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE node_runs (
 task_id TEXT NOT NULL REFERENCES tasks(task_id), node_run_id TEXT NOT NULL, node_key TEXT NOT NULL,
 parent_run_ids TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT, output TEXT,
 PRIMARY KEY(task_id,node_run_id), UNIQUE(task_id,node_key)
);
CREATE TABLE events (
 task_id TEXT NOT NULL REFERENCES tasks(task_id), seq INTEGER NOT NULL, node_run_id TEXT,
 round_id INTEGER, work_id TEXT, call_ref TEXT, source TEXT NOT NULL, layer TEXT NOT NULL,
 program INTEGER NOT NULL, model INTEGER NOT NULL, kind TEXT NOT NULL, at TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(task_id,seq), FOREIGN KEY(task_id,node_run_id) REFERENCES node_runs(task_id,node_run_id)
);
CREATE INDEX node_round ON events(task_id,node_run_id,round_id);
CREATE INDEX tool_call ON events(task_id,call_ref);
PRAGMA user_version=1;
COMMIT;
'''


class SQLiteStore:
    def __init__(self, directory: Path):
        self.path = directory / DATABASE
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='workflow-journal')
        self._db: sqlite3.Connection | None = None

    async def _call(self, fn, *args):
        try:
            return await asyncio.get_running_loop().run_in_executor(self._writer, fn, *args)
        except (sqlite3.Error, OSError) as exc:
            raise StoreUnavailable() from exc

    def _open(self):
        self._db = db = sqlite3.connect(self.path)
        version, = db.execute('PRAGMA user_version').fetchone()
        if version not in (0, 1) or (version == 0 and db.execute('SELECT 1 FROM sqlite_schema LIMIT 1').fetchone()):
            raise WorkflowError('UNSUPPORTED_STORE_VERSION')
        mode, = db.execute('PRAGMA journal_mode=WAL').fetchone()
        if mode != 'wal':
            raise StoreUnavailable()
        db.execute('PRAGMA foreign_keys=ON')
        if version == 0:
            db.executescript(SCHEMA)

    async def open(self):
        await self._call(self._open)

    def _commit(self, db: sqlite3.Connection):
        db.commit()

    def _transaction(self, operation):
        db = self._db
        assert db is not None
        try:
            db.execute('BEGIN IMMEDIATE')
            result = operation(db)
            self._commit(db)
            return result
        except BaseException:
            db.rollback()
            raise

    async def write(self, operation: Callable):
        return await self._call(self._transaction, operation)

    async def close(self):
        try:
            if self._db is not None:
                await self._call(self._db.close)
        finally:
            self._writer.shutdown()


def _decoded(row, *keys):
    values = dict(row)
    for key in keys:
        if values[key] is not None:
            values[key] = json.loads(values[key])
    return values


class WorkflowReader:
    def __init__(self, data_dir):
        self._uri = (Path(data_dir) / DATABASE).resolve().as_uri() + '?mode=ro'

    @contextmanager
    def _snapshot(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._uri, uri=True)) as db:
                db.row_factory = sqlite3.Row
                db.execute('BEGIN')
                yield db
        except sqlite3.Error as exc:
            raise StoreUnavailable() from exc

    def _get(self, task_id):
        with self._snapshot() as db:
            task = db.execute('''SELECT task_id,topic,status,accepted_at,started_at,ended_at,
              result,failure,evaluation_status,evaluation_receipt FROM tasks WHERE task_id=?''', (task_id,)).fetchone()
            if task is None:
                raise WorkflowError('TASK_NOT_FOUND')
            rows = db.execute('SELECT * FROM node_runs WHERE task_id=? ORDER BY started_at,node_key', (task_id,))
            nodes = tuple(NodeRecord(**_decoded(row, 'parent_run_ids', 'output')) for row in rows)
            return TaskRecord(**_decoded(task, 'result', 'failure', 'evaluation_receipt'), nodes=nodes)

    async def get(self, task_id: str) -> TaskRecord:
        return await asyncio.to_thread(self._get, task_id)

    def _events(self, task_id, view, after_seq, limit):
        if view not in ('program', 'model') or type(limit) is not int or not 1 <= limit <= 500:
            raise WorkflowError('INVALID_PAGE')
        if type(after_seq) is not int or not 0 <= after_seq < 2**63:
            raise WorkflowError('INVALID_PAGE')
        with self._snapshot() as db:
            if not db.execute('SELECT 1 FROM tasks WHERE task_id=?', (task_id,)).fetchone():
                raise WorkflowError('TASK_NOT_FOUND')
            rows = db.execute(f'''SELECT * FROM events WHERE task_id=? AND {view}=1
                                AND seq>? ORDER BY seq LIMIT ?''', (task_id, after_seq, limit))
            events = []
            for row in rows:
                fields = _decoded(row, 'payload')
                for flag in ('program', 'model'):
                    fields[flag] = bool(fields[flag])
                events.append(EventRecord(**fields))
            return EventPage(tuple(events), events[-1].seq if events else after_seq)

    async def events(self, task_id: str, *, view: str, after_seq: int = 0, limit: int = 100) -> EventPage:
        return await asyncio.to_thread(self._events, task_id, view, after_seq, limit)


@asynccontextmanager
async def open_reader(data_dir: Path | str) -> AsyncIterator[WorkflowReader]:
    yield WorkflowReader(data_dir)
