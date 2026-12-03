"""Terminal evaluation is separate from graph execution and is never replayed."""
import asyncio
from collections.abc import Awaitable, Callable
import json
import sqlite3

from .contracts import TaskRecord
from .definition import encode_json
from .evidence import EvidenceRedactor
from .journal import Event, Journal, RunContext, prepare_event_write


def _public_receipt(receipt: str, redactor: EvidenceRedactor) -> str:
    if not receipt.lstrip().startswith(('{', '[')):
        return redactor.text(receipt)
    try:
        document = json.loads(receipt)
    except json.JSONDecodeError:
        return redactor.text(receipt)

    def project(value):
        if isinstance(value, dict):
            return {redactor.text(key): '[REDACTED]' if redactor.is_credential_key(key) else project(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [project(item) for item in value]
        if isinstance(value, str):
            return redactor.text(value)
        literal = encode_json(value)
        public = redactor.text(literal)
        return value if public == literal else public

    public = project(document)
    # Re-encode even unchanged objects: duplicate keys discarded by the decoder
    # could otherwise carry private values in the original text.
    text = encode_json(public)
    if any(secret and secret in text for secret in redactor.sensitive_values):
        # A configured literal can span JSON syntax rather than a single value.
        return '"[REDACTED]"'
    return text


async def evaluate_terminal(evaluator: Callable[[TaskRecord], Awaitable[str]], record: TaskRecord,
                            journal: Journal, redactor: EvidenceRedactor):
    try:
        receipt = await evaluator(record)
        if type(receipt) is not str:
            raise ValueError('expected public text receipt')
        receipt = _public_receipt(receipt, redactor)
    except (Exception, asyncio.CancelledError):
        # A plugin exception may contain credentials, inputs, or private artifacts.
        status, receipt, payload = 'error', None, {'code': 'EVALUATION_FAILED'}
    else:
        status, payload = 'succeeded', {}

    def finish(db, at):
        db.execute('UPDATE tasks SET evaluation_status=?, evaluation_receipt=? WHERE task_id=?',
                   (status, encode_json(receipt) if receipt is not None else None, record.task_id))

    await journal.emit(RunContext(record.task_id), Event('evaluation.' + status, payload, layer='evaluation'),
                       transition=finish)


def recover_evaluations(db: sqlite3.Connection, epoch: str):
    rows = db.execute("""SELECT task_id FROM tasks WHERE owner_epoch<>?
                      AND evaluation_status IN ('waiting','pending')""", (epoch,)).fetchall()
    for task_id, in rows:
        def interrupt(db, at):
            db.execute("UPDATE tasks SET evaluation_status='interrupted',evaluation_receipt=NULL WHERE task_id=?",
                       (task_id,))

        prepare_event_write(RunContext(task_id), Event('evaluation.interrupted', layer='evaluation'),
                            transition=interrupt)(db)
