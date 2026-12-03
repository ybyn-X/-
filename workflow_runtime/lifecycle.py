"""Pair each lifecycle event with the mutation it describes."""
from .definition import encode_json
from .journal import Event, Journal, RunContext


class _TerminalAlreadyFixed(Exception):
    """Roll back the losing event along with its no-op transition."""


class Lifecycle:
    def __init__(self, journal: Journal, epoch: str):
        self.journal = journal
        self.epoch = epoch

    async def accept(self, ctx: RunContext, topic: str, *, evaluate: bool = False):
        def insert(db, at):
            db.execute('''INSERT INTO tasks(task_id,topic,owner_epoch,status,accepted_at,evaluation_status)
                       VALUES (?,?,?,'accepted',?,?)''',
                       (ctx.task_id, topic, self.epoch, at, 'waiting' if evaluate else 'not_configured'))
        await self.journal.emit(ctx, Event('task.accepted'), transition=insert)

    async def start_task(self, ctx):
        def start(db, at):
            db.execute("UPDATE tasks SET status='running',started_at=? WHERE task_id=? AND status='accepted'",
                       (at, ctx.task_id))
        await self.journal.emit(ctx, Event('task.started'), transition=start)

    async def start_node(self, ctx, parents, is_join):
        def start(db, at):
            db.execute('''INSERT INTO node_runs(task_id,node_run_id,node_key,parent_run_ids,status,started_at)
                       VALUES (?,?,?,?,'running',?)''',
                       (ctx.task_id, ctx.node_run_id, ctx.node_key, encode_json(parents), at))
        payload = {'node_key': ctx.node_key, 'parent_run_ids': parents, 'is_join': is_join}
        await self.journal.emit(ctx, Event('node.started', payload), transition=start)

    async def end_node(self, ctx, status, output=None):
        def finish(db, at):
            changed = db.execute("""UPDATE node_runs SET status=?,ended_at=?,output=?
                                 WHERE task_id=? AND node_run_id=? AND status='running'""",
                                 (status, at, encode_json(output), ctx.task_id, ctx.node_run_id))
            if not changed.rowcount:
                # Cancellation can race either the start write or the original terminal write.
                raise _TerminalAlreadyFixed
        try:
            await self.journal.emit(ctx, Event('node.' + status), transition=finish)
        except _TerminalAlreadyFixed:
            return

    async def end_task(self, ctx, status, *, result=None, failure=None) -> bool:
        def finish(db, at):
            changed = db.execute('''UPDATE tasks SET status=?,ended_at=?,result=?,failure=?,
                evaluation_status=CASE evaluation_status WHEN 'waiting' THEN 'pending' ELSE evaluation_status END
                WHERE task_id=? AND owner_epoch=? AND status='running' ''',
                (status, at, encode_json(result), encode_json(failure), ctx.task_id, self.epoch))
            if not changed.rowcount:
                raise _TerminalAlreadyFixed
        try:
            await self.journal.emit(ctx, Event('task.' + status, failure or {}), transition=finish)
        except _TerminalAlreadyFixed:
            return False
        return True
