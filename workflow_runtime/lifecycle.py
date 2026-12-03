"""Pair each lifecycle event with the mutation it describes."""
from .definition import encode_json
from .journal import Event, Journal, RunContext


class Lifecycle:
    def __init__(self, journal: Journal, epoch: str):
        self.journal = journal
        self.epoch = epoch

    async def accept(self, ctx: RunContext, topic: str):
        def insert(db, at):
            db.execute('''INSERT INTO tasks(task_id,topic,owner_epoch,status,accepted_at)
                       VALUES (?,?,?,'accepted',?)''', (ctx.task_id, topic, self.epoch, at))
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
            db.execute('UPDATE node_runs SET status=?,ended_at=?,output=? WHERE task_id=? AND node_run_id=?',
                       (status, at, encode_json(output), ctx.task_id, ctx.node_run_id))
        await self.journal.emit(ctx, Event('node.' + status), transition=finish)

    async def end_task(self, ctx, status, *, result=None, failure=None):
        def finish(db, at):
            db.execute('''UPDATE tasks SET status=?,ended_at=?,result=?,failure=?
                       WHERE task_id=? AND status='running' ''',
                       (status, at, encode_json(result), encode_json(failure), ctx.task_id))
        await self.journal.emit(ctx, Event('task.' + status), transition=finish)
