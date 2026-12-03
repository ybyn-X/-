"""Two real processes compete for one store; only the external chat model is scripted."""
import asyncio
from contextlib import closing, contextmanager
import multiprocessing
from pathlib import Path
import sqlite3

import pytest

from examples.single_node_workflow import GatedEchoModel, ModelGate, echo_definition
from workflow_runtime import RuntimePolicies, WorkflowError, open_reader, open_runtime
from workflow_runtime.sqlite_store import DATABASE


class CountingModel(GatedEchoModel):
    calls: Path

    async def _agenerate(self, messages, **kwargs):
        with self.calls.open('a', encoding='utf-8') as log:
            print(messages[-1].content, file=log)
        return await super()._agenerate(messages, **kwargs)


def _runtime(directory, gate):
    policies = RuntimePolicies(model_factory=lambda name: CountingModel(gate=gate, calls=directory / 'calls'))
    return open_runtime([echo_definition()], directory, policies=policies)


def _host(directory, control):
    async def serve():
        gate = ModelGate()
        gate.release.set()
        async with _runtime(directory, gate) as runtime:
            x = await runtime.submit('echo', {'text': 'X'})
            assert (await runtime.wait(x.task_id)).status == 'succeeded'
            gate.release.clear()
            gate.entered.clear()
            y = await runtime.submit('echo', {'text': 'Y'})
            await gate.entered.wait()
            control.send((x.task_id, y.task_id))
            assert await asyncio.to_thread(control.recv) == 'close'

            async def release_during_close():
                # This task first runs when __aexit__ yields to drain Y.
                try:
                    await runtime.submit('echo', {'text': 'late'})
                except WorkflowError as exc:
                    control.send(exc.code)
                else:
                    control.send('admitted')
                assert await asyncio.to_thread(control.recv) == 'release'
                gate.release.set()

            release = asyncio.create_task(release_during_close())
        await release

    with control:
        asyncio.run(serve())


def _receive(control):
    assert control.poll(20), 'owner did not reach the expected barrier'
    return control.recv()


@contextmanager
def _live_owner(directory):
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_host, args=(directory, child))
    proc.start()
    child.close()
    try:
        with parent:
            yield proc, parent, _receive(parent)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(10)
        assert not proc.is_alive()
        proc.close()


async def _snapshot(reader, task_id):
    return await reader.get(task_id), (await reader.events(task_id, view='program')).events


async def _contend(directory):
    with pytest.raises(WorkflowError, match='STORE_IN_USE'):
        async with _runtime(directory, ModelGate()):
            pytest.fail('contending host opened the live store')


def test_crash_read_only_then_takeover_without_replay(tmp_path):
    async def scenario(proc, ids):
        x, y = ids
        async with open_reader(tmp_path) as reader:
            saved_x = await _snapshot(reader, x)
            before, steps = await _snapshot(reader, y)
            assert saved_x[0].status == 'succeeded' and saved_x[0].result == {'answer': 'X'}
            assert before.status == 'running' and len(before.nodes) == 1
            assert 'node.started' in [e.kind for e in steps]
            await _contend(tmp_path)
            assert await _snapshot(reader, y) == (before, steps)
            proc.kill()
            proc.join(10)
            assert proc.exitcode not in (None, 0)
            # A fresh read-only open after process death still cannot trigger takeover.
            async with open_reader(tmp_path) as after_crash:
                assert await _snapshot(after_crash, y) == (before, steps)
            assert (tmp_path / 'calls').read_text().splitlines() == ['X', 'Y']
            gate = ModelGate()
            gate.release.set()
            # A refused recovery event must roll back the status and sequence too.
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                db.execute("""CREATE TRIGGER refuse_interrupt BEFORE INSERT ON events
                           WHEN NEW.kind='task.interrupted' BEGIN SELECT RAISE(ABORT,'refused'); END""")
                with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                    async with _runtime(tmp_path, gate):
                        pytest.fail('uncommitted takeover exposed a writer')
                assert await _snapshot(reader, y) == (before, steps)
                db.execute('DROP TRIGGER refuse_interrupt')
            async with _runtime(tmp_path, gate) as successor:
                after, events = await _snapshot(successor, y)
                assert after.status == 'interrupted' and after.ended_at and after.result is None
                assert after.nodes == before.nodes
                assert events[:-1] == steps and events[-1].kind == 'task.interrupted'
                assert events[-1].seq == steps[-1].seq + 1
                assert await _snapshot(successor, x) == saved_x
            async with _runtime(tmp_path, gate) as again:
                assert await _snapshot(again, y) == (after, events)
                assert await _snapshot(again, x) == saved_x
            assert (tmp_path / 'calls').read_text().splitlines() == ['X', 'Y']

    with _live_owner(tmp_path) as (proc, _, ids):
        asyncio.run(scenario(proc, ids))


def test_normal_exit_drains_before_unlock(tmp_path):
    with _live_owner(tmp_path) as (proc, control, (x, y)):
        control.send('close')
        assert _receive(control) == 'RUNTIME_CLOSED'

        async def scenario():
            await _contend(tmp_path)
            async with open_reader(tmp_path) as reader:
                assert (await reader.get(y)).status == 'running'
                control.send('release')
                proc.join(15)
                assert proc.exitcode == 0
                record, events = await _snapshot(reader, y)
                assert record.status == 'succeeded' and record.result == {'answer': 'Y'}
                assert events[-1].kind == 'task.succeeded'
            async with _runtime(tmp_path, ModelGate()) as successor:
                assert await _snapshot(successor, y) == (record, events)
                assert (await successor.get(x)).status == 'succeeded'
            assert (tmp_path / 'calls').read_text().splitlines() == ['X', 'Y']

        asyncio.run(scenario())


def test_recover_committed_acceptance_when_start_could_not_commit(tmp_path):
    async def scenario():
        gate = ModelGate()
        gate.release.set()
        async with _runtime(tmp_path, gate) as owner:
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                db.execute("""CREATE TRIGGER refuse_start BEFORE UPDATE OF status ON tasks
                           WHEN NEW.status='running' BEGIN SELECT RAISE(ABORT,'refused'); END""")
                old = await owner.submit('echo', {'text': 'never started'})
                with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                    await owner.wait(old.task_id)
                assert (await owner.get(old.task_id)).status == 'accepted'
                db.execute('DROP TRIGGER refuse_start')
        async with _runtime(tmp_path, gate) as successor:
            record, events = await _snapshot(successor, old.task_id)
            assert record.status == 'interrupted' and record.nodes == () and record.started_at is None
            assert [event.kind for event in events] == ['task.accepted', 'task.interrupted']
            new = await successor.submit('echo', {'text': 'new owner'})
            assert (await successor.wait(new.task_id)).result == {'answer': 'new owner'}
            with closing(sqlite3.connect((tmp_path / DATABASE).as_uri() + '?mode=ro', uri=True)) as db:
                epochs = dict(db.execute('SELECT task_id,owner_epoch FROM tasks'))
                assert epochs[old.task_id] != epochs[new.task_id]
        assert (tmp_path / 'calls').read_text().splitlines() == ['new owner']

    asyncio.run(scenario())


@pytest.mark.parametrize('version', [0, 234])
def test_unsupported_version_refused_without_modifying_database(tmp_path, version):
    database = tmp_path / DATABASE
    with closing(sqlite3.connect(database)) as db:
        db.execute('CREATE TABLE future_data(message TEXT)')
        db.execute("INSERT INTO future_data VALUES ('keep me')")
        db.execute(f'PRAGMA user_version={version}')
        db.commit()
    image = database.read_bytes()

    async def scenario():
        for _ in range(2):  # initialization failure must not leak the lock
            with pytest.raises(WorkflowError, match='UNSUPPORTED_STORE_VERSION'):
                async with _runtime(tmp_path, ModelGate()):
                    pytest.fail('unsupported database opened')

    asyncio.run(scenario())
    assert database.read_bytes() == image
