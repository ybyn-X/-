"""A real blocked model separates durable acceptance from execution completion."""
import asyncio
from contextlib import closing
from dataclasses import replace
import sqlite3
import threading

import pytest

from workflow_runtime import WorkflowError, open_reader, open_runtime
from workflow_runtime.journal import Event, RunContext
from workflow_runtime.sqlite_store import DATABASE, SQLiteStore


def test_submit_before_model_release_and_read_after_reopen(tmp_path, single_topic):
    definition, policies, gate = single_topic

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            try:
                handle = await asyncio.wait_for(runtime.submit('echo', {'text': 'first'}), 5)
                await asyncio.wait_for(gate.entered.wait(), 5)
                async with open_reader(tmp_path) as reader:
                    assert (await reader.get(handle.task_id)).status == 'running'
                    events = (await reader.events(handle.task_id, view='program')).events
                    assert [e.kind for e in events] == ['task.accepted', 'task.started', 'node.started']
            finally:
                gate.release.set()
            record = await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            assert record == await reader.get(handle.task_id)
            events = (await reader.events(handle.task_id, view='program')).events
        assert handle.topic == record.topic == 'echo'
        assert record.status == 'succeeded' and record.result == {'answer': 'first'}
        node, = record.nodes
        assert node.output == record.result and node.status == 'succeeded'
        assert record.accepted_at <= record.started_at <= node.started_at <= node.ended_at <= record.ended_at
        assert all(e.task_id == node.task_id == handle.task_id for e in events)
        assert [e.kind for e in events] == ['task.accepted', 'task.started', 'node.started', 'node.succeeded', 'task.succeeded']
        assert [e.node_run_id for e in events if e.kind.startswith('node.')] == [node.node_run_id] * 2

    asyncio.run(scenario())


def test_rejects_before_acceptance(tmp_path, single_topic):


    definition, policies, gate = single_topic
    workspace_node = replace(definition.nodes[0], agent_name='general')  # configured filesystem tools
    workspace = replace(definition, topic='workspace', nodes=(workspace_node,))

    async def scenario():
        async with open_runtime([definition, workspace], tmp_path, policies=policies) as runtime:
            gate.release.set()
            for topic, inputs, root, code in [
                ('typo', {}, None, 'UNKNOWN_TOPIC'), ('echo', None, None, 'INVALID_INPUT'),
                ('echo', {}, None, 'INVALID_INPUT'), ('echo', {'text': 3}, None, 'INVALID_INPUT'),
                ('echo', {'text': 'ok', 'extra': []}, None, 'INVALID_INPUT'),
                ('workspace', {'text': 'ignore workspace'}, None, 'INVALID_WORKSPACE'),
                ('workspace', {'text': 'ok'}, '', 'INVALID_WORKSPACE'),
                ('workspace', {'text': 'ok'}, tmp_path / 'missing', 'INVALID_WORKSPACE'),
                ('workspace', {'text': 'ok'}, tmp_path / DATABASE, 'INVALID_WORKSPACE'),
            ]:
                with pytest.raises(WorkflowError) as caught:
                    await runtime.submit(topic, inputs, workspace_root=root)
                assert caught.value.code == code
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                assert db.execute('PRAGMA journal_mode').fetchone() == ('wal',)
                for table in ('tasks', 'node_runs', 'events'):
                    assert db.execute(f'SELECT COUNT(*) FROM {table}').fetchone() == (0,)
            async with open_reader(tmp_path) as reader:
                for lookup in [runtime.get('unknown'), runtime.wait('unknown'), reader.get('unknown'),
                               reader.events('unknown', view='program')]:
                    with pytest.raises(WorkflowError, match='TASK_NOT_FOUND'):
                        await lookup
            handle = await runtime.submit('workspace', {'text': 'ok'}, workspace_root=tmp_path)
            assert (await runtime.wait(handle.task_id)).result == {'answer': 'ok'}

    asyncio.run(scenario())


def test_distinct_ids_and_scoped_exclusive_pagination(tmp_path, single_topic):
    definition, policies, gate = single_topic

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            gate.release.set()
            a, b = [await runtime.submit('echo', {'text': 'same'}) for _ in range(2)]
            assert a.task_id != b.task_id
            for handle in (a, b):
                assert (await runtime.wait(handle.task_id)).result == {'answer': 'same'}
            for n in range(101):
                await runtime.journal.emit(RunContext(a.task_id), Event('sample', {'index': n}))
            async with open_reader(tmp_path) as reader:
                async def page(**kwargs):
                    return await reader.events(a.task_id, view='program', **kwargs)
                first = await page()
                assert len(first.events) == first.next_after_seq == 100
                second = await page(after_seq=first.next_after_seq)
                all_events = first.events + second.events
                assert all_events == (await page(limit=500)).events
                assert all(e.task_id == a.task_id for e in all_events)
                assert [e.seq for e in all_events] == list(range(1, 107))
                assert (await page(after_seq=second.next_after_seq)).events == ()
                other = (await reader.events(b.task_id, view='program')).events
                assert len(other) == 5 and all(e.task_id == b.task_id for e in other)
                assert len((await page(limit=1)).events) == 1
                for invalid in (0, -1, 501, 1.5, True):
                    with pytest.raises(WorkflowError, match='INVALID_PAGE'):
                        await page(limit=invalid)

    asyncio.run(scenario())


def refuse_sqlite_commit(db):
    def authorize(action, operation, *unused):
        if action == sqlite3.SQLITE_TRANSACTION and operation == 'COMMIT':
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    try:
        db.commit()
    finally:
        db.set_authorizer(None)


def test_refused_acceptance_commit_has_no_handle_or_rows(tmp_path, single_topic, monkeypatch):
    definition, policies, gate = single_topic
    proposed = []

    def deny_commit(self, db):
        proposed.append(db.execute('SELECT task_id FROM tasks').fetchone()[0])
        assert db.execute('SELECT kind FROM events').fetchone() == ('task.accepted',)
        refuse_sqlite_commit(db)

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            monkeypatch.setattr(SQLiteStore, '_commit', deny_commit)
            with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                await runtime.submit('echo', {'text': 'not accepted'})
            assert len(proposed) == 1 and not gate.entered.is_set()
            async with open_reader(tmp_path) as reader:
                with pytest.raises(WorkflowError, match='TASK_NOT_FOUND'):
                    await reader.get(proposed[0])
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                assert db.execute('SELECT COUNT(*) FROM events').fetchone() == (0,)

    asyncio.run(scenario())


def test_refused_success_commit_readers_see_previous_state_and_events(tmp_path, single_topic, monkeypatch):
    definition, policies, gate = single_topic
    committing, inspected = threading.Event(), threading.Event()
    commit = SQLiteStore._commit

    def deny_success(self, db):
        if db.execute("SELECT 1 FROM tasks WHERE status='succeeded'").fetchone():
            assert db.execute("SELECT 1 FROM events WHERE kind='task.succeeded'").fetchone()
            committing.set()
            assert inspected.wait(10)
            refuse_sqlite_commit(db)
        commit(self, db)

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            monkeypatch.setattr(SQLiteStore, '_commit', deny_success)
            gate.release.set()
            handle = await runtime.submit('echo', {'text': 'durability'})
            try:
                assert await asyncio.to_thread(committing.wait, 5)
                async with open_reader(tmp_path) as reader:
                    before = await reader.get(handle.task_id)
                    events = await reader.events(handle.task_id, view='program')
                    assert before.status == 'running' and before.result is None
                    assert [e.kind for e in events.events] == ['task.accepted', 'task.started', 'node.started', 'node.succeeded']
            finally:
                inspected.set()
            with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                await runtime.wait(handle.task_id)
            with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            assert await reader.get(handle.task_id) == before
            assert await reader.events(handle.task_id, view='program') == events

    asyncio.run(scenario())


def test_workspace_admission_and_assembly_use_same_toml(tmp_path, single_topic):
    from examples.single_node_workflow import GatedEchoModel

    definition, policies, gate = single_topic
    config_dir = tmp_path / 'config'
    data_dir = tmp_path / 'data'
    agent_dir = config_dir / 'agents' / 'shipping'
    agent_dir.mkdir(parents=True)
    (agent_dir / 'SOUL.md').write_text('Echo the input.', encoding='utf-8')
    path = agent_dir / 'config.toml'
    tool_free = '[model]\nref = "examples.single_node_workflow:GatedEchoModel"\n[tools]\n'
    path.write_text(tool_free, encoding='utf-8')
    observed = []

    class ObservedModel(GatedEchoModel):
        def bind_tools(self, tools, **kwargs):
            observed.append([tool.name for tool in tools])
            return super().bind_tools(tools, **kwargs)

    def model_factory(name):
        # After admission, before the Agent builds: a fresh TOML read would lose the tool.
        path.write_text(tool_free, encoding='utf-8')
        return ObservedModel(gate=gate)

    policies = replace(policies, config_dir=config_dir, model_factory=model_factory)

    async def scenario():
        async with open_runtime([definition], data_dir, policies=policies) as runtime:
            gate.release.set()
            path.write_text(tool_free + 'read_file = "tools.filesystem:read_file"\n', encoding='utf-8')
            with pytest.raises(WorkflowError, match='INVALID_WORKSPACE'):
                await runtime.submit('echo', {'text': 'reject'})
            with closing(sqlite3.connect(data_dir / DATABASE)) as db:
                assert db.execute('SELECT COUNT(*) FROM tasks').fetchone() == (0,)
                assert db.execute('SELECT COUNT(*) FROM events').fetchone() == (0,)
            handle = await runtime.submit('echo', {'text': 'accepted'}, workspace_root=tmp_path)
            assert (await runtime.wait(handle.task_id)).result == {'answer': 'accepted'}
            assert observed == [['read_file']]

    asyncio.run(scenario())
