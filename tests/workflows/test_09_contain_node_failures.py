"""Use the client, filesystem side effect and independent SQLite reader as distinct witnesses."""
import asyncio
from collections import Counter
from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from examples.contain_node_failures import run_cases
from workflow_runtime import WorkflowError, open_reader, open_runtime
from workflow_runtime.sqlite_store import DATABASE


def test_tool_correction_fatal_node_and_late_sibling_are_session_local(tmp_path):
    async def scenario():
        single, failed, peer, gates = await run_cases(tmp_path)
        assert single.status == 'succeeded' and single.result == {'answer': 'Wrote note.txt (6 bytes)'}
        assert (failed.status, failed.result) == ('failed', None)
        assert peer.status == 'succeeded' and peer.result == {'answer': 'T2:save/T2:check'}
        assert Counter(gates.calls) == {('single', 'save'): 3, ('T1', 'save'): 3, ('T1', 'check'): 1,
                                        ('T2', 'save'): 1, ('T2', 'check'): 1, ('T2', 'join'): 1}
        async with open_reader(tmp_path / 'data') as reader:
            for session, record in [('single', single), ('T1', failed)]:
                assert await reader.get(record.task_id) == record
                events = (await reader.events(record.task_id, view='program')).events
                original, = [e for e in events if e.kind == 'tool.error']
                corrected, = [e for e in events if e.kind == 'tool.result']
                feedback = [seen for seen in gates.feedback if seen[0] == session]
                assert original.payload['error_type'] == 'ValueError' and original.call_ref == session + '-invalid'
                assert corrected.call_ref == session + '-corrected'
                assert [(ref, status) for _, ref, status, _ in feedback] == [(original.call_ref, 'error'),
                                                                              (corrected.call_ref, 'success')]
                assert original.payload['detail'] in feedback[0][3]
                assert 'Correct the input' in feedback[0][3] and 'Wrote note.txt' in feedback[1][3]
                assert (tmp_path / session / 'note.txt').read_text(encoding='utf-8') == session

            nodes = {n.node_key: n for n in failed.nodes}
            assert nodes.keys() == {'save', 'check'} and nodes['save'].status == 'failed'
            assert failed.failure == {'code': 'NODE_FAILED', 'node_key': 'save', 'node_run_id': nodes['save'].node_run_id,
                                      'stage': 'agent', 'reason': 'RuntimeError'}
            events = (await reader.events(failed.task_id, view='program')).events
            terminal, = [e for e in events if e.kind in ('task.failed', 'task.succeeded', 'task.interrupted')]
            assert terminal.kind == 'task.failed' and terminal.payload == failed.failure
            late, = [e for e in events if e.kind == 'work.finished' and e.node_run_id == nodes['check'].node_run_id]
            assert late.seq > terminal.seq and late.payload['status'] == 'succeeded'
            assert 'demo-only-value' not in repr((failed, events))
            peer_events = (await reader.events(peer.task_id, view='program')).events
            assert await reader.get(peer.task_id) == peer and all(e.task_id == peer.task_id for e in peer_events)
            assert failed.task_id != peer.task_id and failed.topic == peer.topic
            assert not any(marker in repr((peer, peer_events)) for marker in ('T1-invalid', 'T1-corrected', 'demo-only-value'))
            assert not any(e.kind.endswith(('.error', '.failed')) for e in peer_events)

    asyncio.run(scenario())


@pytest.mark.parametrize('stage', ['input', 'output'])
def test_adapter_failure_reports_actual_stage_without_plugin_exception_data(tmp_path, single_topic, stage):
    definition, policies, model = single_topic
    model.release.set()
    private = 'private-adapter-detail'
    plugin_error = type(private, (Exception,), {})

    def broken(_):
        raise plugin_error(private)

    spec, = definition.nodes
    definition = replace(definition, nodes=(replace(spec, **{stage + '_adapter': broken}),))

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            handle = await runtime.submit(definition.topic, {'text': 'check adapter'})
            record = await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            assert await reader.get(handle.task_id) == record
            events = (await reader.events(handle.task_id, view='program')).events
        node, = record.nodes
        failure, = [e for e in events if e.kind == 'task.failed']
        assert record.status == node.status == 'failed' and record.result is node.output is None
        assert model.entered.is_set() == (stage == 'output')
        assert record.failure == failure.payload == {'code': 'NODE_FAILED', 'stage': stage, 'reason': 'UnhandledException',
                                                    'node_run_id': node.node_run_id, 'node_key': node.node_key}
        assert private not in repr((record, events))

    asyncio.run(scenario())


def test_refused_task_failure_event_rolls_back_terminal_state_without_reexecution(tmp_path, single_topic):
    definition, policies, model = single_topic
    model.release.set()
    calls = []

    def broken(_):
        calls.append('extract')
        raise ValueError('unpublished detail')

    spec, = definition.nodes
    definition = replace(definition, nodes=(replace(spec, output_adapter=broken),))

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                db.execute("""CREATE TRIGGER refuse_failure BEFORE INSERT ON events WHEN NEW.kind='task.failed'
                              BEGIN SELECT RAISE(ABORT,'refused'); END""")
            handle = await runtime.submit(definition.topic, {'text': 'only once'})
            with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            record = await reader.get(handle.task_id)
            events = (await reader.events(handle.task_id, view='program')).events
        node, = record.nodes
        assert calls == ['extract'] and node.status == 'failed'
        assert record.status == 'running' and record.ended_at is record.failure is record.result is None
        assert [e.kind for e in events if e.kind.startswith('task.')] == ['task.accepted', 'task.started']

    asyncio.run(scenario())
