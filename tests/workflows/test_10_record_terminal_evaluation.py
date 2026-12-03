"""Exercise a committed terminal transition, its plugin and its durable receipt separately."""
import asyncio
from contextlib import closing
from dataclasses import replace
import json
import sqlite3

import pytest

from examples.terminal_evaluation import offline_policies, paused_host, paused_topic
from workflow_runtime import WorkflowError, open_reader, open_runtime
from workflow_runtime.journal import RunContext
from workflow_runtime.sqlite_store import DATABASE


async def events(reader, task_id, view='program'):
    return (await reader.events(task_id, view=view)).events


def test_committed_snapshot_only_winner_evaluates_and_wait_drains(tmp_path, single_topic):
    plain, policies, model = single_topic
    calls = []
    private = 'opaque-demo-value'
    labelled = 'labelled-demo-value'
    policies = replace(policies, sensitive_values=(private,))

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def mark(record):
            calls.append(record)
            entered.set()
            await release.wait()
            record.result['answer'] = 'detached mutation'
            return f'checked {record.task_id} {private} token={labelled}'

        marked = replace(plain, topic='marked', evaluator=mark)
        async with open_runtime([marked, plain], tmp_path, policies=policies) as runtime:
            task = await runtime.submit('marked', {'text': 'first'})
            try:
                await asyncio.wait_for(model.entered.wait(), 5)
                assert calls == [] and (await runtime.get(task.task_id)).evaluation_status == 'waiting'
                model.release.set()
                await asyncio.wait_for(entered.wait(), 5)
                wait = asyncio.create_task(runtime.wait(task.task_id))
                async with open_reader(tmp_path) as reader:
                    before = await reader.get(task.task_id)
                    assert calls == [before] and before.ended_at and before.status == 'succeeded'
                    assert before.evaluation_status == 'pending' and before.evaluation_receipt is None
                    assert before.result == before.nodes[0].output == {'answer': 'first'}
                    # A late finalizer cannot change the terminal state or run another evaluator.
                    await asyncio.wait_for(runtime._finish_task(RunContext(task.task_id), marked, 'failed',
                                                                failure={'code': 'LATE'}), 5)
                    other = await runtime.submit('echo', {'text': 'second'})
                    untouched = await runtime.wait(other.task_id)
                    assert untouched.evaluation_status == 'not_configured' and untouched.evaluation_receipt is None
                    assert not any(e.layer == 'evaluation' for e in await events(reader, other.task_id))
                    assert not wait.done() and calls == [before] and await reader.get(task.task_id) == before
            finally:
                model.release.set()
                release.set()
            after = await wait
        async with open_reader(tmp_path) as reader:
            assert await reader.get(task.task_id) == after
            assert after.evaluation_status == 'succeeded'
            assert after.evaluation_receipt == f'checked {task.task_id} [REDACTED] token=[REDACTED]'
            assert replace(after, evaluation_receipt=None, evaluation_status='pending') == before
            history = await events(reader, task.task_id)
            assert [e.kind for e in history if e.kind.startswith(('task.', 'evaluation.'))] == [
                'task.accepted', 'task.started', 'task.succeeded', 'evaluation.succeeded']
            event = history[-1]
            assert event.task_id == task.task_id and event.node_run_id is None and event.layer == 'evaluation'
            model_events = await events(reader, task.task_id, 'model')
            assert event not in model_events
            for secret in (private, labelled):
                assert secret not in repr((after, history, model_events))
            assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize('token,authorization', [
    ('"synthetic-token-value"', '"synthetic-auth-value"'),
    ('835192', '-48213.75e+4'),
], ids=['quoted', 'numeric'])
def test_multiline_json_credentials_redacted_in_durable_receipt(tmp_path, single_topic, token, authorization):
    topic, policies, gate = single_topic
    gate.release.set()

    async def evaluate(record):
        return (f'{{"token":\n {token}, "Authorization"\r\n:\r\n\t{authorization}, '
                '"marker":"ok", "count":42, "notes":[{"api_key":{"parts":["private-fragment"]}}]}')

    async def scenario():
        async with open_runtime([replace(topic, evaluator=evaluate)], tmp_path, policies=policies) as runtime:
            task = await runtime.submit('echo', {'text': 'answer'})
            completed = await runtime.wait(task.task_id)
        async with open_reader(tmp_path) as reader:
            persisted = await reader.get(task.task_id)
            assert persisted == completed and persisted.evaluation_status == 'succeeded'
            assert token.strip('"') not in persisted.evaluation_receipt
            assert authorization.strip('"') not in persisted.evaluation_receipt
            assert json.loads(persisted.evaluation_receipt) == {
                'token': '[REDACTED]', 'Authorization': '[REDACTED]', 'marker': 'ok', 'count': 42,
                'notes': [{'api_key': '[REDACTED]'}],
            }

    asyncio.run(scenario())


@pytest.mark.parametrize('form', ['fenced', 'inline', 'quoted-prose', 'string-in-json', 'escaped-fragment',
                                  'key-fragment', 'labelled-container', 'unterminated'])
def test_embedded_credential_boundary_after_host_close(tmp_path, single_topic, form):
    topic, policies, gate = single_topic
    assert policies.sensitive_values == ()
    gate.release.set()
    canary = '745932'
    document = '{"token":\n' + canary + ',"count":61,"marker":"ok"}'
    forms = {
        'fenced': 'public prefix\n```json\n' + document + '\n```\npublic suffix',
        'inline': 'public prefix: ' + document + '; public suffix',
        'quoted-prose': 'public prefix: "' + document + '"; public suffix',
        'string-in-json': json.dumps({'note': 'public prefix: ' + document + '; public suffix'}),
        'escaped-fragment': 'public prefix ' + json.dumps(document)[1:-1] + ' public suffix',
        'key-fragment': 'public prefix token":\n' + canary + ', public suffix',
        'labelled-container': 'public prefix token=\n["piece", ' + canary + '] public suffix',
        'unterminated': 'public prefix token=\n["piece", ' + canary,
    }

    async def evaluate(record):
        return forms[form]

    async def scenario():
        async with open_runtime([replace(topic, evaluator=evaluate)], tmp_path, policies=policies) as runtime:
            handle = await runtime.submit('echo', {'text': 'answer'})
            completed = await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            saved = await reader.get(handle.task_id)
            assert saved == completed and saved.status == saved.evaluation_status == 'succeeded'
            assert saved.result == {'answer': 'answer'}
            receipt = saved.evaluation_receipt
            if form == 'string-in-json':
                receipt = json.loads(receipt)['note']
            if form == 'escaped-fragment':
                receipt = json.loads('"' + receipt + '"')
            private_present = canary in receipt or 'piece' in receipt
            assert not private_present
            assert 'public prefix' in receipt and '[REDACTED]' in receipt
            if form != 'unterminated':
                assert 'public suffix' in receipt
            if form in ('fenced', 'inline', 'quoted-prose', 'string-in-json', 'escaped-fragment'):
                public, _ = json.JSONDecoder().raw_decode(receipt[receipt.index('{'):])
                assert public == {'token': '[REDACTED]', 'count': 61, 'marker': 'ok'}

    asyncio.run(scenario())


@pytest.mark.parametrize('form', ['escaped-fragment', 'standalone-string', 'quoted-fragment-in-prose'])
@pytest.mark.parametrize('container', ['array', 'object'])
def test_enclosing_receipt_encoding_precedes_value_projection(tmp_path, single_topic, form, container):
    topic, policies, gate = single_topic
    assert not policies.sensitive_values
    gate.release.set()
    canary = 869714
    value = [canary] if container == 'array' else {'fragments': [canary]}
    document = json.dumps({'token': value, 'count': 31, 'marker': 'public'})
    encoded = json.dumps(document)

    async def evaluate(record):
        if form == 'standalone-string':
            return encoded
        fragment = encoded[1:-1]
        return 'before ' + (json.dumps(fragment) if form == 'quoted-fragment-in-prose' else fragment) + ' after'

    async def scenario():
        async with open_runtime([replace(topic, evaluator=evaluate)], tmp_path, policies=policies) as runtime:
            handle = await runtime.submit('echo', {'text': 'answer'})
            completed = await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            saved = await reader.get(handle.task_id)
            assert saved == completed and saved.status == saved.evaluation_status == 'succeeded'
            receipt = saved.evaluation_receipt
            canary_present = str(canary) in receipt
            assert not canary_present
            if form != 'standalone-string':
                assert receipt.startswith('before ') and receipt.endswith(' after')
                fragment = receipt[len('before '):-len(' after')]
                if form == 'quoted-fragment-in-prose':
                    fragment = json.loads(fragment)
                receipt = '"' + fragment + '"'
            assert json.loads(json.loads(receipt)) == {'token': '[REDACTED]', 'count': 31, 'marker': 'public'}

    asyncio.run(scenario())


def test_public_artifact_sibling_preserved_in_durable_receipt(tmp_path, single_topic):
    topic, policies, gate = single_topic
    assert not policies.sensitive_values
    gate.release.set()
    artifact = r'\\public-host\public-share\output.json'
    canary = 'private-test-fragment'

    async def evaluate(record):
        return json.dumps({'token': [canary], 'artifact': artifact, 'indexed': artifact + ' [1, 2]',
                           'literal_escape': artifact + r'\u0061',
                           'ambiguous': artifact + r' {\"token\":[' + canary,
                           'labelled': r'\\public-host\token=' + canary,
                           'mixed': r'\\public-host\token=' + canary + ' ' + json.dumps('{"token":[8]}')[1:-1],
                           'encoded': json.dumps('token\n:\n["' + canary + '"]')[1:-1],
                           'duplicate': '{"x":{"token":"' + canary + '"},"x":31}'})

    async def scenario():
        async with open_runtime([replace(topic, evaluator=evaluate)], tmp_path, policies=policies) as runtime:
            handle = await runtime.submit('echo', {'text': 'answer'})
            completed = await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            saved = await reader.get(handle.task_id)
            assert saved == completed and saved.status == saved.evaluation_status == 'succeeded'
            fields = json.loads(saved.evaluation_receipt)
            assert fields['token'] == '[REDACTED]' and canary not in saved.evaluation_receipt
            assert fields['artifact'] == artifact
            assert fields['indexed'] == artifact + ' [1, 2]'
            assert fields['literal_escape'] == artifact + r'\u0061'
            assert all('[REDACTED]' in fields[key] for key in ('ambiguous', 'labelled', 'mixed', 'encoded'))
            assert json.loads(fields['duplicate']) == {'x': 31}

    asyncio.run(scenario())


@pytest.mark.parametrize('mode', ['throw', 'invalid_receipt'])
def test_plugin_errors_preserve_execution_and_do_not_log_private_details(tmp_path, single_topic, mode):
    plain, policies, gate = single_topic
    gate.release.set()
    secret = 'private-example-never-emit'
    calls, agent_starts = [], []

    def create_model(name):
        agent_starts.append(name)
        return policies.model_factory(name)

    async def broken(record):
        calls.append(record)
        if mode == 'throw':
            raise ValueError(secret)
        return {'private': secret}  # Not a public text receipt; must not stringify it.

    async def scenario():
        async with open_runtime([replace(plain, evaluator=broken)], tmp_path,
                                policies=replace(policies, model_factory=create_model)) as runtime:
            task = await runtime.submit('echo', {'text': 'keep'})
            after = await runtime.wait(task.task_id)
            assert len(calls) == len(agent_starts) == 1
            before, = calls
            assert before.status == 'succeeded' and before.result == before.nodes[0].output == {'answer': 'keep'}
            assert before == replace(after, evaluation_status='pending')
            assert after.evaluation_status == 'error' and after.evaluation_receipt is None and after.failure is None
            history = await events(runtime, task.task_id)
            assert [e.kind for e in history].count('node.started') == 1
            error = history[-1]
            assert error.kind == 'evaluation.error' and error.payload == {'code': 'EVALUATION_FAILED'}
            assert error.layer == 'evaluation' and not error.model and error.node_run_id is None
            assert secret not in repr((after, history, await events(runtime, task.task_id, 'model')))

    asyncio.run(scenario())


def test_evaluates_failed_execution_with_committed_earlier_artifacts(tmp_path, single_topic):
    topic, policies, gate = single_topic
    gate.release.set()
    snapshots = []

    async def mark(record):
        snapshots.append(record)
        return 'checked failure'

    def fail_final_output(outputs):
        raise ValueError('no final result')

    async def scenario():
        async with open_runtime([replace(topic, evaluator=mark, final_output=fail_final_output)], tmp_path,
                                policies=policies) as runtime:
            task = await runtime.submit('echo', {'text': 'kept output'})
            after = await runtime.wait(task.task_id)
            assert snapshots == [replace(after, evaluation_status='pending', evaluation_receipt=None)]
            assert after.status == 'failed' and after.failure == {'code': 'WORKFLOW_FAILED'}
            assert after.nodes[0].output == {'answer': 'kept output'} and after.result is None
            assert after.evaluation_status == 'succeeded' and after.evaluation_receipt == 'checked failure'

    asyncio.run(scenario())


@pytest.mark.parametrize('refused,expected_calls', [('task.succeeded', 0), ('evaluation.succeeded', 1)])
def test_uncommitted_transition_does_not_confirm_execution_or_receipt(tmp_path, single_topic, refused, expected_calls):
    plain, policies, gate = single_topic
    gate.release.set()
    calls = []

    async def mark(record):
        calls.append(record.task_id)
        return 'public marker'

    async def scenario():
        topic = replace(plain, evaluator=mark)
        async with open_runtime([topic], tmp_path, policies=policies) as runtime:
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                db.execute(f"""CREATE TRIGGER refuse_event BEFORE INSERT ON events WHEN NEW.kind='{refused}'
                           BEGIN SELECT RAISE(ABORT,'refused'); END""")
                task = await runtime.submit('echo', {'text': 'check commit'})
                with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                    await runtime.wait(task.task_id)
                db.execute('DROP TRIGGER refuse_event')
            before = await runtime.get(task.task_id)
            assert before.status == ('running' if expected_calls == 0 else 'succeeded')
            assert before.evaluation_status == ('waiting' if expected_calls == 0 else 'pending')
            assert before.evaluation_receipt is None
            assert refused not in [e.kind for e in await events(runtime, task.task_id)]
        async with open_runtime([topic], tmp_path, policies=policies) as successor:
            after = await successor.wait(task.task_id)
            assert after.evaluation_status == 'interrupted' and after.evaluation_receipt is None
            assert after.status == ('interrupted' if expected_calls == 0 else 'succeeded')
            assert calls == [task.task_id] * expected_calls

    asyncio.run(scenario())


def test_crash_inside_plugin_then_takeover_does_not_replay(tmp_path):
    async def scenario(owner, task_id):
        def host():
            return open_runtime([paused_topic(tmp_path)], tmp_path, policies=offline_policies())

        async with open_reader(tmp_path) as reader:
            before = await reader.get(task_id)
            history = await events(reader, task_id)
            assert before.status == 'succeeded' and before.result == {'answer': 'keep this answer'}
            assert before.evaluation_status == 'pending' and before.evaluation_receipt is None
            with pytest.raises(WorkflowError, match='STORE_IN_USE'):
                async with host():
                    pytest.fail('second host acquired a live writer lock')
            owner.kill()
            owner.join(10)
            assert owner.exitcode not in (None, 0)
            assert await reader.get(task_id) == before
            for _ in range(2):
                async with host() as successor:
                    after = await successor.wait(task_id)
                    assert after == replace(before, evaluation_status='interrupted')
                    updated = await events(reader, task_id)
                    assert updated[:-1] == history and updated[-1].kind == 'evaluation.interrupted'
                    assert updated[-1].layer == 'evaluation' and updated[-1].node_run_id is None
                assert (tmp_path / 'evaluation-calls').read_text().splitlines() == [task_id]

    with paused_host(tmp_path) as (owner, task_id):
        asyncio.run(scenario(owner, task_id))
