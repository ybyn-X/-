"""Observe admission before pool submission; do not estimate ordering from elapsed time."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import ContextVar
import sqlite3
import threading

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda, RunnableParallel
from langchain_core.tools import tool

from examples.io_overload import ScriptedModel, demo_case
from examples.single_node_workflow import echo_definition
from workflow_runtime import RuntimeLimits, RuntimePolicies, open_reader, open_runtime
from workflow_runtime import dispatch
from workflow_runtime.agent_binding import invoke_agent, load_node_definitions
from workflow_runtime.contracts import StoreUnavailable
from workflow_runtime.dispatch import IODispatch, ResourceBusy
from workflow_runtime.host import open_host_store
from workflow_runtime.journal import Event, Journal, RunContext
from workflow_runtime.lifecycle import Lifecycle
from workflow_runtime.sqlite_store import SQLiteStore


@pytest.mark.parametrize(('stage', 'mode'), [('model', 'async'), ('tool', 'thread')])
def test_three_sessions_rejected_before_submission_on_original_task(tmp_path, monkeypatch, stage, mode):
    submissions, at_rejection = [], []
    class ObservedPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            submissions.append(True)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(dispatch, 'ThreadPoolExecutor', ObservedPool)
    emit = Journal.emit
    async def observe(self, ctx, event, *args, **kwargs):
        if event.kind == 'work.rejected':
            at_rejection.append(len(submissions))
        return await emit(self, ctx, event, *args, **kwargs)
    monkeypatch.setattr(Journal, 'emit', observe)

    async def scenario():
        data, handles, gate = await demo_case(tmp_path, stage)
        assert at_rejection == [1 if stage == 'tool' else 0]
        assert len(submissions) == (2 if stage == 'tool' else 0)
        assert sorted(gate.feedback) == ([('A', 'A', 'success'), ('B', 'B', 'success')] if stage == 'tool' else [])
        assert all(name.startswith('workflow-io') for name in gate.threads)
        async with open_reader(data) as reader:
            for label in 'ABC':
                task_id = handles[label].task_id
                record = await reader.get(task_id)
                node, = record.nodes
                program = (await reader.events(task_id, view='program')).events
                model = (await reader.events(task_id, view='model')).events
                work = [e for e in program if e.layer == 'dispatch' and e.payload['stage'] == stage]
                assert all(e.node_run_id == node.node_run_id and e.task_id == task_id and e.work_id for e in work)
                assert len({e.work_id for e in work}) == 1
                assert all(e.payload['resource'] == 'io' and e.payload['mode'] == mode for e in work)
                assert all(e.call_ref == ('call-1' if stage == 'tool' else None) for e in work)
                if label == 'C':
                    denied, = work
                    assert denied.kind == 'work.rejected'
                    assert record.failure == {**denied.payload, 'work_id': denied.work_id,
                                              'node_run_id': node.node_run_id, 'node_key': node.node_key}
                    assert denied.payload == {'stage': stage, 'resource': 'io', 'mode': mode, 'reason': 'queue_full',
                                              'code': 'RESOURCE_BUSY', 'active_limit': 1, 'queue_limit': 1}
                    assert not any(e.kind == 'model.feedback' or e.layer == 'dispatch' for e in model)
                else:
                    assert [e.kind for e in work] == (['work.queued'] if label == 'B' else []) + ['work.admitted', 'work.finished']
                    times = work[-1].payload
                    assert (times['queue_ns'] > 0) == (label == 'B')
                    assert times['dispatch_ns'] >= times['execution_ns'] > 0
    asyncio.run(scenario())


class EventProbe:
    def __init__(self):
        self.events = asyncio.Queue()

    async def emit(self, context, event):
        self.events.put_nowait((context.task_id, event))

    async def next(self, task, kind):
        found, event = await asyncio.wait_for(self.events.get(), 5)
        assert (found, event.kind) == (task, kind)
        return event.payload


def test_fifo_handoffs_exclude_controlled_queue_delay_from_execution(monkeypatch):
    now = 0
    monkeypatch.setattr(dispatch, 'perf_counter_ns', lambda: now)
    async def scenario():
        nonlocal now
        probe = EventProbe()
        io = IODispatch(RuntimeLimits(1, 2), probe)
        order = []
        entered, release = {x: asyncio.Event() for x in 'ABC'}, {x: asyncio.Event() for x in 'ABC'}
        def start(label):
            async def work():
                order.append(label)
                entered[label].set()
                await release[label].wait()
            return asyncio.create_task(io.run(RunContext(label), 'model', work, blocking=False))
        a = start('A')
        await entered['A'].wait()
        await probe.next('A', 'work.admitted')
        now = 10
        b = start('B')
        await probe.next('B', 'work.queued')
        now = 20
        c = start('C')
        await probe.next('C', 'work.queued')
        now = 100
        release['A'].set()
        await entered['B'].wait()
        a_times = await probe.next('A', 'work.finished')
        await probe.next('B', 'work.admitted')
        now = 110
        release['B'].set()
        await entered['C'].wait()
        b_times = await probe.next('B', 'work.finished')
        await probe.next('C', 'work.admitted')
        now = 150
        release['C'].set()
        await asyncio.gather(a, b, c)
        assert order == list('ABC')
        c_times = await probe.next('C', 'work.finished')
        for times, queue, run in [(a_times, 0, 100), (b_times, 90, 10), (c_times, 90, 40)]:
            assert (times['queue_ns'], times['dispatch_ns'], times['execution_ns']) == (queue, run, run)
        await io.close()
    asyncio.run(asyncio.wait_for(scenario(), 10))


def test_cancel_waiter_recovers_queue_but_cancel_started_thread_does_not_recover_active_slot():
    async def scenario():
        probe = EventProbe()
        io = IODispatch(RuntimeLimits(1, 1), probe)
        entered, release = threading.Event(), threading.Event()
        arrivals = []
        def block():
            arrivals.append('A')
            entered.set()
            assert release.wait(10)
            arrivals.append('A-end')

        def start(label, op):
            return asyncio.create_task(io.run(RunContext(label), 'tool', op, blocking=True))
        try:
            a = start('A', block)
            assert await asyncio.to_thread(entered.wait, 5)
            await probe.next('A', 'work.admitted')
            b = start('B', lambda: arrivals.append('B'))
            await probe.next('B', 'work.queued')
            b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await b
            c = start('C', lambda: arrivals.append('C'))
            await probe.next('C', 'work.queued')
            a.cancel()
            with pytest.raises(asyncio.CancelledError):
                await a
            with pytest.raises(ResourceBusy):
                await start('D', lambda: arrivals.append('D'))
            await probe.next('D', 'work.rejected')
            assert arrivals == ['A']
            release.set()
            await c
            assert arrivals == ['A', 'A-end', 'C']
        finally:
            release.set()
            await io.close()
    asyncio.run(asyncio.wait_for(scenario(), 15))


# Use an async tool rather than LangChain's implicit thread fallback. Hold it
# across a new sync-only model request to prove both adapters use the same slot.
native_read_gates = ContextVar('native_read_gates')


@tool
async def native_read(label: str) -> str:
    """Read using the host event loop."""
    entered, release = native_read_gates.get()
    entered.set()
    await asyncio.wait_for(release.wait(), 10)
    return label


class SyncClient(BaseChatModel):
    @property
    def _llm_type(self):
        return 'sync-io-probe'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        assert threading.current_thread().name.startswith('workflow-io')
        if messages[-1].type == 'tool':
            reply = AIMessage(content=messages[-1].content)
        else:
            assert messages[-1].content == 'A', 'rejected model reached its client'
            reply = AIMessage(content='', tool_calls=[{'name': 'native_read', 'id': 'one', 'args': {'label': 'A'}}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_zero_wait_native_tool_blocks_thread_model_and_releases_for_next_turn(tmp_path):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        native_read_gates.set((entered, release))
        agent = tmp_path / 'agents' / 'shipping'
        agent.mkdir(parents=True)
        (agent / 'config.toml').write_text(f'[model]\nref="{__name__}:SyncClient"\n[tools]\nnative_read="{__name__}:native_read"')
        (agent / 'SOUL.md').write_text('Use the tool.')
        policies = RuntimePolicies(config_dir=tmp_path, model_factory=lambda _: SyncClient())
        async with open_runtime([echo_definition()], tmp_path / 'data', RuntimeLimits(1, 0), policies) as rt:
            a = await rt.submit('echo', {'text': 'A'})
            try:
                await asyncio.wait_for(entered.wait(), 5)
                b = await rt.submit('echo', {'text': 'B'})
                denied = await asyncio.wait_for(rt.wait(b.task_id), 5)
                assert denied.failure['code'] == 'RESOURCE_BUSY' and denied.failure['queue_limit'] == 0
                assert denied.failure['mode'] == 'thread' and denied.failure['stage'] == 'model'
            finally:
                release.set()
            assert (await rt.wait(a.task_id)).result == {'answer': 'A'}
            events = (await rt.events(a.task_id, view='program')).events
            assert [(e.payload['stage'], e.payload['mode']) for e in events if e.kind == 'work.finished'] == [
                ('model', 'thread'), ('tool', 'async'), ('model', 'thread')]
            feedback, = [e for e in events if e.kind == 'model.feedback']
            assert feedback.call_ref == 'one' and feedback.payload['text'] == 'A'
    asyncio.run(scenario())


@pytest.mark.parametrize(('active', 'queue'), [(0, 1), (True, 1), (1, -1), (1, False), (1.5, 2)])
def test_runtime_limits_require_integer_capacities(active, queue):
    with pytest.raises(ValueError):
        RuntimeLimits(active, queue)


def test_thread_entry_excludes_executor_handoff_and_failure_returns_slot(monkeypatch):
    now = 0
    class MeteredPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            nonlocal now
            now += 13  # Substitute a deterministic handoff cost before worker entry.
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(dispatch, 'ThreadPoolExecutor', MeteredPool)
    monkeypatch.setattr(dispatch, 'perf_counter_ns', lambda: now)
    def broken():
        nonlocal now
        now += 21
        raise OSError('offline')

    async def scenario():
        probe = EventProbe()
        io = IODispatch(RuntimeLimits(1, 0), probe)
        try:
            with pytest.raises(OSError, match='offline'):
                await io.run(RunContext('A'), 'tool', broken, blocking=True)
            await probe.next('A', 'work.admitted')
            times = await probe.next('A', 'work.finished')
            assert times['status'] == 'failed'
            assert (times['queue_ns'], times['dispatch_ns'], times['execution_ns']) == (0, 34, 21)
            assert await io.run(RunContext('B'), 'tool', lambda: 'ok', blocking=True) == 'ok'
        finally:
            await io.close()
    asyncio.run(scenario())


@pytest.mark.parametrize(('stage', 'model_retries'), [('model', 0), ('model', 1), ('tool', 0)])
def test_retry_middleware_cannot_convert_admission_denial(tmp_path, stage, model_retries):
    (tmp_path / 'defaults.toml').write_text(
        '[[middleware]]\nref="langchain.agents.middleware:ModelRetryMiddleware"\n'
        f'max_retries={model_retries}\ninitial_delay=0\n'
        '[[middleware]]\nref="langchain.agents.middleware:ToolRetryMiddleware"\nmax_retries=1\ninitial_delay=0\n',
        encoding='utf-8')

    async def scenario():
        data, handles, gate = await demo_case(tmp_path, stage)
        async with open_reader(data) as reader:
            task_id = handles['C'].task_id
            denied = await reader.get(task_id)
            assert denied.status == 'failed' and denied.result is None and denied.nodes[0].output is None
            assert denied.failure['code'] == 'RESOURCE_BUSY' and denied.failure['stage'] == stage
            events = (await reader.events(task_id, view='program')).events
            rejection, = [e for e in events if e.kind == 'work.rejected']
            assert rejection.work_id == denied.failure['work_id']
            assert not any(e.kind == 'model.feedback' for e in events)
            assert not any(label == 'C' for label, _, _ in gate.feedback)
    asyncio.run(scenario())


@pytest.mark.parametrize('binding', ['lambda', 'default_ainvoke', 'sequence'])
def test_cancel_sync_runnable_binding_keeps_slot_until_worker_returns(binding):
    entered, release = threading.Event(), threading.Event()
    entries = []

    class GatedBinding(SyncClient):
        def bind_tools(self, tools, **kwargs):
            invoke_model = self.invoke

            class SyncRunnable(Runnable):
                def invoke(self, input, config=None, **kwargs):
                    return invoke_model(input, config, **kwargs)

            if binding == 'sequence':
                client = RunnableLambda(lambda messages: messages) | RunnableLambda(invoke_model)
            elif binding == 'lambda':
                client = RunnableLambda(invoke_model)
            else:
                client = SyncRunnable()
            return client.with_config(tags=['bound-client'])

        def _generate(self, messages, **kwargs):
            label = messages[-1].content
            entries.append((label, threading.current_thread().name))
            if label == 'A':
                entered.set()
                assert release.wait(10)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=label))])

    async def scenario():
        probe = EventProbe()
        io = IODispatch(RuntimeLimits(1, 0), probe)
        policies = RuntimePolicies(model_factory=lambda _: GatedBinding())
        agent = load_node_definitions(echo_definition(), policies)['reply']

        def call(label):
            return invoke_agent(agent, {'messages': [('user', label)]}, RunContext(label), probe, policies, None, io)

        a = asyncio.create_task(call('A'))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if binding == 'sequence':
                identity = await probe.next('A', 'work.admitted')
                assert identity['mode'] == 'thread' and identity['client_step'] == [0]
                assert (await probe.next('A', 'work.finished'))['status'] == 'succeeded'
            admitted = await probe.next('A', 'work.admitted')
            a.cancel()
            with pytest.raises(asyncio.CancelledError):
                await a
            with pytest.raises(ResourceBusy):
                await call('B')
            await probe.next('B', 'work.rejected')
            assert admitted['mode'] == 'thread' and len(entries) == 1
            release.set()
            assert (await probe.next('A', 'work.finished'))['status'] == 'succeeded'
            assert (await call('C'))['messages'][-1].content == 'C'
            assert [label for label, _ in entries] == ['A', 'C']
            assert all(name.startswith('workflow-io') for _, name in entries)
        finally:
            release.set()
            await io.close()
    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_sequence_with_native_async_model_keeps_host_loop(tmp_path, monkeypatch):
    def bind_tools(self, tools, **kwargs):
        return RunnableLambda(lambda messages: messages) | self

    # ScriptedModel checks the loop at _agenerate entry and refuses sync calls.
    monkeypatch.setattr(ScriptedModel, 'bind_tools', bind_tools)

    async def scenario():
        data, handles, _ = await demo_case(tmp_path, 'model')
        async with open_reader(data) as reader:
            for label in 'AB':
                events = (await reader.events(handles[label].task_id, view='program')).events
                steps = [e.payload for e in events if e.kind == 'work.finished']
                assert [(s['client_step'], s['mode'], s['status']) for s in steps] == [
                    ([0], 'thread', 'succeeded'), ([1], 'async', 'succeeded')]
    asyncio.run(scenario())


@pytest.mark.parametrize('binding', ['model', 'sync_lambda', 'nested', 'map'])
def test_mixed_client_cancellation_tracks_real_worker(binding, monkeypatch):
    async def scenario():
        host_loop = asyncio.get_running_loop()
        entered, release, returned = threading.Event(), threading.Event(), threading.Event()
        finished = asyncio.Event()
        model_calls, loop_calls, model_starts, records = [], [], [], []
        postprocessed = []
        now = 0
        monkeypatch.setattr(dispatch, 'perf_counter_ns', lambda: now)

        class Trace(BaseCallbackHandler):
            def on_chat_model_start(self, serialized, messages, *, parent_run_id, tags, **kwargs):
                assert parent_run_id is not None and 'bound-client' in tags
                model_starts.append(messages[0][-1].content)

        class JournalProbe:
            async def emit(self, ctx, event):
                records.append((ctx.task_id, event))
                if ctx.task_id == 'A' and event.kind == 'work.finished' and release.is_set():
                    finished.set()

        class MixedClient(SyncClient):
            def bind_tools(self, tools, **kwargs):
                async def identity(value, config: RunnableConfig):
                    nonlocal now
                    now += 7  # Measured adapter time must not be attributed to the model worker.
                    assert asyncio.get_running_loop() is host_loop
                    assert config['metadata']['fixture'] == 'mixed'
                    loop_calls.append(value[-1].content)
                    return value

                model = RunnableLambda(self.invoke) if binding == 'sync_lambda' else self
                model = model.bind(stop=['stop'])
                client = RunnableLambda(identity) | model
                if binding == 'nested':
                    async def finish(message):
                        assert asyncio.get_running_loop() is host_loop
                        postprocessed.append(message.content)
                        return message
                    client = RunnableLambda(identity) | client.with_config(tags=['inner']) | RunnableLambda(finish)
                if binding == 'map':
                    client = RunnableParallel(reply=client) | RunnableLambda(lambda value: value['reply'])
                return client.with_config(tags=['bound-client'], callbacks=[Trace()], metadata={'fixture': 'mixed'})

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                assert stop == ['stop']
                label = messages[-1].content
                model_calls.append((label, threading.current_thread().name))
                if label == 'A':
                    entered.set()
                    assert release.wait(10)
                    returned.set()
                elif label == 'C':
                    assert returned.is_set()
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=label))])

        journal = JournalProbe()
        io = IODispatch(RuntimeLimits(1, 0), journal)
        policies = RuntimePolicies(model_factory=lambda _: MixedClient())
        agent = load_node_definitions(echo_definition(), policies)['reply']

        def call(label):
            return invoke_agent(agent, {'messages': [('user', label)]}, RunContext(label), journal, policies, None, io)

        a = asyncio.create_task(call('A'))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            worker_start = now
            now = worker_start + 10
            a.cancel()
            with pytest.raises(asyncio.CancelledError):
                await a
            with pytest.raises(ResourceBusy):
                await call('B')
            rejection, = [e for task, e in records if task == 'B']
            assert rejection.kind == 'work.rejected' and rejection.payload['code'] == 'RESOURCE_BUSY'
            assert [label for label, _ in model_calls] == model_starts == ['A']
            assert loop_calls[0] == 'A' and not returned.is_set()
            prep = [e.payload for task, e in records if task == 'A' and e.kind == 'work.finished']
            assert [(step['mode'], step['execution_ns']) for step in prep] == [
                ('async', 7)] * (2 if binding == 'nested' else 1)
            admitted = [e for task, e in records if task == 'A' and e.kind == 'work.admitted'][-1]
            paths = {'model': [1], 'sync_lambda': [1], 'nested': [1, 1], 'map': [0, 0, 1]}
            assert admitted.payload['client_step'] == paths[binding] and admitted.payload['mode'] == 'thread'
            assert not any(e.kind == 'work.finished' and e.work_id == admitted.work_id for _, e in records)
            now = worker_start + 90  # Worker remained inside the gate for 80 ticks *after* cancellation.
            release.set()
            await asyncio.wait_for(finished.wait(), 5)
            result, = [e for _, e in records if e.kind == 'work.finished' and e.work_id == admitted.work_id]
            assert (result.payload['status'], result.payload['mode'], result.payload['execution_ns']) == (
                'succeeded', 'thread', 90)
            assert (await call('C'))['messages'][-1].content == 'C'
            assert model_starts == ['A', 'C'] and loop_calls[-1] == 'C'
            assert postprocessed == (['C'] if binding == 'nested' else [])
            assert all(name.startswith('workflow-io') for _, name in model_calls)
        finally:
            release.set()
            await io.close()
    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize('case', ['attached', 'detached', 'cached-after-generation', 'cached-in-lambda'])
@pytest.mark.parametrize('mode', ['async', 'thread'])
def test_delayed_bound_generation_records_only_real_model_delivery(tmp_path, monkeypatch, case, mode):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        calls, inputs, acquisitions = [], [], []

        class ProviderLimiter(BaseRateLimiter):
            def acquire(self, *, blocking=True):
                acquisitions.append(('thread', blocking))
                return True

            async def aacquire(self, *, blocking=True):
                acquisitions.append(('async', blocking))
                return True

        class PlanClient(SyncClient):
            def bind_tools(self, tools, **kwargs):
                async def prefix(messages):
                    messages = [*messages, ToolMessage(content='offline rate', tool_call_id='fee')]
                    inputs.append(messages)
                    entered.set()
                    await release.wait()
                    return messages

                branch = RunnableLambda(prefix) | self
                if case == 'cached-after-generation':
                    async def same_input(_):
                        return inputs[0]
                    return branch | RunnableLambda(same_input) | self
                if case == 'cached-in-lambda':
                    def twice(messages, config: RunnableConfig):
                        self.invoke(messages, config)
                        return self.invoke(messages, config)

                    async def atwice(messages, config: RunnableConfig):
                        await self.ainvoke(messages, config)
                        return await self.ainvoke(messages, config)

                    return RunnableLambda(prefix) | RunnableLambda(twice if mode == 'thread' else atwice)
                if case == 'detached':
                    return RunnableParallel(survivor=branch, denied=self.bind(label='denied'))
                return branch

            def _generate(self, messages, label='model', **kwargs):
                calls.append((label, messages[-1].content))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content='Plan: check rate'))])

        class NativePlanClient(PlanClient):
            async def _agenerate(self, messages, **kwargs):
                return self._generate(messages, **kwargs)

        cache = InMemoryCache() if case.startswith('cached') else False
        limiter = ProviderLimiter()
        client = (NativePlanClient if mode == 'async' else PlanClient)(cache=cache, rate_limiter=limiter)
        policies = RuntimePolicies(model_factory=lambda _: client)
        async with open_runtime([echo_definition()], tmp_path, RuntimeLimits(1, 0), policies) as rt:
            run = rt.io.run

            async def ordered_run(*args, **kwargs):
                if case == 'detached' and kwargs.get('client_step') == (1,):
                    await entered.wait()
                return await run(*args, **kwargs)

            monkeypatch.setattr(rt.io, 'run', ordered_run)
            handle = await rt.submit('echo', {'text': 'same question'})
            try:
                await asyncio.wait_for(entered.wait(), 5)
                if case == 'detached':
                    record = await asyncio.wait_for(rt.wait(handle.task_id), 5)
                    assert record.failure['code'] == 'RESOURCE_BUSY' and not calls
            finally:
                release.set()
            if case != 'detached':
                record = await rt.wait(handle.task_id)
                assert record.status == 'succeeded'
        async with open_reader(tmp_path) as reader:
            assert calls == [('model', 'offline rate')] and acquisitions == [(mode, True)]
            assert client.rate_limiter is limiter and await reader.get(handle.task_id) == record
            work = (await reader.events(handle.task_id, view='program')).events
            admitted = [e.work_id for e in work if e.kind == 'work.admitted']
            completed = [e.work_id for e in work if e.kind == 'work.finished' and e.payload['status'] == 'succeeded']
            assert admitted == completed and len(completed) == (4 if case == 'cached-after-generation' else 2)
            rejected = [e.work_id for e in work if e.kind == 'work.rejected']
            assert rejected == ([record.failure['work_id']] if case == 'detached' else [])
            model = (await reader.events(handle.task_id, view='model')).events
            assert [(e.round_id, e.kind, e.call_ref, e.payload) for e in model] == [
                (1, 'model.feedback', 'fee', {'phase': 'input', 'text': 'offline rate'}),
                (1, 'model.plan', None, {'phase': 'output', 'summary': 'check rate'})]
    asyncio.run(asyncio.wait_for(scenario(), 15))


def refuse_sqlite_commit(db):
    def authorize(action, op, *_):
        if (action, op) == (sqlite3.SQLITE_TRANSACTION, 'COMMIT'):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    try:
        db.commit()
    finally:
        db.set_authorizer(None)


@pytest.mark.parametrize('refuse_last', [False, True], ids=['committed', 'detached-rollback'])
def test_normal_close_drains_surviving_parallel_branch_and_last_journal_write(tmp_path, monkeypatch, refuse_last):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        writing, allow_commit = asyncio.Event(), asyncio.Event()
        closing, dispatch_closed = asyncio.Event(), asyncio.Event()
        calls, settlement, refused = [], [], []
        record = None

        if refuse_last:
            original_commit = SQLiteStore._commit

            def deny_last_commit(store, db):
                row = db.execute("SELECT work_id FROM events WHERE kind='work.finished' "
                                 "AND json_extract(payload,'$.client_step')='[0,1]'").fetchone()
                if row is not None and not refused:
                    refused.append(row[0])
                    refuse_sqlite_commit(db)
                original_commit(store, db)

            monkeypatch.setattr(SQLiteStore, '_commit', deny_last_commit)

        class ParallelClient(SyncClient):
            def bind_tools(self, tools, **kwargs):
                async def first(value):
                    calls.append('first')
                    entered.set()
                    await release.wait()
                    return value

                async def last(value):
                    calls.append('last')
                    return AIMessage(content='surviving result')

                async def denied(value):
                    calls.append('denied')
                    return value

                return RunnableParallel(survivor=RunnableLambda(first) | RunnableLambda(last), denied=denied)

        async def host():
            nonlocal record
            policies = RuntimePolicies(model_factory=lambda _: ParallelClient())
            async with open_runtime([echo_definition()], tmp_path, RuntimeLimits(1, 0), policies) as rt:
                emit, close, run = rt.journal.emit, rt.io.close, rt.io.run

                async def ordered_run(*args, **kwargs):
                    if kwargs.get('client_step') == (1,):
                        await entered.wait()  # Compete for the real slot only after the survivor is inside.
                    return await run(*args, **kwargs)

                async def gated_emit(ctx, event, *args, **kwargs):
                    last_finish = event.kind == 'work.finished' and event.payload['client_step'] == [0, 1]
                    if last_finish:
                        writing.set()
                        await allow_commit.wait()
                    try:
                        result = await emit(ctx, event, *args, **kwargs)
                    except StoreUnavailable:
                        settlement.append('last.rollback')
                        raise
                    if last_finish:
                        settlement.append('last.commit')
                    return result

                async def observe_close():
                    closing.set()
                    try:
                        await close()
                    finally:
                        settlement.append('dispatch.closed')
                        dispatch_closed.set()

                monkeypatch.setattr(rt.io, 'run', ordered_run)
                monkeypatch.setattr(rt.journal, 'emit', gated_emit)
                monkeypatch.setattr(rt.io, 'close', observe_close)
                handle = await rt.submit('echo', {'text': 'parallel'})
                record = await rt.wait(handle.task_id)
                assert record.status == 'failed' and record.failure['code'] == 'RESOURCE_BUSY'
                assert not release.is_set(), 'wait must not join the surviving sibling'

        task = asyncio.create_task(host())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await asyncio.wait_for(closing.wait(), 5)
            assert not dispatch_closed.is_set(), 'dispatch closed with admitted native work still running'
            release.set()
            await asyncio.wait_for(writing.wait(), 5)
            assert not dispatch_closed.is_set(), 'dispatch closed before the last journal commit'
        finally:
            release.set()
            allow_commit.set()
            with pytest.raises(StoreUnavailable, match='STORE_UNAVAILABLE') if refuse_last else nullcontext():
                await asyncio.wait_for(task, 5)
        assert calls == ['first', 'last']
        assert settlement == [('last.rollback' if refuse_last else 'last.commit'), 'dispatch.closed']
        async with open_reader(tmp_path) as reader:
            assert await reader.get(record.task_id) == record
            events = (await reader.events(record.task_id, view='program')).events
            work = [e for e in events if e.layer == 'dispatch']
            admitted = {e.work_id for e in work if e.kind == 'work.admitted'}
            finished = [e for e in work if e.kind == 'work.finished']
            assert len(admitted) == 2 and len(refused) == int(refuse_last)
            assert {e.work_id for e in finished} == admitted - set(refused)
            assert [(e.payload['client_step'], e.payload['mode'], e.payload['status']) for e in finished] == [
                ([0, i], 'async', 'succeeded') for i in range(2 - int(refuse_last))]
            rejected, = [e for e in work if e.kind == 'work.rejected']
            assert rejected.work_id == record.failure['work_id'] and rejected.payload['client_step'] == [1]
        async with open_host_store(tmp_path):  # Even the error exit released the host lock and writer.
            pass
    asyncio.run(asyncio.wait_for(scenario(), 20))


@pytest.mark.parametrize('detached', [False, True], ids=['wait', 'detached-close'])
@pytest.mark.parametrize('mode', ['async', 'thread'])
def test_refused_model_plan_in_admitted_work_reaches_caller(tmp_path, monkeypatch, mode, detached):
    async def scenario():
        entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        thread_release = threading.Event()
        loop = asyncio.get_running_loop()
        calls, refused = [], []
        commit = SQLiteStore._commit

        def refuse_model_plan(store, db):
            plan = db.execute("SELECT task_id FROM events WHERE kind='model.plan'").fetchone()
            if plan is not None and not refused:
                refused.append(plan[0])
                refuse_sqlite_commit(db)
            commit(store, db)

        def plan():
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='Plan: check rate'))])

        class BlockingPlanClient(SyncClient):
            def bind_tools(self, tools, **kwargs):
                async def denied(value):
                    calls.append('denied')
                    return value
                return RunnableParallel(survivor=self, denied=denied) if detached else self

            def _generate(self, messages, **kwargs):
                calls.append('model')
                loop.call_soon_threadsafe(entered.set)
                assert thread_release.wait(10)
                return plan()

        class NativePlanClient(BlockingPlanClient):
            async def _agenerate(self, messages, **kwargs):
                calls.append('model')
                entered.set()
                await release.wait()
                return plan()

        monkeypatch.setattr(SQLiteStore, '_commit', refuse_model_plan)
        client = NativePlanClient if mode == 'async' else BlockingPlanClient
        policies = RuntimePolicies(model_factory=lambda _: client())
        with pytest.raises(StoreUnavailable, match='STORE_UNAVAILABLE') if detached else nullcontext():
            async with open_runtime([echo_definition()], tmp_path, RuntimeLimits(1, 0), policies) as rt:
                emit = rt.journal.emit

                async def observe_finish(ctx, event, *args, **kwargs):
                    result = await emit(ctx, event, *args, **kwargs)
                    if event.kind == 'work.finished':
                        finished.set()
                    return result

                monkeypatch.setattr(rt.journal, 'emit', observe_finish)
                handle = await rt.submit('echo', {'text': 'parallel plan'})
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    if detached:
                        original = await asyncio.wait_for(rt.wait(handle.task_id), 5)
                        assert original.failure['code'] == 'RESOURCE_BUSY' and not refused
                finally:
                    release.set()
                    thread_release.set()
                await asyncio.wait_for(finished.wait(), 5)
                await rt.journal.emit(RunContext(handle.task_id), Event('control.committed'))
                if detached:
                    assert await rt.wait(handle.task_id) == original
                else:
                    for _ in range(2):
                        with pytest.raises(StoreUnavailable, match='STORE_UNAVAILABLE'):
                            await rt.wait(handle.task_id)

                assert calls == ['model'] and refused == [handle.task_id]
                work = (await rt.events(handle.task_id, view='program')).events
                admission, = [e for e in work if e.kind == 'work.admitted']
                completion, = [e for e in work if e.kind == 'work.finished']
                assert completion.work_id == admission.work_id and completion.payload['status'] == 'failed'
                assert completion.payload['mode'] == mode
        async with open_reader(tmp_path) as reader:
            record = await reader.get(handle.task_id)
            if detached:
                assert record == original
            else:
                assert record.status == 'running' and record.result is None
            assert (await reader.events(handle.task_id, view='program')).events == work
            assert any(e.kind == 'control.committed' for e in work)
            model = (await reader.events(handle.task_id, view='model')).events
            assert not any(e.kind == 'model.plan' for e in model)
    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize('stage', ['model', 'tool'])
@pytest.mark.parametrize('retries', [0, 1])
def test_refused_dispatch_completion_commit_bypasses_retry_on_original_task(tmp_path, monkeypatch, stage, retries):
    model_calls, tool_calls, refused = [], [], []
    commit = SQLiteStore._commit

    def deny_completion(self, db):
        row = db.execute("SELECT work_id FROM events WHERE kind='work.finished' AND json_extract(payload,'$.stage')=?",
                         (stage,)).fetchone()
        if refused or row is None:
            return commit(self, db)
        refused.append(row[0])
        refuse_sqlite_commit(db)

    def shipping_fee(subtotal_yuan: int) -> str:
        """Read the offline rate."""
        tool_calls.append(subtotal_yuan)
        return 'real tool result'

    class CountingClient(SyncClient):
        def _generate(self, messages, **kwargs):
            model_calls.append(messages[-1].type)
            answer = AIMessage(content='real model answer')
            if stage == 'tool' and messages[-1].type == 'human':
                answer = AIMessage(content='', tool_calls=[{'name': 'shipping_fee', 'id': 'fee-1',
                                                            'args': {'subtotal_yuan': 7}}])
            return ChatResult(generations=[ChatGeneration(message=answer)])

    directory = tmp_path / 'agents' / 'shipping'
    directory.mkdir(parents=True)
    (directory / 'SOUL.md').write_text('Read the rate.')
    (directory / 'config.toml').write_text(
        f'[model]\nref="{__name__}:SyncClient"\n[tools]\nshipping_fee="tools.shipping:shipping_fee"\n'
        + ''.join(f'[[middleware]]\nref="langchain.agents.middleware:{layer}RetryMiddleware"\n'
                  f'max_retries={retries}\ninitial_delay=0\n' for layer in ['Model', 'Tool']))
    monkeypatch.setattr('tools.shipping.shipping_fee', shipping_fee)
    monkeypatch.setattr(SQLiteStore, '_commit', deny_completion)

    async def scenario():
        policies = RuntimePolicies(config_dir=tmp_path, model_factory=lambda _: CountingClient())
        data = tmp_path / 'data'
        async with open_runtime([echo_definition()], data, RuntimeLimits(1, 0), policies) as rt:
            handle = await rt.submit('echo', {'text': 'read'})
            for _ in range(2):
                with pytest.raises(StoreUnavailable, match='STORE_UNAVAILABLE'):
                    await rt.wait(handle.task_id)
        assert model_calls == ['human'] and tool_calls == ([7] if stage == 'tool' else [])
        work_id, = refused
        async with open_reader(data) as reader:
            record = await reader.get(handle.task_id)
            assert record.status == 'running' and record.result is None and record.nodes[0].output is None
            events = (await reader.events(handle.task_id, view='program')).events
            assert [e.kind for e in events if e.work_id == work_id] == ['work.admitted']
            assert not any(e.kind in ('task.succeeded', 'node.succeeded', 'model.feedback') for e in events)
    asyncio.run(scenario())


@pytest.mark.parametrize('cancel_inside', [False, True], ids=['returned', 'cancelled-in-operation'])
def test_cancelling_native_caller_cannot_cancel_queued_finish_transaction(tmp_path, monkeypatch, cancel_inside):
    async def scenario():
        ctx = RunContext('queued-finish', 'native-run', 'native')
        entered, return_now = asyncio.Event(), asyncio.Event()
        occupied, free_writer = threading.Event(), threading.Event()
        queued = asyncio.Queue()

        async def native():
            entered.set()
            await return_now.wait()
            return 'result'

        def occupy_writer(db):
            occupied.set()
            assert free_writer.wait(10)

        async with open_host_store(tmp_path) as (store, epoch):
            journal = Journal(store)
            lifecycle = Lifecycle(journal, epoch)
            task = RunContext(ctx.task_id)
            await lifecycle.accept(task, 'offline')
            await lifecycle.start_task(task)
            await lifecycle.start_node(ctx, [], is_join=False)
            io = IODispatch(RuntimeLimits(1, 0), journal)
            caller = asyncio.create_task(io.run(ctx, 'tool', native, blocking=False, call_ref='A'))
            await asyncio.wait_for(entered.wait(), 5)
            barrier = asyncio.create_task(store.write(occupy_writer))
            try:
                assert await asyncio.to_thread(occupied.wait, 5)
                submit = store._writer.submit

                def observe_submit(*args, **kwargs):
                    future = submit(*args, **kwargs)
                    queued.put_nowait(future)
                    return future

                monkeypatch.setattr(store._writer, 'submit', observe_submit)
                if cancel_inside:
                    caller.cancel()  # The native operation itself must remain cancellable.
                else:
                    return_now.set()
                finish = await asyncio.wait_for(queued.get(), 5)
                assert not finish.running() and not finish.done()
                return_now.set()
                # B attempts admission before A's caller cancels and before A's commit.
                other = asyncio.create_task(io.run(ctx, 'tool', native, blocking=False, call_ref='B'))
                await asyncio.wait_for(queued.get(), 5)
                caller.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await caller
            finally:
                free_writer.set()
                await barrier
            assert await other == 'result', 'finishing a journal write must not hold an I/O slot'
            await journal.emit(task, Event('control.committed'))
            await io.close()
        async with open_reader(tmp_path) as reader:
            events = (await reader.events(ctx.task_id, view='program')).events
            assert any(e.kind == 'control.committed' for e in events)
            for ref in ['A', 'B']:
                admission, completion = [e for e in events if e.call_ref == ref]
                assert (admission.kind, completion.kind) == ('work.admitted', 'work.finished')
                assert completion.work_id == admission.work_id
                assert completion.payload['status'] == ('failed' if ref == 'A' and cancel_inside else 'succeeded')
                assert completion.payload['dispatch_ns'] >= completion.payload['execution_ns'] >= 0
            assert not finish.cancelled()
    asyncio.run(asyncio.wait_for(scenario(), 15))
