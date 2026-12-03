"""Host observations, real spawned entry probes and controlled releases; no speed comparisons."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from examples.cpu_isolation import CalculatorModel, KERNEL, PROBE_DIR, demo_case, fixture, wait_for_entry
from examples.single_node_workflow import echo_definition
from workflow_runtime import RuntimeLimits, open_reader, open_runtime
from workflow_runtime import cpu_tools, dispatch
from workflow_runtime.cpu_tools import cpu_tool
from workflow_runtime.dispatch import CPUDispatch, ResourceBusy
from workflow_runtime.journal import RunContext


PROBES = 'tests.workflows.test_07_isolate_cpu_work'


def test_agent_in_both_saturation_orders_and_model_receives_child_result(tmp_path):
    async def scenario():
        record = await demo_case(tmp_path)
        async with open_reader(tmp_path / 'data') as reader:
            events = (await reader.events(record.task_id, view='program')).events
            node, = record.nodes
            work = [e for e in events if e.kind == 'work.finished']
            assert all(e.task_id == record.task_id and e.node_run_id == node.node_run_id for e in work)
            assert [(e.payload['stage'], e.payload['mode']) for e in work] == [('model', 'async'), ('tool', 'process'), ('model', 'async')]
            assert len({e.work_id for e in work}) == 3
            assert work[1].payload['dispatch_ns'] >= work[1].payload['execution_ns'] > 0
            feedback, = [e for e in events if e.kind == 'model.feedback']
            assert feedback.call_ref == work[1].call_ref == 'calc-1'
            assert json.loads(feedback.payload['text']) == json.loads(record.result['answer'])
    asyncio.run(scenario())


async def cpu_work(reader, task_id):
    events = (await reader.events(task_id, view='program')).events
    return [e for e in events if e.layer == 'dispatch' and e.payload['resource'] == 'cpu']


def test_cpu_rejects_third_on_original_task_before_submitting_second(tmp_path, monkeypatch):
    submissions = []
    results = {}
    host_clock = 100
    monkeypatch.setattr(dispatch, 'perf_counter_ns', lambda: host_clock)

    class CountPool(ProcessPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            label = json.loads(args[1])['label']
            submissions.append(label)
            results[label] = super().submit(fn, *args, **kwargs)
            return results[label]

    monkeypatch.setattr(dispatch, 'ProcessPoolExecutor', CountPool)

    async def scenario():
        nonlocal host_clock
        with fixture(tmp_path) as (gates, policies):
            gates.allow_tool.set()
            data = tmp_path / 'data'
            async with open_runtime([echo_definition()], data, RuntimeLimits(1, 1, 1, 1), policies) as rt, open_reader(data) as reader:
                async def submit(label):
                    return (await rt.submit('echo', {'text': label})).task_id

                a = await submit('A')
                try:
                    await wait_for_entry(tmp_path, 'A')
                    host_clock = 200
                    b = await submit('B')
                    async with asyncio.timeout(10):
                        while not await cpu_work(reader, b):
                            await asyncio.sleep(.01)
                    c = await submit('C')
                    third = await asyncio.wait_for(rt.wait(c), 10)
                    assert third == await reader.get(c)
                    denied, = await cpu_work(reader, c)
                    assert denied.kind == 'work.rejected'
                    assert denied.payload == {'code': 'RESOURCE_BUSY', 'active_limit': 1, 'queue_limit': 1,
                                              'resource': 'cpu', 'stage': 'tool', 'mode': 'process', 'reason': 'queue_full'}
                    assert third.failure == {**denied.payload, 'work_id': denied.work_id,
                                             'node_run_id': denied.node_run_id, 'node_key': 'reply'}
                    assert submissions == ['A']
                    assert [e.kind for e in await cpu_work(reader, b)] == ['work.queued']
                    host_clock = 900
                finally:
                    (tmp_path / 'release').touch()
                assert (await rt.wait(a)).status == (await rt.wait(b)).status == 'succeeded'
                assert submissions == ['A', 'B']
                queued, admitted, finished = await cpu_work(reader, b)
                assert queued.work_id == admitted.work_id == finished.work_id
                assert finished.payload['queue_ns'] == admitted.payload['queue_ns'] == 700
                # Synthetic host clock didn't advance during B's dispatch. Only the
                # child's clock can have produced the recorded, nonzero kernel time.
                assert finished.payload['dispatch_ns'] == 0
                assert finished.payload['execution_ns'] == results['B'].result()[1] > 0
                assert (await cpu_work(reader, a))[-1].payload['dispatch_ns'] == 800
                assert not (tmp_path / 'entered-C').exists()
    asyncio.run(scenario())


def test_cancelling_waiter_not_kernel_releases_its_reservation(tmp_path):
    async def scenario():
        events = asyncio.Queue()

        class Probe:
            async def emit(self, ctx, event):
                events.put_nowait((ctx.task_id, event.kind))

        async def expect(label, kind):
            assert await asyncio.wait_for(events.get(), 10) == (label, kind)

        cpu = CPUDispatch(RuntimeLimits(1, 1, 1, 1), Probe())
        tool = cpu_tool(KERNEL)

        def submit(label):
            return asyncio.create_task(cpu.run(RunContext(label), 'calc-1', tool, {'label': label, 'count': 5}))

        with fixture(tmp_path):
            a = submit('A')
            try:
                await wait_for_entry(tmp_path, 'A')
                await expect('A', 'work.admitted')
                b = submit('B')
                await expect('B', 'work.queued')
                b.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await b
                c = submit('C')
                await expect('C', 'work.queued')
                a.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await a
                with pytest.raises(ResourceBusy):
                    await submit('B')
                await expect('B', 'work.rejected')
                assert not (tmp_path / 'entered-C').exists()
                (tmp_path / 'release').touch()
                assert (await c)['sum'] == 55
                assert not (tmp_path / 'entered-B').exists()
            finally:
                (tmp_path / 'release').touch()
                await cpu.close()
    asyncio.run(scenario())


def lose_worker(label: str, count: int):
    """Controlled, durable acknowledgement immediately before real process loss."""
    with (Path(os.environ[PROBE_DIR]) / 'lost').open('a', encoding='utf-8') as stream:
        stream.write(f'{os.getpid()}\n')
    os._exit(37)


def test_lost_worker_has_unknown_kernel_timing_and_is_never_replayed(tmp_path):
    async def scenario():
        data = tmp_path / 'data'
        with fixture(tmp_path, f'{PROBES}:lose_worker') as (gates, policies):
            gates.allow_tool.set()
            limits = RuntimeLimits(1, 0, 1, 0)
            async with open_runtime([echo_definition()], data, limits, policies) as rt:
                for phase in ['await_result', 'submit']:
                    task = await rt.submit('echo', {'text': 'A'})
                    record = await asyncio.wait_for(rt.wait(task.task_id), 25)
                    assert record.status == 'failed' and record.failure['code'] == 'CPU_WORKER_LOST'
                    admitted, finished = await cpu_work(rt, task.task_id)
                    assert record.failure['work_id'] == finished.work_id == admitted.work_id
                    assert record.failure['failure_phase'] == finished.payload['failure_phase'] == phase
                    assert finished.payload['execution_missing_reason'] == 'worker_lost'
                    assert finished.payload['execution_ns'] is None and finished.payload['dispatch_ns'] > 0
                    assert finished.payload['status'] == 'failed'
            async with open_runtime([echo_definition()], data, limits, policies) as reopened:
                assert record == await reopened.get(task.task_id)
            pid, = (tmp_path / 'lost').read_text().splitlines()
            assert int(pid) != os.getpid()
    asyncio.run(scenario())


class InvalidChoiceModel(CalculatorModel):
    async def _agenerate(self, messages, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            reply = AIMessage(content=messages[-1].status)
        else:
            case = next(m.content for m in messages if isinstance(m, HumanMessage))
            name = 'calculate'
            args = {'label': 'A', 'count': 5}
            if case == 'unknown':
                name = KERNEL
            elif case == 'target':
                args['kernel'] = KERNEL
            elif case == 'wrong-type':
                args['count'] = '5'
            elif case == 'out-of-range':
                args['count'] = -1
            reply = AIMessage(content='', tool_calls=[{'name': name, 'id': 'check', 'args': args}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_unregistered_choices_and_invalid_arguments_cannot_reach_child(tmp_path):
    async def scenario():
        with fixture(tmp_path, model_factory=InvalidChoiceModel) as (gates, policies):
            gates.allow_tool.set()
            (tmp_path / 'release').touch()
            async with open_runtime([echo_definition()], tmp_path / 'data', RuntimeLimits(1, 1), policies) as rt:
                for case in ('positive-control', 'unknown', 'wrong-type', 'out-of-range', 'target'):
                    handle = await rt.submit('echo', {'text': case})
                    record = await asyncio.wait_for(rt.wait(handle.task_id), 25)
                    work = await cpu_work(rt, handle.task_id)
                    if case == 'positive-control':
                        assert record.result == {'answer': 'success'} and len(work) == 2
                    else:
                        assert record.status == 'failed' or record.result == {'answer': 'error'}
                        assert work == []
                    pid, = (tmp_path / 'entered-A').read_text().splitlines()
                    assert int(pid) != os.getpid()
    asyncio.run(scenario())


def test_only_kernel_entry_to_return_counts_even_if_result_is_not_json(monkeypatch):
    now = 0

    def kernel():
        nonlocal now
        now += 59
        return object()

    def resolve(_):
        nonlocal now
        now += 200
        return kernel

    monkeypatch.setattr(cpu_tools, 'load_symbol', resolve)
    monkeypatch.setattr(cpu_tools, 'perf_counter_ns', lambda: now)
    assert cpu_tools.compute('trusted:kernel', '{}') == ('encode_result', 59, None)


@pytest.mark.parametrize(('active', 'queue'), [(0, 0), (1, -1), (True, 0), (1, False)])
def test_cpu_limits_require_explicit_integer_capacity(active, queue):
    with pytest.raises(ValueError):
        RuntimeLimits(1, 1, active, queue)


def test_cpu_active_limit_honors_platform_process_pool_maximum():
    assert RuntimeLimits(1, 0, 61, 0).cpu_active_limit == 61
    if sys.platform == 'win32':
        with pytest.raises(ValueError, match='cpu_active_limit.*61'):
            RuntimeLimits(1, 0, 62, 0)
    else:
        assert RuntimeLimits(1, 0, 62, 0).cpu_active_limit == 62


def named_runtime(runtime: str) -> str:
    return runtime


def test_cpu_tool_rejects_reserved_runtime_parameter_at_registration():
    with pytest.raises(ValueError, match='runtime.*reserved'):
        cpu_tool(f'{PROBES}:named_runtime')


def private_count(_count: int) -> int:
    return _count


def test_cpu_tool_rejects_parameter_missing_from_generated_schema():
    with pytest.raises(ValueError, match='_count'):
        cpu_tool(f'{PROBES}:private_count')


class MustNotTravel(Exception):
    def __reduce__(self):
        (Path(os.environ[PROBE_DIR]) / 'pickled').touch()
        raise AssertionError('raw kernel object reached pickle')


def unsafe_result(label: str, count: int):
    with (Path(os.environ[PROBE_DIR]) / 'entries').open('a', encoding='utf-8') as stream:
        stream.write(f'{os.getpid()}\n')
    if label == 'A':
        raise MustNotTravel()
    return MustNotTravel()


def test_worker_does_not_pickle_kernel_exceptions_or_non_json_results(tmp_path):
    async def scenario():
        with fixture(tmp_path, f'{PROBES}:unsafe_result') as (gates, policies):
            gates.allow_tool.set()
            async with open_runtime([echo_definition()], tmp_path / 'data', RuntimeLimits(1, 0), policies) as rt:
                for label, stage in [('A', 'kernel'), ('B', 'encode_result')]:
                    task = await rt.submit('echo', {'text': label})
                    await asyncio.wait_for(rt.wait(task.task_id), 25)
                    admitted, finished = await cpu_work(rt, task.task_id)
                    assert finished.payload['status'] == 'failed' and finished.payload['failure_phase'] == stage
                    assert finished.payload['execution_ns'] > 0 and admitted.work_id == finished.work_id
            pids = (tmp_path / 'entries').read_text().splitlines()
            assert len(pids) == 2 and int(pids[0]) == int(pids[1]) != os.getpid()
            assert not (tmp_path / 'pickled').exists()
    asyncio.run(scenario())
