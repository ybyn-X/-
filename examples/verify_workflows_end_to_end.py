"""Run the offline release check: python -m examples.verify_workflows_end_to_end."""
import asyncio
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.release_topic import GUIDANCE, PAIRS, PRIVATE, ReportModel, ReportProbes, report_topic
from workflow_runtime import EventRecord, RuntimeLimits, RuntimePolicies, TaskRecord, WorkflowError, open_reader, open_runtime


ReportSnapshot = tuple[TaskRecord, list[EventRecord], list[EventRecord]]


async def contend(data):
    try:
        async with open_runtime([], data):
            raise AssertionError('another process acquired the live host lock')
    except WorkflowError as exc:
        return exc.code


async def read_reports(data: Path, ids: list[str]) -> dict[str, ReportSnapshot]:
    async def events(task_id, view):
        after = 0
        rows = []
        while page := (await reader.events(task_id, view=view, after_seq=after, limit=32)).events:
            rows.extend(page)
            after = page[-1].seq
        return rows

    async with open_reader(data) as reader:
        return {i: (await reader.get(i), await events(i, 'program'), await events(i, 'model')) for i in ids}


def _child(send, query, args):
    with send:
        send.send(asyncio.run(query(*args)))


def independent_process(query, *args):
    spawn = multiprocessing.get_context('spawn')
    receive, send = spawn.Pipe(duplex=False)
    with receive, send:
        proc = spawn.Process(target=_child, args=(send, query, args))
        proc.start()
        send.close()
        try:
            if not receive.poll(45):
                raise TimeoutError(f'{query.__name__} did not answer')
            result = receive.recv()
            proc.join(15)
            assert proc.exitcode == 0, (query.__name__, proc.exitcode)
            return result
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(10)
            proc.close()


def verify_report(label: str, task_id: str, snapshot: ReportSnapshot, probes: ReportProbes):
    """Check the original handle and expected label, not labels inferred from the database."""
    record, program, model = snapshot
    assert record.task_id == task_id, 'wrong task ID'
    assert record.topic == 'report'
    nodes = {n.node_key: n for n in record.nodes}
    assert nodes['confirm'].output == {'answer': label}, 'wrong report label'
    public = repr(snapshot)
    assert PRIVATE not in public and not any(other in public for pair in PAIRS for other in pair if other != label)
    assert len(nodes) == len(record.nodes) and all(n.task_id == task_id for n in record.nodes)
    run_ids = {n.node_run_id for n in record.nodes}
    assert all(e.task_id == task_id and (e.node_run_id is None or e.node_run_id in run_ids) for e in program + model)
    assert record.evaluation_status == 'succeeded' and record.evaluation_receipt == f'checked/{task_id}/1'
    evaluated, = [e for e in program if e.kind.startswith('evaluation.')]
    assert evaluated.kind == 'evaluation.succeeded'
    assert probes.evaluations[task_id] == 1
    assert nodes['confirm'].parent_run_ids == []
    for key in ('save', 'digest'):
        assert nodes[key].parent_run_ids == [nodes['confirm'].node_run_id]

    # Successful and failed tasks deliberately reuse the same node keys and tool call IDs.
    raw, = [e for e in program if e.kind == 'tool.result' and e.call_ref == 'label']
    delivered, = [e for e in model if e.kind == 'model.feedback' and e.call_ref == 'label']
    assert raw.node_run_id == delivered.node_run_id == nodes['confirm'].node_run_id
    assert raw.payload['tool_name'] == 'confirm' and delivered.payload['text'] == label
    assert delivered.round_id == raw.round_id + 1

    terminal, = [e for e in program if e.kind in ('task.failed', 'task.succeeded', 'task.interrupted')]
    assert terminal.kind == 'task.' + record.status
    starts = Counter(e.payload['node_key'] for e in program if e.kind == 'node.started')
    if label == 'fault-report':
        assert record.status == 'failed' and record.result is None
        assert starts == {'confirm': 1, 'save': 1, 'digest': 1} and (label, 'join') not in probes.client_calls
        assert nodes['confirm'].status == 'succeeded' and nodes['save'].status == 'failed'
        error, = [e for e in program if e.kind == 'tool.error']
        deliveries = [e for e in model if e.kind == 'model.feedback' and e.call_ref == error.call_ref and e.round_id == 2]
        assert len(deliveries) == 1, 'missing or ambiguous next-round error delivery'
        seen, = deliveries
        assert error.node_run_id == seen.node_run_id == nodes['confirm'].node_run_id
        assert error.call_ref == 'empty-label' and error.round_id == 1 and error not in model
        assert error.payload == {'tool_name': 'confirm', 'error_type': 'ToolException',
                                 'detail': 'empty report label: token=[REDACTED]'}
        assert probes.client_errors == [(label, 'confirm', seen.call_ref, seen.payload['text'])]
        assert seen.payload['text'] == GUIDANCE and error.seq < seen.seq < terminal.seq
        assert record.failure == terminal.payload == {'code': 'NODE_FAILED', 'stage': 'agent', 'reason': 'RuntimeError',
                                                     'node_key': 'save', 'node_run_id': nodes['save'].node_run_id}
        late, = [e for e in program if e.kind == 'work.finished' and e.node_run_id == nodes['digest'].node_run_id]
        assert late.seq > terminal.seq and late.payload['status'] == 'succeeded'
    else:
        assert starts == {'confirm': 1, 'save': 1, 'digest': 1, 'join': 1} and record.status == 'succeeded'
        assert not any(e.kind.endswith(('.failed', '.error')) or e.call_ref == 'empty-label' for e in program + model)
        assert set(nodes['join'].parent_run_ids) == {nodes[k].node_run_id for k in ('save', 'digest')}
        result = record.result
        assert result['label'] == label and result['note'] == f'Wrote note.txt ({len(label)} bytes)'
        assert result['digest']['sha256'] == hashlib.sha256(label.encode()).hexdigest()
        assert result == json.loads(nodes['join'].output['answer'])
        assert result['note'] == nodes['save'].output['answer']
        assert result['digest'] == json.loads(nodes['digest'].output['answer'])
        assert result['digest']['pid'] != os.getpid() and result['digest']['start'] == 'spawn'
        completed = [e for e in program if e.kind == 'work.finished']
        assert {e.payload['resource'] for e in completed} == {'io', 'cpu'}
        cpu, = [e for e in completed if e.payload['resource'] == 'cpu']
        assert cpu.call_ref == 'hash' and cpu.node_run_id == nodes['digest'].node_run_id


async def run_check(directory: Path):
    data = directory / 'data'
    probes = ReportProbes()
    policies = RuntimePolicies(config_dir=Path(__file__).with_name('release_config'),
                               model_factory=lambda _: ReportModel(probes=probes))
    ids, waited = {}, {}
    async with open_runtime([report_topic(probes)], data, RuntimeLimits(4, 4, 1, 1), policies) as rt:
        lock_result = await asyncio.to_thread(independent_process, contend, data)
        assert lock_result == 'STORE_IN_USE'
        try:
            for pair in PAIRS:
                for label in pair:
                    workspace = directory / label
                    workspace.mkdir()
                    handle = await rt.submit('report', {'label': label}, workspace_root=workspace)
                    ids[label] = handle.task_id
                for label in pair:
                    waited[label] = await asyncio.wait_for(rt.wait(ids[label]), 45)
                    assert waited[label] == await rt.get(ids[label])
            assert waited['fault-report'].status == 'failed' and waited['peer-report'].status == 'succeeded'
            assert not probes.late_returned.is_set()
        finally:
            probes.release_late.set()
    assert probes.late_returned.is_set() and len(set(ids.values())) == 4

    # Launch only after __aexit__ drains the late call and closes SQLite and both pools.
    snapshots = await asyncio.to_thread(independent_process, read_reports, data, list(ids.values()))
    for label, task_id in ids.items():
        snapshot = snapshots[task_id]
        assert snapshot[0] == waited[label]
        verify_report(label, task_id, snapshot, probes)
        note = directory / label / 'note.txt'
        if label == 'fault-report':
            assert not note.exists()
        else:
            assert note.read_text(encoding='utf-8') == label
    return ids, snapshots, probes


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        ids, snapshots, _ = asyncio.run(run_check(Path(tmp)))
        for label, task_id in ids.items():
            record, program, model = snapshots[task_id]
            print(label, task_id, record.status, record.result or record.failure, record.evaluation_receipt,
                  f'{len(program)} program events, {len(model)} model events')
            for error in (e for e in program if e.kind == 'tool.error'):
                seen = next(e for e in model if e.kind == 'model.feedback' and e.call_ref == error.call_ref
                            and e.node_run_id == error.node_run_id and e.round_id == error.round_id + 1)
                print(f'  {error.call_ref}: {error.payload["detail"]} -> round {seen.round_id}: {seen.payload["text"]}')
