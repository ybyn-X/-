"""Exercise the selected graph, its real model inputs and independently readable dependencies."""
import asyncio
from collections import Counter
from dataclasses import replace
import json

import pytest

from examples.selected_branches import BranchBarrier, BranchModel, SIDES, run_selection, selected_branches
from workflow_runtime import (
    EdgeSpec, InputBinding, RouteDecision, RuntimeLimits, RuntimePolicies, open_reader, open_runtime,
)


@pytest.mark.parametrize(('mode', 'order'), [('left', ('left',)), ('right', ('right',)), ('empty', ()),
                                             ('both', SIDES), ('both', SIDES[::-1])])
def test_only_selected_models_enter_and_join_once_after_last_commit(tmp_path, mode, order):
    async def scenario():
        barrier = BranchBarrier()
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        async with open_runtime([selected_branches()], tmp_path, policies=policies) as runtime, open_reader(tmp_path) as reader:
            record, entered, after_first = await run_selection(runtime, reader, barrier, mode, order)
            assert record.status == 'succeeded' and set(entered) == set(order)
            assert len(order) != 2 or after_first == 0
            assert barrier.calls == Counter(['route', *order, 'join'])
            assert not any(barrier.release[s].is_set() for s in set(SIDES) - set(order))
            assert json.loads(record.result['report']) == {side: f'{side}:{mode}' for side in order}

        async with open_reader(tmp_path) as reader:
            events = (await reader.events(record.task_id, view='program')).events
            assert (await reader.get(record.task_id)) == record
        nodes = {n.node_key: n for n in record.nodes}
        assert nodes.keys() == {'route', *order, 'join'}
        assert len({n.node_run_id for n in record.nodes}) == len(nodes) == len(record.nodes)
        assert all(n.task_id == record.task_id for n in record.nodes)
        assert all(e.task_id == record.task_id for e in events)

        # Use seq only to verify the experiment actually reversed commit order.
        by_id = {n.node_run_id: n.node_key for n in record.nodes}
        assert [by_id[e.node_run_id] for e in events if e.kind == 'node.succeeded'] == ['route', *order, 'join']
        parents = set(order or ('route',))
        assert set(nodes['join'].parent_run_ids) == {nodes[p].node_run_id for p in parents}

        # Reconstruct lineage and selection from the program events alone, out of order.
        starts = {e.node_run_id: e.payload for e in reversed(events) if e.kind == 'node.started'}
        joins = [start for start in starts.values() if start['is_join']]
        join, = joins
        assert join['node_key'] == 'join'
        assert {starts[p]['node_key'] for p in join['parent_run_ids']} == parents
        for side in order:
            assert starts[nodes[side].node_run_id]['parent_run_ids'] == [nodes['route'].node_run_id]
        decisions = {}
        for event in reversed(events):
            if event.kind == 'workflow.edge':
                payload = event.payload
                source = starts[event.node_run_id]['node_key']
                assert payload['source'] == source and event.source == 'program' and not event.model
                decisions[source, payload['target']] = (payload['selected'], payload['basis'])
        assert decisions == {**{('route', side): (side in order, 'route mode: ' + mode) for side in SIDES},
                             ('route', 'join'): (mode == 'empty', 'route mode: ' + mode),
                             **{(side, 'join'): (True, 'unconditional') for side in order}}

    asyncio.run(scenario())


def test_selected_sibling_overload_finishes_started_nodes_before_evaluation(tmp_path):
    async def scenario():
        snapshots = []

        async def evaluate(record):
            snapshots.append(record)
            return 'checked failure'

        barrier = BranchBarrier()
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        definition = replace(selected_branches(), evaluator=evaluate)
        async with open_runtime([definition], tmp_path, limits=RuntimeLimits(1, 0), policies=policies) as runtime:
            handle = await runtime.submit('fork', {'mode': 'both'})
            try:
                record = await asyncio.wait_for(runtime.wait(handle.task_id), 5)
            finally:
                for release in barrier.release.values():
                    release.set()

        async with open_reader(tmp_path) as reader:
            assert await reader.get(handle.task_id) == record
            events = (await reader.events(handle.task_id, view='program')).events
        assert snapshots == [replace(record, evaluation_status='pending', evaluation_receipt=None)]
        assert record.status == 'failed' and record.failure['code'] == 'RESOURCE_BUSY'
        assert record.evaluation_status == 'succeeded' and record.evaluation_receipt == 'checked failure'
        rejected = record.failure['node_key']
        admitted, = [side for side in SIDES if barrier.entered[side].is_set()]
        assert {admitted, rejected} == set(SIDES) and barrier.calls == {'route': 1, admitted: 1}
        nodes = {node.node_key: node for node in record.nodes}
        assert nodes.keys() == {'route', *SIDES} and record.failure['node_run_id'] == nodes[rejected].node_run_id
        assert nodes['route'].status == 'succeeded' and all(nodes[side].status == 'failed' for side in SIDES)
        failed, = [e for e in events if e.kind == 'task.failed']
        for node in record.nodes:
            start, end = [e for e in events if e.node_run_id == node.node_run_id and e.kind.startswith('node.')]
            assert start.kind == 'node.started' and end.kind == 'node.' + node.status
            assert node.ended_at and end.at == node.ended_at
            assert end.seq < failed.seq

    asyncio.run(scenario())


@pytest.mark.parametrize('boundary', ['before-start', 'after-success'])
def test_sibling_cancellation_preserves_committed_node_transitions(tmp_path, monkeypatch, boundary):
    async def scenario():
        barrier = BranchBarrier()
        for release in barrier.release.values():
            release.set()
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        at_boundary, unblock = asyncio.Event(), asyncio.Event()

        def fail_route(output):
            raise ValueError('stop after right branch')

        definition = selected_branches()
        edges = tuple(replace(e, condition=fail_route) if e.source == 'right' else e for e in definition.edges)
        async with open_runtime([replace(definition, edges=edges)], tmp_path, policies=policies) as runtime:
            start, end = runtime.lifecycle.start_node, runtime.lifecycle.end_node

            async def start_node(ctx, parents, is_join):
                if ctx.node_key == 'left' and boundary == 'before-start':
                    at_boundary.set()
                    await unblock.wait()
                await start(ctx, parents, is_join)

            async def end_node(ctx, status, output=None):
                if ctx.node_key == 'right':
                    await at_boundary.wait()
                await end(ctx, status, output)
                if ctx.node_key == 'left' and status == 'succeeded' and boundary == 'after-success':
                    at_boundary.set()
                    await unblock.wait()

            monkeypatch.setattr(runtime.lifecycle, 'start_node', start_node)
            monkeypatch.setattr(runtime.lifecycle, 'end_node', end_node)
            handle = await runtime.submit('fork', {'mode': 'both'})
            try:
                record = await asyncio.wait_for(runtime.wait(handle.task_id), 5)
            finally:
                unblock.set()
        async with open_reader(tmp_path) as reader:
            events = (await reader.events(handle.task_id, view='program')).events
            assert record == await reader.get(handle.task_id)
        assert at_boundary.is_set() and record.failure == {'code': 'WORKFLOW_FAILED'}
        expected = {'route', 'right'} if boundary == 'before-start' else {'route', *SIDES}
        assert {n.node_key for n in record.nodes} == expected
        for node in record.nodes:
            assert node.status == 'succeeded' and node.output is not None and node.ended_at
            assert [e.kind for e in events if e.node_run_id == node.node_run_id and e.kind.startswith('node.')] == [
                'node.started', 'node.succeeded']

    asyncio.run(scenario())


def test_executed_but_not_participating_parent_cannot_deliver_artifact(tmp_path):
    definition = selected_branches()
    # Both branches run, but only the right product can pass on to join.
    edges = tuple(EdgeSpec('left', 'join', lambda out: RouteDecision(False, 'secret=private-value'))
                  if e.source == 'left' else e for e in definition.edges)

    async def scenario():
        barrier = BranchBarrier()
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        async with open_runtime([replace(definition, edges=edges)], tmp_path, policies=policies) as runtime, open_reader(tmp_path) as reader:
            record, _, _ = await run_selection(runtime, reader, barrier, 'both', SIDES)
            events = (await reader.events(record.task_id, view='program')).events
        assert json.loads(record.result['report']) == {'right': 'right:both'}
        nodes = {n.node_key: n for n in record.nodes}
        assert nodes['join'].parent_run_ids == [nodes['right'].node_run_id]
        edge, = [e for e in events if e.kind == 'workflow.edge' and e.payload['source'] == 'left']
        assert edge.payload['basis'] == 'secret=[REDACTED]'

    asyncio.run(scenario())


def test_sibling_output_is_not_a_static_ancestor(tmp_path):
    definition = selected_branches()
    route, left, right, join = definition.nodes
    right = replace(right, input_bindings=(InputBinding('mode', 'artifact', 'left'),))

    async def scenario():
        with pytest.raises(ValueError, match='not an upstream node: left'):
            async with open_runtime([replace(definition, nodes=(route, left, right, join))], tmp_path):
                pytest.fail('accepted a cross-branch reference')

    asyncio.run(scenario())


@pytest.mark.parametrize(('condition', 'reason_code'), [
    (lambda output: output['private-predicate-detail'], 'CONDITION_RAISED'),
    (lambda output: RouteDecision('invalid', 'private-predicate-detail'), 'INVALID_DECISION'),
], ids=['raising-condition', 'invalid-decision'])
def test_failed_route_identifies_edge_without_exposing_predicate_details(tmp_path, condition, reason_code):
    definition = selected_branches()
    edge, *rest = definition.edges
    definition = replace(definition, edges=(replace(edge, condition=condition), *rest))

    async def scenario():
        barrier = BranchBarrier()
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            handle = await runtime.submit('fork', {'mode': 'left'})
            await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            record = await reader.get(handle.task_id)
            events = (await reader.events(handle.task_id, view='program')).events
            model_events = (await reader.events(handle.task_id, view='model')).events
        assert record.status == 'failed' and barrier.calls == {'route': 1}
        source, = record.nodes
        assert source.node_key == edge.source and source.status == 'succeeded'
        errors = [e for e in events if e.kind == 'workflow.edge_error']
        assert len(errors) == 1
        error, = errors
        assert error.source == 'program' and error.layer == 'workflow' and error not in model_events
        assert error.task_id == handle.task_id and error.node_run_id == source.node_run_id
        assert error.payload == {'source': edge.source, 'target': edge.target, 'reason_code': reason_code}
        assert 'private-predicate-detail' not in repr((record, events, model_events))

    asyncio.run(scenario())
