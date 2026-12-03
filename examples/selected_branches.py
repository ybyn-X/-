"""Run `python -m examples.selected_branches` for a fully offline fork/join demonstration."""
import asyncio
from collections import Counter
from dataclasses import dataclass, field
import json
from tempfile import TemporaryDirectory

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from workflow_runtime import (
    EdgeSpec, InputBinding, NodeSpec, RouteDecision, RuntimePolicies, WorkflowDefinition, open_reader, open_runtime,
)


SIDES = ('left', 'right')


def selected_branches():
    def node(key, bindings, field):
        def request(inputs):
            return {'messages': [('user', json.dumps({'step': key, 'inputs': inputs}))]}

        return NodeSpec(key, 'shipping', request, lambda state: {field: state['messages'][-1].content},
                        input_bindings=bindings, output_fields=(field,))

    def select(*modes):
        def condition(output):
            return RouteDecision(output['mode'] in modes, 'route mode: ' + output['mode'])
        return condition

    route = node('route', (InputBinding('mode', 'mode'),), 'mode')
    branches = tuple(node(side, (InputBinding('mode', 'mode', 'route'),), 'artifact') for side in SIDES)
    join = node('join', tuple(InputBinding(side, 'artifact', side) for side in SIDES), 'report')
    edges = (EdgeSpec('route', 'left', select('left', 'both')), EdgeSpec('route', 'right', select('right', 'both')),
             EdgeSpec('route', 'join', select('empty')), *(EdgeSpec(side, 'join') for side in SIDES))
    return WorkflowDefinition('fork', {'mode': str}, (route, *branches, join), lambda out: out['join'], edges=edges)


@dataclass
class BranchBarrier:
    calls: Counter = field(default_factory=Counter)
    entered: dict[str, asyncio.Event] = field(default_factory=lambda: {s: asyncio.Event() for s in SIDES})
    release: dict[str, asyncio.Event] = field(default_factory=lambda: {s: asyncio.Event() for s in SIDES})


class BranchModel(BaseChatModel):
    barrier: BranchBarrier

    @property
    def _llm_type(self):
        return 'offline-selected-branches'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError('expected an async model call')

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        request = json.loads(messages[-1].content)
        key, inputs = request['step'], request['inputs']
        self.barrier.calls[key] += 1
        if key in SIDES:
            self.barrier.entered[key].set()
            await asyncio.wait_for(self.barrier.release[key].wait(), 15)
            answer = key + ':' + inputs['mode']
        elif key == 'route':
            answer = inputs['mode']
        else:
            answer = json.dumps(inputs, sort_keys=True)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


async def run_selection(runtime, reader, barrier, mode, release_order):
    handle = await runtime.submit('fork', {'mode': mode})
    joins_after_first = None
    try:
        async with asyncio.timeout(10):
            for side in release_order:
                await barrier.entered[side].wait()
            entered = tuple(side for side in SIDES if barrier.entered[side].is_set())
            if len(release_order) == 2:
                first = release_order[0]
                barrier.release[first].set()
                while not any(n.node_key == first and n.status == 'succeeded'
                              for n in (await reader.get(handle.task_id)).nodes):
                    await asyncio.sleep(0.01)
                joins_after_first = barrier.calls['join']
            for side in release_order:
                barrier.release[side].set()
            await runtime.wait(handle.task_id)
    except BaseException:
        # Unstick the demo on failure only. Success never signals a skipped branch.
        for side in SIDES:
            barrier.release[side].set()
        raise
    return await reader.get(handle.task_id), entered, joins_after_first


async def demo():
    with TemporaryDirectory() as directory:
        policies = RuntimePolicies(model_factory=lambda name: BranchModel(barrier=barrier))
        async with open_runtime([selected_branches()], directory, policies=policies) as runtime, open_reader(directory) as reader:
            for mode, order in [('left', ('left',)), ('right', ('right',)), ('both', SIDES),
                                ('both', SIDES[::-1]), ('empty', ())]:
                barrier = BranchBarrier()
                record, entered, after_first = await run_selection(runtime, reader, barrier, mode, order)
                assert record.status == 'succeeded' and barrier.calls == Counter(['route', *order, 'join'])
                assert json.loads(record.result['report']) == {side: side + ':' + mode for side in order}
                assert set(entered) == set(order) and (len(order) < 2 or after_first == 0)
                print(mode, 'entered before release:', entered, 'release order:', order,
                      'joins after first commit:', after_first, 'final joins:', barrier.calls['join'], record.result)


if __name__ == '__main__':
    asyncio.run(demo())
