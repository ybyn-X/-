"""A real offline Agent crosses model I/O and spawned CPU boundaries (python -m examples.cpu_isolation)."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Annotated, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from examples.single_node_workflow import echo_definition
from workflow_runtime import RuntimeLimits, RuntimePolicies, open_reader, open_runtime


# Only this synthetic kernel uses a probe. Its callers cannot choose a path or import target.
PROBE_DIR = 'WORKFLOW_CPU_DEMO_PROBE'
KERNEL = 'examples.cpu_isolation:sum_squares'


def sum_squares(label: Literal['A', 'B', 'C'], count: Annotated[int, Field(ge=1, le=10000)]) -> dict:
    """Sum the squares of 1 through count."""
    directory = Path(os.environ[PROBE_DIR])
    with (directory / f'entered-{label}').open('a', encoding='utf-8') as probe:
        probe.write(f'{os.getpid()}\n')
    deadline = time.monotonic() + 30
    while not (directory / 'release').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('CPU release')
        time.sleep(.01)
    return {'sum': sum(i*i for i in range(1, count+1)), 'pid': os.getpid(), 'start': multiprocessing.get_start_method()}


@dataclass
class Gates:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    allow_tool: asyncio.Event = field(default_factory=asyncio.Event)
    model_entered: asyncio.Event = field(default_factory=asyncio.Event)
    release_model: asyncio.Event = field(default_factory=asyncio.Event)


gates: ContextVar[Gates] = ContextVar('cpu_demo_gates')


class ToolReady(AgentMiddleware):
    async def awrap_tool_call(self, request, handler):
        gate = gates.get()
        gate.ready.set()
        await asyncio.wait_for(gate.allow_tool.wait(), 30)
        return await handler(request)


class CalculatorModel(BaseChatModel):
    @property
    def _llm_type(self):
        return 'offline-calculator'

    def bind_tools(self, tools, **kwargs):
        assert 'calculate' in [t.name for t in tools]
        return self.bind()

    def _generate(self, messages, **kwargs):
        raise AssertionError('host async model expected')

    async def _agenerate(self, messages, **kwargs):
        label = next(m.content for m in messages if isinstance(m, HumanMessage))
        if isinstance(messages[-1], ToolMessage):
            reply = AIMessage(content=messages[-1].content)
        elif label == 'held-io':
            gate = gates.get()
            gate.model_entered.set()
            await asyncio.wait_for(gate.release_model.wait(), 30)
            reply = AIMessage(content='released')
        elif label == 'ready-io':
            reply = AIMessage(content='independent model completed')
        else:
            reply = AIMessage(content='', tool_calls=[{'id': 'calc-1', 'name': 'calculate',
                                                       'args': {'label': label, 'count': 5}}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


@contextmanager
def fixture(directory: Path, kernel: str = KERNEL, model_factory=CalculatorModel):
    agent = directory / 'agents' / 'shipping'
    agent.mkdir(parents=True)
    (agent / 'SOUL.md').write_text('Compute the sum.', encoding='utf-8')
    (agent / 'config.toml').write_text(
        '[model]\nref="examples.cpu_isolation:CalculatorModel"\n[tools.calculate]\nkind="factory"\n'
        f'ref="workflow_runtime.cpu_tools:cpu_tool"\nkernel="{kernel}"\n'
        '[[middleware]]\nref="examples.cpu_isolation:ToolReady"\n', encoding='utf-8')
    gate = Gates()
    token = gates.set(gate)
    old = os.environ.get(PROBE_DIR)
    os.environ[PROBE_DIR] = str(directory)
    try:
        yield gate, RuntimePolicies(config_dir=directory, model_factory=lambda _: model_factory())
    finally:
        gates.reset(token)
        if old is None:
            del os.environ[PROBE_DIR]
        else:
            os.environ[PROBE_DIR] = old


async def wait_for_entry(directory: Path, label: str):
    async with asyncio.timeout(25):
        while not (directory / f'entered-{label}').exists():
            await asyncio.sleep(.01)


async def demo_case(directory: Path):
    data = directory / 'data'
    with fixture(directory) as (gate, policies):
        async with open_runtime([echo_definition()], data, RuntimeLimits(1, 1, 1, 1), policies) as rt:
            async def submit(label):
                return (await rt.submit('echo', {'text': label})).task_id

            cpu = await submit('A')
            try:
                await asyncio.wait_for(gate.ready.wait(), 10)
                io = await submit('held-io')
                await asyncio.wait_for(gate.model_entered.wait(), 10)
                gate.allow_tool.set()  # Already-chosen tool needs no more model I/O to start.
                await wait_for_entry(directory, 'A')
                print('CPU kernel entered while the model held the only I/O slot')
                gate.release_model.set()
                assert (await rt.wait(io)).status == 'succeeded'
                other = await submit('ready-io')
                assert (await asyncio.wait_for(rt.wait(other), 10)).result == {'answer': 'independent model completed'}
                print('Independent model completed before releasing the only CPU slot')
            finally:
                gate.allow_tool.set()
                gate.release_model.set()
                (directory / 'release').touch()
            record = await rt.wait(cpu)
    async with open_reader(data) as reader:
        assert record == await reader.get(cpu)
        finished = [e for e in (await reader.events(cpu, view='program')).events if e.kind == 'work.finished']
        assert [e.payload['resource'] for e in finished] == ['io', 'cpu', 'io']
        answer = json.loads(record.result['answer'])
        assert answer['sum'] == 55 and answer['pid'] != os.getpid() and answer['start'] == 'spawn'
        print(cpu, 'host', os.getpid(), 'answer', answer, 'CPU timings', finished[1].payload)
    return record


if __name__ == '__main__':
    # Import the canonical module so config refs and this driver use the same host-only gates.
    from examples.cpu_isolation import demo_case
    with TemporaryDirectory() as tmp:
        asyncio.run(demo_case(Path(tmp)))
