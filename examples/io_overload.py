"""Offline I/O saturation at real model and tool boundaries: python -m examples.io_overload."""
import asyncio
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from typing import Literal

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from examples.single_node_workflow import echo_definition
from workflow_runtime import RuntimeLimits, RuntimePolicies, open_reader, open_runtime


class Gates:
    def __init__(self, stage, fixture_dir: Path):
        self.fixture_dir = fixture_dir
        self.stage = stage
        self.loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.release_model = asyncio.Event()
        self.release_tool = threading.Event()
        self.tool_ready = {label: asyncio.Event() for label in 'ABC'}
        self.allow_tool = {label: asyncio.Event() for label in 'ABC'}
        self.calls = []
        self.threads = []
        self.feedback = []


gates: ContextVar[Gates] = ContextVar('io_demo_gates')


def read_item(label: Literal['A', 'B', 'C']) -> str:
    """Read a fixture after the test releases the blocking device."""
    gate = gates.get()
    gate.calls.append(label)
    gate.threads.append(threading.current_thread().name)
    gate.loop.call_soon_threadsafe(gate.entered.set)
    if not gate.release_tool.wait(15):
        raise TimeoutError('tool gate')
    return (gate.fixture_dir / f'{label}.txt').read_text(encoding='utf-8')


class ReadyTool(AgentMiddleware):
    async def awrap_tool_call(self, request, handler):
        label = request.tool_call['args']['label']
        gate = gates.get()
        gate.tool_ready[label].set()
        await asyncio.wait_for(gate.allow_tool[label].wait(), 15)
        return await handler(request)


class ScriptedModel(BaseChatModel):
    @property
    def _llm_type(self):
        return 'io-demo'

    def bind_tools(self, tools, **kwargs):
        return self.bind()

    def _generate(self, messages, **kwargs):
        raise AssertionError('native async client expected')

    async def _agenerate(self, messages, **kwargs):
        gate = gates.get()
        label = next(m.content for m in messages if isinstance(m, HumanMessage))
        reply = AIMessage(content=label)
        if gate.stage == 'model':
            assert asyncio.get_running_loop() is gate.loop
            gate.calls.append(label)
            gate.entered.set()
            await asyncio.wait_for(gate.release_model.wait(), 15)
        elif isinstance(messages[-1], ToolMessage):
            gate.feedback.append((label, messages[-1].content, messages[-1].status))
        else:
            reply = AIMessage(content='', tool_calls=[{'name': 'read_item', 'id': 'call-1', 'args': {'label': label}}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


async def wait_for_queue(reader, task_id):
    async with asyncio.timeout(10):
        while True:
            events = (await reader.events(task_id, view='program')).events
            if any(e.kind == 'work.queued' for e in events):
                return


async def demo_case(directory: Path, stage: str):
    gate = Gates(stage, directory)
    directory.mkdir(parents=True, exist_ok=True)
    for label in 'ABC':
        (directory / f'{label}.txt').write_text(label, encoding='utf-8')
    agent = directory / 'agents' / 'shipping'
    agent.mkdir(parents=True)
    (agent / 'SOUL.md').write_text('Read the fixture.', encoding='utf-8')
    (agent / 'config.toml').write_text(
        f'[model]\nref="{__name__}:ScriptedModel"\n[tools]\nread_item="{__name__}:read_item"\n'
        f'[[middleware]]\nref="{__name__}:ReadyTool"\n'
        '[[middleware]]\nref="middleware.tool_errors:ToolErrorMiddleware"\n', encoding='utf-8')
    token = gates.set(gate)
    try:
        policies = RuntimePolicies(config_dir=directory, model_factory=lambda _: ScriptedModel())
        data = directory / 'data'
        async with open_runtime([echo_definition()], data, RuntimeLimits(1, 1), policies) as rt, open_reader(data) as reader:
            handles = {}
            async def submit(label):
                handles[label] = await rt.submit('echo', {'text': label})

            try:
                if stage == 'tool':
                    # Prepare each session's actual tool call before competing for the
                    # shared slot. Otherwise an earlier *model* may correctly be busy.
                    for label in 'ABC':
                        await submit(label)
                        await asyncio.wait_for(gate.tool_ready[label].wait(), 10)

                for label in 'ABC':
                    if stage == 'model':
                        await submit(label)
                    else:
                        gate.allow_tool[label].set()
                    if label == 'A':
                        await asyncio.wait_for(gate.entered.wait(), 10)
                    elif label == 'B':
                        await wait_for_queue(reader, handles[label].task_id)
                third = await asyncio.wait_for(rt.wait(handles['C'].task_id), 10)
                assert third == await reader.get(handles['C'].task_id)
                assert third.status == 'failed' and third.failure['code'] == 'RESOURCE_BUSY'
                assert gate.calls == ['A']
                for label, state in [('A', 'work.admitted'), ('B', 'work.queued')]:
                    events = (await reader.events(handles[label].task_id, view='program')).events
                    work = [e for e in events if e.layer == 'dispatch' and e.payload['stage'] == stage]
                    finished = {e.work_id for e in work if e.kind == 'work.finished'}
                    assert [e.kind for e in work if e.work_id not in finished] == [state]
                print(stage, 'before release: entered=A, queued=B,', third.task_id, third.failure)
            finally:
                gate.release_tool.set()
                gate.release_model.set()
                for latch in gate.allow_tool.values():
                    latch.set()
            for label in 'AB':
                record = await asyncio.wait_for(rt.wait(handles[label].task_id), 10)
                assert record.status == 'succeeded' and record.result == {'answer': label}
            assert gate.calls == ['A', 'B']
            print(stage, 'after release:', gate.calls)
        return data, handles, gate
    finally:
        gates.reset(token)


async def demo():
    with TemporaryDirectory() as tmp:
        for stage in ('model', 'tool'):
            await demo_case(Path(tmp) / stage, stage)


if __name__ == '__main__':
    asyncio.run(demo())
