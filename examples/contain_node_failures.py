"""Offline tool recovery and same-topic failure isolation: python -m examples.contain_node_failures."""
import asyncio
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from workflow_runtime import (
    EdgeSpec, InputBinding, NodeSpec, RuntimeLimits, RuntimePolicies, WorkflowDefinition, open_reader, open_runtime,
)


class FailureGates:
    def __init__(self):
        self.late_started = Event()
        self.allow_late = Event()
        self.late_returned = Event()
        self.peer_started = Event()
        self.allow_peer = Event()
        self.allow_failure = Event()
        self.calls = []
        self.feedback = []


def wait_at(gate: Event):
    if not gate.wait(15):
        raise TimeoutError('demo barrier was not released')


class FailureModel(BaseChatModel):
    gates: FailureGates

    @property
    def _llm_type(self):
        return 'offline-failure-isolation'

    def bind_tools(self, tools, **kwargs):
        return self.bind()

    def _generate(self, messages, **kwargs):
        session, node, inputs = json.loads(next(m.content for m in messages if isinstance(m, HumanMessage)))
        self.gates.calls.append((session, node))
        last = messages[-1]
        if node == 'save' and session != 'T2':
            # Change the argument only on receiving the error for our own invalid call.
            if isinstance(last, ToolMessage):
                self.gates.feedback.append((session, last.tool_call_id, last.status, last.content))
            if isinstance(last, HumanMessage):
                ref, path = 'invalid', '../note.txt'
            elif last.status == 'error' and last.tool_call_id == session + '-invalid':
                ref, path = 'corrected', 'note.txt'
            elif last.status == 'success' and last.tool_call_id == session + '-corrected':
                if session == 'T1':
                    wait_at(self.gates.allow_failure)
                    raise RuntimeError('private T1 exception: token=demo-only-value')
                return self._reply(AIMessage(content=last.content))
            else:
                raise AssertionError('unexpected tool response')
            msg = AIMessage(content='', tool_calls=[{'id': session + '-' + ref, 'name': 'write',
                                                     'args': {'path': path, 'content': session}}])
        else:
            if (session, node) == ('T1', 'check'):
                self.gates.late_started.set()
                wait_at(self.gates.allow_late)
                self.gates.late_returned.set()
            if (session, node) == ('T2', 'save'):
                self.gates.peer_started.set()
                wait_at(self.gates.allow_peer)
            answer = '/'.join([inputs['save'], inputs['check']]) if node == 'join' else session + ':' + node
            msg = AIMessage(content=answer)
        return self._reply(msg)

    @staticmethod
    def _reply(msg):
        return ChatResult(generations=[ChatGeneration(message=msg)])


def definitions():
    def node(key, *parents):
        bindings = (InputBinding('session', 'session'), *(InputBinding(p, 'answer', p) for p in parents))
        return NodeSpec(key, 'pi', lambda inputs: {'messages': [('user', json.dumps([inputs['session'], key, inputs]))]},
                        lambda state: {'answer': state['messages'][-1].content}, bindings, ('answer',))

    save = node('save')
    return (WorkflowDefinition('save', {'session': str}, (save,), lambda out: out['save']),
            WorkflowDefinition('verify', {'session': str}, (save, node('check'), node('join', 'save', 'check')),
                               lambda out: out['join'], edges=(EdgeSpec('save', 'join'), EdgeSpec('check', 'join'))))


async def run_cases(directory: Path):
    data = directory / 'data'
    gates = FailureGates()
    policies = RuntimePolicies(model_factory=lambda _: FailureModel(gates=gates))
    async with open_runtime(definitions(), data, RuntimeLimits(4, 4), policies) as runtime, open_reader(data) as reader:
        async def submit(topic, session):
            workspace = directory / session
            workspace.mkdir()
            return (await runtime.submit(topic, {'session': session}, workspace_root=workspace)).task_id

        async with asyncio.timeout(12):
            try:
                recovered_id = await submit('save', 'single')
                recovered = await runtime.wait(recovered_id)
                failed_id = await submit('verify', 'T1')
                await asyncio.to_thread(wait_at, gates.late_started)
                peer_id = await submit('verify', 'T2')
                await asyncio.to_thread(wait_at, gates.peer_started)
                gates.allow_failure.set()
                await runtime.wait(failed_id)
                before_release = await reader.get(failed_id)
                assert before_release.status == 'failed' and not gates.late_returned.is_set()
                gates.allow_peer.set()
                peer = await runtime.wait(peer_id)
                assert peer.status == 'succeeded' and not gates.late_returned.is_set()
            finally:
                gates.allow_failure.set()
                gates.allow_peer.set()
                gates.allow_late.set()
    # The host has drained the real blocking call and its completion event.
    async with open_reader(data) as reader:
        failed = await reader.get(failed_id)
        assert failed == before_release and gates.late_returned.is_set()
        return recovered, failed, peer, gates


async def demo():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        recovered, failed, peer, gates = await run_cases(directory)
        async with open_reader(directory / 'data') as reader:
            errors = [e.call_ref for e in (await reader.events(recovered.task_id, view='program')).events
                      if e.kind == 'tool.error']
        print('Single client feedback:', [(ref, status, text) for session, ref, status, text in gates.feedback
                                           if session == 'single'])
        print('Single:', recovered.status, recovered.result, 'recorded tool errors:', errors)
        print('T1 after late return:', failed.status, failed.failure, 'join calls:', Counter(gates.calls)['T1', 'join'])
        print('T2:', peer.status, peer.result)


if __name__ == '__main__':
    asyncio.run(demo())
