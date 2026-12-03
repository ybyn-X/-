"""Barrier proof at the real chat-model boundary, not at task submission."""
import asyncio
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from workflow_runtime import NodeSpec, RuntimePolicies, WorkflowDefinition, open_runtime


@dataclass
class PairGate:
    arrivals: set[str] = field(default_factory=set)
    both_inside: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    discovered: asyncio.Event = field(default_factory=asyncio.Event)


class SessionModel(BaseChatModel):
    gate: PairGate
    _requests: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return 'offline-session'

    def bind_tools(self, tools, **kwargs):
        return self.bind(tool_names=tuple(t.name for t in tools))

    def _generate(self, messages, **kwargs):
        raise AssertionError('expected async model call')

    async def _agenerate(self, messages, *, tool_names, **kwargs):
        marker = [m.content for m in messages if m.type == 'human'][-1]
        self._requests.append((marker, [m.model_dump() for m in messages], tool_names))
        turn = len(self._requests)
        if turn == 1:
            self.gate.arrivals.add(marker)
            if len(self.gate.arrivals) == 2:
                self.gate.both_inside.set()
            await asyncio.wait_for(self.gate.release.wait(), 10)

        call = None
        if marker == 'T1-private' and turn == 1:
            call = ('write_todos', {'todos': [{'content': marker, 'status': 'in_progress'}]})
        elif marker == 'T1-private' and turn == 2:
            call = ('tool_research', {'query': 'select:write_file'})
        elif marker == 'T1-private' and 'write_file' in tool_names:
            self.gate.discovered.set()
        elif marker == 'T2-public' and turn == 1:
            # Its next actual bind must happen AFTER T1 has seen the promoted tool.
            await asyncio.wait_for(self.gate.discovered.wait(), 10)
            call = ('list_directory', {'path': '.'})
        reply = AIMessage(content=marker) if not call else AIMessage(content='', tool_calls=[
            {'name': call[0], 'args': call[1], 'id': f'{marker}-{turn}'},
        ])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def topic(name, agent, input_adapter=lambda data: {'messages': [('user', data['marker'])]}):
    def project(state):
        return {'answer': state['messages'][-1].content, 'todos': state.get('todos', []),
                'messages': [msg.content for msg in state['messages']]}

    node = NodeSpec('reply', agent, input_adapter, project)
    return WorkflowDefinition(name, {'marker': str}, (node,), lambda outputs: {name: outputs['reply']})


async def run_pair(tmp_path, topics, submissions):
    gate = PairGate()
    models = []

    def model_factory(_):
        model = SessionModel(gate=gate)
        models.append(model)
        return model

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    async with open_runtime(topics, tmp_path / 'data', policies=RuntimePolicies(model_factory=model_factory)) as runtime:
        try:
            handles = [await runtime.submit(name, {'marker': marker}, workspace_root=workspace)
                       for name, marker in submissions]
            await asyncio.wait_for(gate.both_inside.wait(), 10)
            assert gate.arrivals == {marker for _, marker in submissions}
            for handle in handles:
                assert (await runtime.get(handle.task_id)).status == 'running'
        finally:
            gate.release.set()
        assert handles[0].task_id != handles[1].task_id
        records = [await runtime.wait(h.task_id) for h in handles]
        for record, handle in zip(records, handles, strict=True):
            assert record.task_id == handle.task_id and record.topic == handle.topic
            assert record.status == 'succeeded'
            assert record == await runtime.get(handle.task_id)
    assert len(models) == 2 and models[0] is not models[1]
    return records, {m._requests[0][0]: m._requests for m in models}


def test_same_topic_messages_todos_and_promoted_tool_stay_with_discoverer(tmp_path):
    submissions = [('desk', 'T1-private'), ('desk', 'T2-public')]
    (first, second), requests = asyncio.run(run_pair(tmp_path, [topic('desk', 'general')], submissions))
    one, two = first.result['desk'], second.result['desk']
    assert one['answer'] == 'T1-private' and two['answer'] == 'T2-public'
    assert one['todos'] == [{'content': 'T1-private', 'status': 'in_progress'}] and two['todos'] == []
    assert 'T2-public' not in str(one['messages']) and 'T1-private' not in str(two['messages'])
    first_turns, second_turns = requests['T1-private'], requests['T2-public']
    assert ['write_file' in names for _, _, names in first_turns] == [False, False, True]
    assert ['write_file' in names for _, _, names in second_turns] == [False, False]
    assert [(m['name'], m['status']) for m in first_turns[-1][1] if m['type'] == 'tool'] == [
        ('write_todos', 'success'), ('tool_research', 'success'),
    ]
    assert all('T1-private' not in str(messages) for _, messages, _ in second_turns)
    assert all('T2-public' not in str(messages) for _, messages, _ in first_turns)
    assert any(m['type'] == 'tool' and m['name'] == 'list_directory' and m['status'] == 'success'
               for m in second_turns[-1][1])


def test_different_topics_share_host_but_use_registered_agents(tmp_path):
    topics = [topic('desk', 'general'), topic('quote', 'shipping')]
    submissions = [('desk', 'T3'), ('quote', 'T4')]
    (desk, quote), requests = asyncio.run(run_pair(tmp_path, topics, submissions))
    assert desk.result['desk']['answer'] == 'T3' and quote.result['quote']['answer'] == 'T4'
    assert 'write_todos' in requests['T3'][0][2] and 'shipping_fee' not in requests['T3'][0][2]
    assert requests['T4'][0][2] == ('shipping_fee',)


def test_reusable_message_template_does_not_acquire_a_sessions_generated_id(tmp_path):
    question = HumanMessage(content='Example question', id='example')
    answer = AIMessage(content='Example answer')

    def with_example(data):
        return {'messages': [question, answer, ('user', data['marker'])]}

    submissions = [('quote', 'left'), ('quote', 'right')]
    _, requests = asyncio.run(run_pair(tmp_path, [topic('quote', 'shipping', with_example)], submissions))
    assert answer.id is None, 'LangGraph must stamp a node-local message, not the reusable template'
    assigned_ids = []
    for _, marker in submissions:
        messages = requests[marker][0][1]
        assert [(m['type'], m['content']) for m in messages[1:]] == [
            ('human', 'Example question'), ('ai', 'Example answer'), ('human', marker),
        ]
        assert messages[1]['id'] == 'example' and messages[2]['id']
        assigned_ids.append(messages[2]['id'])
    assert assigned_ids[0] != assigned_ids[1]
