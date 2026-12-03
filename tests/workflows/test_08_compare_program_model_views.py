"""Compare durable evidence with the actual requests received by an offline client."""
import asyncio
from contextlib import closing
import sqlite3
from typing import Annotated
from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import InjectedToolCallId, ToolException, tool
from langchain_core.caches import InMemoryCache
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from pydantic import AfterValidator, Field, ValidationError
from pydantic_core import PydanticCustomError

from examples.single_node_workflow import echo_definition
from workflow_runtime import RuntimePolicies, WorkflowError, open_reader, open_runtime
from workflow_runtime.sqlite_store import DATABASE

CREDENTIAL = 'synthetic-private-value-97'
HIDDEN = 'private-reasoning-not-output'
OPAQUE = 'synthetic-unlabelled-value'


def rows(label: str) -> str:
    """Produce exactly 100 lines; even the three delivered lines are not log-sized."""
    return '\n'.join([label, f'api_key={CREDENTIAL}', 'x' * 4096, *(f'undelivered-{i}' for i in range(97))])


@tool
def update_state(tool_call_id: Annotated[str, InjectedToolCallId], label: str = '') -> Command:
    """Return state control, not text that is necessarily delivered to the client."""
    content = 'from command'
    if label == 'blocks':
        content = [{'type': 'text-plain', 'text': 'inline command text'},
                   {'type': 'file', 'source_type': 'text', 'url': 'legacy inline result'},
                   {'type': 'file', 'source_type': 'url', 'url': 'https://example.invalid/private-field'},
                   {'type': 'text-plain', 'url': 'https://example.invalid/private-field'},
                   {'type': 'text-plain', 'file_id': 'private-field'},
                   {'type': 'text-plain', 'base64': 'private-field'}]
    elif label == 'atomic':
        content = [{'type': 'text', 'text': 'first'}, {'type': 'text', 'text': 'second'}]
    return Command(update={'messages': [ToolMessage(content, tool_call_id=tool_call_id)]})


def broken(label: str) -> str:
    """Raise an operational error with a synthetic secret."""
    if label == 'authorization':
        raise ValueError(f'Authorization: Token {CREDENTIAL}')
    if label == 'fatal':
        raise RuntimeError(f'fatal api_key={CREDENTIAL}')
    raise ValueError(f'recoverable api_key={CREDENTIAL}')


@tool
def converted(label: str) -> str:
    """Convert a private operational failure into generic recovery guidance."""
    raise ToolException(f'original {label}: api_key={CREDENTIAL}')


converted.handle_tool_error = 'try again'


PRIVATE_INPUT, PRIVATE_KEY, PRIVATE_CODE = (str(uuid4()) for _ in range(3))


def positive_count(value: int) -> int:
    if value < 1:
        # Custom validators can put sensitive data in codes, messages and context.
        raise PydanticCustomError(PRIVATE_CODE, 'Invalid count: {reason}', {'reason': PRIVATE_INPUT})
    return value


@tool
async def require_number(quantity: int, api_key: int = 0,
                         counts: dict[str, Annotated[int, AfterValidator(positive_count)]] | None = None) -> str:
    """Require a validated numeric quantity."""
    return str(quantity)


require_number.handle_validation_error = lambda error: 'supply a number'
render_validation = require_number.model_copy(update={'handle_validation_error': str})


class DeliveryMiddleware(AgentMiddleware):
    async def awrap_model_call(self, request, handler):
        label = next(m.content for m in request.messages if isinstance(m, HumanMessage))
        if any(isinstance(m, ToolMessage) for m in request.messages):
            if label == 'short':
                return AIMessage(content='short-circuited')
            if label == 'bind-failure':
                request.model.reject_binding = True
        messages = [m.model_copy(update={'content': '\n'.join(m.content.splitlines()[:3])})
                    if isinstance(m, ToolMessage) and isinstance(m.content, str) else m for m in request.messages]
        return await handler(request.override(messages=messages))


class RecordingModel(BaseChatModel):
    requests: list[list] = Field(default_factory=list)
    reject_binding: bool = False

    @property
    def _llm_type(self):
        return 'recording-model'

    def bind_tools(self, tools, **kwargs):
        if self.reject_binding:
            raise ValueError(f'bind failed api_key={CREDENTIAL}')
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(list(messages))
        label = next(m.content for m in messages if isinstance(m, HumanMessage))
        turn = len(self.requests)
        if not any(isinstance(m, ToolMessage) for m in messages) or turn == 2 and label in ('alpha', 'beta', 'rendered-validation'):
            name = 'broken' if label in ('recover', 'fatal', 'authorization') else 'rows'
            if label == 'converted':
                name = 'converted'
            if label in ('command', 'cached-command', 'short', 'atomic', 'blocks') or turn == 2:
                name = 'update_state'
            call = {'name': name, 'id': f'call-{turn}', 'args': {'label': label}}
            if label == 'validation':
                call = {'name': 'require_number', 'id': 'call-1', 'args': {'quantity': f'api_key={CREDENTIAL}'}}
            if turn == 1 and label in ('private-validation', 'rendered-validation'):
                name = 'require_number' if label == 'private-validation' else 'render_validation'
                call = {'name': name, 'id': 'call-1',
                        'args': {'quantity': 1, 'api_key': PRIVATE_INPUT, 'counts': {PRIVATE_KEY: 0}}}
            if label == 'todo':
                call = {'name': 'write_todos', 'id': f'plan-{OPAQUE}',
                        'args': {'todos': [{'content': f'collect {OPAQUE}', 'status': 'in_progress'}]}}
            content = f'Inventory checked.\nPlan: gather rows api_key={CREDENTIAL}' if label in ('alpha', 'beta') and turn == 1 else ''
            if label == 'cached-command':
                content = 'Plan: read state'
            answer = AIMessage(content=content, tool_calls=[call], additional_kwargs={'reasoning_content': HIDDEN})
        else:
            answer = AIMessage(content='done')
        return ChatResult(generations=[ChatGeneration(message=answer)])


async def read_pages(reader, task_id, view):
    events = []
    after = 0
    while (page := await reader.events(task_id, view=view, after_seq=after, limit=1)).events:
        event, = page.events
        assert event.task_id == task_id and event.seq > after
        events.append(event)
        after = page.next_after_seq
    assert tuple(events) == (await reader.events(task_id, view=view)).events
    return events


def configure_agent(tmp_path):
    directory = tmp_path / 'agents' / 'shipping'
    directory.mkdir(parents=True)
    (directory / 'SOUL.md').write_text('Use tools.', encoding='utf-8')
    (directory / 'config.toml').write_text(
        f'[model]\nref="{__name__}:RecordingModel"\n[tools]\nrows="{__name__}:rows"\n'
        f'update_state="{__name__}:update_state"\nbroken="{__name__}:broken"\nconverted="{__name__}:converted"\n'
        f'require_number="{__name__}:require_number"\nrender_validation="{__name__}:render_validation"\n'
        f'[[middleware]]\nref="{__name__}:DeliveryMiddleware"\n'
        '[[middleware]]\nref="middleware.tool_errors:ToolErrorMiddleware"\n'
        '[[middleware]]\nref="langchain.agents.middleware:TodoListMiddleware"\n', encoding='utf-8')


async def run_cases(tmp_path, labels, *, sensitive_values=(OPAQUE,)):
    configure_agent(tmp_path)
    models = []

    def make_model(_):
        models.append(RecordingModel())
        return models[-1]

    policies = RuntimePolicies(config_dir=tmp_path, model_factory=make_model, sensitive_values=sensitive_values)
    data = tmp_path / 'data'
    async with open_runtime([echo_definition()], data, policies=policies) as runtime:
        handles = await asyncio.gather(*(runtime.submit('echo', {'text': label}) for label in labels))
        await asyncio.gather(*(runtime.wait(handle.task_id) for handle in handles))
    cases = []
    async with open_reader(data) as reader:
        for handle, label in zip(handles, labels, strict=True):
            record = await reader.get(handle.task_id)
            node, = record.nodes
            program, model = [await read_pages(reader, handle.task_id, view) for view in ('program', 'model')]
            client, = [m for m in models if any(isinstance(msg, HumanMessage) and msg.content == label
                                                for msg in m.requests[0])]
            assert not any(value in repr((record, program, model)) for value in (CREDENTIAL, OPAQUE, HIDDEN))
            assert all(e.node_run_id == node.node_run_id for e in program + model if e.call_ref or e.round_id)
            cases.append((record, program, model, client.requests))
    return cases


def test_full_result_and_repeated_trimmed_requests_by_task_and_call(tmp_path):
    cases = asyncio.run(run_cases(tmp_path, ['alpha', 'beta']))
    assert cases[0][0].nodes[0].node_run_id != cases[1][0].nodes[0].node_run_id
    for label, (record, program, model, requests) in zip(('alpha', 'beta'), cases, strict=True):
        assert record.status == 'succeeded'
        raw, = [e for e in program if e.kind == 'tool.result' and e.call_ref == 'call-1']
        assert raw.payload == {'tool_name': 'rows', 'result_type': 'text', 'line_count': 100}
        assert raw.layer == 'tool' and raw.source == 'program' and not raw.model and raw.round_id == 1
        assert 'undelivered-' not in repr(program + model)
        feedback = [e for e in model if e.kind == 'model.feedback' and e.call_ref == raw.call_ref]
        assert [e.round_id for e in feedback] == [2, 3]
        for event in feedback:
            delivered, = [m for m in requests[event.round_id - 1] if isinstance(m, ToolMessage) and m.tool_call_id == raw.call_ref]
            assert delivered.content == '\n'.join(rows(label).splitlines()[:3])
            assert event.payload['text'] == delivered.content.replace(CREDENTIAL, '[REDACTED]')
            assert event in program and event.program and event.model and event.source == 'middleware'
        plan, = [e for e in model if e.kind == 'model.plan']
        assert plan.round_id == 1 and plan.payload == {'phase': 'output', 'summary': 'gather rows api_key=[REDACTED]'}


@pytest.mark.parametrize(('label', 'status', 'turns'), [('short', 'succeeded', 1), ('bind-failure', 'failed', 1),
                                                        ('command', 'succeeded', 2)])
def test_tool_completion_is_not_delivery(tmp_path, label, status, turns):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, [label]))
    assert record.status == status and len(requests) == turns
    result, = [e for e in program if e.kind == 'tool.result']
    assert result.call_ref == 'call-1' and result.payload['result_type'] == ('text' if label == 'bind-failure' else 'command')
    feedback = [e for e in model if e.kind == 'model.feedback']
    assert not any(e.kind == 'model.plan' for e in model)
    if label == 'command':
        event, = feedback
        assert (event.round_id, event.call_ref, event.payload['text']) == (2, result.call_ref, requests[-1][-1].content)
    else:
        assert feedback == []


@pytest.mark.parametrize('label', ['recover', 'fatal'])
def test_original_exception_is_program_only(tmp_path, label):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, [label]))
    error, = [e for e in program if e.kind == 'tool.error']
    assert error.call_ref == 'call-1' and error.round_id == 1 and not error.model and error not in model
    assert '[REDACTED]' in error.payload['detail']
    feedback = [e for e in model if e.kind == 'model.feedback']
    if label == 'recover':
        assert record.status == 'succeeded' and error.payload['error_type'] == 'ValueError'
        seen, = feedback
        assert seen in program and seen.round_id == 2 and seen.call_ref == error.call_ref
        assert seen.payload['text'] == requests[1][-1].content.replace(CREDENTIAL, '[REDACTED]')
        assert seen.payload['text'] != error.payload['detail']
    else:
        assert record.status == 'failed' and record.failure and error.payload['error_type'] == 'RuntimeError'
        assert feedback == [] and len(requests) == 1


def test_explicit_todo_output_and_opaque_secret_in_reference(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['todo']))
    assert record.status == 'succeeded'
    choice, = [e for e in model if e.kind == 'model.tool_choice']
    plan, = [e for e in model if e.kind == 'model.plan']
    seen, = [e for e in model if e.kind == 'model.feedback']
    result, = [e for e in program if e.kind == 'tool.result']
    assert plan.round_id == choice.round_id == 1 and seen.round_id == 2
    assert choice.payload == {'phase': 'output', 'tool_name': 'write_todos'}
    assert plan.payload == {'phase': 'output', 'summary': 'collect [REDACTED]'}
    delivered = requests[1][-1]
    assert OPAQUE in delivered.tool_call_id and OPAQUE in delivered.content
    assert plan.call_ref == choice.call_ref == result.call_ref == seen.call_ref != delivered.tool_call_id
    assert seen.payload == {'phase': 'input', 'text': delivered.content.replace(OPAQUE, '[REDACTED]')}


def test_authorization_unknown_scheme_in_error_and_delivered_feedback(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['authorization']))
    assert record.status == 'succeeded' and CREDENTIAL in requests[1][-1].content
    error, = [e for e in program if e.kind == 'tool.error']
    assert error.payload['detail'] == 'Authorization: [REDACTED]'
    feedback, = [e for e in model if e.kind == 'model.feedback']
    delivered = requests[1][-1].content
    assert delivered.splitlines()[-1] == 'Correct the input or choose another approach.'
    assert feedback in program and feedback.payload['text'] == delivered.replace(f'Token {CREDENTIAL}', '[REDACTED]')


def test_inline_plaintext_command_blocks_only(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['blocks']))
    assert record.status == 'succeeded'
    blocks = requests[1][-1].content
    assert blocks[0] == {'type': 'text-plain', 'text': 'inline command text'}
    assert blocks[1]['type'] == 'text-plain' and blocks[1]['text'] == 'legacy inline result'
    events = [e for e in model if e.kind == 'model.feedback']
    assert [(event.round_id, event.payload['text']) for event in events] == [(2, block['text']) for block in blocks[:2]]
    assert 'private-field' not in repr((program, model))


def test_builtin_tool_error_conversion_keeps_original_program_only(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['converted']))
    assert record.status == 'succeeded'
    original, = [e for e in program if e.kind == 'tool.error']
    delivered, = [e for e in model if e.kind == 'model.feedback']
    assert original.payload == {'tool_name': 'converted', 'error_type': 'ToolException',
                                'detail': 'original converted: api_key=[REDACTED]'}
    assert original.call_ref == delivered.call_ref == 'call-1' and (original.round_id, delivered.round_id) == (1, 2)
    assert original not in model and original.payload['detail'] not in repr(model)
    assert requests[1][-1].status == 'error' and requests[1][-1].content == delivered.payload['text'] == 'try again'


def test_native_validation_handler_receives_exception_and_keeps_its_feedback(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['validation']))
    assert record.status == 'succeeded'
    original, = [e for e in program if e.kind == 'tool.error']
    delivered, = [e for e in model if e.kind == 'model.feedback']
    assert original.payload['error_type'] == 'ValidationError' and '[REDACTED]' in original.payload['detail']
    assert original not in model and original.call_ref == delivered.call_ref == 'call-1'
    assert requests[1][-1].content == delivered.payload['text'] == 'supply a number'


@pytest.mark.parametrize('include_credential', [False, True], ids=['schema-field', 'redacted-crop'])
def test_fixed_validation_guidance_matches_delivered_input(tmp_path, monkeypatch, include_credential):
    literal = 'Supply an integer for quantity.'
    if include_credential:
        literal += f'\napi_key={CREDENTIAL}\nUse digits.\nThis fourth line is not delivered.'
    monkeypatch.setattr(require_number, 'handle_validation_error', literal)
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['validation'], sensitive_values=()))
    assert record.status == 'succeeded'
    delivered = [(i, msg) for i, batch in enumerate(requests, 1) for msg in batch if isinstance(msg, ToolMessage)]
    assert [(i, msg.tool_call_id) for i, msg in delivered] == [(2, 'call-1')]
    client_text = delivered[0][1].content
    actual_matches_crop = client_text == '\n'.join(literal.splitlines()[:3])
    assert actual_matches_crop
    expected = client_text.replace(CREDENTIAL, '[REDACTED]')
    matches = []
    for view in (program, model):
        feedback = [e for e in view if e.kind == 'model.feedback']
        assert [(e.round_id, e.call_ref, e.node_run_id) for e in feedback] == [(2, 'call-1', record.nodes[0].node_run_id)]
        matches.append(feedback[0].payload == {'phase': 'input', 'text': expected})
    assert matches == [True, True]


def test_native_validation_error_persists_only_safe_structure(tmp_path):
    (record, program, model, requests), = asyncio.run(run_cases(tmp_path, ['private-validation'], sensitive_values=()))
    assert record.status == 'succeeded'
    original, = [e for e in program if e.kind == 'tool.error']
    delivered, = [e for e in model if e.kind == 'model.feedback']
    assert original not in model and original.call_ref == delivered.call_ref == 'call-1'
    assert requests[1][-1].content == delivered.payload['text'] == 'supply a number'
    # Report only the leak verdict, never the synthetic input or stored error text.
    leaked = any(marker in repr(item) for marker in (PRIVATE_INPUT, PRIVATE_KEY, PRIVATE_CODE)
                 for item in (record, program, model, original.payload['detail']))
    assert not leaked, 'validation evidence disclosed an input, dynamic key or custom code'
    assert original.payload == {'tool_name': 'require_number', 'error_type': 'ValidationError',
                                'detail': '[REDACTED]', 'validation_codes': ['int_parsing', 'validation_error']}


def test_rendered_validation_feedback_is_private_on_every_delivery(tmp_path):
    rendered, control = asyncio.run(run_cases(tmp_path, ['rendered-validation', 'private-validation'],
                                              sensitive_values=()))
    record, program, model, requests = rendered
    node = record.nodes[0].node_run_id
    assert record.status == 'succeeded' and len(requests) == 3
    error, = [e for e in program if e.kind == 'tool.error']
    assert (error.node_run_id, error.call_ref, error.round_id) == (node, 'call-1', 1)
    assert error.payload['validation_codes'] == ['int_parsing', 'validation_error']
    markers = (PRIVATE_INPUT, PRIVATE_KEY, PRIVATE_CODE)
    program_error_safe = not any(marker in repr(error) for marker in markers)
    assert program_error_safe

    # Compare to the configured str(exc) followed by the test middleware's actual crop.
    with pytest.raises(ValidationError) as invalid:
        require_number.args_schema.model_validate({'quantity': 1, 'api_key': PRIVATE_INPUT, 'counts': {PRIVATE_KEY: 0}})
    clipped = '\n'.join(str(invalid.value).splitlines()[:3])
    actual = [(i, msg) for i, batch in enumerate(requests, 1) for msg in batch
              if isinstance(msg, ToolMessage) and msg.tool_call_id == 'call-1']
    assert [i for i, _ in actual] == [2, 3]
    unchanged_client_input = all(msg.content == clipped and PRIVATE_INPUT in msg.content for _, msg in actual)
    assert unchanged_client_input

    for view in (program, model):
        feedback = [e for e in view if e.kind == 'model.feedback']
        assert [(e.node_run_id, e.call_ref, e.round_id) for e in feedback] == [
            (node, 'call-1', 2), (node, 'call-1', 3), (node, 'call-2', 3)]
        # Report booleans/counts only on failure; never print the stored diagnostic.
        control_visible = feedback[-1].payload['text'] == 'from command'
        assert control_visible
    other_record, _, other_view, _ = control
    assert other_record.nodes[0].node_run_id != node
    other_feedback, = [e for e in other_view if e.kind == 'model.feedback']
    other_visible = other_feedback.call_ref == 'call-1' and other_feedback.payload['text'] == 'supply a number'
    assert other_visible
    disclosures = [any(marker in repr(view) for marker in markers) for view in (program, model)]
    assert disclosures == [False, False]
    projected = [e.payload == {'phase': 'input', 'text': '[REDACTED]'} for e in model
                 if e.kind == 'model.feedback' and e.call_ref == 'call-1']
    assert projected == [True, True]


def test_cache_replay_correlates_tool_without_claiming_client_delivery(tmp_path):
    configure_agent(tmp_path)
    cache = InMemoryCache()
    clients = []

    def make_model(_):
        clients.append(RecordingModel(cache=cache))
        return clients[-1]

    async def scenario():
        policies = RuntimePolicies(config_dir=tmp_path, model_factory=make_model)
        async with open_runtime([echo_definition()], tmp_path, policies=policies) as runtime:
            origins = []
            for _ in range(3):
                handle = await runtime.submit('echo', {'text': 'cached-command'})
                record = await runtime.wait(handle.task_id)
                assert record.status == 'succeeded' and record.result == {'answer': 'done'}
                async with open_reader(tmp_path) as reader:
                    program = await read_pages(reader, handle.task_id, 'program')
                    result, = [e for e in program if e.kind == 'tool.result']
                    assert result.node_run_id == record.nodes[0].node_run_id and result.call_ref == 'call-1'
                    assert result.payload == {'tool_name': 'update_state', 'result_type': 'command'}
                    origins.append(result.round_id)
                    model = await read_pages(reader, handle.task_id, 'model')
                    expected = []
                    for request in clients[-1].requests:
                        if isinstance(request[-1], ToolMessage):
                            expected.append((2, 'model.feedback'))
                        else:
                            expected.extend([(1, 'model.plan'), (1, 'model.tool_choice')])
                    assert [(e.round_id, e.kind) for e in model] == expected
                    seen = [e.payload['text'] for e in model if e.kind == 'model.feedback']
                    delivered = [m.content for request in clients[-1].requests for m in request if isinstance(m, ToolMessage)]
                    assert seen == delivered
        # A replayed first turn carries cached usage metadata, so the next
        # turn's cache key warms separately before the fully cached third task.
        assert [len(client.requests) for client in clients] == [2, 1, 0]
        assert origins == [1, 1, 1]

    asyncio.run(scenario())


def test_second_feedback_write_failure_never_exposes_partial_round(tmp_path):
    configure_agent(tmp_path)
    client = RecordingModel()

    async def scenario():
        policies = RuntimePolicies(config_dir=tmp_path, model_factory=lambda _: client)
        async with open_runtime([echo_definition()], tmp_path, policies=policies) as runtime:
            with closing(sqlite3.connect(tmp_path / DATABASE)) as db:
                db.execute('''CREATE TRIGGER fail_second BEFORE INSERT ON events
                    WHEN NEW.kind='model.feedback' AND json_extract(NEW.payload, '$.text')='second'
                    BEGIN SELECT RAISE(ABORT, 'second feedback write failed'); END''')
            handle = await runtime.submit('echo', {'text': 'atomic'})
            with pytest.raises(WorkflowError, match='STORE_UNAVAILABLE'):
                await runtime.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            for view in ('program', 'model'):
                assert not any(e.kind == 'model.feedback' for e in await read_pages(reader, handle.task_id, view))
        assert len(client.requests) == 2 and client.requests[1][-1].content[1]['text'] == 'second'

    asyncio.run(scenario())
