"""Exercise declaration, binding and lineage at the public runtime/model boundaries."""
import asyncio
from dataclasses import replace
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from workflow_runtime import (
    EdgeSpec, InputBinding, NodeSpec, RuntimePolicies, WorkflowDefinition, open_reader, open_runtime,
)


def input_message(selected):
    # Serialize *everything* handed to the adapter so accidental overdelivery is observable.
    return {'messages': [('user', json.dumps(selected))]}


def chain():
    extract = NodeSpec('extract', 'shipping', input_message,
                       lambda state: json.loads(state['messages'][-1].content),
                       input_bindings=(InputBinding('document', 'text'),),
                       output_fields=('summary', 'private', 'citation'))
    summarize = NodeSpec('summarize', 'general', input_message,
                         lambda state: {'report': state['messages'][-1].content},
                         input_bindings=(InputBinding('excerpt', 'summary', 'extract'),), output_fields=('report',))
    # The edge, not the declaration order, determines which Agent runs first.
    return WorkflowDefinition('reports', {'text': str, 'ignored': str}, (summarize, extract),
                              lambda outputs: outputs['summarize'], edges=(EdgeSpec('extract', 'summarize'),))


@pytest.fixture
def model_probe():
    received = {'shipping': [], 'general': []}

    class Script(BaseChatModel):
        agent_name: str

        @property
        def _llm_type(self):
            return 'offline-extract-summarize'

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            received[self.agent_name].append([m.model_dump() for m in messages])
            selected = json.loads(next(m.content for m in messages if m.type == 'human'))
            if self.agent_name == 'shipping' and messages[-1].type == 'human':
                message = AIMessage(content='', tool_calls=[{'name': 'shipping_fee', 'args': {'subtotal_yuan': 100},
                                                             'id': 'extract-only-call'}])
            elif self.agent_name == 'shipping':
                assert messages[-1].type == 'tool' and messages[-1].content == '0 元'
                message = AIMessage(content=json.dumps({'summary': selected['document'].partition(':')[0],
                                                        'private': 'EXTRACT-PRIVATE', 'debug': 'UNDECLARED-DEBUG'}))
            else:
                message = AIMessage(content='report: ' + selected['excerpt'])
            return ChatResult(generations=[ChatGeneration(message=message)])

    return RuntimePolicies(model_factory=lambda name: Script(agent_name=name)), received


def test_actual_model_receives_only_bound_summary_and_lineage_is_task_local(tmp_path, model_probe):
    policies, received = model_probe
    definition = chain()

    async def scenario():
        async with open_runtime([definition], tmp_path, policies=policies) as runtime:
            handles = {word: await runtime.submit('reports', {'text': word + ':UPSTREAM-HISTORY',
                                                               'ignored': 'TASK-PRIVATE'}, workspace_root=tmp_path)
                       for word in ('alpha', 'beta')}
            for handle in handles.values():
                assert (await runtime.wait(handle.task_id)).status == 'succeeded'
        ids = set()
        async with open_reader(tmp_path) as reader:
            for word, handle in handles.items():
                record = await reader.get(handle.task_id)
                assert record.result == {'report': 'report: ' + word}
                extract, summarize = record.nodes
                assert extract.output == {'summary': word, 'private': 'EXTRACT-PRIVATE'}
                assert summarize.output == record.result
                assert handle.task_id == extract.task_id == summarize.task_id
                assert extract.parent_run_ids == [] and summarize.parent_run_ids == [extract.node_run_id]
                ids.update([extract.node_run_id, summarize.node_run_id])
        assert len(ids) == 4

    asyncio.run(scenario())
    assert len(received['shipping']) == 4 and len(received['general']) == 2
    assert 'TASK-PRIVATE' not in repr(received['shipping'])
    assert sorted(json.loads(request[-1]['content'])['excerpt'] for request in received['general']) == ['alpha', 'beta']
    for request in received['general']:
        for forbidden in ('EXTRACT-PRIVATE', 'UNDECLARED-DEBUG', 'UPSTREAM-HISTORY', 'TASK-PRIVATE', 'extract-only-call'):
            assert forbidden not in repr(request)
        assert [m['type'] for m in request if m['type'] != 'system'] == ['human']
        assert json.loads(request[-1]['content']).keys() == {'excerpt'}


def test_missing_required_artifact_fails_original_task_before_downstream_model(tmp_path, model_probe):
    policies, received = model_probe
    definition = chain()
    summarize, extract = definition.nodes
    summarize = replace(summarize, input_bindings=(InputBinding('excerpt', 'citation', 'extract'),))

    async def scenario():
        async with open_runtime([replace(definition, nodes=(extract, summarize))], tmp_path, policies=policies) as host:
            handle = await host.submit('reports', {'text': 'alpha', 'ignored': 'ignored'}, workspace_root=tmp_path)
            await host.wait(handle.task_id)
        async with open_reader(tmp_path) as reader:
            record = await reader.get(handle.task_id)
        assert record.status == 'failed' and record.result is None
        upstream, failed = record.nodes
        assert upstream.status == 'succeeded' and failed.status == 'failed'
        assert upstream.task_id == failed.task_id == handle.task_id
        assert failed.parent_run_ids == [upstream.node_run_id]
        assert record.failure == {'code': 'BINDING_ERROR', 'node_key': 'summarize', 'node_run_id': failed.node_run_id,
                                  'source_node': 'extract', 'field': 'citation', 'input_name': 'excerpt'}

    asyncio.run(scenario())
    assert len(received['shipping']) == 2 and not received['general']


def test_explicit_merge_receives_values_in_binding_order(tmp_path, model_probe):
    policies, received = model_probe
    definition = chain()
    summarize, extract = definition.nodes
    summarize = replace(summarize, input_bindings=(*summarize.input_bindings, InputBinding('excerpt', 'ignored')),
                        merge_rules={'excerpt': '+'.join})

    async def scenario():
        async with open_runtime([replace(definition, nodes=(extract, summarize))], tmp_path, policies=policies) as host:
            handle = await host.submit('reports', {'text': 'alpha', 'ignored': 'suffix'}, workspace_root=tmp_path)
            assert (await host.wait(handle.task_id)).result == {'report': 'report: alpha+suffix'}

    asyncio.run(scenario())
    assert json.loads(received['general'][0][-1]['content']) == {'excerpt': 'alpha+suffix'}


@pytest.mark.parametrize(('invalid', 'item'), [
    (lambda d, s, e: replace(d, nodes=(s, e, s)), 'summarize'),
    (lambda d, s, e: replace(d, nodes=(replace(s, agent_name='typo_agent'), e)), 'typo_agent'),
    (lambda d, s, e: replace(d, edges=(EdgeSpec('typo_source', 'extract'),)), 'typo_source'),
    (lambda d, s, e: replace(d, edges=(EdgeSpec('extract', 'typo_target'),)), 'typo_target'),
    (lambda d, s, e: replace(d, edges=(*d.edges, EdgeSpec('summarize', 'extract'))), 'cycle: .*extract'),
    (lambda d, s, e: replace(d, nodes=(s, replace(e, input_bindings=(InputBinding('doc', 'missing'),)))), 'missing'),
    (lambda d, s, e: replace(d, nodes=(replace(s, input_bindings=(InputBinding('doc', 'debug', 'extract'),)), e)),
     'unknown field .debug'),
    (lambda d, s, e: replace(d, nodes=(s, replace(e, input_bindings=(InputBinding('doc', 'report', 'summarize'),)))),
     'not an upstream node: summarize'),
    (lambda d, s, e: replace(d, nodes=(replace(s, input_bindings=(*s.input_bindings, InputBinding('excerpt', 'text'))),
                                       e)), 'excerpt: duplicate'),
    (lambda d, s, e: replace(d, edges=()), 'connected sequential chain'),
    (lambda d, s, e: replace(d, nodes=(replace(s, input_bindings=None), e)), 'summarize: .*explicit'),
], ids=['duplicate', 'unknown-agent', 'unknown-source', 'unknown-target', 'cycle', 'unknown-task-field',
        'undeclared-output', 'future-output', 'no-merge-rule', 'disconnected', 'implicit-input'])
def test_registration_identifies_invalid_item_before_execution(tmp_path, model_probe, invalid, item):
    policies, received = model_probe
    definition = chain()

    async def scenario():
        with pytest.raises(ValueError, match=item):
            async with open_runtime([invalid(definition, *definition.nodes)], tmp_path, policies=policies):
                pytest.fail('invalid workflow accepted')

    asyncio.run(scenario())
    assert received == {'shipping': [], 'general': []}
