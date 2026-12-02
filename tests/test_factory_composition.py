"""Exercise public configuration and builder extension points."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent_factory import AgentConfigurationError, AgentFactory, LangChainBuilder
from tests.test_general_agent import GeneralModel


MODEL = '[model]\nref = "tests.test_general_agent:GeneralModel"\n'
LOG = 'middleware.model_logging:ModelLoggingMiddleware'
ERRORS = 'middleware.tool_errors:ToolErrorMiddleware'


def configured(tmp_path, extra='', defaults=None, builder=None):
    directory = tmp_path / 'agents' / 'example'
    directory.mkdir(parents=True)
    (directory / 'SOUL.md').write_text('prompt', encoding='utf-8')
    (directory / 'config.toml').write_text(MODEL + extra, encoding='utf-8')
    if defaults is not None:
        (tmp_path / 'defaults.toml').write_text(defaults, encoding='utf-8')
    return AgentFactory(config_dir=tmp_path, builder=builder)


def make_tool():
    from tools.shipping import shipping_fee
    return shipping_fee


def test_factory_without_arguments(tmp_path):
    factory = configured(tmp_path, '''
[tools.fee]
ref = "tests.test_factory_composition:make_tool"
kind = "factory"
''')
    model = GeneralModel(steps=[('fee', {'subtotal_yuan': 120})])
    result = factory.create('example', model_name=model).invoke({'messages': [('user', 'hello')]})
    assert next(m for m in result['messages'] if m.type == 'tool').status == 'success'


def test_describe_does_not_import_components(tmp_path):
    factory = configured(tmp_path, '''
[tools]
example = "nonexistent_package:example"

[[middleware]]
ref = "nonexistent_package:OtherMiddleware"
deferred_names = ["example"]
''')
    assert factory.describe('example').tools == ('example',)
    assert factory.describe('example').deferred_tools == ()


def test_unknown_deferred_tool_rejected(build_agent):
    with pytest.raises(AgentConfigurationError, match="Unknown deferred tools.*missing"):
        build_agent(GeneralModel(), middleware=[{
            'ref': 'middleware.deferred_middleware:DeferredMiddleware',
            'deferred_names': ['missing'],
        }])


def test_middleware_disable_and_replace_in_place(tmp_path):
    defaults = f'''
[[middleware]]
id = "logging"
ref = "{LOG}"
[[middleware]]
id = "remove"
ref = "{ERRORS}"
[[middleware]]
id = "keep"
ref = "{LOG}"
'''
    factory = configured(tmp_path, f'''
[[middleware]]
id = "logging"
ref = "{ERRORS}"
[[middleware]]
id = "remove"
disabled = true
''', defaults)
    assert factory.describe('example').middleware == (ERRORS, LOG)
    factory.create('example')


@pytest.mark.parametrize('extra, error', [
    ('[[middleware]]\nid = "missing"\ndisabled = true\n', 'disabling requires'),
    (f'[[middleware]]\nid = "dup"\nref = "{LOG}"\n' * 2, 'Duplicate middleware id'),
])
def test_invalid_middleware_overrides(tmp_path, extra, error):
    with pytest.raises(AgentConfigurationError, match=error):
        configured(tmp_path, extra).describe('example')


def test_metadata_and_session_isolation(tmp_path):
    agent = configured(
        tmp_path, '\n[metadata]\nowner = "checkout"\n',
        '[metadata]\nenvironment = "test"\nowner = "platform"\n',
        LangChainBuilder(checkpointer=InMemorySaver()),
    ).create('example')
    config = {'metadata': {'owner': 'caller'}, 'configurable': {'thread_id': 'one'}}
    prepared = agent._prepare_config(config)
    assert prepared['metadata'] == {'owner': 'caller', 'environment': 'test', 'agent_name': 'example'}
    assert agent._prepare_config(None)['metadata']['owner'] == 'checkout'
    assert config['metadata'] == {'owner': 'caller'}

    def messages(text, run_config):
        result = agent.invoke({'messages': [('user', text)]}, config=run_config)
        return [m.content for m in result['messages'] if m.type == 'human']

    assert messages('first', config) == ['first']
    assert messages('other', {'configurable': {'thread_id': 'two'}}) == ['other']
    assert messages('second', config) == ['first', 'second']
