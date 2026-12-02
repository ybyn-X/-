"""Node-local assembly; AgentFactory remains the sole component loader."""
from agent_factory import AgentFactory
from agent_factory.configuration import load_definition
from agent_factory.factory import DEFAULT_CONFIG_DIR

from .definition import NodeSpec, RuntimePolicies
from .model_hooks import model_hooks


def needs_workspace(agent_name: str, policies: RuntimePolicies) -> bool:
    agent = load_definition(policies.config_dir or DEFAULT_CONFIG_DIR, agent_name)
    for spec in agent.tools.values():
        ref = spec if isinstance(spec, str) else spec['ref']
        if ref.partition(':')[0] in ('tools.filesystem', 'tools.shell'):
            return True
    return False


async def invoke_agent(spec: NodeSpec, inputs, context, journal, policies, workspace):
    builder, config = model_hooks(context, journal, workspace)
    model = policies.model_factory(spec.agent_name) if policies.model_factory else None
    agent = AgentFactory(config_dir=policies.config_dir, builder=builder).create(spec.agent_name, model_name=model)
    return await agent.ainvoke(inputs, config=config)
