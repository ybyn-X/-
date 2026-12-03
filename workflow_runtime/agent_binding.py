"""Node-local assembly; AgentFactory remains the sole component loader."""
from agent_factory import AgentDefinition, AgentFactory
from agent_factory.configuration import load_definition
from agent_factory.factory import DEFAULT_CONFIG_DIR

from .definition import RuntimePolicies, WorkflowDefinition
from .model_hooks import model_hooks


def load_node_definitions(workflow: WorkflowDefinition, policies: RuntimePolicies) -> dict[str, AgentDefinition]:
    directory = policies.config_dir or DEFAULT_CONFIG_DIR
    return {node.node_key: load_definition(directory, node.agent_name) for node in workflow.nodes}


def needs_workspace(agent: AgentDefinition) -> bool:
    for spec in agent.tools.values():
        ref = spec if isinstance(spec, str) else spec['ref']
        if ref.partition(':')[0] in ('tools.filesystem', 'tools.shell'):
            return True
    return False


async def invoke_agent(definition: AgentDefinition, inputs, context, journal, policies, workspace):
    builder, config = model_hooks(context, journal, workspace, policies.sensitive_values)
    model = policies.model_factory(definition.name) if policies.model_factory else None
    agent = AgentFactory(builder=builder).create_from_definition(definition, model_name=model)
    return await agent.ainvoke(inputs, config=config)
