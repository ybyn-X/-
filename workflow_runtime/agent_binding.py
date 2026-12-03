"""Node-local assembly; AgentFactory remains the sole component loader."""
from typing import Any

from langchain_core.messages import BaseMessage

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


def _node_local_messages(inputs: dict[str, Any]) -> dict[str, Any]:
    # LangGraph assigns missing IDs directly on BaseMessage instances. Adapters may
    # reuse few-shot templates, so give the reducer its own message objects.
    messages = inputs.get('messages')
    if isinstance(messages, BaseMessage):
        return {**inputs, 'messages': messages.model_copy()}
    if isinstance(messages, list):
        return {**inputs, 'messages': [m.model_copy() if isinstance(m, BaseMessage) else m for m in messages]}
    return inputs


async def invoke_agent(definition: AgentDefinition, inputs, context, journal, policies, workspace, io=None, cpu=None):
    builder, config = model_hooks(context, journal, workspace, policies.sensitive_values, io, cpu)
    model = policies.model_factory(definition.name) if policies.model_factory else None
    agent = AgentFactory(builder=builder).create_from_definition(definition, model_name=model)
    return await agent.ainvoke(_node_local_messages(inputs), config=config)
