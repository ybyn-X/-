"""Compile the fixed single-node graph once; each invocation gets its own node runner."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .definition import NodeSpec, WorkflowDefinition


class GraphState(TypedDict, total=False):
    inputs: dict
    outputs: dict[str, dict]


@dataclass(frozen=True)
class GraphContext:
    run_node: Callable[[NodeSpec, dict, list[str]], Awaitable[dict]]


def compile_workflow(definition: WorkflowDefinition):
    if len(definition.nodes) != 1:
        raise ValueError('expected one node for a single-node workflow')
    spec, = definition.nodes

    async def execute(state: GraphState, runtime: Runtime[GraphContext]):
        output = await runtime.context.run_node(spec, state['inputs'], [])
        return {'outputs': {spec.node_key: output}}

    graph = StateGraph(GraphState, context_schema=GraphContext)
    graph.add_node(spec.node_key, execute)
    graph.add_edge(START, spec.node_key)
    graph.add_edge(spec.node_key, END)
    return graph.compile()
