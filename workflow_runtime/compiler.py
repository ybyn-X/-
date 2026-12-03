"""Validate a static chain and compile its declared edges to an outer LangGraph."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import TypedDict

from langchain_core.runnables.config import DEFAULT_RECURSION_LIMIT
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .bindings import bind_inputs, validate_bindings
from .definition import NodeSpec, WorkflowDefinition


class GraphState(TypedDict, total=False):
    inputs: dict
    outputs: dict[str, dict]
    run_ids: dict[str, str]


@dataclass(frozen=True)
class GraphContext:
    run_node: Callable[[NodeSpec, Callable[[], dict], list[str]], Awaitable[tuple[str, dict]]]


def _ordered_chain(definition: WorkflowDefinition) -> tuple[NodeSpec, ...]:
    nodes = {}
    for node in definition.nodes:
        if node.node_key in nodes:
            raise ValueError(f'duplicate node: {node.node_key}')
        nodes[node.node_key] = node
    if not nodes:
        raise ValueError(f'empty workflow: {definition.topic}')
    parents = {key: set() for key in nodes}
    children = {key: set() for key in nodes}
    for edge in definition.edges:
        for key in (edge.source, edge.target):
            if key not in nodes:
                raise ValueError(f'unknown edge endpoint: {key}')
        if edge.source in parents[edge.target]:
            raise ValueError(f'duplicate edge: {edge.source} -> {edge.target}')
        parents[edge.target].add(edge.source)
        children[edge.source].add(edge.target)
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        raise ValueError(f'cycle: {" -> ".join(exc.args[1])}') from exc
    for key in order:
        if len(parents[key]) > 1 or len(children[key]) > 1 or (key != order[0] and not parents[key]):
            raise ValueError(f'{key}: expected one connected sequential chain')
    return tuple(nodes[key] for key in order)


def _step(node: NodeSpec, parent: str | None):
    async def execute(state: GraphState, runtime: Runtime[GraphContext]):
        outputs = state.get('outputs', {})
        run_ids = state.get('run_ids', {})
        parents = [] if parent is None else [run_ids[parent]]
        run_id, output = await runtime.context.run_node(
            node, lambda: bind_inputs(node, state['inputs'], outputs), parents,
        )
        return {'outputs': {**outputs, node.node_key: output}, 'run_ids': {**run_ids, node.node_key: run_id}}
    return execute


def compile_workflow(definition: WorkflowDefinition):
    chain = _ordered_chain(definition)
    validate_bindings(definition, chain)
    graph = StateGraph(GraphState, context_schema=GraphContext)
    parent = None
    for node in chain:
        graph.add_node(node.node_key, _step(node, parent))
        graph.add_edge(START if parent is None else parent, node.node_key)
        parent = node.node_key
    graph.add_edge(parent, END)
    compiled = graph.compile()
    if len(chain) + 2 > DEFAULT_RECURSION_LIMIT:
        return compiled.with_config(recursion_limit=len(chain) + 2)
    return compiled
