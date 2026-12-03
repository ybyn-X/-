"""Select static nodes by topological layer; only selected nodes enter a graph superstep."""
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from operator import or_
from typing import Annotated, TypedDict

from langchain_core.runnables.config import DEFAULT_RECURSION_LIMIT
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .bindings import bind_inputs, validate_bindings
from .definition import EdgeSpec, NodeSpec, RouteDecision, WorkflowDefinition


@dataclass(frozen=True)
class CompletedNode:
    run_id: str
    output: dict
    targets: tuple[str, ...]
    parents: tuple[str, ...]


class GraphState(TypedDict, total=False):
    inputs: dict
    # Each static node writes only its own key, exactly once.
    completed: Annotated[dict[str, CompletedNode], or_]


@dataclass(frozen=True)
class GraphContext:
    run_node: Callable[[NodeSpec, Callable[[], dict], list[str], bool], Awaitable[tuple[str, dict]]]
    record_edge: Callable[[str, EdgeSpec, RouteDecision], Awaitable[None]]
    record_edge_error: Callable[[str, EdgeSpec, str], Awaitable[None]]


def _topology(definition: WorkflowDefinition):
    nodes = {}
    for node in definition.nodes:
        if node.node_key in nodes:
            raise ValueError(f'duplicate node: {node.node_key}')
        nodes[node.node_key] = node
    if not nodes:
        raise ValueError(f'empty workflow: {definition.topic}')
    parents = {key: [] for key in nodes}
    outgoing = {key: [] for key in nodes}
    for edge in definition.edges:
        for key in (edge.source, edge.target):
            if key not in nodes:
                raise ValueError(f'unknown edge endpoint: {key}')
        if edge.source in parents[edge.target]:
            raise ValueError(f'duplicate edge: {edge.source} -> {edge.target}')
        if edge.condition is not None and not callable(edge.condition):
            raise ValueError(f'{edge.source} -> {edge.target}: expected a condition function')
        parents[edge.target].append(edge.source)
        outgoing[edge.source].append(edge)
    sorter = TopologicalSorter(parents)
    try:
        sorter.prepare()
    except CycleError as exc:
        raise ValueError(f'cycle: {" -> ".join(exc.args[1])}') from exc
    layers = []
    ancestors = {}
    while sorter.is_active():
        layer = sorter.get_ready()
        layers.append(layer)
        for key in layer:
            ancestors[key] = set(parents[key]).union(*(ancestors[p] for p in parents[key]))
        sorter.done(*layer)

    # Multiple roots may meet at a join, but unrelated graphs are not one topic.
    seen = set()
    pending = [layers[0][0]]
    while pending:
        key = pending.pop()
        if key not in seen:
            seen.add(key)
            pending.extend(parents[key])
            pending.extend(edge.target for edge in outgoing[key])
    if seen != nodes.keys():
        key = next(key for key in nodes if key not in seen)
        raise ValueError(f'{key}: expected one connected sequential chain or branching graph')
    validate_bindings(definition, ancestors)
    return nodes, parents, outgoing, layers


def _actual_parents(key: str, completed: dict[str, CompletedNode], parents: dict[str, list[str]]) -> tuple[str, ...]:
    return tuple(p for p in parents[key] if p in completed and key in completed[p].targets)


def _step(node: NodeSpec, parents: dict[str, list[str]], outgoing: list[EdgeSpec]):
    async def execute(state: GraphState, runtime: Runtime[GraphContext]):
        completed = state['completed']
        actual = _actual_parents(node.node_key, completed, parents)
        outputs = {}
        pending = list(actual)
        while pending:
            key = pending.pop()
            if key not in outputs:
                outputs[key] = completed[key].output
                pending.extend(completed[key].parents)
        run_id, output = await runtime.context.run_node(
            node, lambda: bind_inputs(node, state['inputs'], outputs),
            [completed[p].run_id for p in actual], len(parents[node.node_key]) > 1,
        )
        targets = []
        for edge in outgoing:
            try:
                decision = (edge.condition(deepcopy(output)) if edge.condition is not None
                            else RouteDecision(True, 'unconditional'))
            except Exception:
                await runtime.context.record_edge_error(run_id, edge, 'CONDITION_RAISED')
                raise ValueError(f'{edge.source} -> {edge.target}: condition failed') from None
            if (not isinstance(decision, RouteDecision) or type(decision.selected) is not bool
                    or not isinstance(decision.basis, str)):
                await runtime.context.record_edge_error(run_id, edge, 'INVALID_DECISION')
                raise ValueError(f'{edge.source} -> {edge.target}: expected a RouteDecision')
            await runtime.context.record_edge(run_id, edge, decision)
            if decision.selected:
                targets.append(edge.target)
        return {'completed': {node.node_key: CompletedNode(run_id, output, tuple(targets), actual)}}
    return execute


def _select(layer: tuple[str, ...], parents: dict[str, list[str]], skip_to: str):
    def route(state: GraphState):
        return [key for key in layer if not parents[key] or _actual_parents(key, state['completed'], parents)] or skip_to
    return route


def compile_workflow(definition: WorkflowDefinition):
    nodes, parents, outgoing, layers = _topology(definition)
    graph = StateGraph(GraphState, context_schema=GraphContext)
    for key, node in nodes.items():
        graph.add_node(key, _step(node, parents, outgoing[key]))
    prefix = '_select_layer_'
    while any(key.startswith(prefix) for key in nodes):
        prefix = '_' + prefix
    selectors = [prefix + str(i) for i in range(len(layers))]
    graph.add_edge(START, selectors[0])
    for selector, layer, following in zip(selectors, layers, [*selectors[1:], END], strict=True):
        graph.add_node(selector, lambda state: {})
        graph.add_conditional_edges(selector, _select(layer, parents, following), [*layer, following])
        # Independent edges converge at the next superstep, even for a partial selection.
        for key in layer:
            graph.add_edge(key, following)
    compiled = graph.compile()
    steps = 2 * len(layers) + 2
    return compiled.with_config(recursion_limit=steps) if steps > DEFAULT_RECURSION_LIMIT else compiled
