"""Check static references and construct one Agent input from selected JSON fields."""
from copy import deepcopy

from .definition import InputBinding, NodeSpec, WorkflowDefinition


class BindingError(Exception):
    def __init__(self, binding: InputBinding):
        self.binding = binding
        super().__init__(binding.name)


def validate_bindings(definition: WorkflowDefinition, chain: tuple[NodeSpec, ...]):
    upstream = {}
    for node in chain:
        if len(chain) > 1 and (node.input_bindings is None or node.output_fields is None):
            raise ValueError(f'{node.node_key}: chains require explicit input_bindings and output_fields')
        if node.output_fields is not None and len(set(node.output_fields)) != len(node.output_fields):
            raise ValueError(f'{node.node_key}: duplicate output field in {node.output_fields}')
        names = set()
        duplicates = set()
        for binding in node.input_bindings or ():
            if binding.source_node is None:
                fields = definition.input_fields
            elif binding.source_node in upstream:
                fields = upstream[binding.source_node]
            else:
                raise ValueError(f'{node.node_key}.{binding.name}: not an upstream node: {binding.source_node}')
            if binding.field not in fields:
                raise ValueError(f'{node.node_key}.{binding.name}: unknown field {binding.field!r} '
                                 f'on {binding.source_node or "task"}')
            if binding.name in names:
                duplicates.add(binding.name)
            names.add(binding.name)
        for name in duplicates:
            if not callable(node.merge_rules.get(name)):
                raise ValueError(f'{node.node_key}.{name}: duplicate input needs a merge rule')
        for name in node.merge_rules.keys() - duplicates:
            raise ValueError(f'{node.node_key}.{name}: merge rule without duplicate input')
        upstream[node.node_key] = node.output_fields


def bind_inputs(node: NodeSpec, inputs: dict, outputs: dict[str, dict]) -> dict:
    if node.input_bindings is None:  # Legacy single-node definition: task fields only.
        return node.input_adapter(deepcopy(inputs))
    groups = {}
    for binding in node.input_bindings:
        source = inputs if binding.source_node is None else outputs.get(binding.source_node, {})
        if binding.field not in source:
            raise BindingError(binding)
        groups.setdefault(binding.name, []).append(deepcopy(source[binding.field]))
    selected = {name: values[0] if len(values) == 1 else node.merge_rules[name](tuple(values))
                for name, values in groups.items()}
    return node.input_adapter(selected)


def declared_output(node: NodeSpec, state: dict) -> dict:
    output = node.output_adapter(state)
    if not isinstance(output, dict):
        raise ValueError('node output must be a JSON object')
    if node.output_fields is None:
        return output
    return {key: output[key] for key in node.output_fields if key in output}
