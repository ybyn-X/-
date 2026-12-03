"""Trusted Python declarations for workflow topics and their static graphs."""
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from .contracts import TaskRecord, WorkflowError


@dataclass(frozen=True)
class InputBinding:
    """Require a task field (source_node=None), or an output field when that ancestor participates."""
    name: str
    field: str
    source_node: str | None = None


@dataclass(frozen=True)
class RouteDecision:
    """A trusted condition's selection and its brief, program-visible explanation."""
    selected: bool
    basis: str


@dataclass(frozen=True)
class EdgeSpec:
    source: str
    target: str
    condition: Callable[[dict], RouteDecision] | None = None


@dataclass(frozen=True)
class NodeSpec:
    node_key: str
    agent_name: str
    input_adapter: Callable[[dict], dict]
    output_adapter: Callable[[dict], dict]
    input_bindings: tuple[InputBinding, ...] | None = None
    output_fields: tuple[str, ...] | None = None
    # A duplicate destination receives the values in binding declaration order.
    merge_rules: Mapping[str, Callable[[tuple], Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowDefinition:
    topic: str
    input_fields: Mapping[str, type]
    nodes: tuple[NodeSpec, ...]
    final_output: Callable[[dict[str, dict]], Any]
    requires_workspace: bool = False
    edges: tuple[EdgeSpec, ...] = ()
    evaluator: Callable[[TaskRecord], Awaitable[str]] | None = None


@dataclass(frozen=True)
class RuntimePolicies:
    config_dir: Path | None = None
    model_factory: Callable[[str], BaseChatModel] | None = None
    sensitive_values: tuple[str, ...] = field(default=(), repr=False)


def _check_json(value):
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError('JSON keys must be strings')
            _check_json(item)
    elif type(value) is list:
        for item in value:
            _check_json(item)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise ValueError('not a JSON value')


def encode_json(value):
    _check_json(value)
    return json.dumps(value, allow_nan=False, separators=(',', ':'))


def prepare_inputs(definition: WorkflowDefinition, inputs: dict) -> dict:
    try:
        if type(inputs) is not dict or inputs.keys() != definition.input_fields.keys():
            raise ValueError
        if any(type(inputs[k]) is not t for k, t in definition.input_fields.items()):
            raise ValueError
        return json.loads(encode_json(inputs))
    except (ValueError, RecursionError) as exc:
        raise WorkflowError('INVALID_INPUT') from exc
