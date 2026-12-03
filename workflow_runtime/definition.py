"""Trusted, single-node topic declarations."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from .contracts import WorkflowError


@dataclass(frozen=True)
class NodeSpec:
    node_key: str
    agent_name: str
    input_adapter: Callable[[dict], dict]
    output_adapter: Callable[[dict], dict]


@dataclass(frozen=True)
class WorkflowDefinition:
    topic: str
    input_fields: Mapping[str, type]
    nodes: tuple[NodeSpec, ...]
    final_output: Callable[[dict[str, dict]], Any]
    requires_workspace: bool = False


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
