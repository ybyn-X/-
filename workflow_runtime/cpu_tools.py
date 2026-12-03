"""Trusted configuration chooses the kernel; tool calls provide only its arguments."""
import inspect
import json
from time import perf_counter_ns
from typing import get_type_hints

from langchain_core.tools import StructuredTool
from pydantic import ConfigDict, create_model

from agent_factory._loading import load_symbol
from .definition import encode_json


class CPUKernelTool(StructuredTool):
    kernel: str

    def _to_args_and_kwargs(self, tool_input, tool_call_id):
        # StructuredTool normally discards all input for an empty schema. A CPU
        # registration must reject extra fields even for a zero-argument kernel.
        return (tool_input,), {}

    def pack_arguments(self, arguments: dict) -> str:
        values = self.args_schema.model_validate(arguments)
        return encode_json({name: getattr(values, name) for name in type(values).model_fields})


async def _unbound(arguments):
    raise RuntimeError('CPU tools require a workflow host with RuntimeLimits')


def cpu_tool(kernel: str) -> CPUKernelTool:
    """AgentFactory kind="factory" tool for a top-level typed Python function."""
    function = load_symbol(kernel)
    if (not inspect.isfunction(function) or inspect.iscoroutinefunction(function)
            or inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function)
            or function.__module__ == '__main__' or kernel != f'{function.__module__}:{function.__qualname__}'):
        raise ValueError('kernel must name an importable top-level synchronous function')
    annotations = get_type_hints(function, include_extras=True)
    fields = {}
    for name, param in inspect.signature(function).parameters.items():
        if name == 'runtime':
            raise ValueError("kernel parameter 'runtime' is reserved for LangGraph ToolRuntime injection")
        if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY) or name not in annotations:
            raise ValueError(f'kernel requires typed keyword arguments: {name}')
        fields[name] = (annotations[name], ... if param.default is param.empty else param.default)
    config = ConfigDict(strict=True, extra='forbid', validate_default=True)
    schema = create_model(f'{function.__name__}Args', __config__=config, **fields)
    missing = fields.keys() - schema.model_fields.keys()
    if missing:
        raise ValueError(f'kernel parameters missing from argument schema: {", ".join(sorted(missing))}')
    return CPUKernelTool(name=function.__name__, description=function.__doc__ or function.__name__,
                         args_schema=schema, coroutine=_unbound, kernel=kernel)


def compute(kernel: str, arguments: str) -> tuple[str, int | None, str | None]:
    """Spawn entry. Never pickle a kernel result or transport a user exception."""
    try:
        function = load_symbol(kernel)
        values = json.loads(arguments)
    except BaseException:
        return 'prepare', None, None
    started = perf_counter_ns()
    try:
        result = function(**values)
    except BaseException:
        return 'kernel', perf_counter_ns() - started, None
    elapsed = perf_counter_ns() - started
    try:
        return 'ok', elapsed, encode_json(result)
    except BaseException:
        return 'encode_result', elapsed, None
