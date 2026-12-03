"""Admit executable client and tool steps, not composition containers or the Agent."""
from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel, SimpleChatModel
from langchain_core.runnables import (
    Runnable, RunnableBinding, RunnableConfig, RunnableLambda, RunnableParallel, RunnableSequence,
)
from langchain_core.tools import BaseTool, StructuredTool, Tool

from .cpu_tools import CPUKernelTool
from .dispatch import CPUDispatch, IODispatch
from .journal import RunContext


def _sync_model_leaf(client: Runnable) -> bool:
    if type(client).ainvoke is Runnable.ainvoke:
        return True  # Runnable's default async path submits invoke to the loop executor.
    if isinstance(client, RunnableLambda) and type(client).ainvoke is RunnableLambda.ainvoke:
        return type(client)._ainvoke is RunnableLambda._ainvoke and not hasattr(client, 'afunc')
    return (isinstance(client, BaseChatModel) and type(client).ainvoke is BaseChatModel.ainvoke
            and type(client)._agenerate in (BaseChatModel._agenerate, SimpleChatModel._agenerate))


def _sync_tool(tool):
    # Replace only LangChain's standard executor fallbacks, not a custom ainvoke.
    if type(tool).ainvoke is BaseTool.ainvoke:
        return type(tool)._arun is BaseTool._arun
    return type(tool).ainvoke in (Tool.ainvoke, StructuredTool.ainvoke) and tool.coroutine is None


class _AsyncClientInvocation(Runnable):
    def invoke(self, input, config=None, **kwargs):
        raise NotImplementedError('Workflow I/O admission requires ainvoke')


class _ParallelClientBranch(_AsyncClientInvocation):
    """Parallel.ainvoke can propagate a sibling's error before this branch ends."""

    def __init__(self, branch: Runnable, io: IODispatch):
        self.branch = branch
        self.io = io

    async def ainvoke(self, input, config=None, **kwargs):
        return await self.io.start_tracked(self.branch.ainvoke(input, config, **kwargs))


class _AdmittedClientStep(_AsyncClientInvocation):
    """Forward the original input, kwargs and callback config without adding a trace run."""

    def __init__(self, client: Runnable, io: IODispatch, context: RunContext, path: tuple[int, ...],
                 observe_generation: Callable[[], AbstractContextManager[None]]):
        self.io = io
        self.context = context
        self.path = path
        self.blocking = _sync_model_leaf(client)
        self.observe_generation = observe_generation
        self.call = client.invoke if self.blocking else client.ainvoke

    async def ainvoke(self, input, config: RunnableConfig | None = None, **kwargs):
        def invoke():
            with self.observe_generation():
                return self.call(input, config, **kwargs)

        async def ainvoke():
            with self.observe_generation():
                return await self.call(input, config, **kwargs)

        return await self.io.run(self.context, 'model', invoke if self.blocking else ainvoke,
                                 blocking=self.blocking, client_step=self.path)


class IOMiddleware(AgentMiddleware):
    def __init__(self, io: IODispatch, context: RunContext, project_call_ref,
                 observe_model: Callable[[BaseChatModel], AbstractContextManager[None]], cpu: CPUDispatch | None = None):
        self.cpu = cpu
        self.io = io
        self.context = context
        self.project_call_ref = project_call_ref
        self.observe_model = observe_model

    def _admit_client_leaves(self, client: Runnable, model: BaseChatModel, path: tuple[int, ...] = ()) -> Runnable:
        # Containers keep their own config merging, callbacks and task coordination.
        # A container must not own a slot: its await may end before a child thread.
        if isinstance(client, RunnableBinding) and type(client).ainvoke is RunnableBinding.ainvoke:
            return client.model_copy(update={'bound': self._admit_client_leaves(client.bound, model, path)})
        if isinstance(client, RunnableSequence) and type(client).ainvoke is RunnableSequence.ainvoke:
            steps = [self._admit_client_leaves(step, model, (*path, i)) for i, step in enumerate(client.steps)]
            return client.model_copy(update={'first': steps[0], 'middle': steps[1:-1], 'last': steps[-1]})
        if isinstance(client, RunnableParallel) and type(client).ainvoke is RunnableParallel.ainvoke:
            branches = {key: _ParallelClientBranch(self._admit_client_leaves(step, model, (*path, i)), self.io)
                        for i, (key, step) in enumerate(client.steps__.items())}
            return client.model_copy(update={'steps__': branches})

        observed = client if isinstance(client, BaseChatModel) else model
        return _AdmittedClientStep(client, self.io, self.context, path, partial(self.observe_model, observed))

    async def awrap_model_call(self, request, handler):
        def after_binding(bind):
            def bind_client(*args, **kwargs):
                return self._admit_client_leaves(bind(*args, **kwargs), request.model)
            return bind_client

        # Let the provider perform its usual tool binding. Decorate the *returned*
        # runnable so binding failures and short-circuited requests don't consume work.
        model = request.model
        proxy = model.model_copy(update={'bind': after_binding(model.bind), 'bind_tools': after_binding(model.bind_tools)})
        return await handler(request.override(model=proxy))

    async def awrap_tool_call(self, request, handler):
        tool = request.tool
        if tool is None:
            return await handler(request)
        ref = self.project_call_ref(request.tool_call['id'])
        if isinstance(tool, CPUKernelTool):
            if self.cpu is None:
                raise RuntimeError('CPU tools require a workflow host with RuntimeLimits')

            async def compute(arguments):
                return await self.cpu.run(self.context, ref, tool, arguments)

            return await handler(request.override(tool=tool.model_copy(update={'coroutine': compute})))
        blocking = _sync_tool(tool)
        call = tool.invoke if blocking else tool.ainvoke

        async def invoke(*args, **kwargs):
            return await self.io.run(self.context, 'tool', partial(call, *args, **kwargs), blocking=blocking, call_ref=ref)

        # Keep ToolNode's argument injection, validation and ToolMessage handling.
        return await handler(request.override(tool=tool.model_copy(update={'ainvoke': invoke})))
