"""Admit one bound client invocation, never the Agent or its surrounding middleware."""
from functools import partial

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel, SimpleChatModel
from langchain_core.runnables import Runnable, RunnableBinding, RunnableConfig, RunnableLambda, RunnableSequence
from langchain_core.tools import BaseTool, StructuredTool, Tool

from .dispatch import IODispatch
from .journal import RunContext


def _sync_model(client):
    while isinstance(client, RunnableBinding) and type(client).ainvoke is RunnableBinding.ainvoke:
        client = client.bound
    if isinstance(client, RunnableSequence) and type(client).ainvoke is RunnableSequence.ainvoke:
        # Standard sequences delegate to their steps; do not force a native async step through invoke.
        return all(_sync_model(step) for step in client.steps)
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


class IOMiddleware(AgentMiddleware):
    def __init__(self, io: IODispatch, context: RunContext, project_call_ref):
        self.io = io
        self.context = context
        self.project_call_ref = project_call_ref

    async def awrap_model_call(self, request, handler):
        def after_binding(bind):
            def bind_client(*args, **kwargs):
                client = bind(*args, **kwargs)
                blocking = _sync_model(client)
                call = client.invoke if blocking else client.ainvoke

                async def invoke(messages, config: RunnableConfig):
                    return await self.io.run(self.context, 'model', partial(call, messages, config), blocking=blocking)

                return RunnableLambda(invoke)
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
        blocking = _sync_tool(tool)
        call = tool.invoke if blocking else tool.ainvoke
        ref = self.project_call_ref(request.tool_call['id'])

        async def invoke(*args, **kwargs):
            return await self.io.run(self.context, 'tool', partial(call, *args, **kwargs), blocking=blocking, call_ref=ref)

        # Keep ToolNode's argument injection, validation and ToolMessage handling.
        return await handler(request.override(tool=tool.model_copy(update={'ainvoke': invoke})))
