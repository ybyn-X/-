"""Compile resolved components into a runnable LangChain agent."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from .agent import LangChainAgent
from .contracts import Agent
from .tool import ToolImplementation


@dataclass(frozen=True)
class LangChainBuilder:
    checkpointer: BaseCheckpointSaver | None = None
    store: BaseStore | None = None

    def build(
        self, *, name: str, model: BaseChatModel, prompt: str,
        tools: Sequence[ToolImplementation], middleware: Sequence[AgentMiddleware],
        metadata: Mapping[str, Any],
    ) -> Agent:
        graph = create_agent(
            model=model, system_prompt=prompt, tools=tools, middleware=middleware,
            name=name, checkpointer=self.checkpointer, store=self.store,
        )
        return LangChainAgent(graph, name=name, metadata=metadata)
