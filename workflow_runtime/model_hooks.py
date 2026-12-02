"""Compose the existing builder and invocation config at each node boundary."""
from pathlib import Path

from agent_factory import LangChainBuilder

from .journal import Journal, RunContext


def model_hooks(context: RunContext, journal: Journal, workspace: Path | None) -> tuple[LangChainBuilder, dict]:
    config = {'metadata': {'task_id': context.task_id, 'node_run_id': context.node_run_id,
                           'node_key': context.node_key}}
    if workspace is not None:
        config['configurable'] = {'workspace_root': str(workspace)}
    return LangChainBuilder(), config
