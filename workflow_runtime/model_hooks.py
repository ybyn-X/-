"""Compose the existing builder and invocation config at each node boundary."""
from dataclasses import dataclass
from pathlib import Path

from agent_factory import LangChainBuilder

from .evidence import EvidenceRedactor, ModelEvidenceBoundary, NodeEvidence
from .journal import Journal, RunContext


@dataclass(frozen=True, kw_only=True)
class EvidenceBuilder(LangChainBuilder):
    model_boundary: ModelEvidenceBoundary

    def build(self, *, middleware, **components):
        return super().build(middleware=[*middleware, self.model_boundary], **components)


def model_hooks(context: RunContext, journal: Journal, workspace: Path | None,
                sensitive_values: tuple[str, ...] = ()) -> tuple[LangChainBuilder, dict]:
    evidence = NodeEvidence(context, journal, EvidenceRedactor(sensitive_values))
    config = {'metadata': {'task_id': context.task_id, 'node_run_id': context.node_run_id,
                           'node_key': context.node_key}, 'callbacks': [evidence]}
    if workspace is not None:
        config['configurable'] = {'workspace_root': str(workspace)}
    return EvidenceBuilder(model_boundary=evidence.boundary), config
