"""Compose the existing builder and invocation config at each node boundary."""
from dataclasses import dataclass
from pathlib import Path

from agent_factory import LangChainBuilder

from .dispatch import CPUDispatch, IODispatch
from .io_middleware import IOMiddleware
from .evidence import EvidenceRedactor, NodeEvidence
from .journal import Journal, RunContext


@dataclass(frozen=True, kw_only=True)
class EvidenceBuilder(LangChainBuilder):
    evidence: NodeEvidence
    io: IODispatch | None
    cpu: CPUDispatch | None

    def build(self, *, tools, middleware, **components):
        errors = self.evidence.handled_errors
        for tool in tools:
            errors.register(tool)
        for layer in middleware:
            for tool in getattr(layer, 'tools', ()):
                errors.register(tool)
        layers = [*middleware, self.evidence.boundary]
        if errors.instrumented:
            layers.append(errors)
        if self.io is not None:
            layers.append(IOMiddleware(self.io, self.evidence.context, self.evidence.redactor.call_ref,
                                       self.evidence.boundary.observe, self.cpu))
        return super().build(tools=tools, middleware=layers, **components)


def model_hooks(context: RunContext, journal: Journal, workspace: Path | None,
                sensitive_values: tuple[str, ...] = (), io: IODispatch | None = None,
                cpu: CPUDispatch | None = None) -> tuple[LangChainBuilder, dict]:
    evidence = NodeEvidence(context, journal, EvidenceRedactor(sensitive_values))
    config = {'metadata': {'task_id': context.task_id, 'node_run_id': context.node_run_id,
                           'node_key': context.node_key}, 'callbacks': [evidence]}
    if workspace is not None:
        config['configurable'] = {'workspace_root': str(workspace)}
    return EvidenceBuilder(evidence=evidence, io=io, cpu=cpu), config
