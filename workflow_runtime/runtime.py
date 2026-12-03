"""Durable submission, background execution and a draining async host lifetime."""
import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4

from .agent_binding import invoke_agent, load_node_definitions, needs_workspace
from .bindings import BindingError, declared_output
from .compiler import GraphContext, compile_workflow
from .contracts import StoreUnavailable, TaskHandle, TaskRecord, WorkflowError
from .definition import RuntimePolicies, WorkflowDefinition, encode_json, prepare_inputs
from .dispatch import CPUDispatch, DispatchFailure, DispatchStoreUnavailable, IODispatch, RuntimeLimits
from .evaluation import evaluate_terminal, recover_evaluations
from .evidence import EvidenceRedactor
from .host import open_host_store
from .journal import Event, Journal, RunContext
from .lifecycle import Lifecycle
from .sqlite_store import WorkflowReader


class NodeFailure(Exception):
    def __init__(self, context, code='NODE_FAILED', **details):
        self.failure = {'code': code, 'node_run_id': context.node_run_id, 'node_key': context.node_key, **details}
        super().__init__(code)


class WorkflowRuntime(WorkflowReader):
    def __init__(self, definitions, data_dir, store, epoch, policies, limits):
        super().__init__(data_dir)
        self.policies = policies
        self.journal = Journal(store)
        self.lifecycle = Lifecycle(self.journal, epoch)
        self._topics = {}
        for definition in definitions:
            if definition.topic in self._topics:
                raise ValueError(f'duplicate topic: {definition.topic}')
            graph = compile_workflow(definition)
            load_node_definitions(definition, policies)  # reject invalid registrations before opening for submission
            self._topics[definition.topic] = definition, graph
        self._pending: dict[str, asyncio.Task] = {}
        self._uncommitted: dict[str, str | None] = {}
        self._admissions: set[asyncio.Task] = set()
        self._closed = False
        self.cpu = CPUDispatch(limits, self.journal) if limits is not None else None
        self.io = IODispatch(limits, self.journal) if limits is not None else None

    async def submit(self, topic: str, inputs: dict, *, workspace_root: Path | str | None = None) -> TaskHandle:
        if self._closed:
            raise WorkflowError('RUNTIME_CLOSED')
        if topic not in self._topics:
            raise WorkflowError('UNKNOWN_TOPIC')
        definition, graph = self._topics[topic]
        inputs = prepare_inputs(definition, inputs)
        agents = load_node_definitions(definition, self.policies)
        required = definition.requires_workspace or any(needs_workspace(agent) for agent in agents.values())
        workspace = None
        try:
            if workspace_root is not None:
                if workspace_root == '':
                    raise ValueError
                workspace = Path(workspace_root).resolve(strict=True)
            if (required and workspace is None) or (workspace is not None and not workspace.is_dir()):
                raise ValueError
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            raise WorkflowError('INVALID_WORKSPACE') from exc

        async def admit():
            ctx = RunContext(uuid4().hex)
            await self.lifecycle.accept(ctx, topic, evaluate=definition.evaluator is not None)
            job = asyncio.create_task(self._execute(ctx, definition, graph, agents, inputs, workspace))
            self._pending[ctx.task_id] = job
            job.add_done_callback(lambda completed: self._finished(ctx.task_id, completed))
            return TaskHandle(ctx.task_id, topic)

        # Cancellation of the submitter must not strand a committed acceptance.
        admission = asyncio.create_task(admit())
        self._admissions.add(admission)
        admission.add_done_callback(self._admissions.discard)
        return await asyncio.shield(admission)

    def _finished(self, task_id, job):
        self._pending.pop(task_id)
        error = job.exception()
        if error is not None:
            self._uncommitted[task_id] = error.work_id if isinstance(error, DispatchStoreUnavailable) else None

    async def _execute(self, ctx, definition, graph, agents, inputs, workspace):
        async def run_node(spec, prepare_input, parents, is_join):
            node = RunContext(ctx.task_id, uuid4().hex, spec.node_key)
            try:
                return await execute_node(node, spec, prepare_input, parents, is_join)
            except asyncio.CancelledError:
                # Let the graph owner commit cleanup outside the cancelled branch, before task finalization.
                cancelled_nodes.push_async_callback(self.lifecycle.end_node, node, 'failed')
                raise

        async def execute_node(node, spec, prepare_input, parents, is_join):
            await self.lifecycle.start_node(node, parents, is_join)
            try:
                stage = 'input'
                agent_input = prepare_input()
                stage = 'agent'
                state = await invoke_agent(agents[spec.node_key], agent_input, node,
                                           self.journal, self.policies, workspace, self.io, self.cpu)
                stage = 'output'
                output = declared_output(spec, state)
                encode_json(output)
            except StoreUnavailable:
                raise
            except Exception as exc:
                await self.lifecycle.end_node(node, 'failed')
                if isinstance(exc, DispatchFailure):
                    raise NodeFailure(node, exc.code, **exc.details) from exc
                if isinstance(exc, BindingError):
                    raise NodeFailure(node, 'BINDING_ERROR', input_name=exc.binding.name,
                                      source_node=exc.binding.source_node, field=exc.binding.field) from exc
                # Plugin exception messages, arguments and even class names can contain inputs.
                reason = next((kind.__name__ for kind in (TimeoutError, OSError, ValueError, TypeError,
                                                          LookupError, RuntimeError) if isinstance(exc, kind)),
                              'UnhandledException')
                raise NodeFailure(node, stage=stage, reason=reason) from exc
            await self.lifecycle.end_node(node, 'succeeded', output)
            return node.node_run_id, output

        redactor = EvidenceRedactor(self.policies.sensitive_values)

        async def record_edge(run_id, edge, decision):
            await self.journal.emit(RunContext(ctx.task_id, run_id, edge.source), Event('workflow.edge', {
                'source': edge.source, 'target': edge.target, 'selected': decision.selected,
                'basis': redactor.text(decision.basis)[:256],
            }))

        async def record_edge_error(run_id, edge, reason_code):
            await self.journal.emit(RunContext(ctx.task_id, run_id, edge.source), Event('workflow.edge_error', {
                'source': edge.source, 'target': edge.target, 'reason_code': reason_code,
            }))

        await self.lifecycle.start_task(ctx)
        try:
            async with AsyncExitStack() as cancelled_nodes:
                context = GraphContext(run_node, record_edge, record_edge_error)
                state = await graph.ainvoke({'inputs': inputs}, context=context)
            result = definition.final_output({key: node.output for key, node in state['completed'].items()})
            encode_json(result)
        except StoreUnavailable:
            raise
        except NodeFailure as exc:
            await self._finish_task(ctx, definition, 'failed', failure=exc.failure)
        except Exception:
            await self._finish_task(ctx, definition, 'failed', failure={'code': 'WORKFLOW_FAILED'})
        else:
            await self._finish_task(ctx, definition, 'succeeded', result=result)

    async def _finish_task(self, ctx, definition, status, *, result=None, failure=None):
        won = await self.lifecycle.end_task(ctx, status, result=result, failure=failure)
        if won and definition.evaluator is not None:
            await evaluate_terminal(definition.evaluator, await self.get(ctx.task_id), self.journal,
                                    EvidenceRedactor(self.policies.sensitive_values))

    async def wait(self, task_id: str) -> TaskRecord:
        job = self._pending.get(task_id)
        if job is not None:
            try:
                await asyncio.shield(job)
            except DispatchStoreUnavailable as exc:
                self.io.write_error_reported(exc.work_id)
                self.cpu.write_error_reported(exc.work_id)
                raise
        if task_id in self._uncommitted:
            work_id = self._uncommitted[task_id]
            if work_id is not None:
                self.io.write_error_reported(work_id)
                self.cpu.write_error_reported(work_id)
            raise StoreUnavailable()
        return await self.get(task_id)

    async def close(self):
        self._closed = True
        await asyncio.gather(*self._admissions, return_exceptions=True)
        await asyncio.gather(*self._pending.values(), return_exceptions=True)
        if self.io is not None:
            try:
                await self.io.close()
            finally:
                await self.cpu.close()


@asynccontextmanager
async def open_runtime(
    definitions: Iterable[WorkflowDefinition], data_dir: Path | str, limits: RuntimeLimits | None = None,
    policies: RuntimePolicies | None = None,
) -> AsyncIterator[WorkflowRuntime]:
    if limits is not None and not isinstance(limits, RuntimeLimits):
        raise ValueError('limits must be RuntimeLimits')
    async with open_host_store(Path(data_dir), recover_evaluations=recover_evaluations) as (store, epoch):
        runtime = WorkflowRuntime(definitions, data_dir, store, epoch, policies or RuntimePolicies(), limits)
        try:
            yield runtime
        finally:
            await runtime.close()
