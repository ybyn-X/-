"""Host-loop FIFO admission before submission to separate I/O and CPU executors."""
import asyncio
from collections import deque
from collections.abc import Callable, Coroutine
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextvars import copy_context
from dataclasses import dataclass
import json
from multiprocessing import get_context
import sys
from time import perf_counter_ns
from uuid import uuid4

from langgraph.errors import GraphBubbleUp

from .contracts import StoreUnavailable, WorkflowError
from .cpu_tools import CPUKernelTool, compute
from .journal import Event, Journal, RunContext, require_committed_writes


@dataclass(frozen=True)
class RuntimeLimits:
    io_active_limit: int
    io_queue_limit: int
    cpu_active_limit: int = 1
    cpu_queue_limit: int = 0

    def __post_init__(self):
        for resource in ('io', 'cpu'):
            for suffix, minimum in [('active_limit', 1), ('queue_limit', 0)]:
                name = f'{resource}_{suffix}'
                value = getattr(self, name)
                if type(value) is not int or value < minimum:
                    raise ValueError(f'{name} must be an integer >= {minimum}')
        if sys.platform == 'win32' and self.cpu_active_limit > 61:
            raise ValueError('cpu_active_limit must be <= 61 for ProcessPoolExecutor on Windows')


class DispatchFailure(WorkflowError, GraphBubbleUp):
    """Infrastructure failures must cross Agent retry/error handlers as graph control flow."""

    def __init__(self, code: str, details: dict):
        super().__init__(code)
        self.details = details


class ResourceBusy(DispatchFailure):
    def __init__(self, details: dict):
        super().__init__('RESOURCE_BUSY', details)


class DispatchStoreUnavailable(StoreUnavailable):
    def __init__(self, work_id: str):
        super().__init__()
        self.work_id = work_id


class _BoundedDispatch:
    def __init__(self, active_limit: int, queue_limit: int, journal: Journal):
        self.active_limit = active_limit
        self.queue_limit = queue_limit
        self.journal = journal
        self._active = 0
        self._waiters: deque[asyncio.Future[int]] = deque()
        self._inflight: set[asyncio.Task] = set()
        self._unreported_writes: set[str] = set()

    def _release(self):
        if self._waiters:
            # Transfer the reservation itself; a new arrival cannot jump this waiter.
            self._waiters.popleft().set_result(perf_counter_ns())
        else:
            self._active -= 1

    async def _admit_and_run(self, ctx, fields, call_ref, operation, *, shield_execution):
        work_id = uuid4().hex

        def storage_failure() -> DispatchStoreUnavailable:
            # A parallel caller can already have returned a different branch's error.
            self._unreported_writes.add(work_id)
            return DispatchStoreUnavailable(work_id)

        async def emit(kind, **payload):
            try:
                await self.journal.emit(ctx, Event(kind, {**fields, **payload}, layer='dispatch',
                                                   work_id=work_id, call_ref=call_ref))
            except StoreUnavailable as exc:
                raise storage_failure() from exc

        arrived = perf_counter_ns()
        if self._active < self.active_limit:
            self._active += 1
            admitted = arrived
        elif len(self._waiters) < self.queue_limit:
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await emit('work.queued')
                admitted = await asyncio.shield(waiter)
            except BaseException:
                if waiter.done():
                    self._release()  # Cancel raced with a handoff.
                else:
                    self._waiters.remove(waiter)
                raise
        else:
            reason = {'reason': 'queue_full', 'active_limit': self.active_limit, 'queue_limit': self.queue_limit}
            await emit('work.rejected', code='RESOURCE_BUSY', **reason)
            raise ResourceBusy({**fields, **reason, 'work_id': work_id})

        try:
            await emit('work.admitted', queue_ns=admitted - arrived)
        except BaseException:
            self._release()
            raise

        async def execute():
            measurement = {'execution_ns': None}
            status = 'failed'
            try:
                with require_committed_writes():
                    result = await operation(measurement)
                status = 'succeeded'
                return result
            except DispatchFailure as exc:
                exc.details.update(fields, work_id=work_id)
                raise
            except StoreUnavailable as exc:
                raise storage_failure() from exc
            finally:
                retrieved = perf_counter_ns()
                self._release()
                finish = emit('work.finished', status=status, queue_ns=admitted - arrived,
                              dispatch_ns=retrieved - admitted, **measurement)
                await asyncio.shield(self.start_tracked(finish))

        if not shield_execution:
            return await execute()
        # Cancelling a caller cannot stop an executor worker. Its collector owns
        # the reservation and journal obligation until the real result arrives.
        return await asyncio.shield(self.start_tracked(execute()))

    def start_tracked(self, invocation: Coroutine) -> asyncio.Task:
        task = asyncio.create_task(invocation)
        self._inflight.add(task)
        task.add_done_callback(self._settled)
        return task

    def _settled(self, task):
        self._inflight.discard(task)
        if not task.cancelled():
            task.exception()  # Also observe results when the original caller has gone.

    def write_error_reported(self, work_id: str):
        self._unreported_writes.discard(work_id)

    async def close(self):
        while self._inflight:
            await asyncio.wait(tuple(self._inflight))
        if self._pool is not None:
            self._pool.shutdown()
        if self._unreported_writes:
            raise StoreUnavailable()


class IODispatch(_BoundedDispatch):
    def __init__(self, limits: RuntimeLimits, journal: Journal):
        super().__init__(limits.io_active_limit, limits.io_queue_limit, journal)
        self._pool = ThreadPoolExecutor(max_workers=self.active_limit, thread_name_prefix='workflow-io')

    async def run(self, ctx: RunContext, stage: str, operation: Callable, *, blocking: bool,
                  call_ref=None, client_step: tuple[int, ...] = ()):
        fields = {'resource': 'io', 'stage': stage, 'mode': 'thread' if blocking else 'async'}
        if client_step:
            fields['client_step'] = list(client_step)

        async def invoke(measurement):
            def in_thread():
                started = perf_counter_ns()
                try:
                    return operation()
                finally:
                    measurement['execution_ns'] = perf_counter_ns() - started

            if blocking:
                return await asyncio.get_running_loop().run_in_executor(self._pool, copy_context().run, in_thread)
            started = perf_counter_ns()
            try:
                return await operation()
            finally:
                measurement['execution_ns'] = perf_counter_ns() - started

        return await self.start_tracked(self._admit_and_run(ctx, fields, call_ref, invoke, shield_execution=blocking))


class CPUDispatch(_BoundedDispatch):
    def __init__(self, limits: RuntimeLimits, journal: Journal):
        super().__init__(limits.cpu_active_limit, limits.cpu_queue_limit, journal)
        self._pool: ProcessPoolExecutor | None = None

    async def run(self, ctx: RunContext, call_ref: str, tool: CPUKernelTool, arguments: dict):
        arguments_json = tool.pack_arguments(arguments)
        fields = {'resource': 'cpu', 'stage': 'tool', 'mode': 'process'}

        async def invoke(measurement):
            phase = 'submit'
            try:
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(self.active_limit, mp_context=get_context('spawn'))
                result = asyncio.get_running_loop().run_in_executor(self._pool, compute, tool.kernel, arguments_json)
                phase = 'await_result'
                status, elapsed, value = await result
            except (BrokenProcessPool, OSError, RuntimeError) as exc:
                reason = 'worker_lost' if isinstance(exc, BrokenProcessPool) else 'executor_unavailable'
                measurement.update(failure_phase=phase, execution_missing_reason=reason)
                raise DispatchFailure('CPU_WORKER_LOST' if reason == 'worker_lost' else 'CPU_UNAVAILABLE',
                                      {'failure_phase': phase, 'reason': reason}) from exc
            measurement['execution_ns'] = elapsed
            if status != 'ok':
                measurement['failure_phase'] = status
                if elapsed is None:
                    measurement['execution_missing_reason'] = 'kernel_not_started'
                raise ValueError(f'CPU tool failed at {status}')
            return json.loads(value)

        return await self.start_tracked(self._admit_and_run(ctx, fields, call_ref, invoke, shield_execution=True))
