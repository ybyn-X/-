"""Host-loop FIFO admission, before submission to the shared blocking I/O pool."""
import asyncio
from collections import deque
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from time import perf_counter_ns
from uuid import uuid4

from langgraph.errors import GraphBubbleUp

from .contracts import StoreUnavailable, WorkflowError
from .journal import Event, Journal, RunContext, require_committed_writes


@dataclass(frozen=True)
class RuntimeLimits:
    io_active_limit: int
    io_queue_limit: int

    def __post_init__(self):
        for name, minimum in [('io_active_limit', 1), ('io_queue_limit', 0)]:
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')


class ResourceBusy(WorkflowError, GraphBubbleUp):
    """Admission denial must cross Agent retry/error handlers as graph control flow."""

    def __init__(self, details: dict):
        super().__init__('RESOURCE_BUSY')
        self.details = details


class DispatchStoreUnavailable(StoreUnavailable):
    def __init__(self, work_id: str):
        super().__init__()
        self.work_id = work_id


class IODispatch:
    def __init__(self, limits: RuntimeLimits, journal: Journal):
        self.limits = limits
        self.journal = journal
        self._pool = ThreadPoolExecutor(max_workers=limits.io_active_limit, thread_name_prefix='workflow-io')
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

    async def run(self, ctx: RunContext, stage: str, operation: Callable, *, blocking: bool,
                  call_ref=None, client_step: tuple[int, ...] = ()):
        return await self.start_tracked(self._admit_and_run(ctx, stage, operation, blocking, call_ref, client_step))

    async def _admit_and_run(self, ctx, stage, operation, blocking, call_ref, client_step):
        work_id = uuid4().hex
        fields = {'resource': 'io', 'stage': stage, 'mode': 'thread' if blocking else 'async'}

        if client_step:
            fields['client_step'] = list(client_step)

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
        if self._active < self.limits.io_active_limit:
            self._active += 1
            admitted = arrived
        elif len(self._waiters) < self.limits.io_queue_limit:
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
            reason = {'reason': 'queue_full', 'active_limit': self.limits.io_active_limit,
                      'queue_limit': self.limits.io_queue_limit}
            await emit('work.rejected', code='RESOURCE_BUSY', **reason)
            raise ResourceBusy({**fields, **reason, 'work_id': work_id})

        try:
            await emit('work.admitted', queue_ns=admitted - arrived)
        except BaseException:
            self._release()
            raise

        execution_ns = None

        def in_thread():
            nonlocal execution_ns
            started = perf_counter_ns()
            try:
                return operation()
            finally:
                execution_ns = perf_counter_ns() - started

        async def execute():
            nonlocal execution_ns
            status = 'failed'
            try:
                with require_committed_writes():
                    if blocking:
                        loop = asyncio.get_running_loop()
                        result = await loop.run_in_executor(self._pool, copy_context().run, in_thread)
                    else:
                        started = perf_counter_ns()
                        try:
                            result = await operation()
                        finally:
                            execution_ns = perf_counter_ns() - started
                status = 'succeeded'
                return result
            except StoreUnavailable as exc:
                raise storage_failure() from exc
            finally:
                retrieved = perf_counter_ns()
                self._release()
                # Only the journal obligation outlives cancellation, not a native operation.
                finish = emit('work.finished', status=status, queue_ns=admitted - arrived,
                              dispatch_ns=retrieved - admitted, execution_ns=execution_ns)
                await asyncio.shield(self.start_tracked(finish))

        if not blocking:
            return await execute()
        # A thread cannot be stopped by cancelling its asyncio caller. The collector
        # owns the slot and the final timing record until the real result arrives.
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
        # A surviving branch can schedule its next leaf (or another branch) while draining.
        while self._inflight:
            await asyncio.wait(tuple(self._inflight))
        self._pool.shutdown()
        if self._unreported_writes:
            raise StoreUnavailable()
