"""Values returned by the workflow submission and query APIs."""
from dataclasses import dataclass
from typing import Any

from langgraph.errors import GraphBubbleUp


class WorkflowError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class StoreUnavailable(WorkflowError, GraphBubbleUp):
    """An uncommitted observation cannot be retried or converted into Agent feedback."""

    def __init__(self):
        super().__init__('STORE_UNAVAILABLE')


@dataclass(frozen=True)
class TaskHandle:
    task_id: str
    topic: str


@dataclass(frozen=True)
class NodeRecord:
    task_id: str
    node_run_id: str
    node_key: str
    parent_run_ids: list[str]
    status: str
    started_at: str
    ended_at: str | None
    output: dict | None


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    topic: str
    status: str
    accepted_at: str
    started_at: str | None
    ended_at: str | None
    result: Any
    failure: dict | None
    evaluation_status: str
    evaluation_receipt: Any
    nodes: tuple[NodeRecord, ...]


@dataclass(frozen=True)
class EventRecord:
    task_id: str
    seq: int
    node_run_id: str | None
    round_id: int | None
    work_id: str | None
    call_ref: str | None
    source: str
    layer: str
    program: bool
    model: bool
    kind: str
    at: str
    payload: dict


@dataclass(frozen=True)
class EventPage:
    events: tuple[EventRecord, ...]
    next_after_seq: int
