"""Node-local evidence. A tool result is not evidence of a subsequent model request."""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
import re
from threading import Lock
from typing import get_args
from uuid import UUID

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.tools import BaseTool
from langchain_core.tools.base import _handle_tool_error, _handle_validation_error
from langgraph.types import Command
from pydantic import ValidationError
from pydantic.v1 import ValidationError as ValidationErrorV1
from pydantic_core import ErrorType

from .journal import Event, Journal, RunContext


# In addition to host-declared opaque values, protect common labelled credentials in
# textual feedback. Keep the surrounding text (and line boundaries) intact.
# For a header, the scheme and all of its parameters are a single value, not
# whitespace-delimited credentials. For a quoted field stop at its closing quote.
# Only a JSON string field may span lines between its key, colon and quoted value.
_JSON_STRING_SEPARATOR = r'"[ \t\r\n]*:[ \t\r\n]*(?=")'
_AUTHORIZATION = re.compile(
    rf'''(?ix)(\bauthorization\b(?:{_JSON_STRING_SEPARATOR}|["']?[ \t]*[:=][ \t]*))'''
    r'''(?:"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\r\n]*)''')
_CREDENTIAL_NAME = r'(?:[\w-]*api[_-]?key|[\w-]*token|[\w-]*password|[\w-]*secret)'
_CREDENTIAL_KEY = re.compile(rf'(?i)\b(?:authorization|{_CREDENTIAL_NAME})\Z')
_CREDENTIAL = re.compile(
    rf'''(?ix)(\b{_CREDENTIAL_NAME}\b'''
    rf'''(?:{_JSON_STRING_SEPARATOR}|["']?[^\S\r\n]*[:=][^\S\r\n]*)(?:(?:bearer|basic)[^\S\r\n]+)?)'''
    r'''(\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\]]+)''')
_BEARER = re.compile(r'(?i)(\bbearer[ \t]+)[\w.~+/=-]+')
_BUILTIN_VALIDATION_CODES = frozenset(get_args(ErrorType))
_PLAN = re.compile(r'(?im)^[ \t]*(?:plan|计划)[ \t]*[:：]\s*(\S[^\r\n]*)')


def _text_parts(message: BaseMessage) -> Iterator[str]:
    if isinstance(message.content, str):
        yield message.content
    else:
        for block in message.content:
            if isinstance(block, str):
                yield block
            elif block.get('type') in ('text', 'text-plain') and isinstance(block.get('text'), str):
                yield block['text']
            elif (isinstance(message, ToolMessage) and block.get('type') == 'file'
                  and block.get('source_type') == 'text' and isinstance(block.get('url'), str)):
                # LangChain v0 stores *inline text* in this field; generation normalizes it
                # to text-plain.text. Never resolve references or decode attachments.
                yield block['url']


@dataclass(frozen=True, repr=False)
class EvidenceRedactor:
    sensitive_values: tuple[str, ...]

    @staticmethod
    def is_credential_key(key: str) -> bool:
        return _CREDENTIAL_KEY.search(key) is not None

    def text(self, text: str) -> str:
        def mask(match: re.Match) -> str:
            # Preserve sentence punctuation after a bare value in an error message.
            suffix = '.' if match[0].endswith('.') else ''
            return match[1] + '[REDACTED]' + suffix

        for value in sorted(self.sensitive_values, key=len, reverse=True):
            if value:
                text = text.replace(value, '[REDACTED]')
        text = _AUTHORIZATION.sub(r'\g<1>[REDACTED]', text)
        return _BEARER.sub(mask, _CREDENTIAL.sub(mask, text))

    def call_ref(self, ref: str | None) -> str | None:
        if ref is not None and self.text(ref) != ref:
            # Preserve distinct correlations even if two IDs contain credentials.
            return 'redacted:' + sha256(ref.encode()).hexdigest()
        return ref


@dataclass
class GenerationAdmission:
    entered: bool = False


class GenerationLimiter(BaseRateLimiter):
    """LangChain acquires the configured limiter after cache lookup, before generation."""

    def __init__(self, limiter: BaseRateLimiter | None, current: ContextVar[GenerationAdmission | None]):
        self.limiter = limiter
        self.current = current

    def _record(self, acquired: bool) -> bool:
        admission = self.current.get()
        if admission is not None:
            admission.entered = acquired
        return acquired

    def acquire(self, *, blocking: bool = True) -> bool:
        return self._record(self.limiter.acquire(blocking=blocking) if self.limiter else True)

    async def aacquire(self, *, blocking: bool = True) -> bool:
        return self._record(await self.limiter.aacquire(blocking=blocking) if self.limiter else True)


@dataclass
class ObservedModel:
    limiter: GenerationLimiter
    users: int = 0


class ModelEvidenceBoundary(AgentMiddleware):
    def __init__(self):
        self.admission: ContextVar[GenerationAdmission | None] = ContextVar('generation_admission', default=None)
        self._observed: dict[int, ObservedModel] = {}
        self._lock = Lock()

    @contextmanager
    def observe(self, model: BaseChatModel) -> Iterator[None]:
        # Binding and actual invocations can overlap or finish in either order.
        # Keep the provider instance (including its mutable state) and restore its limiter.
        with self._lock:
            observed = self._observed.get(id(model))
            if observed is None:
                observed = ObservedModel(GenerationLimiter(model.rate_limiter, self.admission))
                self._observed[id(model)] = observed
                model.rate_limiter = observed.limiter
            observed.users += 1
        token = self.admission.set(GenerationAdmission())
        try:
            yield
        finally:
            self.admission.reset(token)
            with self._lock:
                observed.users -= 1
                if not observed.users:
                    model.rate_limiter = observed.limiter.limiter
                    del self._observed[id(model)]

    async def awrap_model_call(self, request, handler):
        with self.observe(request.model):
            return await handler(request)


@dataclass
class PendingRequest:
    round_id: int
    admission: GenerationAdmission
    feedback: list[Event]


def _mentions_validation_data(text: str, value, depth: int = 0) -> bool:
    """Check guidance against untrusted validation values without serializing them."""
    if depth > 32:
        return True  # Unknown/recursive data can't establish public guidance.
    if isinstance(value, str):
        return bool(value and (value in text or text in value))
    if value is None or type(value) in (bool, int, float):
        return str(value) in text
    if isinstance(value, dict):
        return any(_mentions_validation_data(text, k, depth + 1) or _mentions_validation_data(text, v, depth + 1)
                   for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return any(_mentions_validation_data(text, item, depth + 1) for item in value)
    return True


@dataclass
class ToolConversion:
    call_ref: str
    args: dict = field(repr=False)
    original: dict | None = None


class HandledToolErrors(AgentMiddleware):
    """BaseTool converts some exceptions without firing on_tool_error."""

    def __init__(self, evidence: 'NodeEvidence'):
        self.evidence = evidence
        self.current: ContextVar[ToolConversion | None] = ContextVar('tool_conversion', default=None)
        self.instrumented: dict[int, BaseTool] = {}

    def _observe(self, policy, convert):
        def before_conversion(error):
            conversion = self.current.get()
            if conversion is None:
                return convert(error, flag=policy)
            conversion.original = self.evidence.error_payload(error)
            if not isinstance(error, (ValidationError, ValidationErrorV1)):
                return convert(error, flag=policy)
            self.evidence.restrict_validation_feedback(conversion.call_ref)
            guidance = convert(error, flag=policy)
            self.evidence.check_validation_guidance(conversion, error, guidance, policy)
            return guidance
        return before_conversion

    def register(self, tool):
        if not isinstance(tool, BaseTool):
            return
        updates = {}
        if tool.handle_tool_error:
            updates['handle_tool_error'] = self._observe(tool.handle_tool_error, _handle_tool_error)
        if tool.handle_validation_error:
            updates['handle_validation_error'] = self._observe(tool.handle_validation_error, _handle_validation_error)
        if updates:
            self.instrumented[id(tool)] = tool.model_copy(update=updates)

    async def awrap_tool_call(self, request, handler):
        tool = self.instrumented.get(id(request.tool))
        if tool is None:
            return await handler(request)
        call = request.tool_call
        conversion = ToolConversion(call['id'], call['args'])
        token = self.current.set(conversion)
        try:
            return await handler(request.override(tool=tool))
        finally:
            self.current.reset(token)
            if conversion.original is not None:
                await self.evidence.emit_tool_event(call['name'], call['id'], 'tool.error', conversion.original)


class NodeEvidence(AsyncCallbackHandler):
    run_inline = True  # The calling model and its post-cache limiter must inherit this request marker.
    raise_error = True  # Never confirm a run on the strength of an uncommitted observation.

    def __init__(self, context: RunContext, journal: Journal, redactor: EvidenceRedactor):
        self.context = context
        self.journal = journal
        self.redactor = redactor
        self.boundary = ModelEvidenceBoundary()
        self.handled_errors = HandledToolErrors(self)
        self._tools: dict[UUID, tuple[str, str]] = {}
        self._rounds = count(1)
        self._requests: dict[UUID, PendingRequest] = {}
        self._call_rounds: dict[str, int] = {}
        self._validation_guidance: dict[str, str | None] = {}

    def restrict_validation_feedback(self, ref: str):
        self._validation_guidance[ref] = None

    def check_validation_guidance(self, conversion: ToolConversion, error, guidance, policy):
        try:
            if type(guidance) is not str:
                return
            # A configured string is returned verbatim. Only dynamic results
            # need checking for text derived from this failed invocation.
            fixed_literal = type(policy) is str and guidance is policy
            if not fixed_literal:
                if _mentions_validation_data(guidance, conversion.args):
                    return
                issues = error.errors(include_url=False) if isinstance(error, ValidationError) else error.errors()
                if any(_mentions_validation_data(guidance, value) for issue in issues for value in issue.values()):
                    return
            self._validation_guidance[conversion.call_ref] = self.redactor.text(guidance)
        except Exception:
            # A custom validator's context need not be inspectable. Leave the call
            # restricted, without interfering with conversion or logging that context.
            return

    def _feedback_text(self, ref: str, text: str) -> str:
        projected = self.redactor.text(text)
        if text and ref in self._validation_guidance:
            # A converter or later middleware may expose private inputs in any format.
            # Only permit the vetted guidance (or a crop of it), on *every* delivery.
            guidance = self._validation_guidance[ref]
            if guidance is None or projected not in guidance:
                return '[REDACTED]'
        return projected

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if self.boundary.admission.get() is None:
            return
        admission = GenerationAdmission()
        self.boundary.admission.set(admission)
        request = self._requests[run_id] = PendingRequest(next(self._rounds), admission, [])
        for batch in messages:
            for message in batch:
                if isinstance(message, ToolMessage):
                    for text in _text_parts(message):
                        request.feedback.append(Event(
                            'model.feedback', {'phase': 'input', 'text': self._feedback_text(message.tool_call_id, text)},
                            source='middleware', layer='model', program=True, model=True,
                            round_id=request.round_id, call_ref=self.redactor.call_ref(message.tool_call_id)))

    async def _finish_request(self, run_id: UUID) -> PendingRequest | None:
        request = self._requests.pop(run_id, None)
        if request is not None and request.admission.entered and request.feedback:
            await self.journal.emit(self.context, *request.feedback)
        return request

    async def on_llm_error(self, error, *, run_id, **kwargs):
        await self._finish_request(run_id)

    async def _model_output(self, kind: str, payload: dict, round_id: int, ref: str | None = None):
        await self.journal.emit(self.context, Event(
            kind, {'phase': 'output', **payload}, source='middleware', layer='model',
            program=False, model=True, round_id=round_id, call_ref=self.redactor.call_ref(ref)))

    async def on_llm_end(self, response, *, run_id, **kwargs):
        request = await self._finish_request(run_id)
        if request is None:
            return
        round_id = request.round_id
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, 'message', None)
                if not isinstance(message, AIMessage):
                    continue
                # A cached choice can cause real work in this logical round without
                # delivering inputs to, or generating outputs from, a model client.
                for call in message.tool_calls:
                    if call['id'] is not None:
                        self._call_rounds[call['id']] = round_id
                if not request.admission.entered:
                    continue
                for text in _text_parts(message):
                    if match := _PLAN.search(self.redactor.text(text)):
                        await self._model_output('model.plan', {'summary': match[1][:256]}, round_id)
                for call in message.tool_calls:
                    await self._model_output('model.tool_choice', {'tool_name': self.redactor.text(call['name'])},
                                             round_id, call['id'])
                    if call['name'] == 'write_todos' and isinstance(todos := call['args'].get('todos'), list):
                        steps = [item['content'] for item in todos if isinstance(item, dict)
                                 and isinstance(item.get('content'), str)]
                        if steps:
                            summary = self.redactor.text('; '.join(steps))[:256]
                            await self._model_output('model.plan', {'summary': summary}, round_id, call['id'])

    async def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, tool_call_id=None, **kwargs):
        if tool_call_id is not None and (metadata or {}).get('langgraph_node') == 'tools':
            self._tools[run_id] = serialized['name'], tool_call_id

    def error_payload(self, error: BaseException) -> dict:
        if isinstance(error, (ValidationError, ValidationErrorV1)):
            # Locations can contain caller-supplied mapping keys. Only emit known
            # structural codes, never locations, messages, inputs or custom context.
            codes = {'validation_error'}
            if isinstance(error, ValidationError):
                issues = error.errors(include_input=False, include_context=False, include_url=False)
                codes = {issue['type'] if issue['type'] in _BUILTIN_VALIDATION_CODES else 'validation_error'
                         for issue in issues}
            return {'error_type': 'ValidationError', 'detail': '[REDACTED]', 'validation_codes': sorted(codes)}
        return {'error_type': self.redactor.text(type(error).__name__), 'detail': self.redactor.text(str(error))[:512]}

    async def emit_tool_event(self, name: str, ref: str, kind: str, payload: dict):
        await self.journal.emit(self.context, Event(
            kind, {**payload, 'tool_name': self.redactor.text(name)}, source='program', layer='tool',
            round_id=self._call_rounds.get(ref), call_ref=self.redactor.call_ref(ref)))

    async def _tool_event(self, run_id: UUID, kind: str, payload: dict):
        if tool := self._tools.pop(run_id, None):
            await self.emit_tool_event(*tool, kind, payload)

    async def on_tool_error(self, error, *, run_id, **kwargs):
        if run_id in self._tools:
            if isinstance(error, (ValidationError, ValidationErrorV1)):
                self.restrict_validation_feedback(self._tools[run_id][1])
            await self._tool_event(run_id, 'tool.error', self.error_payload(error))

    async def on_tool_end(self, output, *, run_id, **kwargs):
        if run_id not in self._tools:
            return
        conversion = self.handled_errors.current.get()
        if conversion and conversion.original is not None and conversion.call_ref == self._tools[run_id][1]:
            del self._tools[run_id]  # The converter already observed the original failure.
            return
        if isinstance(output, ToolMessage) and isinstance(output.content, str):
            payload = {'result_type': 'text', 'line_count': len(output.content.splitlines())}
        else:
            payload = {'result_type': 'command' if isinstance(output, Command) else 'blocks'}
        kind = 'tool.error' if isinstance(output, ToolMessage) and output.status == 'error' else 'tool.result'
        await self._tool_event(run_id, kind, payload)
