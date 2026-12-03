"""The offline report topic used by examples.verify_workflows_end_to_end."""
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from threading import Barrier, Event

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import ToolException, tool

from workflow_runtime import EdgeSpec, InputBinding, NodeSpec, WorkflowDefinition


PAIRS = (('blue-report', 'gold-report'), ('fault-report', 'peer-report'))
PRIVATE = 'synthetic-confirm-detail'
GUIDANCE = 'Supply a non-empty report label.'


@tool
def confirm(label: str) -> str:
    """Confirm the label printed on the report."""
    if not label:
        raise ToolException(f'empty report label: token={PRIVATE}')
    return label


# Only the tool boundary sees the original exception; the next client gets safe guidance.
confirm.handle_tool_error = GUIDANCE


def digest(label: str) -> dict:
    """Compute a report digest and identify the execution process."""
    return {'sha256': hashlib.sha256(label.encode()).hexdigest(), 'pid': os.getpid(),
            'start': multiprocessing.get_start_method()}


class ReportProbes:
    def __init__(self):
        self.sessions = {}
        for first, second in PAIRS:
            self.sessions[first] = self.sessions[second] = Barrier(2, timeout=20)
        self.branches = {label: Barrier(2, timeout=20) for label in self.sessions}
        self.release_late = Event()
        self.late_returned = Event()
        self.client_errors = []
        self.client_calls = []
        self.evaluations = Counter()

    async def evaluate(self, record):
        self.evaluations[record.task_id] += 1
        return f'checked/{record.task_id}/{self.evaluations[record.task_id]}'


class ReportModel(BaseChatModel):
    probes: ReportProbes

    @property
    def _llm_type(self):
        return 'offline-report'

    def bind_tools(self, tools, **kwargs):
        assert {t.name for t in tools} == {'confirm', 'write', 'digest'}
        return self.bind()

    def _generate(self, messages, **kwargs):
        node, inputs = json.loads(next(m.content for m in messages if isinstance(m, HumanMessage)))
        label = inputs['label']
        last = messages[-1]
        self.probes.client_calls.append((label, node))

        def call(name, ref, **args):
            return AIMessage(content='', tool_calls=[{'name': name, 'id': ref, 'args': args}])

        if isinstance(last, ToolMessage):
            if last.status == 'error':
                self.probes.client_errors.append((label, node, last.tool_call_id, last.content))
                assert node == 'confirm' and last.tool_call_id == 'empty-label' and last.content == GUIDANCE
                reply = call('confirm', 'label', label=label)
            else:
                reply = AIMessage(content=last.content)
        elif node == 'confirm':
            self.probes.sessions[label].wait()  # One root from each task in this pair.
            reply = (call('confirm', 'empty-label', label='') if label == 'fault-report'
                     else call('confirm', 'label', label=label))
        elif node in ('save', 'digest'):
            assert inputs['confirm'] == label
            self.probes.branches[label].wait()  # Both active branches of this task, never its peer's.
            if label == 'fault-report':
                if node == 'save':
                    raise RuntimeError('synthetic unhandled report failure')
                if not self.probes.release_late.wait(30):
                    raise TimeoutError('late branch not released')
                self.probes.late_returned.set()
                reply = AIMessage(content='late response')
            elif node == 'save':
                reply = call('write', 'note', path='note.txt', content=label)
            else:
                reply = call('digest', 'hash', label=label)
        else:
            assert node == 'join'
            reply = AIMessage(content=json.dumps({'label': label, 'note': inputs['save'],
                                                  'digest': json.loads(inputs['digest'])}))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def report_topic(probes: ReportProbes):
    def node(key, *parents):
        bindings = (InputBinding('label', 'label'), *(InputBinding(p, 'answer', p) for p in parents))
        return NodeSpec(key, 'report', lambda inputs: {'messages': [('user', json.dumps([key, inputs]))]},
                        lambda state: {'answer': state['messages'][-1].content}, bindings, ('answer',))

    return WorkflowDefinition('report', {'label': str},
                              (node('confirm'), node('save', 'confirm'), node('digest', 'confirm'),
                               node('join', 'save', 'digest')), lambda outputs: json.loads(outputs['join']['answer']),
                              edges=(EdgeSpec('confirm', 'save'), EdgeSpec('confirm', 'digest'),
                                     EdgeSpec('save', 'join'), EdgeSpec('digest', 'join')), evaluator=probes.evaluate)
