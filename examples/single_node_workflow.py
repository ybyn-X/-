"""Run with `python -m examples.single_node_workflow`; no network or credentials."""
import asyncio
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from workflow_runtime import NodeSpec, RuntimePolicies, WorkflowDefinition, open_reader, open_runtime


@dataclass
class ModelGate:
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


class GatedEchoModel(BaseChatModel):
    gate: ModelGate

    @property
    def _llm_type(self):
        return 'offline-echo'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=messages[-1].content))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.gate.entered.set()
        await asyncio.wait_for(self.gate.release.wait(), 15)
        return self._generate(messages)


def echo_definition():
    node = NodeSpec('reply', 'shipping', lambda inputs: {'messages': [('user', inputs['text'])]},
                    lambda state: {'answer': state['messages'][-1].content})
    return WorkflowDefinition('echo', {'text': str}, (node,), lambda outputs: outputs['reply'])


async def demo():
    gate = ModelGate()
    policies = RuntimePolicies(model_factory=lambda name: GatedEchoModel(gate=gate))
    with TemporaryDirectory() as directory:
        async with open_runtime([echo_definition()], directory, policies=policies) as runtime:
            handle = await runtime.submit('echo', {'text': 'offline result'})
            try:
                await asyncio.wait_for(gate.entered.wait(), 10)
                async with open_reader(directory) as reader:
                    print(handle.task_id, (await reader.get(handle.task_id)).status)
            finally:
                gate.release.set()
            record = await runtime.wait(handle.task_id)
        async with open_reader(directory) as reader:
            assert await reader.get(handle.task_id) == record
        assert record.result == {'answer': 'offline result'}
        print(record.status, record.result)


if __name__ == '__main__':
    asyncio.run(demo())
