"""Offline terminal evaluation, including a host killed inside its plugin.

Run with `python -m examples.terminal_evaluation`.
"""
import asyncio
from contextlib import contextmanager
from dataclasses import replace
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.single_node_workflow import GatedEchoModel, ModelGate, echo_definition
from workflow_runtime import RuntimePolicies, open_reader, open_runtime


def offline_policies():
    gate = ModelGate()
    gate.release.set()
    return RuntimePolicies(model_factory=lambda _: GatedEchoModel(gate=gate))


def paused_topic(directory, entered=None):
    async def pause(record):
        with (directory / 'evaluation-calls').open('a', encoding='ascii') as calls:
            print(record.task_id, file=calls)
        if entered is not None:
            entered.send(record.task_id)
            await asyncio.Event().wait()
        return 'unexpected replay'

    return replace(echo_definition(), evaluator=pause)


def _paused_host(directory, entered):
    async def serve():
        async with open_runtime([paused_topic(directory, entered)], directory, policies=offline_policies()) as runtime:
            task = await runtime.submit('echo', {'text': 'keep this answer'})
            await runtime.wait(task.task_id)

    with entered:
        asyncio.run(serve())


@contextmanager
def paused_host(directory):
    ctx = multiprocessing.get_context('spawn')
    receive, send = ctx.Pipe(duplex=False)
    owner = ctx.Process(target=_paused_host, args=(directory, send))
    owner.start()
    send.close()
    try:
        with receive:
            if not receive.poll(30):
                raise TimeoutError('evaluator did not signal entry')
            yield owner, receive.recv()
    finally:
        if owner.is_alive():
            owner.kill()
        owner.join(10)
        assert not owner.is_alive()
        owner.close()


async def demo(directory):
    calls = []

    async def mark(record):
        calls.append(record.task_id)
        return 'checked'

    async def reject(record):
        calls.append(record.task_id)
        raise ValueError('demo-only private detail')

    plain = echo_definition()
    topics = [plain, replace(plain, topic='marked', evaluator=mark), replace(plain, topic='error', evaluator=reject)]
    async with open_runtime(topics, directory, policies=offline_policies()) as runtime:
        for topic in topics:
            handle = await runtime.submit(topic.topic, {'text': topic.topic})
            record = await runtime.wait(handle.task_id)
            print(record.topic, record.status, record.evaluation_status, record.evaluation_receipt,
                  'calls:', calls.count(record.task_id))

    with paused_host(directory) as (owner, task_id):
        async with open_reader(directory) as reader:
            before = await reader.get(task_id)
            print('during plugin:', before.status, before.evaluation_status)
        owner.kill()
        owner.join(10)
        assert owner.exitcode not in (None, 0)
    async with open_runtime([paused_topic(directory)], directory, policies=offline_policies()) as successor:
        after = await successor.wait(task_id)
        count = (directory / 'evaluation-calls').read_text().splitlines().count(task_id)
        print('after takeover:', after.result, after.evaluation_status, after.evaluation_receipt, 'calls:', count)
        assert after.result == before.result and after.evaluation_status == 'interrupted' and count == 1


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        asyncio.run(demo(Path(tmp)))
