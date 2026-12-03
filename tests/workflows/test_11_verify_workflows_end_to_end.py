"""Release gate: real ownership, fan-out, tools, failure isolation and process-boundary readback."""
import asyncio
from dataclasses import replace
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from examples.verify_workflows_end_to_end import run_check, verify_report


def test_two_offline_runs_and_mismatched_evidence(tmp_path, monkeypatch):
    for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'LANGCHAIN_API_KEY', 'LANGSMITH_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    for key in ('LANGCHAIN_TRACING_V2', 'LANGSMITH_TRACING'):
        monkeypatch.setenv(key, 'false')
    before = {p.pid for p in multiprocessing.active_children()}
    all_ids = set()
    for _ in range(2):
        with TemporaryDirectory(dir=tmp_path) as tmp:
            ids, snapshots, probes = asyncio.run(run_check(Path(tmp)))
            assert all_ids.isdisjoint(ids.values())
            all_ids.update(ids.values())
            blue, gold = ids['blue-report'], ids['gold-report']
            # Both records are successful with one evaluation. A status-only verifier would pass.
            with pytest.raises(AssertionError, match='wrong task ID'):
                verify_report('blue-report', blue, snapshots[gold], probes)
            with pytest.raises(AssertionError, match='wrong report label'):
                verify_report('blue-report', gold, snapshots[gold], probes)
            # A safe-looking text alone is not delivery of *this* failing call in round two.
            failed = ids['fault-report']
            record, program, model = snapshots[failed]
            wrong_ref = [replace(e, call_ref='unrelated') if e.call_ref == 'empty-label' else e for e in model]
            with pytest.raises(AssertionError, match='next-round error delivery'):
                verify_report('fault-report', failed, (record, program, wrong_ref), probes)
        assert not list(tmp_path.iterdir())
        assert {p.pid for p in multiprocessing.active_children()} <= before
