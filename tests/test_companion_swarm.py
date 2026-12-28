"""Offline async unit tests for CompanionSwarmCoordinator."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Tuple

from caelus.agent.swarm import (
    CompanionSwarmCoordinator,
    SwarmProgressEvent,
    SwarmWorkerSpec,
)


async def test_parallel_fanout_and_concurrency_cap() -> None:
    active = 0
    max_seen = 0

    async def runner(
        spec: SwarmWorkerSpec, system_prompt: str, scratchpad: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.08)
        active -= 1
        return f"{spec.companion_id} done", [f"fact:{spec.companion_id}"]

    specs = [
        SwarmWorkerSpec("t1", "satura", "companion", "alpha"),
        SwarmWorkerSpec("t2", "thena", "scholar", "beta"),
        SwarmWorkerSpec("t3", "luna", "architect", "gamma"),
        SwarmWorkerSpec("t4", "orbita", "advisor", "delta"),
    ]
    coord = CompanionSwarmCoordinator(worker_runner=runner, max_concurrency=2)

    t0 = time.perf_counter()
    res = await coord.run(specs, swarm_id="sw-par")
    elapsed = time.perf_counter() - t0

    assert res.swarm_id == "sw-par"
    assert res.succeeded == 4 and res.failed == 0
    assert max_seen == 2
    assert elapsed < 0.28, f"Expected parallel batches <0.28s, got {elapsed:.3f}s"
    assert [o.task_id for o in res.outcomes] == ["t1", "t2", "t3", "t4"]
    assert "SATURA" in res.merged_summary and "ORBITA" in res.merged_summary


async def test_isolated_scratchpads_and_deduped_facts() -> None:
    async def runner(
        spec: SwarmWorkerSpec, system_prompt: str, scratchpad: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        assert scratchpad == {}
        scratchpad["owner"] = spec.companion_id
        scratchpad["marker"] = f"only-{spec.task_id}"
        await asyncio.sleep(0.01)
        assert scratchpad["owner"] == spec.companion_id
        return f"ok-{spec.task_id}", ["shared fact", f"unique-{spec.companion_id}", "  shared fact  "]

    specs = [
        SwarmWorkerSpec("a", "satura", "companion", "one"),
        SwarmWorkerSpec("b", "thena", "scholar", "two"),
    ]
    res = await CompanionSwarmCoordinator(worker_runner=runner).run(specs)
    assert res.outcomes[0].scratchpad == {"owner": "satura", "marker": "only-a"}
    assert res.outcomes[1].scratchpad == {"owner": "thena", "marker": "only-b"}
    assert res.proposed_facts == ["shared fact", "unique-satura", "unique-thena"]


async def test_fault_and_timeout_isolation() -> None:
    async def runner(
        spec: SwarmWorkerSpec, system_prompt: str, scratchpad: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        if spec.task_id == "boom":
            raise RuntimeError("worker exploded")
        if spec.task_id == "slow":
            await asyncio.sleep(1.0)
            return "too late", []
        return f"healthy-{spec.task_id}", ["ok fact"]

    specs = [
        SwarmWorkerSpec("ok1", "satura", "companion", "p1"),
        SwarmWorkerSpec("boom", "thena", "scholar", "p2"),
        SwarmWorkerSpec("slow", "luna", "architect", "p3", timeout_s=0.05),
        SwarmWorkerSpec("ok2", "orbita", "advisor", "p4"),
    ]
    events: List[SwarmProgressEvent] = []
    coord = CompanionSwarmCoordinator(
        worker_runner=runner,
        max_concurrency=4,
        on_event=events.append,
    )
    res = await coord.run(specs)

    assert res.succeeded == 2 and res.failed == 2
    by_id = {o.task_id: o for o in res.outcomes}
    assert by_id["ok1"].status == "completed"
    assert by_id["ok2"].status == "completed"
    assert by_id["boom"].status == "failed" and "exploded" in (by_id["boom"].error or "")
    assert by_id["slow"].status == "timeout"
    assert "FAILED WORKERS" in res.merged_summary
    assert res.proposed_facts == ["ok fact"]

    assert events[0].event_type == "swarm_started"
    assert events[-1].event_type == "swarm_completed"
    assert events[-1].status == "partial"
    ev_by_task = {(e.task_id, e.event_type) for e in events if e.task_id is not None}
    assert ("ok1", "worker_started") in ev_by_task
    assert ("ok1", "worker_completed") in ev_by_task
    assert ("boom", "worker_failed") in ev_by_task
    assert ("slow", "worker_timeout") in ev_by_task


async def test_real_compose_system_prompt_injection() -> None:
    seen_prompts: Dict[str, str] = {}

    async def runner(
        spec: SwarmWorkerSpec, system_prompt: str, scratchpad: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        seen_prompts[spec.task_id] = system_prompt
        return "ok", []

    specs = [
        SwarmWorkerSpec("p1", "satura", "companion", "hi"),
        SwarmWorkerSpec("p2", "thena", "scholar", "research"),
        SwarmWorkerSpec("p3", "luna", "architect", "design"),
        SwarmWorkerSpec("p4", "orbita", "advisor", "plan"),
    ]
    coord = CompanionSwarmCoordinator(worker_runner=runner, user_name="Alex")
    res = await coord.run(specs)

    assert res.succeeded == 4
    assert len(set(seen_prompts.values())) == 4
    assert "[SPECIALIST ROLE — SCHOLAR]" in seen_prompts["p2"]
    assert "[SPECIALIST ROLE — ARCHITECT]" in seen_prompts["p3"]
    assert "[SPECIALIST ROLE — ADVISOR]" in seen_prompts["p4"]
    assert "Alex" in seen_prompts["p1"]
