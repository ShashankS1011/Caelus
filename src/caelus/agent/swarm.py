"""Parallel multi-companion swarm coordinator with isolated scratchpads and fault isolation."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, Union

from caelus.companions.personality import get_companion
from caelus.companions.roles import compose_system_prompt, get_specialist_role

logger = logging.getLogger(__name__)

MAX_SWARM_CONCURRENCY = 16
MAX_SWARM_WORKERS = 32


@dataclass
class SwarmWorkerSpec:
    """Bounded work order assigned to a single companion + specialist role worker."""

    task_id: str
    companion_id: str
    role_id: str
    prompt: str
    timeout_s: float = 45.0
    allowed_tools: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwarmWorkerOutcome:
    """Isolated execution outcome for one swarm worker."""

    task_id: str
    companion_id: str
    role_id: str
    status: str  # "completed" | "failed" | "timeout"
    output: str
    error: Optional[str]
    duration_ms: int
    scratchpad: Dict[str, Any] = field(default_factory=dict)
    proposed_facts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwarmProgressEvent:
    """JSON-serializable lifecycle event emitted during swarm execution."""

    event_type: str
    swarm_id: str
    task_id: Optional[str]
    companion_id: Optional[str]
    role_id: Optional[str]
    status: str
    detail: str
    timestamp_ms: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwarmResult:
    """Aggregated result of a completed parallel companion swarm run."""

    swarm_id: str
    outcomes: List[SwarmWorkerOutcome]
    merged_summary: str
    proposed_facts: List[str]
    total_duration_ms: int
    succeeded: int
    failed: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


WorkerRunner = Callable[
    [SwarmWorkerSpec, str, Dict[str, Any]],
    Awaitable[Tuple[str, List[str]]],
]
ProgressCallback = Callable[[SwarmProgressEvent], Union[None, Awaitable[None]]]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _dedupe_facts(outcomes: Sequence[SwarmWorkerOutcome]) -> List[str]:
    seen: set[str] = set()
    merged: List[str] = []
    for outcome in outcomes:
        for raw_fact in outcome.proposed_facts:
            fact = str(raw_fact or "").strip()
            if fact and fact not in seen:
                seen.add(fact)
                merged.append(fact)
    return merged


def _build_merged_summary(outcomes: Sequence[SwarmWorkerOutcome]) -> str:
    sections: List[str] = []
    failures: List[str] = []
    for outcome in outcomes:
        header = f"[{outcome.companion_id.upper()} / {outcome.role_id}]"
        if outcome.status == "completed":
            body = outcome.output.strip() or "(no output)"
            sections.append(f"{header}\n{body}")
        else:
            err = outcome.error or outcome.status
            failures.append(f"- {header} ({outcome.task_id}): {outcome.status} — {err}")
    if failures:
        sections.append("[FAILED WORKERS]\n" + "\n".join(failures))
    return "\n\n".join(sections)


class CompanionSwarmCoordinator:
    """Executes parallel companion workers with isolated scratchpads and fault isolation."""

    def __init__(
        self,
        *,
        worker_runner: Optional[WorkerRunner] = None,
        supervisor: Optional[Any] = None,
        max_concurrency: int = 3,
        on_event: Optional[ProgressCallback] = None,
        user_name: str = "",
    ) -> None:
        self._worker_runner = worker_runner
        self._supervisor = supervisor
        self.max_concurrency = max(1, min(MAX_SWARM_CONCURRENCY, int(max_concurrency)))
        self._on_event = on_event
        self._user_name = user_name

    def _build_supervisor_runner(
        self,
        parent_session_id: str,
        parent_cancel_token: Optional[Any] = None,
    ) -> WorkerRunner:
        from caelus.agent.supervisor import SubagentTaskSpec

        supervisor = self._supervisor

        async def _run_via_supervisor(
            spec: SwarmWorkerSpec,
            system_prompt: str,
            scratchpad: Dict[str, Any],
        ) -> Tuple[str, List[str]]:
            if spec.allowed_tools is not None:
                raise ValueError(
                    f"Swarm worker '{spec.task_id}' requested allowed_tools ceiling, "
                    "which is not supported by SubagentSupervisor yet."
                )
            task_spec = SubagentTaskSpec(
                target_role=spec.role_id,
                objective=spec.prompt,
                context_slice="Focus strictly on the objective above.",
                companion_id=spec.companion_id,
                timeout_seconds=spec.timeout_s,
            )
            call_kwargs: Dict[str, Any] = {
                "parent_session_id": parent_session_id,
                "require_delegation_privilege": False,
            }
            if parent_cancel_token is not None:
                call_kwargs["parent_cancel_token"] = parent_cancel_token
            res = await supervisor.delegate_subtask(task_spec, **call_kwargs)
            scratchpad["subagent_run_id"] = res.run_id
            if res.status != "completed":
                raise RuntimeError(res.error or f"Subagent ended with status '{res.status}'")
            return str(res.output or ""), []

        return _run_via_supervisor

    async def _emit(
        self,
        *,
        event_type: str,
        swarm_id: str,
        status: str,
        detail: str,
        task_id: Optional[str] = None,
        companion_id: Optional[str] = None,
        role_id: Optional[str] = None,
    ) -> None:
        if self._on_event is None:
            return
        event = SwarmProgressEvent(
            event_type=event_type,
            swarm_id=swarm_id,
            task_id=task_id,
            companion_id=companion_id,
            role_id=role_id,
            status=status,
            detail=detail,
            timestamp_ms=_now_ms(),
        )
        try:
            res = self._on_event(event)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("Swarm progress callback failed for %s: %s", event_type, exc)

    async def _run_worker(
        self,
        spec: SwarmWorkerSpec,
        *,
        swarm_id: str,
        runner: WorkerRunner,
        sem: asyncio.Semaphore,
    ) -> SwarmWorkerOutcome:
        scratchpad: Dict[str, Any] = {}

        async with sem:
            await self._emit(
                event_type="worker_started",
                swarm_id=swarm_id,
                task_id=spec.task_id,
                companion_id=spec.companion_id,
                role_id=spec.role_id,
                status="running",
                detail=f"Started {spec.companion_id}/{spec.role_id}",
            )
            t0 = time.perf_counter()
            try:
                companion = get_companion(spec.companion_id)
                role = get_specialist_role(spec.role_id)
                system_prompt = compose_system_prompt(companion, role, user_name=self._user_name)
                raw_out, raw_facts = await asyncio.wait_for(
                    runner(spec, system_prompt, scratchpad),
                    timeout=max(0.01, float(spec.timeout_s)),
                )
                duration_ms = int((time.perf_counter() - t0) * 1000.0)
                outcome = SwarmWorkerOutcome(
                    task_id=spec.task_id,
                    companion_id=spec.companion_id,
                    role_id=spec.role_id,
                    status="completed",
                    output=str(raw_out or ""),
                    error=None,
                    duration_ms=duration_ms,
                    scratchpad=dict(scratchpad),
                    proposed_facts=[str(f) for f in (raw_facts or ())],
                )
                ev_type = "worker_completed"
                detail = f"Completed {spec.companion_id}/{spec.role_id}"
            except asyncio.TimeoutError:
                duration_ms = int((time.perf_counter() - t0) * 1000.0)
                outcome = SwarmWorkerOutcome(
                    task_id=spec.task_id,
                    companion_id=spec.companion_id,
                    role_id=spec.role_id,
                    status="timeout",
                    output="",
                    error=f"Timed out after {spec.timeout_s}s",
                    duration_ms=duration_ms,
                    scratchpad=dict(scratchpad),
                    proposed_facts=[],
                )
                ev_type = "worker_timeout"
                detail = outcome.error or "Worker timed out"
            except Exception as exc:
                duration_ms = int((time.perf_counter() - t0) * 1000.0)
                outcome = SwarmWorkerOutcome(
                    task_id=spec.task_id,
                    companion_id=spec.companion_id,
                    role_id=spec.role_id,
                    status="failed",
                    output="",
                    error=str(exc),
                    duration_ms=duration_ms,
                    scratchpad=dict(scratchpad),
                    proposed_facts=[],
                )
                ev_type = "worker_failed"
                detail = outcome.error or "Worker failed"

            await self._emit(
                event_type=ev_type,
                swarm_id=swarm_id,
                task_id=spec.task_id,
                companion_id=spec.companion_id,
                role_id=spec.role_id,
                status=outcome.status,
                detail=detail,
            )
            return outcome

    async def run(
        self,
        specs: Sequence[SwarmWorkerSpec],
        *,
        swarm_id: Optional[str] = None,
        parent_session_id: str = "swarm",
        parent_cancel_token: Optional[Any] = None,
    ) -> SwarmResult:
        """Executes worker specs concurrently with isolated scratchpads and aggregates outcomes."""
        if len(specs) > MAX_SWARM_WORKERS:
            raise ValueError(f"Swarm worker count {len(specs)} exceeds limit ({MAX_SWARM_WORKERS}).")
        runner = self._worker_runner
        if runner is None:
            if self._supervisor is None:
                raise ValueError("CompanionSwarmCoordinator requires worker_runner or supervisor.")
            runner = self._build_supervisor_runner(
                parent_session_id,
                parent_cancel_token=parent_cancel_token,
            )

        sid = swarm_id or f"swarm-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()
        await self._emit(
            event_type="swarm_started",
            swarm_id=sid,
            status="running",
            detail=f"Launching {len(specs)} worker(s) with max_concurrency={self.max_concurrency}",
        )

        sem = asyncio.Semaphore(self.max_concurrency)
        try:
            outcomes = list(
                await asyncio.gather(
                    *(self._run_worker(spec, swarm_id=sid, runner=runner, sem=sem) for spec in specs)
                )
            )
        except BaseException as exc:
            await self._emit(
                event_type="swarm_completed",
                swarm_id=sid,
                status="failed",
                detail=str(exc) or exc.__class__.__name__,
            )
            raise

        total_ms = int((time.perf_counter() - t0) * 1000.0)
        succeeded = sum(1 for o in outcomes if o.status == "completed")
        failed = len(outcomes) - succeeded
        final_status = "completed" if failed == 0 else ("partial" if succeeded > 0 else "failed")

        result = SwarmResult(
            swarm_id=sid,
            outcomes=outcomes,
            merged_summary=_build_merged_summary(outcomes),
            proposed_facts=_dedupe_facts(outcomes),
            total_duration_ms=total_ms,
            succeeded=succeeded,
            failed=failed,
        )
        await self._emit(
            event_type="swarm_completed",
            swarm_id=sid,
            status=final_status,
            detail=f"Finished {succeeded} succeeded, {failed} failed",
        )
        return result
