"""Offline unit tests for local-only tool capping and swarm subagent context limits."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List

import pytest

from caelus.agent.orchestrator import TurnCompleted
from caelus.agent.supervisor import SubagentSupervisor, SubagentTaskSpec
from caelus.agent.swarm import CompanionSwarmCoordinator, SwarmWorkerSpec
from caelus.companions.roles import LOCAL_MAX_TOOLS, compose_system_prompt, get_specialist_role
from caelus.companions.personality import get_companion
from caelus.config import CaelusConfig
from caelus.core.service import CaelusCoreService
from caelus.gateway.router import ModelGateway, RoutingPolicy
from caelus.protocols import ModelProvider
from caelus.security.approval_manager import ApprovalManager
from caelus.security.firewall import ExecutionFirewall
from caelus.types import ChatChunk, ChatMessage, ToolDefinition


class _CloudClassifyingLocalGateway:
    """Fake gateway under LOCAL_ONLY whose classify_task_tier returns 'cloud'."""

    def __init__(self) -> None:
        self.policy = RoutingPolicy.LOCAL_ONLY
        self.task_tier = "local"
        self.ollama = None

    def classify_task_tier(self, query: str, role_id: str = "advisor") -> str:
        return "cloud"


class _CapturingOrchestrator:
    """Minimal orchestrator capturing the tools list passed to run_turn."""

    def __init__(self) -> None:
        self.captured_tools: List[Any] = []

    async def run_turn(
        self,
        history: List[ChatMessage],
        session_id: str = "default",
        tools: Any = None,
        **_kwargs: Any,
    ) -> AsyncIterator[Any]:
        self.captured_tools = list(tools or [])
        yield TurnCompleted(final_text="ok", usage={}, tool_calls_executed=0, turn_counter=0)


class _RecordingLocalProvider(ModelProvider):
    """Minimal LLM provider recording system prompts and tool names."""

    def __init__(self, reply: str = "done") -> None:
        self.reply = reply
        self.calls: List[Dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return "recording-local-fake"

    async def is_available(self) -> bool:
        return True

    async def stream_chat(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[ChatChunk]:
        self.calls.append(
            {
                "messages": list(messages),
                "tool_names": [getattr(t, "name", str(t)) for t in (tools or [])],
            }
        )
        yield ChatChunk(text_delta=self.reply, is_final=True)


def _make_isolated_cfg(tmp_path: Path, user_name: str = "") -> CaelusConfig:
    return CaelusConfig(
        data_dir=tmp_path / "data",
        workspace_root=tmp_path / "ws",
        user_name=user_name,
        enable_tools_in_chat=True,
    )


def _tool_names(tools: List[Any]) -> List[str]:
    return [t.get("name", "") if isinstance(t, dict) else getattr(t, "name", "") for t in tools]


async def _run_dispatch_capture(
    tmp_path: Path,
    prompt: str,
    role_id: str = "architect",
) -> List[str]:
    cfg = _make_isolated_cfg(tmp_path)
    cfg.workspace_root.mkdir(parents=True, exist_ok=True)
    fw = ExecutionFirewall(
        workspace_root=cfg.workspace_root,
        approval_manager=ApprovalManager(),
        config=cfg,
    )
    gw = _CloudClassifyingLocalGateway()
    svc = CaelusCoreService(cfg=cfg, gateway=gw, firewall=fw)
    orch = _CapturingOrchestrator()
    # CaelusCoreService checks `"run_turn" in self.orchestrator.__dict__` for injected fakes.
    orch.run_turn = orch.run_turn  # type: ignore[method-assign]
    svc.orchestrator = orch
    svc._running = True

    events = [
        ev
        async for ev in svc.dispatch_turn(
            prompt=prompt,
            session_id="proj-cap-test",
            routing_policy=RoutingPolicy.LOCAL_ONLY,
            role_id=role_id,
            chat_mode="project",
        )
    ]
    assert any(isinstance(ev, TurnCompleted) for ev in events)
    return _tool_names(orch.captured_tools)


@pytest.mark.asyncio
async def test_local_only_swarm_prompt_caps_tools_and_prioritizes_run_swarm(tmp_path: Path) -> None:
    names = await _run_dispatch_capture(
        tmp_path,
        "use swarm to write two short markdown notes about Mr Robot",
        role_id="architect",
    )
    assert len(names) <= LOCAL_MAX_TOOLS
    assert names[0] == "run_swarm"


@pytest.mark.asyncio
async def test_local_only_coding_prompt_caps_tools_even_when_tier_is_cloud(tmp_path: Path) -> None:
    names = await _run_dispatch_capture(
        tmp_path,
        "inspect and refactor the authentication middleware in this workspace",
        role_id="architect",
    )
    assert len(names) <= LOCAL_MAX_TOOLS
    assert len(names) > 0


@pytest.mark.asyncio
async def test_swarm_supervisor_runner_passes_short_context_slice() -> None:
    captured_specs: List[SubagentTaskSpec] = []

    class _FakeSupervisor:
        async def delegate_subtask(
            self,
            spec: SubagentTaskSpec,
            **_kwargs: Any,
        ) -> Any:
            captured_specs.append(spec)
            return SimpleNamespace(run_id="sub-1", status="completed", output="ok", error=None)

    coord = CompanionSwarmCoordinator(supervisor=_FakeSupervisor(), max_concurrency=1, user_name="Sudhan")
    runner = coord._build_supervisor_runner(parent_session_id="proj-1")
    spec = SwarmWorkerSpec(
        task_id="worker-1",
        companion_id="caelus",
        role_id="architect",
        prompt="Write note A",
        timeout_s=90.0,
    )
    full_sys_prompt = compose_system_prompt(
        get_companion("caelus"),
        get_specialist_role("architect"),
        user_name="Sudhan",
    )
    out, facts = await runner(spec, full_sys_prompt, {})
    assert out == "ok"
    assert facts == []
    assert len(captured_specs) == 1
    ctx = captured_specs[0].context_slice
    assert ctx == "Focus strictly on the objective above."
    assert "caelus" not in ctx.lower()
    assert "swarm worker" not in ctx.lower()
    assert "\n" not in ctx
    assert len(ctx) < len(full_sys_prompt) // 4


@pytest.mark.asyncio
async def test_supervisor_caps_child_tools_excludes_recursion_and_adds_workspace_guidance(tmp_path: Path) -> None:
    cfg = _make_isolated_cfg(tmp_path, user_name="Sudhan")
    cfg.workspace_root.mkdir(parents=True, exist_ok=True)
    fw = ExecutionFirewall(
        workspace_root=cfg.workspace_root,
        approval_manager=ApprovalManager(),
        config=cfg,
    )
    provider = _RecordingLocalProvider(reply="wrote file")
    gateway = ModelGateway(ollama_provider=provider, policy=RoutingPolicy.LOCAL_ONLY)
    sup = SubagentSupervisor(gateway=gateway, firewall=fw, user_name="Sudhan")

    res = await sup.delegate_subtask(
        SubagentTaskSpec(
            target_role="architect",
            objective="use swarm to write a note in parallel",
            context_slice="Swarm worker worker-1 (caelus/architect).",
            companion_id="caelus",
        ),
        parent_session_id="proj-sub",
        parent_role_id="advisor",
        require_delegation_privilege=False,
    )
    assert res.status == "completed"
    assert len(provider.calls) >= 1
    first_call = provider.calls[0]
    tool_names = first_call["tool_names"]
    assert len(tool_names) <= LOCAL_MAX_TOOLS
    assert "run_swarm" not in tool_names
    assert "delegate_subtask" not in tool_names
    assert "delegate_subtasks" not in tool_names

    sys_msg = first_call["messages"][0].content
    assert f"Workspace root: {cfg.workspace_root}" in sys_msg
    assert "write_file" in sys_msg
    assert "do not search Obsidian unless explicitly requested" in sys_msg


@pytest.mark.asyncio
async def test_run_companion_swarm_defaults_timeout_90_and_passes_user_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured_init: Dict[str, Any] = {}
    captured_specs: List[SwarmWorkerSpec] = []

    class _FakeCoord:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)

        async def run(self, specs: List[SwarmWorkerSpec], **_kwargs: Any) -> Any:
            captured_specs.extend(specs)
            from caelus.agent.swarm import SwarmResult

            return SwarmResult(
                swarm_id="swarm-test",
                outcomes=[],
                merged_summary="done",
                proposed_facts=[],
                total_duration_ms=1,
                succeeded=0,
                failed=0,
            )

    monkeypatch.setattr("caelus.agent.swarm.CompanionSwarmCoordinator", _FakeCoord)

    svc = object.__new__(CaelusCoreService)
    svc.subagent_supervisor = object()
    svc.cfg = _make_isolated_cfg(tmp_path, user_name="Sudhan")
    svc._event_sink = None
    svc._session_cancel_tokens = {}

    await svc.run_companion_swarm(tasks=[{"prompt": "Write note A"}])
    assert captured_init["user_name"] == "Sudhan"
    assert len(captured_specs) == 1
    assert captured_specs[0].timeout_s == 90.0


@pytest.mark.asyncio
async def test_firewall_run_swarm_coerces_hallucinated_role_and_companion(tmp_path: Path) -> None:
    captured_tasks: List[Dict[str, Any]] = []

    async def _fake_swarm(
        tasks: List[Dict[str, Any]],
        max_concurrency: int = 3,
        parent_session_id: str = "swarm",
    ) -> Dict[str, Any]:
        captured_tasks.extend(tasks)
        return {
            "swarm_id": "swarm-coerce",
            "succeeded": len(tasks),
            "failed": 0,
            "total_duration_ms": 5,
            "outcomes": [],
            "merged_summary": "ok",
        }

    fw = ExecutionFirewall(workspace_root=tmp_path)
    fw.set_swarm_handler(_fake_swarm)
    await fw.execute_tool(
        "run_swarm",
        {
            "tasks": [
                {"prompt": "Write file 1", "role_id": "agent_1", "companion_id": "caelus"},
                {"prompt": "Research topic", "role_id": "researcher", "companion_id": "thena"},
            ],
        },
        session_id="proj-coerce",
    )
    assert len(captured_tasks) == 2
    assert captured_tasks[0]["role_id"] == "architect"
    assert captured_tasks[0]["companion_id"] == "satura"
    assert captured_tasks[1]["role_id"] == "scholar"
    assert captured_tasks[1]["companion_id"] == "thena"


@pytest.mark.asyncio
async def test_swarm_coordinator_emits_swarm_completed_on_invalid_role_id() -> None:
    events: List[Any] = []

    async def _unused_runner(spec: SwarmWorkerSpec, system_prompt: str, scratchpad: Dict[str, Any]) -> Any:
        return ("should-not-run", [])

    coord = CompanionSwarmCoordinator(
        worker_runner=_unused_runner,
        max_concurrency=2,
        on_event=events.append,
    )
    result = await coord.run(
        [
            SwarmWorkerSpec(
                task_id="bad-1",
                companion_id="satura",
                role_id="nonexistent_role",
                prompt="Do work",
            )
        ],
        swarm_id="swarm-bad-role",
    )
    assert result.failed == 1
    assert result.succeeded == 0
    assert result.outcomes[0].status == "failed"
    ev_types = [e.event_type for e in events]
    assert ev_types[0] == "swarm_started"
    assert "worker_failed" in ev_types
    assert ev_types[-1] == "swarm_completed"


def test_architect_coding_intent_stays_within_golden_tool_cap(tmp_path: Path) -> None:
    fw = ExecutionFirewall(workspace_root=tmp_path)
    coding_names = {d.name for d in fw.get_tool_definitions(role_id="architect", task_intent="coding")}
    assert len(coding_names) <= 16
    assert "web_search" in coding_names
    assert "run_swarm" not in coding_names

    swarm_names = {d.name for d in fw.get_tool_definitions(role_id="architect", task_intent="swarm")}
    assert "run_swarm" in swarm_names


@pytest.mark.asyncio
async def test_firewall_run_swarm_promotes_file_writing_worker_to_architect(tmp_path: Path) -> None:
    captured_tasks: List[Dict[str, Any]] = []

    async def _fake_swarm(
        tasks: List[Dict[str, Any]],
        max_concurrency: int = 3,
        parent_session_id: str = "swarm",
    ) -> Dict[str, Any]:
        captured_tasks.extend(tasks)
        return {
            "swarm_id": "swarm-promote",
            "succeeded": len(tasks),
            "failed": 0,
            "total_duration_ms": 5,
            "outcomes": [],
            "merged_summary": "ok",
        }

    fw = ExecutionFirewall(workspace_root=tmp_path)
    fw.set_swarm_handler(_fake_swarm)
    await fw.execute_tool(
        "run_swarm",
        {
            "tasks": [
                {
                    "prompt": "search Mr Robot awards and create file elliot_profile.md in this workspace",
                    "role_id": "scholar",
                },
                {"prompt": "summarize Mr Robot awards", "role_id": "scholar"},
                {"prompt": "Write notes.md", "role_id": "researcher"},
            ],
        },
        session_id="proj-promote",
    )
    assert len(captured_tasks) == 3
    assert captured_tasks[0]["role_id"] == "architect"
    assert captured_tasks[1]["role_id"] == "scholar"
    assert captured_tasks[2]["role_id"] == "architect"
