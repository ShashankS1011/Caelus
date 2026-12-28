"""Offline unit tests for the LLM-callable run_swarm tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from caelus.companions.roles import (
    LOCAL_MAX_TOOLS,
    cap_tools_for_local_tier,
)
from caelus.core.service import _GENERAL_CHAT_EXCLUDED_TOOLS
from caelus.protocols import PermissionDeniedError
from caelus.security.firewall import ExecutionFirewall, classify_tool_intent
from caelus.security.tool_registry import PermissionTier, ToolRegistry


def test_tool_registry_registers_run_swarm_minimal_schema() -> None:
    reg = ToolRegistry.create_default()
    cap = reg.get("run_swarm")
    assert cap is not None
    assert cap.tier == PermissionTier.TIER_1_READ_ONLY
    assert cap.deferred is False
    ok, err = reg.validate_call("run_swarm", {"tasks": [{"prompt": "Write file 1"}]})
    assert ok is True
    assert err is None


def test_swarm_intent_routes_and_places_run_swarm_at_slot_zero(tmp_path: Path) -> None:
    intent = classify_tool_intent("use swarm to write three files about mr robot")
    assert intent == "swarm"
    assert classify_tool_intent("run parallel agents to research two topics") == "swarm"
    assert classify_tool_intent("multi-agent review of this module") == "swarm"
    assert classify_tool_intent("write notes in parallel") == "swarm"
    # Existing intent precedence preserved.
    assert classify_tool_intent("open notepad") == "desktop"
    assert classify_tool_intent("open it") == "default"
    assert classify_tool_intent("make notes.txt that says hi") == "coding"

    fw = ExecutionFirewall(workspace_root=tmp_path)
    for role_id in ("architect", "scholar", "advisor", "companion"):
        defs = fw.get_tool_definitions(role_id=role_id, task_intent=intent)
        capped = cap_tools_for_local_tier(defs, tier="local", max_tools=LOCAL_MAX_TOOLS, task_intent=intent)
        names = [d.name for d in capped]
        assert len(names) <= LOCAL_MAX_TOOLS
        assert names[0] == "run_swarm", f"expected run_swarm at slot 0 for {role_id}, got {names}"


def test_general_chat_excludes_run_swarm_but_keeps_web_search() -> None:
    assert "run_swarm" in _GENERAL_CHAT_EXCLUDED_TOOLS
    assert "web_search" not in _GENERAL_CHAT_EXCLUDED_TOOLS


@pytest.mark.asyncio
async def test_firewall_executes_run_swarm_normalizes_and_formats(tmp_path: Path) -> None:
    captured: Dict[str, Any] = {}

    async def _fake_swarm(
        tasks: List[Dict[str, Any]],
        max_concurrency: int = 3,
        parent_session_id: str = "swarm",
    ) -> Dict[str, Any]:
        captured["tasks"] = tasks
        captured["max_concurrency"] = max_concurrency
        captured["parent_session_id"] = parent_session_id
        return {
            "swarm_id": "swarm-test01",
            "succeeded": len(tasks),
            "failed": 0,
            "total_duration_ms": 42,
            "outcomes": [
                {
                    "task_id": t["task_id"],
                    "companion_id": t["companion_id"],
                    "role_id": t["role_id"],
                    "status": "completed",
                    "output": f"Done {t['task_id']}",
                    "error": None,
                }
                for t in tasks
            ],
            "merged_summary": "[WORKER-1]\nFile 1 written\n\n[WORKER-2]\nFile 2 written",
        }

    fw = ExecutionFirewall(workspace_root=tmp_path)
    fw.set_swarm_handler(_fake_swarm)
    out = await fw.execute_tool(
        "run_swarm",
        {
            "tasks": [
                {"prompt": "Write mr_robot_1.md", "allowed_tools": ["write_file"]},
                {"prompt": "Write mr_robot_2.md", "task_id": "custom-2", "role_id": "scholar"},
            ],
            "max_concurrency": 99,
        },
        session_id="proj-42",
    )
    assert captured["parent_session_id"] == "proj-42"
    assert captured["max_concurrency"] == 4
    assert captured["tasks"][0] == {
        "task_id": "worker-1",
        "role_id": "architect",
        "companion_id": "satura",
        "prompt": "Write mr_robot_1.md",
    }
    assert "allowed_tools" not in captured["tasks"][0]
    assert captured["tasks"][1] == {
        "task_id": "custom-2",
        "role_id": "scholar",
        "companion_id": "satura",
        "prompt": "Write mr_robot_2.md",
    }
    assert "swarm-test01 completed" in out
    assert "File 1 written" in out
    assert "File 2 written" in out

    fw.quarantine_mode = True
    with pytest.raises(PermissionDeniedError, match="Quarantine"):
        await fw.execute_tool("run_swarm", {"tasks": [{"prompt": "Write a.md"}]})


@pytest.mark.asyncio
async def test_firewall_run_swarm_validation_and_unwired_errors(tmp_path: Path) -> None:
    fw_unwired = ExecutionFirewall(workspace_root=tmp_path)
    unwired_out = await fw_unwired.execute_tool("run_swarm", {"tasks": [{"prompt": "Do work"}]})
    assert "no swarm handler is wired" in unwired_out.lower()

    async def _noop(**_kwargs: Any) -> Dict[str, Any]:
        raise AssertionError("handler should not be called on invalid tasks")

    fw = ExecutionFirewall(workspace_root=tmp_path)
    fw.set_swarm_handler(_noop)

    empty_out = await fw.execute_tool("run_swarm", {"tasks": []})
    assert "error:" in empty_out.lower()

    too_many_out = await fw.execute_tool(
        "run_swarm",
        {"tasks": [{"prompt": f"Task {i}"} for i in range(7)]},
    )
    assert "error:" in too_many_out.lower()
    assert "6" in too_many_out
