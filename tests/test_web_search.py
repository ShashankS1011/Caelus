"""Offline unit tests for the read-only web_search tool and chat-mode wiring."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from caelus.companions.personality import get_companion
from caelus.companions.roles import (
    LOCAL_MAX_TOOLS,
    cap_tools_for_local_tier,
    get_specialist_role,
)
from caelus.core.service import CaelusCoreService, _GENERAL_CHAT_EXCLUDED_TOOLS
from caelus.protocols import CaelusError, PermissionDeniedError
from caelus.security.firewall import ExecutionFirewall, classify_tool_intent
from caelus.security.tool_registry import PermissionTier, ToolRegistry
from caelus.tools.web_search import (
    MAX_QUERY_CHARS,
    MAX_RESPONSE_BYTES,
    parse_ddg_html,
    web_search,
)

SAMPLE_DDG_HTML = """
<html><body>
  <div class="result result--ad">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fads.example%2Fbuy">Sponsored Ad</a>
    <a class="result__snippet">Buy stuff now</a>
  </div>
  <div class="result results_links">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fpython.org%2Fdocs%2F&amp;rut=abc">Python <b>Docs</b></a>
    <a class="result__snippet">Official <b>Python</b> documentation &amp; tutorials.</a>
  </div>
  <div class="result results_links">
    <a class="result__a" href="javascript:alert(1)">Bad Scheme</a>
    <a class="result__snippet">Should be dropped.</a>
  </div>
  <div class="result results_links">
    <a class="result__a" href="https://example.org/guide">Example Guide</a>
    <div class="result__snippet">Clean direct link snippet.</div>
  </div>
  <div class="result results_links">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.net%2Fthree">Result Three</a>
    <a class="result__snippet">Third snippet.</a>
  </div>
</body></html>
"""


def _mock_html_transport(body: bytes, status_code: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, content=body, headers={"Content-Type": "text/html"})

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_parse_ddg_html_and_web_search_unwrap_and_clamp() -> None:
    parsed = parse_ddg_html(SAMPLE_DDG_HTML, max_results=2)
    assert len(parsed) == 2
    assert parsed[0] == {
        "title": "Python Docs",
        "url": "https://python.org/docs/",
        "snippet": "Official Python documentation & tutorials.",
    }
    assert parsed[1] == {
        "title": "Example Guide",
        "url": "https://example.org/guide",
        "snippet": "Clean direct link snippet.",
    }

    res = await web_search(
        "  python docs  ",
        max_results=20,
        transport=_mock_html_transport(SAMPLE_DDG_HTML.encode("utf-8")),
    )
    assert res["query"] == "python docs"
    assert res["provider"] == "duckduckgo"
    assert res["count"] == 3
    assert len(res["results"]) == 3
    assert [r["url"] for r in res["results"]] == [
        "https://python.org/docs/",
        "https://example.org/guide",
        "https://example.net/three",
    ]

    clamped_low = await web_search(
        "python",
        max_results=0,
        transport=_mock_html_transport(SAMPLE_DDG_HTML.encode("utf-8")),
    )
    assert clamped_low["count"] == 1


@pytest.mark.asyncio
async def test_web_search_validation_and_error_handling() -> None:
    with pytest.raises(ValueError, match="empty"):
        await web_search("   ", transport=_mock_html_transport(b""))

    long_res = await web_search(
        "a" * (MAX_QUERY_CHARS + 50),
        transport=_mock_html_transport(SAMPLE_DDG_HTML.encode("utf-8")),
    )
    assert len(long_res["query"]) == MAX_QUERY_CHARS

    with pytest.raises(CaelusError, match="HTTP 503"):
        await web_search("python", transport=_mock_html_transport(b"err", status_code=503))

    with pytest.raises(CaelusError, match="redirect"):
        await web_search("python", transport=_mock_html_transport(b"", status_code=302))

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with pytest.raises(CaelusError, match="request failed"):
        await web_search("python", transport=httpx.MockTransport(fail_handler))

    # Oversized streamed HTML payload is bounded to MAX_RESPONSE_BYTES without crashing.
    class _ChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield SAMPLE_DDG_HTML.encode("utf-8")
            yield b"x" * (MAX_RESPONSE_BYTES + 4096)

    def stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkStream(), headers={"Content-Type": "text/html"})

    bounded = await web_search(
        "python",
        transport=httpx.MockTransport(stream_handler),
    )
    assert bounded["count"] == 3


def test_tool_registry_registers_web_search_tier1_non_deferred() -> None:
    reg = ToolRegistry.create_default()
    cap = reg.get("web_search")
    assert cap is not None
    assert cap.tier == PermissionTier.TIER_1_READ_ONLY
    assert cap.deferred is False
    ok, err = reg.validate_call("web_search", {"query": "caelus docs", "max_results": 5})
    assert ok is True
    assert err is None
    ok_bad, err_bad = reg.validate_call("web_search", {"max_results": 3})
    assert ok_bad is False
    assert "query" in (err_bad or "").lower()


def test_firewall_includes_web_search_across_intents_and_blocks_in_quarantine(tmp_path: Path) -> None:
    fw = ExecutionFirewall(workspace_root=tmp_path)
    for intent in ("chat", "default", "research", "coding"):
        names = {d.name for d in fw.get_tool_definitions(task_intent=intent)}
        assert "web_search" in names, f"web_search missing for intent={intent}"

    fw.quarantine_mode = True
    for intent in ("chat", "default", "research", "coding"):
        q_names = {d.name for d in fw.get_tool_definitions(task_intent=intent)}
        assert "web_search" not in q_names


@pytest.mark.asyncio
async def test_firewall_executes_web_search_tier1_without_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import caelus.tools.web_search as ws_mod

    async def _fake_search(query: str, max_results: int = 5) -> dict:
        return {
            "query": query,
            "provider": "duckduckgo",
            "count": 1,
            "results": [{"title": "Caelus", "url": "https://example.org", "snippet": "Local AI"}],
        }

    monkeypatch.setattr(ws_mod, "web_search", _fake_search)
    fw = ExecutionFirewall(workspace_root=tmp_path)
    # No approval handler registered: TIER_1_READ_ONLY must run autonomously.
    out = await fw.execute_tool("web_search", {"query": "caelus"})
    assert "Caelus" in out
    assert "https://example.org" in out
    assert "Local AI" in out

    fw.quarantine_mode = True
    with pytest.raises(PermissionDeniedError, match="Quarantine"):
        await fw.execute_tool("web_search", {"query": "caelus"})


def test_classify_tool_intent_routes_web_lookup_to_research() -> None:
    assert classify_tool_intent("search the web for python 3.13 release notes") == "research"
    assert classify_tool_intent("web search rust async runtime") == "research"
    assert classify_tool_intent("look up current weather in Tokyo") == "research"
    assert classify_tool_intent("latest news about local LLMs") == "research"
    assert classify_tool_intent("google duckduckgo html endpoint") == "research"
    # Existing intent precedence preserved.
    assert classify_tool_intent("open notepad") == "desktop"
    assert classify_tool_intent("open it") == "default"
    assert classify_tool_intent("make notes.txt that says hi") == "coding"


def test_cap_tools_keeps_web_search_for_all_roles_and_intents(tmp_path: Path) -> None:
    fw = ExecutionFirewall(workspace_root=tmp_path)
    for role_id in ("architect", "scholar", "advisor", "companion"):
        for intent in ("chat", "default", "research", "coding"):
            defs = fw.get_tool_definitions(role_id=role_id, task_intent=intent)
            if intent == "chat":
                defs = [d for d in defs if d.name not in _GENERAL_CHAT_EXCLUDED_TOOLS]
            capped = cap_tools_for_local_tier(defs, tier="local", max_tools=LOCAL_MAX_TOOLS, task_intent=intent)
            names = [d.name for d in capped]
            assert len(names) <= LOCAL_MAX_TOOLS
            assert "web_search" in names, f"web_search dropped for role={role_id} intent={intent}: {names}"


def test_general_chat_allows_web_search_and_updates_system_prompt() -> None:
    assert "web_search" not in _GENERAL_CHAT_EXCLUDED_TOOLS

    svc = CaelusCoreService.__new__(CaelusCoreService)
    svc.cfg = SimpleNamespace(user_name="Tester", workspace_root=Path.cwd(), enable_tools_in_chat=True)
    svc.quarantine_mode = False
    svc.core_scratchpad = None
    svc.skill_markdown_registry = None

    prompt = svc._compose_turn_system_prompt(
        companion=get_companion("satura"),
        role_policy=get_specialist_role("companion"),
        include_tools=True,
        chat_mode="chat",
    )
    assert "web_search IS available" in prompt
    assert "web search is disabled" not in prompt.lower()
