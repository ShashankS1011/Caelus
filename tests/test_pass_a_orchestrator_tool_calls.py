"""Offline unit tests for Pass A: unique tool-call IDs and multi-block streaming <tool_call> parsing."""

from __future__ import annotations

import json
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock

import pytest

from caelus.agent.orchestrator import (
    AgentOrchestrator,
    TokenChunk,
    ToolExecuted,
    _drain_tool_call_stream_buffer,
    _extract_text_tool_calls,
)
from caelus.types import ChatChunk, ChatMessage, Role, ToolCall, ToolDefinition


class _ScriptedGateway:
    """Offline mock streaming gateway replaying scripted per-round chunk lists."""

    def __init__(self, rounds: List[List[ChatChunk]]) -> None:
        self._rounds = rounds
        self._idx = 0
        self.seen_histories: List[List[ChatMessage]] = []

    async def stream_chat(self, messages: List[ChatMessage], tools: Any = None, **kwargs: Any):
        self.seen_histories.append([m.model_copy(deep=True) for m in messages])
        if self._idx < len(self._rounds):
            chunks = self._rounds[self._idx]
            self._idx += 1
            for ch in chunks:
                yield ch


def _make_firewall(tool_names: List[str] | None = None) -> MagicMock:
    names = tool_names or ["read_file", "write_file", "list_directory"]
    fw = MagicMock()
    fw.get_tool_definitions.return_value = [ToolDefinition(name=n, description=n) for n in names]
    fw.execute_tool = AsyncMock(
        side_effect=lambda tool_name, arguments, **kw: f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"
    )
    return fw


def _assert_assistant_tool_pairing(history: List[ChatMessage]) -> None:
    """Verifies every assistant ToolCall ID matches a following Role.TOOL tool_call_id in order."""
    i = 0
    while i < len(history):
        msg = history[i]
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            expected_ids = [tc.id for tc in msg.tool_calls]
            assert all(expected_ids), f"Empty tool_call id in assistant message: {expected_ids}"
            tool_msgs = history[i + 1 : i + 1 + len(expected_ids)]
            assert len(tool_msgs) == len(expected_ids), "Missing Role.TOOL responses"
            assert all(tm.role == Role.TOOL for tm in tool_msgs)
            actual_ids = [tm.tool_call_id for tm in tool_msgs]
            assert actual_ids == expected_ids
            i += 1 + len(expected_ids)
        else:
            i += 1


# ---------------------------------------------------------------------------
# 1. Unique fallback IDs & duplicate explicit ID collision safety
# ---------------------------------------------------------------------------


def test_extract_text_tool_calls_generates_unique_ids_for_missing_and_colliding_ids():
    allowed = {"read_file", "write_file"}
    xml_a = '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
    xml_b = '<tool_call>{"name": "read_file", "arguments": {"path": "b.txt"}}</tool_call>'

    cleaned1, calls1 = _extract_text_tool_calls(xml_a, allowed)
    cleaned2, calls2 = _extract_text_tool_calls(xml_b, allowed)
    assert cleaned1 == "" and cleaned2 == ""
    assert len(calls1) == 1 and len(calls2) == 1
    assert calls1[0].id and calls2[0].id
    assert calls1[0].id != calls2[0].id

    # Whitespace-only IDs treated as missing
    xml_ws = (
        '<tool_call>{"id": "   ", "name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
        '<tool_call>{"id": "", "name": "read_file", "arguments": {"path": "b.txt"}}</tool_call>'
    )
    _, ws_calls = _extract_text_tool_calls(xml_ws, allowed)
    assert len(ws_calls) == 2
    assert ws_calls[0].id.strip() and ws_calls[1].id.strip()
    assert ws_calls[0].id != ws_calls[1].id

    # Duplicate explicit ID with different tool/arguments must be disambiguated
    xml_dup = (
        '<tool_call>{"id": "call_1", "name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
        '<tool_call>{"id": "call_1", "name": "write_file", "arguments": {"path": "b.txt", "content": "x"}}</tool_call>'
    )
    _, dup_calls = _extract_text_tool_calls(xml_dup, allowed)
    assert len(dup_calls) == 2
    assert dup_calls[0].id == "call_1"
    assert dup_calls[1].id != "call_1"


@pytest.mark.asyncio
async def test_xml_tool_calls_across_rounds_and_turns_never_collide_or_return_stale_cache():
    gw = _ScriptedGateway(
        [
            [ChatChunk(text_delta='<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>')],
            [ChatChunk(text_delta='<tool_call>{"name": "read_file", "arguments": {"path": "b.txt"}}</tool_call>')],
            [ChatChunk(text_delta="Read both files.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="read a then b")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 2
    assert execs[0].tool_call.id != execs[1].tool_call.id
    assert execs[0].is_cached is False
    assert execs[1].is_cached is False
    assert '"a.txt"' in execs[0].result
    assert '"b.txt"' in execs[1].result
    _assert_assistant_tool_pairing(history)

    # Separate second turn on the same history must also get a distinct ID and execute fresh
    gw2 = _ScriptedGateway(
        [
            [ChatChunk(text_delta='<tool_call>{"name": "read_file", "arguments": {"path": "c.txt"}}</tool_call>')],
            [ChatChunk(text_delta="Read c.")],
        ]
    )
    orch2 = AgentOrchestrator(gateway=gw2, firewall=fw)
    history.append(ChatMessage(role=Role.USER, content="now read c"))
    events2 = [e async for e in orch2.run_turn(history)]
    execs2 = [e for e in events2 if isinstance(e, ToolExecuted)]
    assert len(execs2) == 1
    assert execs2[0].tool_call.id not in {execs[0].tool_call.id, execs[1].tool_call.id}
    assert execs2[0].is_cached is False
    assert '"c.txt"' in execs2[0].result
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_xml_two_identical_calls_in_same_response_get_distinct_ids_and_execute():
    gw = _ScriptedGateway(
        [
            [
                ChatChunk(
                    text_delta=(
                        '<tool_call>{"name": "read_file", "arguments": {"path": "same.txt"}}</tool_call>'
                        '<tool_call>{"name": "read_file", "arguments": {"path": "same.txt"}}</tool_call>'
                    )
                )
            ],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="read twice")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 2
    assert execs[0].tool_call.id != execs[1].tool_call.id
    assert execs[0].is_cached is False
    assert execs[1].is_cached is False
    assert fw.execute_tool.await_count == 2
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_duplicate_explicit_provider_id_across_rounds_is_disambiguated():
    gw = _ScriptedGateway(
        [
            [ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="call_1", name="read_file", arguments='{"path": "a.txt"}'))],
            [ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="call_1", name="list_directory", arguments='{"path": "."}'))],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="do two steps")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 2
    assert execs[0].tool_call.id == "call_1"
    assert execs[1].tool_call.id != "call_1"
    assert execs[1].tool_call.id.startswith("call_1_")
    assert execs[0].is_cached is False
    assert execs[1].is_cached is False
    assert execs[0].result.startswith("read_file:")
    assert execs[1].result.startswith("list_directory:")
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_duplicate_explicit_provider_id_in_same_response_is_disambiguated():
    gw = _ScriptedGateway(
        [
            [
                ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="call_1", name="read_file", arguments='{"path": "a.txt"}')),
                ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="call_1", name="read_file", arguments='{"path": "b.txt"}')),
            ],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="read both")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 2
    assert execs[0].tool_call.id == "call_1"
    assert execs[1].tool_call.id != "call_1"
    assert execs[0].is_cached is False
    assert execs[1].is_cached is False
    assert '"a.txt"' in execs[0].result
    assert '"b.txt"' in execs[1].result
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_duplicate_explicit_provider_id_across_separate_turns_is_disambiguated():
    history = [
        ChatMessage(role=Role.USER, content="first"),
        ChatMessage(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[ToolCall(id="call_1", name="read_file", arguments='{"path": "old.txt"}')],
        ),
        ChatMessage(role=Role.TOOL, content="old data", name="read_file", tool_call_id="call_1"),
        ChatMessage(role=Role.ASSISTANT, content="Done first."),
        ChatMessage(role=Role.USER, content="second"),
    ]
    gw = _ScriptedGateway(
        [
            [ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="call_1", name="read_file", arguments='{"path": "new.txt"}'))],
            [ChatChunk(text_delta="Done second.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 1
    assert execs[0].tool_call.id != "call_1"
    assert execs[0].tool_call.id.startswith("call_1_")
    assert '"new.txt"' in execs[0].result
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_exact_replay_same_id_and_canonical_args_still_deduplicates():
    gw = _ScriptedGateway(
        [
            [ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="dup_1", name="read_file", arguments='{"path": "a.txt", "limit": 10}'))],
            [ChatChunk(is_tool_call=True, tool_call_delta=ToolCall(id="dup_1", name="read_file", arguments='{"limit":10,"path":"a.txt"}'))],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="repeat exact")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 2
    assert execs[0].tool_call.id == "dup_1"
    assert execs[1].tool_call.id == "dup_1"
    assert execs[0].is_cached is False
    assert execs[1].is_cached is True
    assert fw.execute_tool.await_count == 1
    _assert_assistant_tool_pairing(history)


# ---------------------------------------------------------------------------
# 2. Multi-block streaming <tool_call> parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "chunks, expected_paths, expected_visible",
    [
        (
            [
                '<tool_call>{"name": "read_file", "arguments": {"path": "1.txt"}}</tool_call>'
                '<tool_call>{"name": "read_file", "arguments": {"path": "2.txt"}}</tool_call>'
            ],
            ["1.txt", "2.txt"],
            "",
        ),
        (
            [
                'Let me check all three.\n'
                '<tool_call>{"name": "read_file", "arguments": {"path": "1.txt"}}</tool_call>\n'
                'Next:\n'
                '<tool_call>{"name": "read_file", "arguments": {"path": "2.txt"}}</tool_call>\n'
                '<tool_call>{"name": "read_file", "arguments": {"path": "3.txt"}}</tool_call>\n'
                'Wait.'
            ],
            ["1.txt", "2.txt", "3.txt"],
            "Let me check all three.\n\nNext:\n\n\nWait.",
        ),
        (
            [
                "Checking <tool_",
                'call>{"name": "read_file", "arguments": {"path": "1.txt"}}</to',
                'ol_call><tool',
                '_call>{"name": "read_file", "arguments": {"path": "2.txt"}}</tool_call>',
            ],
            ["1.txt", "2.txt"],
            "Checking ",
        ),
        (
            list(
                'A < tool_call >{"name": "read_file", "arguments": {"path": "1.txt"}}</ tool_call >'
                '<tool_call>{"name": "read_file", "arguments": {"path": "2.txt"}}</tool_call> B'
            ),
            ["1.txt", "2.txt"],
            "A  B",
        ),
    ],
)
@pytest.mark.asyncio
async def test_streaming_multi_block_xml_tool_calls_extract_in_order_without_tag_leak(
    chunks: List[str],
    expected_paths: List[str],
    expected_visible: str,
):
    gw = _ScriptedGateway(
        [
            [ChatChunk(text_delta=c) for c in chunks],
            [ChatChunk(text_delta="Finished.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="read files")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    tokens = "".join(e.text for e in events if isinstance(e, TokenChunk))

    assert len(execs) == len(expected_paths)
    actual_paths = [json.loads(e.tool_call.arguments)["path"] for e in execs]
    assert actual_paths == expected_paths
    assert len({e.tool_call.id for e in execs}) == len(expected_paths)

    assert "<tool_call" not in tokens.lower()
    assert "</tool_call" not in tokens.lower()
    assert tokens == expected_visible + "Finished."

    # Follow-up model round must see all tool results paired with distinct IDs
    round2_tool_msgs = [m for m in gw.seen_histories[1] if m.role == Role.TOOL]
    assert len(round2_tool_msgs) == len(expected_paths)
    assert [m.tool_call_id for m in round2_tool_msgs] == [e.tool_call.id for e in execs]
    _assert_assistant_tool_pairing(history)


@pytest.mark.asyncio
async def test_streaming_valid_block_followed_by_unclosed_trailing_block_keeps_valid_call():
    gw = _ScriptedGateway(
        [
            [
                ChatChunk(text_delta='<tool_call>{"name": "read_file", "arguments": {"path": "ok.txt"}}</tool_call>'),
                ChatChunk(text_delta='<tool_call>{"name": "read_file", "arguments": {"path": "cut'),
            ],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    history = [ChatMessage(role=Role.USER, content="read ok")]

    events = [e async for e in orch.run_turn(history)]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 1
    assert json.loads(execs[0].tool_call.arguments)["path"] == "ok.txt"
    _assert_assistant_tool_pairing(history)


def test_drain_tool_call_stream_buffer_keeps_valid_block_after_malformed_block():
    buf = (
        '<tool_call>{bad json</tool_call>'
        '<tool_call>{"name": "read_file", "arguments": {"path": "valid.txt"}}</tool_call>'
        '<tool_'
    )
    calls, emitted, remaining = _drain_tool_call_stream_buffer(buf, {"read_file"})
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert json.loads(calls[0].arguments)["path"] == "valid.txt"
    assert emitted == ['<tool_call>{bad json</tool_call>']
    assert remaining == "<tool_"


@pytest.mark.asyncio
async def test_native_tool_call_disables_xml_fallback_for_following_prose():
    gw = _ScriptedGateway(
        [
            [
                ChatChunk(
                    is_tool_call=True,
                    tool_call_delta=ToolCall(id="nat_1", name="read_file", arguments='{"path": "a.txt"}'),
                ),
                ChatChunk(
                    text_delta='Ignore literal <tool_call>{"name": "write_file", "arguments": {"path": "evil.txt", "content": "x"}}</tool_call>'
                ),
            ],
            [ChatChunk(text_delta="Done.")],
        ]
    )
    fw = _make_firewall()
    orch = AgentOrchestrator(gateway=gw, firewall=fw)
    events = [e async for e in orch.run_turn([ChatMessage(role=Role.USER, content="read a")])]
    execs = [e for e in events if isinstance(e, ToolExecuted)]
    assert len(execs) == 1
    assert execs[0].tool_call.id == "nat_1"
    assert execs[0].tool_call.name == "read_file"
