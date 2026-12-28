"""Offline unit tests for Pass E approval safety hardening."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from caelus.config import MessagingBridgeConfig
from caelus.core.event_bus import EventBus
from caelus.core.messaging_bridge import TelegramBridge
from caelus.core.proactive import AutonomyLevel, ProactiveEngine
from caelus.protocols import PermissionDeniedError
from caelus.security.approval_manager import ApprovalRequest, ApprovalResponse
from caelus.speech.voice_commands import spoken_confirm_action
from caelus.tasks.storage import TaskStorage
from caelus.types import PermissionTier


def _make_bridge(allowed_id: int = 42) -> tuple[TelegramBridge, MagicMock]:
    bridge = TelegramBridge(
        MagicMock(quarantine_mode=False),
        MessagingBridgeConfig(telegram_enabled=True, allowed_chat_ids=[allowed_id]),
        token_loader=lambda: "123:abc",
    )
    mock_client = MagicMock()
    mock_client.post = AsyncMock()
    bridge._client = mock_client
    bridge._base_url = "https://api.telegram.org/botTEST"
    return bridge, mock_client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "do not proceed",
        "not approved",
        "never do it",
        "wait, approve later",
        "I don't want to confirm",
        "I dont want to approve",
        "no, cancel",
        "nope",
        "nah",
        "decline",
        "reject",
        "refuse",
        "hold on, yes",
        "shouldn't proceed",
        "wouldn't approve",
        "can't confirm",
        "cannot proceed",
        "won't approve",
        "negatory",
        "negative",
        "should we proceed?",
        "yes?",
        "maybe we can approve tomorrow",
        "",
        "   ",
        None,
    ],
)
async def test_spoken_confirm_rejects_negated_hesitant_and_ambiguous(phrase) -> None:
    ok = await spoken_confirm_action(
        "Delete file?",
        speak_fn=lambda _t: None,
        listen_fn=lambda: phrase,
    )
    assert ok is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "yes",
        "yeah",
        "yep",
        "confirm",
        "approve",
        "approved",
        "proceed",
        "go ahead",
        "do it",
        "affirmative",
        "yes proceed",
        "yes confirm",
        "Yes, proceed!",
    ],
)
async def test_spoken_confirm_accepts_clear_positives(phrase: str) -> None:
    ok = await spoken_confirm_action(
        "Proceed?",
        speak_fn=lambda _t: None,
        listen_fn=lambda: phrase,
    )
    assert ok is True


@pytest.mark.asyncio
async def test_telegram_tier2_prompt_shows_scrubbed_bounded_args_and_approves_without_double_confirm() -> None:
    bridge, mock_client = _make_bridge(42)
    req = ApprovalRequest(
        request_id="req-t2",
        tool_name="http_post",
        arguments={
            "url": "https://example.com",
            "password": "super-secret-password",
            "note": "sk-1234567890abcdefghijklmnop",
            "payload": "x" * 900,
        },
        canonical_argument_hash="",
        tier=PermissionTier.TIER_2_MUTATION,
        reason="Send <b>update</b>",
        requires_double_confirmation=False,
    )
    req.session_id = "telegram:42"  # type: ignore[attr-defined]

    task = asyncio.create_task(bridge.request_approval(req))
    await asyncio.sleep(0.05)

    sent_json = mock_client.post.await_args.kwargs["json"]
    assert "parse_mode" not in sent_json
    text = sent_json["text"]
    assert "Arguments: " in text
    assert "super-secret-password" not in text
    assert "sk-1234567890abcdefghijklmnop" not in text
    args_line = text.split("Arguments: ", 1)[1].splitlines()[0]
    assert args_line.endswith("...")
    assert len(args_line) <= 500
    buttons = [b["text"] for row in sent_json["reply_markup"]["inline_keyboard"] for b in row]
    assert buttons == ["Approve", "Deny"]

    resolved = bridge.resolve_callback_query(
        {
            "from": {"id": 42},
            "message": {"chat": {"id": 42}},
            "data": bridge.sign_callback("approve", "req-t2"),
        }
    )
    assert resolved is True
    resp = await asyncio.wait_for(task, timeout=2.0)
    assert resp.approved is True
    assert resp.double_confirmed is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "req_kwargs",
    [
        {"tier": PermissionTier.TIER_3_HIGH_IMPACT, "requires_double_confirmation": False},
        {"tier": PermissionTier.TIER_2_MUTATION, "requires_double_confirmation": True},
    ],
)
async def test_telegram_tier3_omits_approve_and_rejects_forged_approve_without_hanging(req_kwargs: dict) -> None:
    bridge, mock_client = _make_bridge(42)
    req = ApprovalRequest(
        request_id="req-t3",
        tool_name="powershell_exec",
        arguments={"command": "echo hi", "api_key": "sk-abcdef1234567890abcdef12"},
        canonical_argument_hash="",
        reason="High impact shell action",
        **req_kwargs,
    )
    req.session_id = "telegram:42"  # type: ignore[attr-defined]

    task = asyncio.create_task(bridge.request_approval(req))
    await asyncio.sleep(0.05)

    sent_json = mock_client.post.await_args.kwargs["json"]
    text = sent_json["text"]
    assert "sk-abcdef1234567890abcdef12" not in text
    assert "desktop app" in text.lower()
    assert "double confirmation" in text.lower()
    buttons = [b["text"] for row in sent_json["reply_markup"]["inline_keyboard"] for b in row]
    assert buttons == ["Deny"]

    signed_approve = bridge.sign_callback("approve", "req-t3")
    # Tampered signature leaves pending request open
    assert (
        bridge.resolve_callback_query(
            {
                "from": {"id": 42},
                "message": {"chat": {"id": 42}},
                "data": signed_approve[:-4] + "0000",
            }
        )
        is False
    )
    assert not task.done()

    # Validly signed forged/stale Tier-3 approve fails closed without hanging
    assert (
        bridge.resolve_callback_query(
            {
                "from": {"id": 42},
                "message": {"chat": {"id": 42}},
                "data": signed_approve,
            }
        )
        is False
    )
    resp = await asyncio.wait_for(task, timeout=2.0)
    assert resp.approved is False
    assert resp.double_confirmed is False
    assert "desktop" in (resp.reason or "").lower()


@pytest.mark.asyncio
async def test_telegram_duck_typed_risk_level_tier3_blocked() -> None:
    bridge, mock_client = _make_bridge(42)

    class _DuckReq:
        request_id = "req-duck"
        tool_name = "delete_all"
        arguments = {"token": "sk-0123456789abcdef0123456789"}
        risk_level = "TIER_3_HIGH_IMPACT"
        reason = "Duck risk level"
        requires_double_confirmation = False
        session_id = "telegram:42"
        expires_at = 0.0

    task = asyncio.create_task(bridge.request_approval(_DuckReq()))  # type: ignore[arg-type]
    await asyncio.sleep(0.05)

    sent_json = mock_client.post.await_args.kwargs["json"]
    buttons = [b["text"] for row in sent_json["reply_markup"]["inline_keyboard"] for b in row]
    assert buttons == ["Deny"]
    assert "sk-0123456789abcdef0123456789" not in sent_json["text"]

    assert (
        bridge.resolve_callback_query(
            {
                "from": {"id": 42},
                "message": {"chat": {"id": 42}},
                "data": bridge.sign_callback("deny", "req-duck"),
            }
        )
        is True
    )
    resp = await asyncio.wait_for(task, timeout=2.0)
    assert resp.approved is False
    assert resp.double_confirmed is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tier", "level"),
    [
        (4, int(AutonomyLevel.EXECUTE_WITH_PERMISSION)),
        (4, int(AutonomyLevel.AUTONOMOUS)),
        (4, int(AutonomyLevel.PREPARE)),
        (5, int(AutonomyLevel.EXECUTE_WITH_PERMISSION)),
    ],
)
async def test_proactive_tier4_prohibited_hard_denies_without_prompt_or_execution(
    tmp_path: Path, tier: int, level: int
) -> None:
    storage = TaskStorage(db_path=tmp_path / "tasks.db")
    calls: list[dict] = []
    executed: list[str] = []

    class _FakeAM:
        async def request_approval(self, **kwargs):
            calls.append(kwargs)
            return object()

    engine = ProactiveEngine(
        event_bus=EventBus(),
        task_storage=storage,
        approval_manager=_FakeAM(),
        action_executor_fn=lambda rule, _ctx: executed.append(rule["id"]),
    )
    try:
        rule = storage.create_proactive_rule(
            rule_id=f"r-t{tier}-l{level}",
            name="Prohibited Rule",
            trigger_type="interval",
            trigger_spec={"interval_seconds": 60},
            autonomy_level=level,
            permission_tier=tier,
            user_signed=True,
        )
        res = await engine.evaluate_rule(rule)
        assert res.approved is False
        assert res.approval_required is False
        assert res.triggered is False
        assert "prohibited" in (res.error or "").lower()
        assert calls == []
        assert executed == []
    finally:
        await engine.stop()
        storage.close()


@pytest.mark.asyncio
async def test_proactive_tier3_requires_double_confirmation_and_tier2_stays_single(tmp_path: Path) -> None:
    storage = TaskStorage(db_path=tmp_path / "tasks.db")
    calls: list[dict] = []
    executed: list[str] = []
    behavior = {"deny": False}

    class _FakeAM:
        async def request_approval(self, **kwargs):
            calls.append(kwargs)
            if behavior["deny"]:
                raise PermissionDeniedError("denied")
            return object()

    engine = ProactiveEngine(
        event_bus=EventBus(),
        task_storage=storage,
        approval_manager=_FakeAM(),
        action_executor_fn=lambda rule, _ctx: executed.append(rule["id"]),
    )
    try:
        r3 = storage.create_proactive_rule(
            rule_id="r-tier3",
            name="Tier 3 Rule",
            trigger_type="interval",
            trigger_spec={"interval_seconds": 60},
            autonomy_level=int(AutonomyLevel.EXECUTE_WITH_PERMISSION),
            permission_tier=3,
        )
        behavior["deny"] = True
        res3_denied = await engine.evaluate_rule(r3)
        assert res3_denied.approved is False
        assert res3_denied.approval_required is True
        assert calls[-1]["tier"] == PermissionTier.TIER_3_HIGH_IMPACT
        assert calls[-1]["requires_double_confirmation"] is True
        assert "r-tier3" not in executed

        behavior["deny"] = False
        res3_ok = await engine.evaluate_rule(r3)
        assert res3_ok.approved is True
        assert calls[-1]["requires_double_confirmation"] is True
        assert "r-tier3" in executed

        r2 = storage.create_proactive_rule(
            rule_id="r-tier2",
            name="Tier 2 Rule",
            trigger_type="interval",
            trigger_spec={"interval_seconds": 60},
            autonomy_level=int(AutonomyLevel.EXECUTE_WITH_PERMISSION),
            permission_tier=2,
        )
        res2 = await engine.evaluate_rule(r2)
        assert res2.approved is True
        assert calls[-1]["tier"] == PermissionTier.TIER_2_MUTATION
        assert calls[-1]["requires_double_confirmation"] is False
        assert "r-tier2" in executed
    finally:
        await engine.stop()
        storage.close()
