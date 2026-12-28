"""Offline unit tests for Pass G: compactor tool_calls scrubbing, backup_restore pause/rebind, and turn cancellation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from caelus.agent.orchestrator import TokenChunk, TurnCompleted
from caelus.agent.supervisor import SubagentSupervisor
from caelus.config import CaelusConfig, MemoryConfig
from caelus.core.event_bus import EventBus
from caelus.core.proactive import ProactiveEngine
from caelus.core.service import CaelusCoreService
from caelus.memory.context_compactor import ContextCompactor
from caelus.memory.sqlite_store import SQLiteMemoryStore
from caelus.memory.tombstones import DeletionTombstoneLedger
from caelus.tasks.models import TaskPlan
from caelus.tasks.storage import TaskStorage
from caelus.types import ChatMessage, MemoryRecord, Role, ToolCall


class _InMemorySyncRoot:
    def __init__(self) -> None:
        self.anchor = None

    def read_anchor(self):
        return self.anchor

    def write_anchor(self, seq: int, tail_hmac: str, memory_epoch=None) -> None:
        self.anchor = {"seq": seq, "tail_hmac": tail_hmac, "memory_epoch": memory_epoch}


def _close_service_handles(svc: CaelusCoreService, ledger: DeletionTombstoneLedger | None = None) -> None:
    if svc.memory_store is not None:
        try:
            svc.memory_store.close()
        except Exception:
            pass
    if svc.task_storage is not None:
        try:
            svc.task_storage.close()
        except Exception:
            pass
    if svc.cost_ledger is not None:
        try:
            svc.cost_ledger.close()
        except Exception:
            pass
    if svc.audit_ledger is not None:
        try:
            svc.audit_ledger.close()
        except Exception:
            pass
    if ledger is not None:
        try:
            ledger.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 1. ContextCompactor meta["tool_calls"] scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compactor_scrubs_secrets_in_meta_tool_calls_without_mutating_caller(tmp_path: Path) -> None:
    cfg = MemoryConfig(db_path=str(tmp_path / "compact_secrets.db"), context_token_budget=30)
    store = SQLiteMemoryStore(cfg)
    compactor = ContextCompactor(store, cfg)

    openai_key = "sk-live-secret1234567890abcdef"
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    gh_key = "ghp_" + ("A1b2C3d4" * 4) + "E5f6"
    gemini_key = "AIzaSy" + ("B" * 33)
    pw_val = "SuperSecretPassw0rd!"
    extra_secret = "opaque-header-secret-999"

    raw_json_args = json.dumps(
        {
            "url": "https://api.example.com/v1/data",
            "api_key": openai_key,
            "password": pw_val,
            "note": f"Bearer {openai_key} aws={aws_key} gh={gh_key} gem={gemini_key}",
            "keep_query": "status check",
        }
    )
    malformed_args = f'{{"api_key": "{openai_key}", "password": "{pw_val}", broken'
    extra_fields = {"Authorization": f"Bearer {extra_secret}", "trace": gh_key}

    tc_json = ToolCall(
        id="tc-json-1",
        name="http_fetch",
        arguments=raw_json_args,
        extra_fields=extra_fields,
    )
    tc_bad = ToolCall(
        id="tc-bad-2",
        name="shell_note",
        arguments=malformed_args,
    )

    orig_json_args = tc_json.arguments
    orig_bad_args = tc_bad.arguments
    orig_extra_fields = dict(tc_json.extra_fields or {})

    messages = [
        ChatMessage(role=Role.SYSTEM, content="System prompt"),
        ChatMessage(role=Role.USER, content="Call the external API with credentials"),
        ChatMessage(role=Role.ASSISTANT, content=None, tool_calls=[tc_json, tc_bad]),
        ChatMessage(role=Role.TOOL, content="done 1", tool_call_id="tc-json-1"),
        ChatMessage(role=Role.TOOL, content="done 2", tool_call_id="tc-bad-2"),
        ChatMessage(role=Role.USER, content="Latest message"),
    ]

    try:
        _, pruned_count = await compactor.compact(messages, budget_override=30, session_id="s-sec")
        assert pruned_count >= 1

        records = await store.get_all()
        tc_records = [r for r in records if r.metadata.get("tool_calls")]
        assert len(tc_records) == 1

        archived_tcs = tc_records[0].metadata["tool_calls"]
        assert len(archived_tcs) == 2

        dumped_all = json.dumps(tc_records[0].metadata) + "\n" + tc_records[0].content
        for secret in (openai_key, aws_key, gh_key, gemini_key, pw_val, extra_secret):
            assert secret not in dumped_all

        # Structural fields and non-secret values stay intact and valid JSON
        first = archived_tcs[0]
        assert first["id"] == "tc-json-1"
        assert first["name"] == "http_fetch"
        parsed_first = json.loads(first["arguments"])
        assert parsed_first["keep_query"] == "status check"
        assert parsed_first["api_key"] == "[REDACTED]"
        assert parsed_first["password"] == "[REDACTED]"
        assert first["extra_fields"]["Authorization"] == "[REDACTED]"

        second = archived_tcs[1]
        assert second["id"] == "tc-bad-2"
        assert second["name"] == "shell_note"

        # Caller-owned ToolCall objects and nested dicts remain unmutated
        assert tc_json.arguments == orig_json_args
        assert tc_bad.arguments == orig_bad_args
        assert tc_json.extra_fields == orig_extra_fields
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. backup_restore pauses/resumes obsidian_sync and rebinds all stores
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backup_restore_pauses_obsidian_and_rebinds_task_consumers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = CaelusConfig(
        workspace_root=tmp_path,
        data_dir=data_dir,
        memory=MemoryConfig(db_path=str(data_dir / "memory.db")),
    )
    sync_root = _InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(data_dir / "memory_deletions.db", sync_root=sync_root)
    old_mem = SQLiteMemoryStore(cfg.memory, tombstone_ledger=ledger)
    old_tasks = TaskStorage(data_dir / "tasks.db")

    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc.tombstone_ledger = ledger
    svc.memory_store = old_mem
    svc.task_storage = old_tasks
    svc.proactive_engine = ProactiveEngine(
        event_bus=EventBus(),
        task_storage=old_tasks,
        tick_interval_s=300.0,
    )
    svc.proactive_engine.start()
    svc.subagent_supervisor = SubagentSupervisor(
        gateway=svc.gateway,
        firewall=svc.firewall,
        storage=old_tasks,
    )

    order: list[str] = []

    class _FakeObsidianSync:
        def __init__(self, store: SQLiteMemoryStore) -> None:
            self.store = store
            self.sync_mode = "auto_watch"
            self._observer = object()
            self._sync_lock = asyncio.Lock()

        async def stop(self) -> None:
            order.append(f"obs_stop:{self.sync_mode}")
            self._observer = None

        def start(self) -> bool:
            order.append(f"obs_start:{self.sync_mode}:new_store={self.store is not old_mem}")
            self._observer = object()
            return True

    fake_obs = _FakeObsidianSync(old_mem)
    svc.obsidian_sync = fake_obs
    svc._running = True

    import caelus.memory.backup as backup_mod

    real_restore = backup_mod.restore_encrypted_backup

    def _wrapped_restore(*args, **kwargs):
        order.append(f"restore:mode={fake_obs.sync_mode}:obs_off={fake_obs._observer is None}")
        return real_restore(*args, **kwargs)

    monkeypatch.setattr(backup_mod, "restore_encrypted_backup", _wrapped_restore)

    try:
        await old_mem.store(MemoryRecord(id="m1", content="Before backup", source="user", category="facts"))
        old_tasks.save_plan(TaskPlan(id="plan-1", objective="Check live rebind", steps=[]))

        bkp = await svc.backup_create(passphrase="pass-12345")
        await old_mem.delete("m1")

        res = await svc.backup_restore(bkp["backup_path"], passphrase="pass-12345")
        assert res["restored"] is True
        assert svc._restoring is False

        # Ordering invariant: obsidian stopped & paused before restore, restarted after rebind
        assert order[0] == "obs_stop:paused"
        assert order[1] == "restore:mode=paused:obs_off=True"
        assert order[2] == "obs_start:auto_watch:new_store=True"
        assert fake_obs.sync_mode == "auto_watch"
        assert fake_obs._observer is not None
        assert fake_obs.store is svc.memory_store
        assert svc.memory_store is not old_mem

        # All task-storage consumers rebound to the newly opened open TaskStorage
        assert svc.task_storage is not None
        assert svc.task_storage is not old_tasks
        assert svc.proactive_engine.task_storage is svc.task_storage
        assert svc.subagent_supervisor.storage is svc.task_storage
        assert svc.proactive_engine.is_running is True

        # Queries against rebound consumers succeed immediately without restart
        assert svc.proactive_engine.task_storage.get_plan("plan-1") is not None
        assert svc.subagent_supervisor.list_runs(limit=10) == []
        assert await svc.memory_store.get("m1") is None  # tombstone reconciled
    finally:
        await svc.proactive_engine.stop()
        _close_service_handles(svc, ledger)


@pytest.mark.asyncio
async def test_backup_restore_failure_resumes_obsidian_and_keeps_live_stores_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = CaelusConfig(
        workspace_root=tmp_path,
        data_dir=data_dir,
        memory=MemoryConfig(db_path=str(data_dir / "memory.db")),
    )
    sync_root = _InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(data_dir / "memory_deletions.db", sync_root=sync_root)
    old_mem = SQLiteMemoryStore(cfg.memory, tombstone_ledger=ledger)
    old_tasks = TaskStorage(data_dir / "tasks.db")

    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc.tombstone_ledger = ledger
    svc.memory_store = old_mem
    svc.task_storage = old_tasks
    svc.proactive_engine = ProactiveEngine(
        event_bus=EventBus(),
        task_storage=old_tasks,
        tick_interval_s=300.0,
    )
    svc.proactive_engine.start()
    svc.subagent_supervisor = SubagentSupervisor(
        gateway=svc.gateway,
        firewall=svc.firewall,
        storage=old_tasks,
    )

    events: list[str] = []

    class _FakeObsidianSync:
        def __init__(self, store: SQLiteMemoryStore) -> None:
            self.store = store
            self.sync_mode = "auto_watch"
            self._observer = object()

        async def stop(self) -> None:
            events.append("stop")
            self._observer = None

        def start(self) -> bool:
            events.append("start")
            self._observer = object()
            return True

    fake_obs = _FakeObsidianSync(old_mem)
    svc.obsidian_sync = fake_obs
    svc._running = True

    def _fail_restore(*args, **kwargs):
        events.append("fail_restore")
        raise ValueError("simulated wrong passphrase")

    monkeypatch.setattr("caelus.memory.backup.restore_encrypted_backup", _fail_restore)

    try:
        await old_mem.store(MemoryRecord(id="m-keep", content="Survives failure", source="user", category="facts"))
        old_tasks.save_plan(TaskPlan(id="plan-keep", objective="Survives failure", steps=[]))

        with pytest.raises(ValueError, match="simulated wrong passphrase"):
            await svc.backup_restore(str(data_dir / "missing.cbak"), passphrase="bad")

        assert events == ["stop", "fail_restore", "start"]
        assert svc._restoring is False
        assert fake_obs.sync_mode == "auto_watch"
        assert fake_obs._observer is not None
        assert fake_obs.store is svc.memory_store
        assert svc.proactive_engine.task_storage is svc.task_storage
        assert svc.subagent_supervisor.storage is svc.task_storage
        assert svc.proactive_engine.is_running is True

        rec = await svc.memory_store.get("m-keep")
        assert rec is not None and rec.content == "Survives failure"
        assert svc.proactive_engine.task_storage.get_plan("plan-keep") is not None
    finally:
        await svc.proactive_engine.stop()
        _close_service_handles(svc, ledger)


# ---------------------------------------------------------------------------
# 3. _dispatch_turn_body CancelledError cleanup & clean subsequent turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_turn_body_cancelled_error_cleans_state_and_allows_next_turn(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = CaelusConfig(workspace_root=tmp_path, data_dir=data_dir)
    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc._running = True

    unmarked: list[tuple[str, list]] = []
    fake_retrieved = [SimpleNamespace(id="r1", category="facts", trust_tier="local_verified", source_url=None, content="ctx")]

    class _FakeRetriever:
        async def retrieve(self, query: str, session_id=None, dedup_session=True):
            return list(fake_retrieved)

        def unmark_surfaced(self, session_id: str, records) -> None:
            unmarked.append((session_id, list(records)))

    svc.retriever = _FakeRetriever()
    svc.subagent_supervisor = MagicMock()

    started = asyncio.Event()
    call_idx = 0

    class _FakeOrch:
        async def run_turn(self, history, session_id="default", **kwargs):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                # Simulate partial assistant message appended before cancellation
                history.append(ChatMessage(role=Role.ASSISTANT, content="partial"))
                started.set()
                await asyncio.sleep(10)
            yield TokenChunk(text="second-ok")
            yield TurnCompleted(final_text="second-ok", tool_calls_executed=0, turn_counter=1, model="mock")

    svc.orchestrator = _FakeOrch()
    svc.orchestrator.__dict__["run_turn"] = svc.orchestrator.run_turn

    async def _consume(prompt: str):
        out = []
        async for ev in svc.dispatch_turn(prompt=prompt, session_id="s-cancel"):
            out.append(ev)
        return out

    try:
        task = asyncio.create_task(_consume("First slow query"))
        await started.wait()
        assert svc._active_turns == 1
        assert "s-cancel" in svc._session_cancel_tokens

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Active state, cancel token, telemetry, history rollback, retriever unmark, and lock released
        assert svc._active_turns == 0
        assert "s-cancel" not in svc._session_cancel_tokens
        assert svc.telemetry._active_turns == {}
        assert not svc._get_session_lock("s-cancel").locked()
        assert unmarked and unmarked[0][0] == "s-cancel"
        svc.subagent_supervisor.cancel_children.assert_called_once_with("s-cancel", reason="Turn cancelled")

        hist_after_cancel = svc._session_histories.get("s-cancel", [])
        assert all(m.role == Role.SYSTEM for m in hist_after_cancel)

        # Immediate follow-up turn succeeds cleanly
        events = await _consume("Second quick query")
        assert any(isinstance(ev, TurnCompleted) and ev.final_text == "second-ok" for ev in events)
        assert svc._active_turns == 0
        assert "s-cancel" not in svc._session_cancel_tokens
    finally:
        _close_service_handles(svc)
