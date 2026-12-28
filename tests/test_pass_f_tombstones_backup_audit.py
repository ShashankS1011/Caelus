"""Offline regression tests for Pass F:
1. Tombstone ledger commit-before-anchor ordering, rollback guard, and first-deletion crash recovery.
2. Crash-safe encrypted backup restore with staging reconciliation, WAL preservation, and full rollback.
3. AuditLedger fail-closed master key loading, creation, and atomic persistence.
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from caelus.config import CaelusConfig, MemoryConfig
from caelus.core.service import CaelusCoreService
from caelus.memory.backup import create_encrypted_backup, restore_encrypted_backup
from caelus.memory.sqlite_store import SQLiteMemoryStore
from caelus.memory.tombstones import DeletionTombstoneLedger, TombstoneIntegrityError
from caelus.security import audit_ledger
from caelus.security.audit_ledger import AuditIntegrityError, AuditLedger
from caelus.security.firewall import ExecutionFirewall
from caelus.security.sync_root import InMemorySyncRoot
from caelus.types import MemoryRecord

try:
    from keyring.errors import NoKeyringError
except Exception:  # pragma: no cover
    class NoKeyringError(RuntimeError):  # type: ignore[no-redef]
        pass


class _FailCommitCursor:
    def __init__(self, inner: sqlite3.Cursor) -> None:
        self._inner = inner

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        if "COMMIT" in sql.upper():
            raise sqlite3.OperationalError("simulated commit failure")
        return self._inner.execute(sql, *args)

    def close(self) -> None:
        self._inner.close()


class _FailCommitConn:
    def __init__(self, inner: sqlite3.Connection) -> None:
        self._inner = inner

    def cursor(self) -> _FailCommitCursor:
        return _FailCommitCursor(self._inner.cursor())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FailWriteSyncRoot(InMemorySyncRoot):
    def __init__(self, fail_once: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fail_once = fail_once
        self.write_calls: List[Dict[str, Any]] = []

    def write_anchor(self, seq: int, tail_hmac: str, memory_epoch: int = 1) -> None:
        self.write_calls.append({"seq": seq, "tail_hmac": tail_hmac, "memory_epoch": memory_epoch})
        if self.fail_once:
            self.fail_once = False
            raise OSError("simulated HKCU write failure")
        super().write_anchor(seq=seq, tail_hmac=tail_hmac, memory_epoch=memory_epoch)


def _create_uncheckpointed_wal_memory_db(mem_db: Path, backup_row_id: str, wal_row_id: str) -> tuple[bytes, bytes, bytes]:
    """Creates a WAL-mode memory.db with `wal_row_id` present strictly inside its -wal sidecar."""
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)))
    asyncio.run(store.store(MemoryRecord(id=backup_row_id, content="in backup", source="user", category="g")))
    store._sync_checkpoint(mode="TRUNCATE", raise_on_error=True)
    store.close()

    store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)))
    c2 = sqlite3.connect(str(mem_db), timeout=30.0)
    try:
        store._conn.execute("PRAGMA journal_mode = WAL;")
        store._conn.execute("PRAGMA wal_autocheckpoint = 0;")
        c2.execute("BEGIN;")
        c2.execute("SELECT COUNT(*) FROM memories;").fetchone()
        asyncio.run(store.store(MemoryRecord(id=wal_row_id, content="lives strictly in WAL", source="user", category="g")))
        db_bytes = mem_db.read_bytes()
        wal_path = Path(f"{mem_db}-wal")
        shm_path = Path(f"{mem_db}-shm")
        wal_bytes = wal_path.read_bytes()
        shm_bytes = shm_path.read_bytes() if shm_path.exists() else b""
    finally:
        c2.rollback()
        c2.close()
        store.close()

    # Restore exact pre-close snapshot so the WAL row genuinely sits only in -wal with no open handles.
    mem_db.write_bytes(db_bytes)
    Path(f"{mem_db}-wal").write_bytes(wal_bytes)
    if shm_bytes:
        Path(f"{mem_db}-shm").write_bytes(shm_bytes)
    return db_bytes, wal_bytes, shm_bytes


# ---------------------------------------------------------------------------
# 1. Tombstone Ledger: Commit-Before-Anchor, Rollback Guard & Recovery
# ---------------------------------------------------------------------------


def test_tombstone_commit_failure_never_writes_anchor(tmp_path: Path) -> None:
    sync_root = _FailWriteSyncRoot(fail_once=False)
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    real_conn = ledger._conn
    try:
        ledger._conn = _FailCommitConn(real_conn)  # type: ignore[assignment]
        with pytest.raises(sqlite3.OperationalError, match="simulated commit failure"):
            ledger.record_deletion("mem-1", content="never committed")
        assert sync_root.write_calls == []
        assert sync_root.read_anchor()["seq"] == 0
    finally:
        ledger._conn = real_conn
        ledger.close()

    reopened = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    try:
        assert reopened.count() == 0
        seq, _ = reopened.verify_integrity()
        assert seq == 0
        assert reopened.is_locked is False
    finally:
        reopened.close()


def test_tombstone_first_deletion_anchor_failure_recovers_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "memory_deletions.db"
    sync_root = _FailWriteSyncRoot(fail_once=True)
    ledger = DeletionTombstoneLedger(db_path, sync_root=sync_root)
    try:
        with pytest.raises(OSError, match="simulated HKCU write failure"):
            ledger.record_deletion("mem-first", content="committed before anchor write")
        assert ledger.count() == 1
        assert sync_root.read_anchor()["seq"] == 0
    finally:
        ledger.close()

    reopened = DeletionTombstoneLedger(db_path, sync_root=sync_root)
    try:
        seq, tail_hmac = reopened.verify_integrity()
        assert seq == 1
        assert len(tail_hmac) == 64
        assert reopened.is_locked is False
        assert sync_root.read_anchor()["seq"] == 1
        assert sync_root.read_anchor()["tail_hmac"] == tail_hmac
        assert reopened.is_tombstoned("mem-first") is True
    finally:
        reopened.close()


def test_tombstone_missing_anchor_with_multiple_rows_still_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "memory_deletions.db"
    sync_root = InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(db_path, sync_root=sync_root)
    try:
        ledger.record_deletion("mem-1", content="one")
        ledger.record_deletion("mem-2", content="two")
        sync_root._state = {"seq": 0, "tail_hmac": "", "memory_epoch": 1}
        with pytest.raises(TombstoneIntegrityError, match="missing"):
            ledger.verify_integrity()
        assert ledger.is_locked is True
    finally:
        ledger.close()


def test_tombstone_record_deletion_refuses_anchor_rollback(tmp_path: Path) -> None:
    sync_root = InMemorySyncRoot(seq=5, tail_hmac="a" * 64, memory_epoch=2)
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    try:
        with pytest.raises(TombstoneIntegrityError, match="roll back"):
            ledger.record_deletion("mem-1", content="attempt rollback")
        assert ledger.is_locked is True
        assert ledger.count() == 0
        assert sync_root.read_anchor() == {"seq": 5, "tail_hmac": "a" * 64, "memory_epoch": 2}
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# 2. Backup Restore: Locked DB Rollback, WAL Preservation & Staging Reconcile
# ---------------------------------------------------------------------------


def test_restore_rolls_back_both_dbs_and_wal_when_tasks_db_is_locked(tmp_path: Path) -> None:
    mem_db = tmp_path / "memory.db"
    tasks_db = tmp_path / "tasks.db"
    backup_file = tmp_path / "backup.cbak"

    # Seed original backup state
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)))
    asyncio.run(store.store(MemoryRecord(id="m-backup", content="old backup", source="user", category="g")))
    t_conn = sqlite3.connect(str(tasks_db))
    try:
        t_conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT);")
        t_conn.execute("INSERT INTO tasks (id, title) VALUES ('t-backup', 'old task');")
        t_conn.commit()
    finally:
        t_conn.close()
    create_encrypted_backup(store, "strong-passphrase", backup_file, tasks_db_path=tasks_db)
    store.close()

    # Overwrite live tasks.db with newer live row
    t_conn = sqlite3.connect(str(tasks_db))
    try:
        t_conn.execute("INSERT INTO tasks (id, title) VALUES ('t-live', 'new live task');")
        t_conn.commit()
    finally:
        t_conn.close()

    # Create live memory.db with an uncommitted-to-main row residing strictly in -wal
    _create_uncheckpointed_wal_memory_db(mem_db, "m-backup", "m-wal-live")
    check_plain_only = tmp_path / "plain_only.db"
    check_plain_only.write_bytes(mem_db.read_bytes())
    c_plain = sqlite3.connect(str(check_plain_only))
    try:
        plain_ids = {r[0] for r in c_plain.execute("SELECT id FROM memories;").fetchall()}
    finally:
        c_plain.close()
    assert "m-wal-live" not in plain_ids, "Test setup must keep m-wal-live strictly inside memory.db-wal"

    # Hold tasks.db open on Windows so moving/replacing tasks.db fails with PermissionError
    with open(tasks_db, "rb"):
        with pytest.raises((PermissionError, OSError)):
            restore_encrypted_backup(
                backup_path=backup_file,
                passphrase="strong-passphrase",
                target_memory_db=mem_db,
                tasks_db_path=tasks_db,
            )

    # Confirm both original memory.db (including WAL row) and tasks.db survived intact
    m_conn = sqlite3.connect(str(mem_db))
    try:
        mem_ids = {r[0] for r in m_conn.execute("SELECT id FROM memories;").fetchall()}
    finally:
        m_conn.close()
    assert mem_ids == {"m-backup", "m-wal-live"}

    t_conn = sqlite3.connect(str(tasks_db))
    try:
        task_ids = {r[0] for r in t_conn.execute("SELECT id FROM tasks;").fetchall()}
    finally:
        t_conn.close()
    assert task_ids == {"t-backup", "t-live"}

    # Confirm zero leftover temp or move-aside files in target directory
    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp" in p.name or ".bak." in p.name]
    assert leftovers == []


def test_restore_reconciliation_failure_leaves_live_dbs_and_wal_untouched(tmp_path: Path) -> None:
    mem_db = tmp_path / "memory.db"
    tasks_db = tmp_path / "tasks.db"
    backup_file = tmp_path / "backup.cbak"
    sync_root = InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)

    try:
        store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)), tombstone_ledger=ledger)
        asyncio.run(store.store(MemoryRecord(id="m-backup", content="old backup", source="user", category="g")))
        t_conn = sqlite3.connect(str(tasks_db))
        try:
            t_conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT);")
            t_conn.execute("INSERT INTO tasks (id, title) VALUES ('t-backup', 'old task');")
            t_conn.commit()
        finally:
            t_conn.close()
        create_encrypted_backup(store, "strong-passphrase", backup_file, tasks_db_path=tasks_db)
        store.close()

        t_conn = sqlite3.connect(str(tasks_db))
        try:
            t_conn.execute("INSERT INTO tasks (id, title) VALUES ('t-live', 'new live task');")
            t_conn.commit()
        finally:
            t_conn.close()

        db_before, wal_before, shm_before = _create_uncheckpointed_wal_memory_db(
            mem_db, "m-backup", "m-wal-live"
        )

        with patch.object(
            SQLiteMemoryStore,
            "_sync_reconcile_tombstones",
            side_effect=RuntimeError("reconcile boom"),
        ):
            with pytest.raises(RuntimeError, match="reconcile boom"):
                restore_encrypted_backup(
                    backup_path=backup_file,
                    passphrase="strong-passphrase",
                    target_memory_db=mem_db,
                    tombstone_ledger=ledger,
                    tasks_db_path=tasks_db,
                )

        assert mem_db.read_bytes() == db_before
        assert Path(f"{mem_db}-wal").read_bytes() == wal_before
        if shm_before:
            assert Path(f"{mem_db}-shm").read_bytes() == shm_before

        m_conn = sqlite3.connect(str(mem_db))
        try:
            mem_ids = {r[0] for r in m_conn.execute("SELECT id FROM memories;").fetchall()}
        finally:
            m_conn.close()
        assert mem_ids == {"m-backup", "m-wal-live"}

        t_conn = sqlite3.connect(str(tasks_db))
        try:
            task_ids = {r[0] for r in t_conn.execute("SELECT id FROM tasks;").fetchall()}
        finally:
            t_conn.close()
        assert task_ids == {"t-backup", "t-live"}

        leftovers = [p.name for p in tmp_path.iterdir() if ".tmp" in p.name or ".bak." in p.name]
        assert leftovers == []
    finally:
        ledger.close()


def test_restore_rejects_unc_target_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="UNC"):
        restore_encrypted_backup(
            backup_path=tmp_path / "missing.cbak",
            passphrase="pw",
            target_memory_db=Path(r"\\server\share\memory.db"),
        )
    with pytest.raises(ValueError, match="UNC"):
        restore_encrypted_backup(
            backup_path=tmp_path / "missing.cbak",
            passphrase="pw",
            target_memory_db=tmp_path / "memory.db",
            tasks_db_path=Path(r"\\server\share\tasks.db"),
        )


# ---------------------------------------------------------------------------
# 3. AuditLedger Master Key Fail-Closed Invariants
# ---------------------------------------------------------------------------


def test_audit_master_key_falls_back_to_valid_key_file_on_keyring_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    key_file = tmp_path / "master.key"
    monkeypatch.setattr(audit_ledger, "keyring", None)
    expected_key = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")
    raw_before = key_file.read_bytes()
    set_called = False

    class _ErrKeyring:
        def get_password(self, service: str, username: str) -> str:
            raise RuntimeError("Credential Manager unavailable")

        def set_password(self, service: str, username: str, password: str) -> None:
            nonlocal set_called
            set_called = True

    monkeypatch.setattr(audit_ledger, "keyring", _ErrKeyring())
    with caplog.at_level("WARNING", logger="caelus.security.audit_ledger"):
        loaded = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert loaded == expected_key
    assert key_file.read_bytes() == raw_before
    assert set_called is False
    assert any("master.key" in rec.message for rec in caplog.records)
    assert expected_key.hex() not in caplog.text


def test_audit_master_key_fails_closed_on_keyring_read_error_with_corrupt_key_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    key_file.write_bytes(b"corrupt-bytes")
    set_called = False

    class _ErrKeyring:
        def get_password(self, service: str, username: str) -> str:
            raise RuntimeError("Credential Manager unavailable")

        def set_password(self, service: str, username: str, password: str) -> None:
            nonlocal set_called
            set_called = True

    monkeypatch.setattr(audit_ledger, "keyring", _ErrKeyring())
    with pytest.raises(AuditIntegrityError, match="decrypt"):
        AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert key_file.read_bytes() == b"corrupt-bytes"
    assert set_called is False


def test_audit_master_key_fails_closed_on_non_nokeyring_error_without_key_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"

    class _ErrKeyring:
        def get_password(self, service: str, username: str) -> str:
            raise RuntimeError("Transient Credential Manager error")

        def set_password(self, service: str, username: str, password: str) -> None:
            raise AssertionError("set_password must not be called")

    monkeypatch.setattr(audit_ledger, "keyring", _ErrKeyring())
    with pytest.raises(AuditIntegrityError, match="keyring"):
        AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert not key_file.exists()


def test_audit_master_key_nokeyring_error_initializes_empty_ledger_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    log_file = tmp_path / "audit.jsonl"

    class _NoBackendKeyring:
        def get_password(self, service: str, username: str) -> str:
            raise NoKeyringError("No recommended backend was available.")

        def set_password(self, service: str, username: str, password: str) -> None:
            raise AssertionError("set_password must not be called")

    monkeypatch.setattr(audit_ledger, "keyring", _NoBackendKeyring())
    key1 = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=log_file)
    assert len(key1) == 32
    assert key_file.exists()
    assert key_file.read_bytes() != key1

    key2 = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=log_file)
    assert key2 == key1


def test_audit_master_key_nokeyring_error_refuses_nonempty_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    log_file = tmp_path / "audit.jsonl"
    cp_file = tmp_path / "checkpoints.db"
    log_file.write_text('{"sequence_id": 1}\n', encoding="utf-8")

    class _NoBackendKeyring:
        def get_password(self, service: str, username: str) -> str:
            raise NoKeyringError("No recommended backend was available.")

        def set_password(self, service: str, username: str, password: str) -> None:
            raise AssertionError("set_password must not be called")

    monkeypatch.setattr(audit_ledger, "keyring", _NoBackendKeyring())
    with pytest.raises(AuditIntegrityError, match="existing records"):
        AuditLedger(log_path=log_file, checkpoint_path=cp_file, key_path=key_file)

    assert not key_file.exists()


def test_audit_master_key_fails_closed_on_malformed_keyring_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    monkeypatch.setattr(audit_ledger, "keyring", None)
    valid_file_key = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")
    raw_before = key_file.read_bytes()

    class _BadKeyring:
        def __init__(self, value: str) -> None:
            self._value = value

        def get_password(self, service: str, username: str) -> str:
            return self._value

        def set_password(self, service: str, username: str, password: str) -> None:
            raise AssertionError("set_password must not be called")

    for bad_value in ("", "not-valid-hex-or-base64", "aa" * 16):
        monkeypatch.setattr(audit_ledger, "keyring", _BadKeyring(bad_value))
        with pytest.raises(AuditIntegrityError):
            AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert key_file.read_bytes() == raw_before
    assert len(valid_file_key) == 32


def test_audit_master_key_fails_closed_on_corrupt_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_file = tmp_path / "master.key"
    original = b"corrupt-or-wrong-dpapi-blob"
    key_file.write_bytes(original)
    monkeypatch.setattr(audit_ledger, "keyring", None)

    with pytest.raises(AuditIntegrityError, match="decrypt"):
        AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert key_file.read_bytes() == original


def test_audit_master_key_refuses_generation_for_nonempty_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    log_file = tmp_path / "audit.jsonl"
    cp_file = tmp_path / "checkpoints.db"
    log_file.write_text('{"sequence_id": 1}\n', encoding="utf-8")
    monkeypatch.setattr(audit_ledger, "keyring", None)

    with pytest.raises(AuditIntegrityError, match="existing records"):
        AuditLedger(log_path=log_file, checkpoint_path=cp_file, key_path=key_file)

    assert not key_file.exists()


def test_audit_master_key_refuses_returning_unsaved_ephemeral_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _WriteFailKeyring:
        def get_password(self, service: str, username: str) -> None:
            return None

        def set_password(self, service: str, username: str, password: str) -> None:
            raise RuntimeError("keyring write failed")

    key_file = tmp_path / "master.key"
    monkeypatch.setattr(audit_ledger, "keyring", _WriteFailKeyring())
    monkeypatch.setattr(audit_ledger, "_dpapi_protect", lambda data: (_ for _ in ()).throw(OSError("dpapi failed")))

    with pytest.raises(AuditIntegrityError, match="persist"):
        AuditLedger.get_or_create_master_key(key_path=key_file, log_path=tmp_path / "audit.jsonl")

    assert not key_file.exists()


def test_audit_master_key_clean_first_run_persists_and_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "master.key"
    log_file = tmp_path / "audit.jsonl"
    log_file.write_text("   \n\t\n", encoding="utf-8")  # whitespace-only = empty
    monkeypatch.setattr(audit_ledger, "keyring", None)

    key1 = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=log_file)
    assert len(key1) == 32
    assert key_file.exists()
    assert key_file.read_bytes() != key1

    key2 = AuditLedger.get_or_create_master_key(key_path=key_file, log_path=log_file)
    assert key2 == key1


@pytest.mark.parametrize("is_first_deletion", [True, False])
def test_real_sqlite_store_delete_anchor_failure_suppresses_and_recovers(
    tmp_path: Path, is_first_deletion: bool
) -> None:
    """Real SQLiteMemoryStore.delete() + failing write_anchor must never leave deleted record retrievable or lock restart."""
    mem_db = tmp_path / "memory.db"
    tomb_db = tmp_path / "memory_deletions.db"
    sync_root = _FailWriteSyncRoot(fail_once=False)
    ledger = DeletionTombstoneLedger(tomb_db, sync_root=sync_root)
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)), tombstone_ledger=ledger)
    target_id = "m-first" if is_first_deletion else "m-second"
    target_token = "uniquedelalpha" if is_first_deletion else "uniquedelbeta"
    try:
        asyncio.run(
            store.store(
                MemoryRecord(id="m-first", content=f"keep or delete uniquedelalpha", source="user", category="g")
            )
        )
        asyncio.run(
            store.store(
                MemoryRecord(id="m-second", content=f"keep or delete uniquedelbeta", source="user", category="g")
            )
        )
        # Simulate completed startup reconciliation (real daemon state during live deletes)
        store._sync_reconcile_tombstones()
        assert store._reconcile_done is True

        if not is_first_deletion:
            assert asyncio.run(store.delete("m-first")) is True
            assert sync_root.read_anchor()["seq"] == 1

        sync_root.fail_once = True
        try:
            asyncio.run(store.delete(target_id))
        except OSError as exc:
            assert "simulated HKCU write failure" in str(exc)

        assert ledger.is_tombstoned(target_id) is True
        assert asyncio.run(store.get(target_id)) is None
        assert [r.id for r in asyncio.run(store.search_lexical(target_token))] == []
        assert target_id not in {r.id for r in asyncio.run(store.get_all())}
    finally:
        store.close()
        ledger.close()

    # Reopen both, verify integrity + reconcile, ensure unlocked and deleted record stays gone
    reopened_ledger = DeletionTombstoneLedger(tomb_db, sync_root=sync_root)
    reopened_store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)), tombstone_ledger=reopened_ledger)
    try:
        seq, _ = reopened_ledger.verify_integrity()
        assert reopened_ledger.is_locked is False
        assert seq == (1 if is_first_deletion else 2)
        reopened_store._sync_reconcile_tombstones()
        assert asyncio.run(reopened_store.get(target_id)) is None
        assert [r.id for r in asyncio.run(reopened_store.search_lexical(target_token))] == []
        assert target_id not in {r.id for r in asyncio.run(reopened_store.get_all())}
    finally:
        reopened_store.close()
        reopened_ledger.close()


# ---------------------------------------------------------------------------
# 4. CaelusCoreService.delete_memory: Single Tombstone & Anchor-Failure Safety
# ---------------------------------------------------------------------------


def _make_isolated_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: SQLiteMemoryStore,
    ledger: DeletionTombstoneLedger,
) -> CaelusCoreService:
    monkeypatch.setattr(audit_ledger, "keyring", None)
    cfg = CaelusConfig(workspace_root=tmp_path, data_dir=tmp_path / "data")
    audit = AuditLedger(
        log_path=tmp_path / "audit.jsonl",
        checkpoint_path=tmp_path / "cp.db",
        key_path=tmp_path / "audit.key",
    )
    fw = ExecutionFirewall(workspace_root=tmp_path, audit_ledger=audit, config=cfg)
    svc = CaelusCoreService(
        cfg=cfg,
        gateway=SimpleNamespace(policy="local_only", cost_ledger=None, resource_governor=None),
        firewall=fw,
        audit_ledger=audit,
        memory_store=store,
        enforce_mutex=False,
        safe_mode=True,
    )
    svc.tombstone_ledger = ledger
    svc.quarantine_mode = False
    return svc


def test_service_delete_memory_records_single_tombstone_with_vault_rel_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_root = InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(tmp_path / "memory.db")), tombstone_ledger=ledger)
    svc = _make_isolated_service(tmp_path, monkeypatch, store, ledger)
    try:
        asyncio.run(
            store.store(
                MemoryRecord(
                    id="m-obs",
                    content="obsidian note secret alpha",
                    source="obsidian_vault",
                    category="obsidian_note",
                    metadata={"vault_rel_path": "notes/secret.md"},
                )
            )
        )
        res = asyncio.run(svc.delete_memory("m-obs"))
        assert res == {"record_id": "m-obs", "deleted": True}
        assert asyncio.run(store.get("m-obs")) is None
        assert asyncio.run(store.search_lexical("obsidian note secret alpha")) == []
        assert "m-obs" not in {r.id for r in asyncio.run(store.get_all())}
        assert ledger.count() == 1

        row = ledger._conn.execute(
            "SELECT record_id, source_uri_hash FROM deletion_tombstones;"
        ).fetchone()
        assert row["record_id"] == "m-obs"
        assert row["source_uri_hash"] == hashlib.sha256(b"notes/secret.md").hexdigest()

        asyncio.run(
            store.store(
                MemoryRecord(
                    id="m-url",
                    content="web note secret beta",
                    source="web",
                    category="semantic",
                    source_url="https://example.com/note",
                )
            )
        )
        res2 = asyncio.run(svc.delete_memory("m-url"))
        assert res2 == {"record_id": "m-url", "deleted": True}
        assert ledger.count() == 2
        row2 = ledger._conn.execute(
            "SELECT record_id, source_uri_hash FROM deletion_tombstones ORDER BY seq DESC LIMIT 1;"
        ).fetchone()
        assert row2["record_id"] == "m-url"
        assert row2["source_uri_hash"] == hashlib.sha256(b"https://example.com/note").hexdigest()
    finally:
        store.close()
        ledger.close()


def test_service_delete_memory_anchor_failure_suppresses_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mem_db = tmp_path / "memory.db"
    tomb_db = tmp_path / "memory_deletions.db"
    sync_root = _FailWriteSyncRoot(fail_once=False)
    ledger = DeletionTombstoneLedger(tomb_db, sync_root=sync_root)
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)), tombstone_ledger=ledger)
    svc = _make_isolated_service(tmp_path, monkeypatch, store, ledger)
    try:
        asyncio.run(
            store.store(
                MemoryRecord(id="m-anchor", content="uniqueanchorfailtoken", source="user", category="g")
            )
        )
        store._sync_reconcile_tombstones()
        assert store._reconcile_done is True

        sync_root.fail_once = True
        with pytest.raises(OSError, match="simulated HKCU write failure"):
            asyncio.run(svc.delete_memory("m-anchor"))

        assert ledger.count() == 1
        assert ledger.is_tombstoned("m-anchor") is True
        assert asyncio.run(store.get("m-anchor")) is None
        assert asyncio.run(store.search_lexical("uniqueanchorfailtoken")) == []
        assert "m-anchor" not in {r.id for r in asyncio.run(store.get_all())}
    finally:
        store.close()
        ledger.close()

    reopened_ledger = DeletionTombstoneLedger(tomb_db, sync_root=sync_root)
    reopened_store = SQLiteMemoryStore(MemoryConfig(db_path=str(mem_db)), tombstone_ledger=reopened_ledger)
    try:
        seq, _ = reopened_ledger.verify_integrity()
        assert reopened_ledger.is_locked is False
        assert seq == 1
        reopened_store._sync_reconcile_tombstones()
        assert asyncio.run(reopened_store.get("m-anchor")) is None
        assert asyncio.run(reopened_store.search_lexical("uniqueanchorfailtoken")) == []
        assert "m-anchor" not in {r.id for r in asyncio.run(reopened_store.get_all())}
    finally:
        reopened_store.close()
        reopened_ledger.close()


def test_service_delete_memory_missing_record_preserves_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_root = InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(tmp_path / "memory.db")), tombstone_ledger=ledger)
    svc = _make_isolated_service(tmp_path, monkeypatch, store, ledger)
    try:
        res = asyncio.run(svc.delete_memory("does-not-exist"))
        assert res == {"record_id": "does-not-exist", "deleted": False}
        assert ledger.count() == 0

        store.tombstone_ledger = None
        res2 = asyncio.run(svc.delete_memory("still-missing"))
        assert res2 == {"record_id": "still-missing", "deleted": False}
        assert ledger.count() == 0
    finally:
        store.close()
        ledger.close()


def test_service_delete_memory_unattached_store_ledger_records_single_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_root = InMemorySyncRoot()
    ledger = DeletionTombstoneLedger(tmp_path / "memory_deletions.db", sync_root=sync_root)
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(tmp_path / "memory.db")), tombstone_ledger=None)
    svc = _make_isolated_service(tmp_path, monkeypatch, store, ledger)
    try:
        asyncio.run(
            store.store(
                MemoryRecord(
                    id="m-standalone",
                    content="standalone secret note",
                    source="obsidian_vault",
                    category="obsidian_note",
                    metadata={"vault_rel_path": "notes/standalone.md"},
                )
            )
        )
        res = asyncio.run(svc.delete_memory("m-standalone"))
        assert res == {"record_id": "m-standalone", "deleted": True}
        assert asyncio.run(store.get("m-standalone")) is None
        assert asyncio.run(store.search_lexical("standalone secret note")) == []
        assert "m-standalone" not in {r.id for r in asyncio.run(store.get_all())}
        assert ledger.count() == 1
        row = ledger._conn.execute(
            "SELECT record_id, source_uri_hash FROM deletion_tombstones;"
        ).fetchone()
        assert row["record_id"] == "m-standalone"
        assert row["source_uri_hash"] == hashlib.sha256(b"notes/standalone.md").hexdigest()
    finally:
        store.close()
        ledger.close()
