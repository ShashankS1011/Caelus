"""Offline verification tests for PASS-V2-12 performance & socket hardening."""

from __future__ import annotations

import asyncio
import http.client
import json
import threading
from pathlib import Path
from unittest.mock import patch

from caelus.config import MemoryConfig, ObsidianConfig
from caelus.gateway.openai_server import CaelusOpenAIServer
from caelus.memory.obsidian import ObsidianVault
from caelus.memory.obsidian_watcher import ObsidianSyncCoordinator
from caelus.memory.sqlite_store import SQLiteMemoryStore


def test_sqlite_store_applies_tuning_pragmas(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(MemoryConfig(db_path=str(db_path)))
    try:
        assert store._conn is not None
        assert store._conn.execute("PRAGMA temp_store;").fetchone()[0] == 2
        assert store._conn.execute("PRAGMA cache_size;").fetchone()[0] == -16000
        with store._reader_conn() as rconn:
            assert rconn.execute("PRAGMA temp_store;").fetchone()[0] == 2
            assert rconn.execute("PRAGMA cache_size;").fetchone()[0] == -16000
        idx_rows = store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='kg_edges' AND name='idx_kg_edges_target';"
        ).fetchall()
        assert len(idx_rows) == 1
    finally:
        store.close()


def test_obsidian_stat_cache_and_only_paths(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    note_a = vault_dir / "alpha.md"
    note_b = vault_dir / "beta.md"
    note_a.write_text("# Alpha\nFirst note linking to [[beta]].\n", encoding="utf-8")
    note_b.write_text("# Beta\nSecond note body.\n", encoding="utf-8")

    store = SQLiteMemoryStore(MemoryConfig(db_path=str(tmp_path / "obs.db")))
    vault = ObsidianVault(vault_dir, config=ObsidianConfig(enabled=True, vault_path=vault_dir))
    stat_cache: dict[str, tuple[int, int, str]] = {}
    try:
        first = asyncio.run(vault.sync_vault_to_store(store, stat_cache=stat_cache))
        assert first == {"scanned": 2, "updated": 2, "skipped": 0}
        assert set(stat_cache.keys()) == {"alpha.md", "beta.md"}

        real_read_text = Path.read_text
        reads: list[str] = []

        def _counting_read_text(self: Path, *args, **kwargs) -> str:
            if self.suffix.lower() == ".md":
                reads.append(self.name)
            return real_read_text(self, *args, **kwargs)

        # Second pass with unchanged stats must perform zero .md reads
        with patch.object(Path, "read_text", _counting_read_text):
            second = asyncio.run(vault.sync_vault_to_store(store, stat_cache=stat_cache))
        assert second == {"scanned": 2, "updated": 0, "skipped": 2}
        assert reads == []

        # Modify note_a (different size guarantees stat mismatch even on coarse clocks)
        note_a.write_text("# Alpha\nUpdated note content with extra words.\n", encoding="utf-8")
        with patch.object(Path, "read_text", _counting_read_text):
            third = asyncio.run(vault.sync_vault_to_store(store, stat_cache=stat_cache, only_paths={note_a}))
        assert third == {"scanned": 1, "updated": 1, "skipped": 0}
        assert reads == ["alpha.md"]

        # note_b must NOT have been pruned by targeted sync
        assert store.get_kg_node_sync("beta") is not None
        assert store.get_kg_node_sync("alpha") is not None
    finally:
        store.close()


def test_obsidian_watcher_dirty_path_tracking(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    note_a = vault_dir / "one.md"
    note_b = vault_dir / "two.md"
    note_a.write_text("# One\nInitial.\n", encoding="utf-8")
    note_b.write_text("# Two\nInitial.\n", encoding="utf-8")

    store = SQLiteMemoryStore(MemoryConfig(db_path=str(tmp_path / "watch.db")))
    vault = ObsidianVault(vault_dir, config=ObsidianConfig(enabled=True, vault_path=vault_dir))
    coord = ObsidianSyncCoordinator(vault=vault, store=store, sync_mode="auto_watch", debounce_ms=5000)
    try:
        init_stats = asyncio.run(coord.sync_now())
        assert init_stats == {"scanned": 2, "updated": 2, "skipped": 0}

        note_a.write_text("# One\nChanged content length!\n", encoding="utf-8")
        coord._notify_file_event(note_a)
        with coord._timer_lock:
            if coord._debounce_timer is not None:
                coord._debounce_timer.cancel()
                coord._debounce_timer = None

        inc_stats = asyncio.run(coord.sync_now())
        assert inc_stats == {"scanned": 1, "updated": 1, "skipped": 0}
        assert store.get_kg_node_sync("two") is not None

        # Overflow cap falls back to full scan safely
        for i in range(205):
            coord._notify_file_event(vault_dir / f"bulk_{i}.md")
        with coord._timer_lock:
            if coord._debounce_timer is not None:
                coord._debounce_timer.cancel()
                coord._debounce_timer = None
            assert coord._force_full_scan is True
            assert coord._dirty_paths == set()
    finally:
        store.close()


def test_openai_server_drains_unauthorized_post_bodies() -> None:
    class _StubClient:
        def health_check(self):
            return {"status": "ok"}

        def stream_turn(self, **kwargs):
            return iter(["unused"])

        def close(self):
            pass

    srv = CaelusOpenAIServer(host="127.0.0.1", port=0, client_factory=_StubClient, api_key="secret-token")
    host, port = srv.server_address
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        payload = json.dumps(
            {
                "model": "caelus-local",
                "messages": [{"role": "user", "content": "x" * 4096}],
            }
        ).encode("utf-8")
        for _ in range(10):
            conn = http.client.HTTPConnection(host, port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=payload,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                assert resp.status == 401
                assert b"authentication_error" in raw
            finally:
                conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
