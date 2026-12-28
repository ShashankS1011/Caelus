"""Privacy-filtered local ambient desktop recall timeline backed by SQLite WAL."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from caelus.config import DEFAULT_EXCLUDED_APPS
from caelus.security.log_scrubber import scrub_secrets_from_string

VALID_EVENT_KINDS: frozenset[str] = frozenset(
    {"window_focus", "clipboard", "terminal_error", "file_activity", "browser_tab"}
)

DEFAULT_BLOCKED_TERMS: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keepass",
    "lastpass",
    "dashlane",
    "inprivate",
    "incognito",
    "private browsing",
    "sign in",
    "log in",
    "banking",
)

_MAX_APP_CHARS = 128
_MAX_TITLE_CHARS = 512
_MAX_SUMMARY_CHARS = 2000
_MAX_SEARCH_LIMIT = 100
_MAX_RECENT_LIMIT = 500
_MAX_METADATA_DEPTH = 5
_MAX_META_KEYS = 32
_MAX_META_LIST = 32
_MAX_META_STR = 512


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

_REDACTED_TAG_RE = re.compile(r"\[REDACTED_[A-Z0-9_]+\]")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-\.=+/]{8,}")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|password|passwd|passphrase|access[_-]?token|auth[_-]?token|client[_-]?secret|secret)\s*([:=])\s*([^\s'\",;&}]{4,}|\"[^\"]*\"|'[^']*')"
)
_JWT_RE = re.compile(r"\b[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{12,}\b")
_EYJ_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b")
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_LONG_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=])")
_SECRET_META_KEYS: tuple[str, ...] = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "passphrase",
    "auth",
    "credential",
)


def _normalize_utc(timestamp_utc: str | None) -> tuple[str, float]:
    """Parses or generates an ISO-8601 UTC timestamp and corresponding epoch seconds."""
    if timestamp_utc is None or not str(timestamp_utc).strip():
        dt = datetime.now(timezone.utc)
        return dt.isoformat().replace("+00:00", "Z"), dt.timestamp()
    raw = str(timestamp_utc).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z"), dt.timestamp()


@dataclass
class AmbientEvent:
    """Single privacy-filtered desktop recall event."""

    id: int | None
    timestamp_utc: str
    app_name: str
    window_title: str
    event_kind: str
    summary_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class AmbientPrivacyFilter:
    """Deterministic privacy gate blocking sensitive windows and redacting secrets."""

    def __init__(self, excluded_apps: Iterable[str] | None = None) -> None:
        terms: set[str] = set(DEFAULT_BLOCKED_TERMS)
        for app in DEFAULT_EXCLUDED_APPS:
            norm = app.strip().lower()
            if norm:
                terms.add(norm)
                if norm.endswith(".exe"):
                    terms.add(norm[:-4])
        if excluded_apps is not None:
            for item in excluded_apps:
                norm = str(item or "").strip().lower()
                if norm:
                    terms.add(norm)
                    if norm.endswith(".exe"):
                        terms.add(norm[:-4])
        self._blocked_terms: tuple[str, ...] = tuple(sorted(terms))

    def is_blocked(self, app_name: str, window_title: str = "") -> bool:
        """Returns True if app or window title matches a sensitive/excluded pattern."""
        app_l = (app_name or "").strip().lower()
        title_l = (window_title or "").strip().lower()
        combined = f"{app_l} {title_l}"
        return any(term in combined for term in self._blocked_terms)

    def redact(self, text: str) -> str:
        """Replaces credential/token patterns with [REDACTED] before storage."""
        if not text:
            return ""
        scrubbed = scrub_secrets_from_string(str(text))
        scrubbed = _REDACTED_TAG_RE.sub("[REDACTED]", scrubbed)
        scrubbed = _BEARER_RE.sub("Bearer [REDACTED]", scrubbed)
        scrubbed = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", scrubbed)
        scrubbed = _EYJ_JWT_RE.sub("[REDACTED]", scrubbed)
        scrubbed = _JWT_RE.sub("[REDACTED]", scrubbed)
        scrubbed = _LONG_HEX_RE.sub("[REDACTED]", scrubbed)
        scrubbed = _LONG_B64_RE.sub(
            lambda m: "[REDACTED]" if not m.group(0).islower() else m.group(0),
            scrubbed,
        )
        return scrubbed

    def _scrub_value(self, value: Any, _depth: int) -> Any:
        if _depth >= _MAX_METADATA_DEPTH:
            return "[TRUNCATED]" if isinstance(value, (dict, list)) else value
        if isinstance(value, str):
            return self.redact(value[:_MAX_META_STR])
        if isinstance(value, dict):
            return self.scrub_metadata(value, _depth + 1)
        if isinstance(value, list):
            return [self._scrub_value(item, _depth + 1) for item in value[:_MAX_META_LIST]]
        return value

    def scrub_metadata(self, metadata: dict[str, Any] | None, _depth: int = 0) -> dict[str, Any]:
        """Recursively redacts metadata values and sensitive keys within bounded depth."""
        if not isinstance(metadata, dict) or _depth >= _MAX_METADATA_DEPTH:
            return {}
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(metadata.items()):
            if idx >= _MAX_META_KEYS:
                break
            key = str(k)[:128]
            kl = key.lower()
            if any(sec in kl for sec in _SECRET_META_KEYS):
                out[key] = "[REDACTED]"
            else:
                out[key] = self._scrub_value(v, _depth)
        return out


class AmbientTimelineStore:
    """Thread-safe SQLite WAL store for privacy-filtered ambient desktop events."""

    def __init__(
        self,
        db_path: Path | str,
        privacy_filter: AmbientPrivacyFilter | None = None,
        dedupe_seconds: float = 10.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.privacy_filter = privacy_filter or AmbientPrivacyFilter()
        self.dedupe_seconds = max(0.0, float(dedupe_seconds))
        self._lock = threading.RLock()
        self._closed = False
        self._conn = self._open_connection()
        self._init_db()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        try:
            cur.execute("PRAGMA busy_timeout = 30000;")
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA foreign_keys = ON;")
        finally:
            cur.close()
        return conn

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ambient_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_utc TEXT NOT NULL,
                        timestamp_epoch REAL NOT NULL,
                        app_name TEXT NOT NULL,
                        window_title TEXT NOT NULL,
                        event_kind TEXT NOT NULL,
                        summary_text TEXT NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ambient_timestamp_utc ON ambient_events (timestamp_utc)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ambient_app_name ON ambient_events (app_name)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ambient_event_kind ON ambient_events (event_kind)"
                )
            finally:
                cur.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AmbientTimelineStore is closed.")

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> AmbientEvent:
        try:
            meta = json.loads(row["metadata_json"])
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        return AmbientEvent(
            id=int(row["id"]),
            timestamp_utc=str(row["timestamp_utc"]),
            app_name=str(row["app_name"]),
            window_title=str(row["window_title"]),
            event_kind=str(row["event_kind"]),
            summary_text=str(row["summary_text"]),
            metadata=meta,
        )

    def record_event(
        self,
        app_name: str,
        window_title: str,
        event_kind: str,
        summary_text: str = "",
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> int | None:
        """Records a privacy-filtered event, returning row id or None if blocked/deduped."""
        kind = str(event_kind or "").strip().lower()
        if kind not in VALID_EVENT_KINDS:
            raise ValueError(f"Unsupported event_kind '{event_kind}'. Expected one of {sorted(VALID_EVENT_KINDS)}.")

        app_raw = str(app_name or "").strip()[:_MAX_APP_CHARS]
        title_raw = str(window_title or "").strip()[:_MAX_TITLE_CHARS]
        if self.privacy_filter.is_blocked(app_raw, title_raw):
            return None

        app_clean = self.privacy_filter.redact(app_raw)[:_MAX_APP_CHARS]
        title_clean = self.privacy_filter.redact(title_raw)[:_MAX_TITLE_CHARS]
        summary_clean = self.privacy_filter.redact(str(summary_text or "").strip()[:_MAX_SUMMARY_CHARS])[:_MAX_SUMMARY_CHARS]
        meta_clean = self.privacy_filter.scrub_metadata(metadata)
        ts_iso, ts_epoch = _normalize_utc(timestamp_utc)

        with self._lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                if self.dedupe_seconds > 0.0:
                    cur.execute(
                        """
                        SELECT id FROM ambient_events
                        WHERE app_name = ? AND window_title = ? AND event_kind = ? AND summary_text = ?
                          AND ABS(timestamp_epoch - ?) <= ?
                        LIMIT 1
                        """,
                        (app_clean, title_clean, kind, summary_clean, ts_epoch, self.dedupe_seconds),
                    )
                    if cur.fetchone() is not None:
                        return None
                cur.execute(
                    """
                    INSERT INTO ambient_events
                        (timestamp_utc, timestamp_epoch, app_name, window_title, event_kind, summary_text, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ts_iso, ts_epoch, app_clean, title_clean, kind, summary_clean, json.dumps(meta_clean)),
                )
                return int(cur.lastrowid) if cur.lastrowid is not None else None
            finally:
                cur.close()

    def search(
        self,
        query: str,
        limit: int = 10,
        app_filter: str | None = None,
        since_hours: float | None = None,
    ) -> list[AmbientEvent]:
        """Tokenized case-insensitive search newest-first, bounded to 1..100 results."""
        capped_limit = max(1, min(_MAX_SEARCH_LIMIT, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []

        if app_filter and app_filter.strip():
            clauses.append(r"LOWER(app_name) LIKE ? ESCAPE '\'")
            params.append(f"%{_escape_like(app_filter.strip().lower())}%")

        if since_hours is not None:
            sh = float(since_hours)
            if not math.isfinite(sh) or sh < 0.0:
                raise ValueError("since_hours must be a finite non-negative number.")
            cutoff = time.time() - sh * 3600.0
            clauses.append("timestamp_epoch >= ?")
            params.append(cutoff)

        tokens = [tok for tok in str(query or "").strip().lower().split() if tok]
        for tok in tokens[:12]:
            clauses.append(r"LOWER(app_name || ' ' || window_title || ' ' || summary_text) LIKE ? ESCAPE '\'")
            params.append(f"%{_escape_like(tok)}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT id, timestamp_utc, app_name, window_title, event_kind, summary_text, metadata_json "
            f"FROM ambient_events {where_sql} ORDER BY timestamp_epoch DESC, id DESC LIMIT ?"
        )
        params.append(capped_limit)

        with self._lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                rows = cur.execute(sql, params).fetchall()
                return [self._row_to_event(r) for r in rows]
            finally:
                cur.close()

    def recent(self, limit: int = 50, since_hours: float | None = None) -> list[AmbientEvent]:
        """Returns newest-first ambient events bounded to 1..500 results."""
        capped_limit = max(1, min(_MAX_RECENT_LIMIT, int(limit)))
        params: list[Any] = []
        where_sql = ""
        if since_hours is not None:
            sh = float(since_hours)
            if not math.isfinite(sh) or sh < 0.0:
                raise ValueError("since_hours must be a finite non-negative number.")
            cutoff = time.time() - sh * 3600.0
            where_sql = "WHERE timestamp_epoch >= ?"
            params.append(cutoff)
        sql = (
            f"SELECT id, timestamp_utc, app_name, window_title, event_kind, summary_text, metadata_json "
            f"FROM ambient_events {where_sql} ORDER BY timestamp_epoch DESC, id DESC LIMIT ?"
        )
        params.append(capped_limit)

        with self._lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                rows = cur.execute(sql, params).fetchall()
                return [self._row_to_event(r) for r in rows]
            finally:
                cur.close()

    def prune_older_than(self, days: int = 14) -> int:
        """Deletes events older than the specified retention window and returns deleted count."""
        cutoff = time.time() - max(0, int(days)) * 86400.0
        with self._lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                cur.execute("DELETE FROM ambient_events WHERE timestamp_epoch < ?", (cutoff,))
                return max(0, int(cur.rowcount or 0))
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> "AmbientTimelineStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
