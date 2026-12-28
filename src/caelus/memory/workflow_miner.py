"""Deterministic offline workflow miner over local ambient recall events."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from caelus.memory.ambient_timeline import AmbientEvent

_MAX_ALLOWED_STEPS = 8
_MAX_SAMPLE_TIMESTAMPS = 5
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class WorkflowSuggestion:
    """Recurring multi-step desktop workflow discovered from ambient history."""

    pattern_id: str
    title: str
    steps: list[str]
    occurrences: int
    confidence: float
    sample_timestamps: list[str]
    suggested_trigger: str
    suggested_prompt: str


def _parse_epoch(timestamp_utc: str) -> float:
    raw = str(timestamp_utc or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _canonical_step(event: AmbientEvent) -> str:
    app = str(event.app_name or "").strip().lower()
    if app.endswith(".exe"):
        app = app[:-4]
    app = _NON_ALNUM_RE.sub("_", app).strip("_") or "unknown"
    kind = _NON_ALNUM_RE.sub("_", str(event.event_kind or "").strip().lower()).strip("_") or "event"
    return f"{app}:{kind}"


def _humanize_step(step: str) -> str:
    if ":" not in step:
        return step.replace("_", " ")
    app, kind = step.split(":", 1)
    return f"{app.replace('_', ' ')} ({kind.replace('_', ' ')})"


def _is_strict_subsequence(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    if len(short) >= len(long):
        return False
    span = len(short)
    return any(long[idx : idx + span] == short for idx in range(len(long) - span + 1))


class WorkflowMiner:
    """Discovers recurring contiguous multi-step workflows across distinct sessions."""

    @staticmethod
    def discover(
        events: Sequence[AmbientEvent],
        min_occurrences: int = 3,
        min_steps: int = 2,
        max_steps: int = 4,
        session_gap_minutes: float = 15.0,
    ) -> list[WorkflowSuggestion]:
        """Segments events into sessions and mines pruned, ranked multi-step patterns."""
        if not events:
            return []
        min_occ = max(1, int(min_occurrences))
        lo = max(1, min(_MAX_ALLOWED_STEPS, int(min_steps)))
        hi = max(lo, min(_MAX_ALLOWED_STEPS, int(max_steps)))
        gap_seconds = max(1.0, float(session_gap_minutes) * 60.0)

        ordered = sorted(
            ((_parse_epoch(ev.timestamp_utc), ev) for ev in events),
            key=lambda pair: pair[0],
        )

        # Segment chronologically into sessions and collapse consecutive duplicate steps.
        sessions: list[list[tuple[str, str]]] = []
        last_epoch: float | None = None
        for epoch, ev in ordered:
            step = _canonical_step(ev)
            if last_epoch is None or (epoch - last_epoch) > gap_seconds:
                sessions.append([(step, ev.timestamp_utc)])
            elif sessions[-1][-1][0] != step:
                sessions[-1].append((step, ev.timestamp_utc))
            last_epoch = epoch

        # Mine contiguous n-grams, counting distinct sessions per pattern.
        pattern_sessions: dict[tuple[str, ...], set[int]] = {}
        pattern_samples: dict[tuple[str, ...], list[str]] = {}
        for sess_idx, sess in enumerate(sessions):
            steps = [s for s, _ in sess]
            n_steps = len(steps)
            for width in range(lo, min(hi, n_steps) + 1):
                for start in range(n_steps - width + 1):
                    gram = tuple(steps[start : start + width])
                    seen = pattern_sessions.setdefault(gram, set())
                    if sess_idx not in seen:
                        seen.add(sess_idx)
                        samples = pattern_samples.setdefault(gram, [])
                        if len(samples) < _MAX_SAMPLE_TIMESTAMPS:
                            samples.append(sess[start][1])

        survivors = {
            gram: len(sids)
            for gram, sids in pattern_sessions.items()
            if len(sids) >= min_occ
        }
        if not survivors:
            return []

        # Prune shorter sub-patterns strictly contained in a longer pattern with equal count.
        kept: list[tuple[tuple[str, ...], int]] = []
        for gram, count in survivors.items():
            redundant = any(
                other_count == count and _is_strict_subsequence(gram, other)
                for other, other_count in survivors.items()
            )
            if not redundant:
                kept.append((gram, count))

        total_sessions = max(1, len(sessions))
        suggestions: list[WorkflowSuggestion] = []
        for gram, count in kept:
            sig = " -> ".join(gram)
            digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10]
            human_steps = [_humanize_step(s) for s in gram]
            title = " → ".join(human_steps)
            conf_raw = (count / total_sessions) * 0.7 + (min(len(gram), hi) / hi) * 0.3
            confidence = round(max(0.01, min(1.0, conf_raw)), 3)
            suggestions.append(
                WorkflowSuggestion(
                    pattern_id=f"wf-{digest}",
                    title=title,
                    steps=list(gram),
                    occurrences=count,
                    confidence=confidence,
                    sample_timestamps=list(pattern_samples.get(gram, ())),
                    suggested_trigger=f"When {human_steps[0]} occurs",
                    suggested_prompt=f"Automate workflow: {title}",
                )
            )

        suggestions.sort(key=lambda s: (-s.occurrences, -len(s.steps), s.pattern_id))
        return suggestions
