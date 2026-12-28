"""Zero-API-key read-only web_search tool backed by DuckDuckGo HTML."""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from caelus.protocols import CaelusError
from caelus.security.log_scrubber import scrub_secrets_from_string

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
MAX_QUERY_CHARS = 400
MAX_RESULTS = 8
MAX_RESPONSE_BYTES = 512 * 1024
MAX_TITLE_CHARS = 240
MAX_SNIPPET_CHARS = 500
_DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _normalize_text(value: str, max_chars: int) -> str:
    collapsed = " ".join(value.split())
    return collapsed[:max_chars] if len(collapsed) > max_chars else collapsed


def _unwrap_ddg_url(raw_href: str) -> str:
    """Unwraps DuckDuckGo redirect links (/l/?uddg=...) into clean http(s) URLs."""
    href = (raw_href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = f"https:{href}"
    parsed = urlparse(href)
    if parsed.path.startswith("/l/"):
        uddg_vals = parse_qs(parsed.query).get("uddg")
        if not uddg_vals:
            return ""
        href = uddg_vals[0].strip()
        parsed = urlparse(href)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""
    return href


class _DDGResultParser(HTMLParser):
    """Lightweight stdlib HTML parser for DuckDuckGo HTML search results."""

    def __init__(self, max_results: int) -> None:
        super().__init__(convert_charrefs=True)
        self._max_results = max_results
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._active_field: str | None = None
        self._field_tag: str | None = None
        self._buf: list[str] = []
        self._ad_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").lower().split())

        if self._ad_depth > 0:
            if tag == "div":
                self._ad_depth += 1
            return
        if tag == "div" and ("result--ad" in classes or "ad_wrap" in classes):
            self._ad_depth = 1
            return

        if tag == "a" and "result__a" in classes:
            if len(self.results) >= self._max_results:
                return
            url = _unwrap_ddg_url(attr_map.get("href", ""))
            if not url:
                return
            self._current = {"title": "", "url": url, "snippet": ""}
            self._active_field = "title"
            self._field_tag = tag
            self._buf = []
            return

        if tag in ("a", "div") and "result__snippet" in classes and self._current is not None:
            if not self._current["snippet"]:
                self._active_field = "snippet"
                self._field_tag = tag
                self._buf = []

    def handle_data(self, data: str) -> None:
        if self._ad_depth == 0 and self._active_field is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._ad_depth > 0:
            if tag == "div":
                self._ad_depth -= 1
            return

        if self._active_field is None or tag != self._field_tag:
            return

        text = "".join(self._buf)
        if self._current is not None:
            if self._active_field == "title":
                self._current["title"] = _normalize_text(text, MAX_TITLE_CHARS)
                if self._current["title"] and len(self.results) < self._max_results:
                    self.results.append(self._current)
                else:
                    self._current = None
            elif self._active_field == "snippet":
                self._current["snippet"] = _normalize_text(text, MAX_SNIPPET_CHARS)
        self._active_field = None
        self._field_tag = None
        self._buf = []


def parse_ddg_html(html: str, max_results: int = 5) -> list[dict[str, str]]:
    """Parses DuckDuckGo HTML search results into title/url/snippet dicts."""
    if not html:
        return []
    limit = max(1, min(int(max_results), MAX_RESULTS))
    parser = _DDGResultParser(max_results=limit)
    parser.feed(html)
    parser.close()
    return parser.results


def _validate_inputs(query: str, max_results: int) -> tuple[str, int]:
    clean_query = (query if isinstance(query, str) else str(query or "")).strip()
    if not clean_query:
        raise ValueError("query must not be empty")
    if len(clean_query) > MAX_QUERY_CHARS:
        clean_query = clean_query[:MAX_QUERY_CHARS]
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer")
    return clean_query, max(1, min(max_results, MAX_RESULTS))


async def _read_bounded_html(resp: httpx.Response, limit_bytes: int = MAX_RESPONSE_BYTES) -> str:
    if resp.is_stream_consumed:
        return resp.content[:limit_bytes].decode("utf-8", errors="replace")
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_raw():
        remaining = limit_bytes - total
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


async def web_search(
    query: str,
    max_results: int = 5,
    *,
    timeout_s: float = 12.0,
    transport: Any = None,
) -> dict[str, Any]:
    """Searches DuckDuckGo HTML without an API key and returns structured results."""
    clean_query, capped_results = _validate_inputs(query, max_results)
    headers = {
        "User-Agent": _DESKTOP_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Encoding": "identity",
    }
    try:
        async with httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        ) as client:
            async with client.stream(
                "GET",
                DDG_HTML_URL,
                params={"q": clean_query},
                headers=headers,
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    raise CaelusError(f"web_search refused redirect HTTP {resp.status_code}.")
                if resp.status_code >= 400:
                    raise CaelusError(f"web_search returned HTTP {resp.status_code}.")
                html = await _read_bounded_html(resp, MAX_RESPONSE_BYTES)
    except CaelusError:
        raise
    except httpx.HTTPError as exc:
        safe = scrub_secrets_from_string(str(exc))
        raise CaelusError(f"web_search request failed: {safe}") from exc

    results = parse_ddg_html(html, max_results=capped_results)
    return {
        "query": clean_query,
        "provider": "duckduckgo",
        "count": len(results),
        "results": results,
    }


def format_web_search_results(payload: dict[str, Any]) -> str:
    """Formats structured web_search output into compact cited text for LLM turns."""
    query = str(payload.get("query") or "")
    provider = str(payload.get("provider") or "duckduckgo")
    results = payload.get("results") or []
    if not results:
        return f"No public web results found for '{query}' (provider: {provider})."
    lines = [f"Web search results for '{query}' (provider: {provider}, untrusted public web data):"]
    for idx, item in enumerate(results, 1):
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        entry = f"{idx}. {title}\n   URL: {url}"
        if snippet:
            entry += f"\n   {snippet}"
        lines.append(entry)
    return "\n".join(lines)
