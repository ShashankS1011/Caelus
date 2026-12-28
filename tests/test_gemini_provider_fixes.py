"""Offline unit tests for Pass I1A Gemini key hygiene, error diagnostics, schema sanitization, and router overrides."""

from __future__ import annotations

import json
import logging
from typing import List

import httpx
import pytest

from caelus import config as cfg_mod
from caelus.gateway.openai_compatible_provider import OpenAICompatibleProvider
from caelus.gateway.router import ModelGateway, RoutingPolicy
from caelus.protocols import ProviderAuthError, ProviderRateLimitError, ProviderUnavailableError
from caelus.types import ChatMessage, ChatResponse, Role, ToolDefinition


class _MemoryKeyring:
    def __init__(self, initial: dict[tuple[str, str], str] | None = None, fail_read: bool = False) -> None:
        self.store: dict[tuple[str, str], str] = dict(initial or {})
        self.fail_read = fail_read

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        if self.fail_read:
            raise RuntimeError("Credential Manager locked")
        return self.store.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        self.store.pop((service, username), None)


def test_keyring_strip_and_google_api_key_fallback(monkeypatch, caplog):
    kr = _MemoryKeyring()
    monkeypatch.setattr(cfg_mod, "_get_keyring", lambda: kr)
    for var in ("GEMINI_API_KEY", "CAELUS_GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    cfg_mod.set_api_key("gemini", "  AIzaTestKey123  \n")
    assert kr.store[(cfg_mod.SERVICE_NAME, "gemini")] == "AIzaTestKey123"

    with pytest.raises(ValueError, match="empty"):
        cfg_mod.set_api_key("gemini", "   \n\t ")

    # Surrounding whitespace in keyring output must be stripped on read
    kr.store[(cfg_mod.SERVICE_NAME, "gemini")] = "  AIzaPaddedKey\r\n"
    assert cfg_mod.get_api_key("gemini") == "AIzaPaddedKey"

    # Empty keyring falls back to GOOGLE_API_KEY when GEMINI_API_KEY is unset
    kr.store.clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "  AIzaFromGoogleEnv  ")
    assert cfg_mod.get_api_key("gemini") == "AIzaFromGoogleEnv"

    # GEMINI_API_KEY takes precedence over GOOGLE_API_KEY
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFromGeminiEnv")
    assert cfg_mod.get_api_key("gemini") == "AIzaFromGeminiEnv"

    # Keyring exception logs a warning instead of failing silently
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    kr.fail_read = True
    with caplog.at_level(logging.WARNING, logger="caelus.config"):
        assert cfg_mod.get_api_key("gemini") is None
    assert any("keyring" in rec.message.lower() for rec in caplog.records)


def _patch_httpx_async_client(monkeypatch, handler) -> List[httpx.Request]:
    requests: List[httpx.Request] = []
    real_async_client = httpx.AsyncClient

    def _recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(_recording_handler)

    def _factory(*args, **kwargs):
        kwargs.setdefault("transport", transport)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("caelus.gateway.openai_compatible_provider.httpx.AsyncClient", _factory)
    return requests


@pytest.mark.asyncio
async def test_test_connection_gemini_400_invalid_key_short_circuits(monkeypatch):
    google_400 = [
        {
            "error": {
                "code": 400,
                "message": "API key not valid. Please pass a valid API key.",
                "status": "INVALID_ARGUMENT",
            }
        }
    ]
    reqs = _patch_httpx_async_client(
        monkeypatch,
        lambda req: httpx.Response(400, json=google_400),
    )
    prov = OpenAICompatibleProvider(provider_id="gemini", api_key="bad-key")
    res = await prov.test_connection()

    assert len(reqs) == 1
    assert reqs[0].method == "GET"
    assert str(reqs[0].url) == "https://generativelanguage.googleapis.com/v1beta/openai/models"
    assert res["status"] == "offline"
    assert res["message"] == "Invalid API key: API key not valid. Please pass a valid API key. (INVALID_ARGUMENT)"


@pytest.mark.asyncio
async def test_test_connection_gemini_429_quota_short_circuits(monkeypatch):
    body = {"error": {"code": 429, "message": "Quota exceeded for quota metric.", "status": "RESOURCE_EXHAUSTED"}}
    reqs = _patch_httpx_async_client(
        monkeypatch,
        lambda req: httpx.Response(429, json=body),
    )
    prov = OpenAICompatibleProvider(provider_id="gemini", api_key="valid-key")
    res = await prov.test_connection()

    assert len(reqs) == 1
    assert res["status"] == "offline"
    assert res["message"] == "Rate limited / quota exceeded (HTTP 429): Quota exceeded for quota metric. (RESOURCE_EXHAUSTED)"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_test_connection_preserves_401_403_json_error(monkeypatch, status_code):
    body = {"error": {"message": "Permission denied for project.", "status": "PERMISSION_DENIED"}}
    reqs = _patch_httpx_async_client(
        monkeypatch,
        lambda req: httpx.Response(status_code, json=body),
    )
    prov = OpenAICompatibleProvider(provider_id="gemini", api_key="bad-key")
    res = await prov.test_connection()

    assert len(reqs) == 1
    assert res["status"] == "offline"
    assert res["message"] == f"Authentication failed (HTTP {status_code}): Permission denied for project. (PERMISSION_DENIED)"


def test_gemini_tool_schema_sanitization_does_not_mutate_or_affect_openrouter():
    tool_with_props = ToolDefinition(
        name="search_docs",
        description="Search docs",
        parameters={
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": False,
            "required": ["query"],
            "properties": {
                "query": {"type": "string", "description": "Search text"},
                "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
                "nested": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"tag": {"type": "string", "default": "all"}},
                },
                "default": {"type": "string", "description": "Parameter literally named default"},
            },
        },
    )
    empty_tool = ToolDefinition(
        name="get_time",
        description="Return current time",
        parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    )

    gemini = OpenAICompatibleProvider(provider_id="gemini", api_key="k")
    g_payload = gemini._build_payload(
        messages=[ChatMessage(role=Role.USER, content="hi")],
        tools=[tool_with_props, empty_tool],
        temperature=0.5,
        max_tokens=None,
        stream=True,
    )
    g_search = g_payload["tools"][0]["function"]["parameters"]
    assert "$schema" not in g_search
    assert "additionalProperties" not in g_search
    assert g_search["required"] == ["query"]
    assert "default" not in g_search["properties"]["limit"]
    assert g_search["properties"]["limit"]["minimum"] == 1
    assert g_search["properties"]["mode"]["enum"] == ["fast", "deep"]
    assert "additionalProperties" not in g_search["properties"]["nested"]
    assert "default" not in g_search["properties"]["nested"]["properties"]["tag"]
    assert g_search["properties"]["default"]["description"] == "Parameter literally named default"

    g_empty = g_payload["tools"][1]["function"]["parameters"]
    assert g_empty == {"type": "object"}

    # Caller ToolDefinition objects remain untouched
    assert tool_with_props.parameters["additionalProperties"] is False
    assert tool_with_props.parameters["properties"]["limit"]["default"] == 5
    assert empty_tool.parameters["properties"] == {}

    # Non-Gemini provider payload remains unchanged
    or_prov = OpenAICompatibleProvider(provider_id="openrouter", api_key="k")
    or_payload = or_prov._build_payload(
        messages=[ChatMessage(role=Role.USER, content="hi")],
        tools=[tool_with_props, empty_tool],
        temperature=0.5,
        max_tokens=None,
        stream=True,
    )
    assert or_payload["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    assert or_payload["tools"][0]["function"]["parameters"]["properties"]["limit"]["default"] == 5
    assert or_payload["tools"][1]["function"]["parameters"]["properties"] == {}


@pytest.mark.asyncio
async def test_stream_chat_parses_compact_sse_and_scrubs_401_429_errors():
    compact_sse = (
        b'data:{"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        b'data:[DONE]\n\n'
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, content=compact_sse, headers={"content-type": "text/event-stream"})
        )
    )
    prov = OpenAICompatibleProvider(provider_id="gemini", api_key="k", client=client)
    try:
        chunks = [c.text_delta async for c in prov.stream_chat([ChatMessage(role=Role.USER, content="hi")])]
    finally:
        await client.aclose()
    assert "".join(chunks) == "Hello world"

    fake_gemini_key = "AIzaSy" + ("A1b2C3d4E5f" * 3)
    err_401_body = json.dumps(
        [{"error": {"message": f"Invalid key {fake_gemini_key}", "status": "UNAUTHENTICATED"}}]
    ).encode("utf-8")
    client_401 = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, content=err_401_body))
    )
    prov_401 = OpenAICompatibleProvider(provider_id="gemini", api_key="k", max_retries=0, client=client_401)
    try:
        with pytest.raises(ProviderAuthError) as ei:
            async for _ in prov_401.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
                pass
    finally:
        await client_401.aclose()
    assert fake_gemini_key not in str(ei.value)
    assert "[REDACTED_GEMINI_KEY]" in str(ei.value)
    assert "UNAUTHENTICATED" in str(ei.value)

    err_429_body = json.dumps(
        {"error": {"message": "Free tier RPM limit exceeded", "status": "RESOURCE_EXHAUSTED"}}
    ).encode("utf-8")
    client_429 = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, content=err_429_body))
    )
    prov_429 = OpenAICompatibleProvider(provider_id="gemini", api_key="k", max_retries=0, client=client_429)
    try:
        with pytest.raises(ProviderRateLimitError) as ei_429:
            async for _ in prov_429.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
                pass
    finally:
        await client_429.aclose()
    assert "Free tier RPM limit exceeded" in str(ei_429.value)
    assert "RESOURCE_EXHAUSTED" in str(ei_429.value)


class _FakeCloudComplete:
    def __init__(self, provider_id: str, model: str) -> None:
        self.provider_id = provider_id
        self.model = model
        self.calls = 0
        self.closed = False

    async def complete_chat(self, *args, **kwargs) -> ChatResponse:
        self.calls += 1
        return ChatResponse(content=f"{self.provider_id}:{self.model}")

    async def aclose(self) -> None:
        self.closed = True


class _FailingLocalComplete:
    model = "llama3.2:3b"

    async def complete_chat(self, *args, **kwargs) -> ChatResponse:
        raise ProviderUnavailableError("ollama down", provider="ollama")


@pytest.mark.asyncio
async def test_complete_chat_with_policy_honors_cloud_overrides(monkeypatch):
    created: List[_FakeCloudComplete] = []

    def _fake_builder(cfg, provider_id=None, model_override=None, base_url_override=None):
        p = _FakeCloudComplete(provider_id or "openrouter", model_override or "default")
        created.append(p)
        return p

    monkeypatch.setattr("caelus.gateway.router.build_cloud_provider_from_config", _fake_builder)

    default_cloud = _FakeCloudComplete("openrouter", "google/gemini-2.5-flash")
    gw = ModelGateway(
        ollama_provider=_FailingLocalComplete(),
        openrouter_provider=default_cloud,
        policy=RoutingPolicy.CLOUD_ONLY,
    )

    resp = await gw._complete_chat_with_policy(
        RoutingPolicy.CLOUD_ONLY,
        [ChatMessage(role=Role.USER, content="ping")],
        cloud_provider_override="gemini",
        fallback_model_override="gemini-2.5-pro",
    )
    assert resp.content == "gemini:gemini-2.5-pro"
    assert default_cloud.calls == 0
    assert len(created) == 1 and created[0].closed is True

    # Also applies on AUTO_FALLBACK failover path
    fb_resp = await gw._complete_chat_with_policy(
        RoutingPolicy.AUTO_FALLBACK,
        [ChatMessage(role=Role.USER, content="ping")],
        cloud_provider_override="gemini",
        fallback_model_override="gemini-2.5-flash",
    )
    assert fb_resp.content == "gemini:gemini-2.5-flash"
    assert len(created) == 2 and created[1].closed is True
