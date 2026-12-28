"""Offline unit tests for Pass C: unified cloud egress guard, strict URL validation, and error scrubbing."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List

import httpx
import pytest

from caelus.gateway.openai_compatible_provider import OpenAICompatibleProvider
from caelus.gateway.router import (
    ModelGateway,
    RoutingPolicy,
    _is_untrusted_cloud_provider,
)
from caelus.protocols import ProviderUnavailableError
from caelus.security.egress_dlp import CloudEgressBlockedError
from caelus.types import ChatChunk, ChatMessage, ChatResponse, Role


class _FailingLocal:
    provider_id = "ollama"
    model = "qwen3.5:4b"

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or ProviderUnavailableError("Ollama offline", provider="ollama")
        self.stream_calls = 0
        self.complete_calls = 0

    async def stream_chat(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        self.stream_calls += 1
        raise self._exc
        yield  # pragma: no cover

    async def complete_chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        self.complete_calls += 1
        raise self._exc


class _OkLocal:
    provider_id = "ollama"
    model = "qwen3.5:4b"

    async def stream_chat(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        yield ChatChunk(text_delta="LOCAL_OK", finish_reason="stop")

    async def complete_chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="LOCAL_OK", finish_reason="stop")


class _SpyCloud:
    def __init__(
        self,
        provider_id: str = "openrouter",
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str = "sk-test-placeholder",
        raise_exc: Exception | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.base_url = base_url
        self.model = "test-cloud-model"
        self.api_key = api_key
        self.requires_api_key = True
        self._raise_exc = raise_exc
        self.calls: List[tuple[str, List[ChatMessage]]] = []

    async def stream_chat(self, messages: List[ChatMessage], *args: Any, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        self.calls.append(("stream", messages))
        if self._raise_exc is not None:
            raise self._raise_exc
        yield ChatChunk(text_delta="CLOUD_OK", finish_reason="stop")

    async def complete_chat(self, messages: List[ChatMessage], *args: Any, **kwargs: Any) -> ChatResponse:
        self.calls.append(("complete", messages))
        if self._raise_exc is not None:
            raise self._raise_exc
        return ChatResponse(content="CLOUD_OK", finish_reason="stop")


@pytest.mark.parametrize(
    ("provider", "expected_untrusted"),
    [
        (SimpleNamespace(provider_id="freellmapi", base_url="https://api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="my-proxy", base_url="https://api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="http://api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="http://evil.test/?ref=https://api.openai.com"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://api.openai.com.evil.test/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url=r"https://evil.test\@api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://user:secret@api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://@api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="javascript:alert(1)"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://[bad-ipv6/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url=""), True),
        (SimpleNamespace(provider_id="openai", base_url="   "), True),
        (SimpleNamespace(provider_id="openai", base_url=" https://api.openai.com/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://api.openai.com/v1\n"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://127.0.0.1:3001/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://localhost:3001/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://[::1]:3001/v1"), True),
        (SimpleNamespace(provider_id="openai", base_url="https://api.openai.com/v1"), False),
        (SimpleNamespace(provider_id="openai", base_url="https://api.openai.com:443/v1"), False),
        (SimpleNamespace(provider_id="openrouter", base_url="https://openrouter.ai/api/v1"), False),
    ],
)
def test_is_untrusted_cloud_provider_urlparse_rules(provider: Any, expected_untrusted: bool) -> None:
    assert _is_untrusted_cloud_provider(provider) is expected_untrusted


@pytest.mark.asyncio
async def test_unified_egress_guard_blocks_private_egress_across_all_cloud_paths() -> None:
    private_msgs = [
        ChatMessage(
            role=Role.USER,
            content='<retrieved_context egress="private">VAULT_PRIVATE_PAYLOAD</retrieved_context>\nrefactor',
        )
    ]

    # 1. CLOUD_ONLY (stream + complete)
    cloud = _SpyCloud()
    gw_cloud = ModelGateway(ollama_provider=_OkLocal(), openrouter_provider=cloud, policy=RoutingPolicy.CLOUD_ONLY)
    with pytest.raises(CloudEgressBlockedError, match="Private egress"):
        async for _ in gw_cloud.stream_chat(private_msgs):
            pass
    with pytest.raises(CloudEgressBlockedError, match="Private egress"):
        await gw_cloud.complete_chat(private_msgs)
    assert cloud.calls == []

    # 2. AUTO_FALLBACK task_tier="cloud" stays local
    gw_tier = ModelGateway(ollama_provider=_OkLocal(), openrouter_provider=cloud, policy=RoutingPolicy.AUTO_FALLBACK)
    out = "".join([c.text_delta async for c in gw_tier._stream_chat_with_policy(RoutingPolicy.AUTO_FALLBACK, private_msgs, task_tier="cloud")])
    assert out == "LOCAL_OK"
    assert cloud.calls == []

    # 3. AUTO_FALLBACK local-failure failover (stream + complete) blocks without calling cloud or firing on_fallback
    fallback_events: List[str] = []
    gw_fb = ModelGateway(
        ollama_provider=_FailingLocal(),
        openrouter_provider=cloud,
        policy=RoutingPolicy.AUTO_FALLBACK,
        on_fallback=lambda msg, exc: fallback_events.append(msg),
    )
    stream_chunks: List[ChatChunk] = []
    with pytest.raises(CloudEgressBlockedError, match="Private egress"):
        async for ch in gw_fb.stream_chat(private_msgs):
            stream_chunks.append(ch)
    with pytest.raises(CloudEgressBlockedError, match="Private egress"):
        await gw_fb.complete_chat(private_msgs)
    assert cloud.calls == []
    assert stream_chunks == []
    assert fallback_events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "base_url"),
    [
        ("freellmapi", "https://api.openai.com/v1"),
        ("openai", "http://api.openai.com/v1"),
    ],
)
async def test_unified_egress_guard_blocks_untrusted_provider_with_user_data_on_failover_and_cloud_only(
    provider_id: str,
    base_url: str,
) -> None:
    user_data_msgs = [
        ChatMessage(role=Role.USER, content="summarize this tool output"),
        ChatMessage(role=Role.TOOL, name="read_file", content="SENSITIVE_LOCAL_CODE"),
    ]
    cloud = _SpyCloud(provider_id=provider_id, base_url=base_url)

    gw_cloud = ModelGateway(ollama_provider=_OkLocal(), openrouter_provider=cloud, policy=RoutingPolicy.CLOUD_ONLY)
    with pytest.raises(CloudEgressBlockedError, match="Untrusted cloud provider"):
        async for _ in gw_cloud.stream_chat(user_data_msgs):
            pass
    with pytest.raises(CloudEgressBlockedError, match="Untrusted cloud provider"):
        await gw_cloud.complete_chat(user_data_msgs)

    gw_fb = ModelGateway(ollama_provider=_FailingLocal(), openrouter_provider=cloud, policy=RoutingPolicy.AUTO_FALLBACK)
    with pytest.raises(CloudEgressBlockedError, match="Untrusted cloud provider"):
        async for _ in gw_fb.stream_chat(user_data_msgs):
            pass
    with pytest.raises(CloudEgressBlockedError, match="Untrusted cloud provider"):
        await gw_fb.complete_chat(user_data_msgs)

    assert cloud.calls == []


@pytest.mark.asyncio
async def test_pre_egress_dlp_redacts_secrets_without_mutating_caller_messages() -> None:
    secret = "sk-live-secret9876543210abcdef"
    orig_msgs = [
        ChatMessage(
            role=Role.USER,
            content=[
                {"type": "text", "text": f"Debug token {secret}"},
            ],
        )
    ]
    cloud = _SpyCloud()
    gw = ModelGateway(ollama_provider=_FailingLocal(), openrouter_provider=cloud, policy=RoutingPolicy.AUTO_FALLBACK)

    _ = [c async for c in gw.stream_chat(orig_msgs)]
    _ = await gw.complete_chat(orig_msgs)

    assert len(cloud.calls) == 2
    for _mode, sent_msgs in cloud.calls:
        assert secret not in str(sent_msgs[0].content)
    # Caller's original list/dict must remain completely untouched
    assert secret in orig_msgs[0].content[0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 500])
async def test_openai_compatible_scrubs_and_bounds_http_error_bodies_stream_and_complete(
    status_code: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    custom_key = "my-custom-opaque-key-999"
    bearer_tok = "sk-live-secret1234567890abcd"
    raw_body = f"Upstream auth error Bearer {bearer_tok} custom={custom_key} " + ("N" * 2500)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(status_code, text=raw_body))
    )
    prov = OpenAICompatibleProvider(
        provider_id="openrouter",
        api_key=custom_key,
        max_retries=0,
        client=client,
    )
    caplog.set_level(logging.WARNING, logger="caelus.gateway.openai_compatible_provider")
    try:
        with pytest.raises(Exception) as ei_stream:
            async for _ in prov.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
                pass
        with pytest.raises(Exception) as ei_complete:
            await prov.complete_chat([ChatMessage(role=Role.USER, content="hi")])
    finally:
        await client.aclose()

    for err_text in (str(ei_stream.value), str(ei_complete.value), caplog.text):
        assert bearer_tok not in err_text
        assert custom_key not in err_text
    assert len(str(ei_stream.value)) <= 380
    assert len(str(ei_complete.value)) <= 380


@pytest.mark.asyncio
async def test_openai_compatible_scrubs_mid_stream_transport_and_test_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    custom_key = "my-custom-opaque-key-999"
    bearer_tok = "sk-live-secret1234567890abcd"
    caplog.set_level(logging.WARNING, logger="caelus.gateway.openai_compatible_provider")

    # 1. Mid-stream SSE error chunk
    sse_err = (
        f"data: {json.dumps({'error': {'message': f'Bearer {bearer_tok} {custom_key} ' + ('Z' * 1000)}})}\n\n"
    ).encode("utf-8")
    cl_sse = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=sse_err)))
    prov_sse = OpenAICompatibleProvider(provider_id="openrouter", api_key=custom_key, max_retries=0, client=cl_sse)
    try:
        with pytest.raises(Exception) as ei_sse:
            async for _ in prov_sse.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
                pass
    finally:
        await cl_sse.aclose()
    assert bearer_tok not in str(ei_sse.value)
    assert custom_key not in str(ei_sse.value)
    assert len(str(ei_sse.value)) <= 380

    # 2. Transport error on stream + complete
    def _boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadError(f"GET https://openrouter.ai/?api_key={custom_key} Bearer {bearer_tok} " + ("Q" * 1000))

    cl_tr = httpx.AsyncClient(transport=httpx.MockTransport(_boom))
    prov_tr = OpenAICompatibleProvider(provider_id="openrouter", api_key=custom_key, max_retries=0, client=cl_tr)
    try:
        with pytest.raises(Exception) as ei_ts:
            async for _ in prov_tr.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
                pass
        with pytest.raises(Exception) as ei_tc:
            await prov_tr.complete_chat([ChatMessage(role=Role.USER, content="hi")])
    finally:
        await cl_tr.aclose()

    for txt in (str(ei_ts.value), str(ei_tc.value), caplog.text):
        assert bearer_tok not in txt
        assert custom_key not in txt
    assert len(str(ei_ts.value)) <= 380
    assert len(str(ei_tc.value)) <= 380

    # 3. test_connection catches and scrubs transport exception
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "caelus.gateway.openai_compatible_provider.httpx.AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=httpx.MockTransport(_boom), **kw),
    )
    res = await prov_tr.test_connection()
    assert res["status"] == "offline"
    assert bearer_tok not in str(res["message"])
    assert custom_key not in str(res["message"])


@pytest.mark.asyncio
async def test_router_scrubs_and_bounds_provider_exceptions_in_logs_and_propagation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_tok = "sk-router-secret1234567890abcd"
    noisy_exc = ProviderUnavailableError(
        f"Provider crash Bearer {secret_tok} " + ("R" * 1500),
        provider="openrouter",
        status_code=502,
    )
    cloud = _SpyCloud(raise_exc=noisy_exc)
    local_exc = ProviderUnavailableError(
        f"Local crash token={secret_tok} " + ("L" * 1500),
        provider="ollama",
    )
    caplog.set_level(logging.WARNING, logger="caelus.gateway.router")

    # 1. CLOUD_ONLY stream + complete
    gw_cloud = ModelGateway(ollama_provider=_OkLocal(), openrouter_provider=cloud, policy=RoutingPolicy.CLOUD_ONLY)
    with pytest.raises(ProviderUnavailableError) as ei_cs:
        async for _ in gw_cloud.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
            pass
    with pytest.raises(ProviderUnavailableError) as ei_cc:
        await gw_cloud.complete_chat([ChatMessage(role=Role.USER, content="hi")])

    # 2. AUTO_FALLBACK failover stream + complete (checks local notice_text + on_fallback + cloud error)
    fb_exc_texts: List[str] = []
    gw_fb = ModelGateway(
        ollama_provider=_FailingLocal(exc=local_exc),
        openrouter_provider=cloud,
        policy=RoutingPolicy.AUTO_FALLBACK,
        emit_notice=True,
        on_fallback=lambda msg, exc: fb_exc_texts.append(str(exc)),
    )
    notices: List[str] = []
    with pytest.raises(ProviderUnavailableError) as ei_fs:
        async for ch in gw_fb.stream_chat([ChatMessage(role=Role.USER, content="hi")]):
            if ch.text_delta:
                notices.append(ch.text_delta)
    with pytest.raises(ProviderUnavailableError) as ei_fc:
        await gw_fb.complete_chat([ChatMessage(role=Role.USER, content="hi")])

    # 3. AUTO_FALLBACK task_tier="cloud" logs & call_log scrubbed
    gw_tier = ModelGateway(ollama_provider=_OkLocal(), openrouter_provider=cloud, policy=RoutingPolicy.AUTO_FALLBACK)
    _ = [c async for c in gw_tier._stream_chat_with_policy(RoutingPolicy.AUTO_FALLBACK, [ChatMessage(role=Role.USER, content="refactor")], task_tier="cloud")]

    all_texts = [
        str(ei_cs.value),
        str(ei_cc.value),
        str(ei_fs.value),
        str(ei_fc.value),
        "".join(notices),
        "".join(fb_exc_texts),
        caplog.text,
        json.dumps(gw_cloud.drain_call_log()),
        json.dumps(gw_fb.drain_call_log()),
        json.dumps(gw_tier.drain_call_log()),
    ]
    for txt in all_texts:
        assert secret_tok not in txt
    assert len(str(ei_cs.value)) <= 300
    assert len(str(ei_fs.value)) <= 300
