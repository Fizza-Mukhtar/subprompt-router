"""The real backend's request building, response mapping and error mapping.

No network: the SDK client is replaced by a stub with the same
``messages.create`` shape that returns real SDK ``Message`` objects.
"""

from __future__ import annotations

from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from subrouter.anthropic_backend import (
    API_KEY_ENV,
    AnthropicBackend,
    DispatchBackend,
    credentials_source,
    render_user_content,
)
from subrouter.backend import BackendError, ContextItem, GenerationRequest, StopReason
from subrouter.registry import ModelRegistry
from subrouter.verifier import ANSWER_SCHEMA

REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def message(
    *,
    text: str = '{"answer": "hi"}',
    stop_reason: str | None = "end_turn",
    thinking: bool = True,
    usage: dict[str, Any] | None = None,
) -> Message:
    content: list[dict[str, Any]] = []
    if thinking:
        content.append({"type": "thinking", "thinking": "", "signature": "sig"})
    content.append({"type": "text", "text": text})
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage or {"input_tokens": 100, "output_tokens": 20},
        }
    )


class StubMessages:
    def __init__(self, outcome: Message | Exception) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class StubClient:
    def __init__(self, outcome: Message | Exception) -> None:
        self.messages = StubMessages(outcome)


def request(registry: ModelRegistry, model: str = "extract-ft") -> GenerationRequest:
    return GenerationRequest(
        model=registry.get(model),
        system="SYSTEM",
        context=(
            ContextItem(label="user_prompt", text="the invoice"),
            ContextItem(label="result:t1 (Extract)", text="A=1", produced_by="haiku"),
        ),
        instruction="Do the task.",
        max_tokens=500,
        output_schema=ANSWER_SCHEMA,
    )


async def test_request_is_built_for_the_messages_api(registry: ModelRegistry) -> None:
    client = StubClient(message())
    await AnthropicBackend(client).generate(request(registry))
    params = client.messages.calls[0]
    assert params["model"] == "claude-haiku-5-5"  # the stand-in runs on haiku
    assert params["max_tokens"] == 500
    assert params["system"].startswith("SYSTEM\n\nYou are an extraction specialist")
    assert params["output_config"] == {
        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        "effort": "low",
    }
    assert "temperature" not in params and "thinking" not in params
    content = params["messages"][0]["content"]
    assert params["messages"][0]["role"] == "user"
    assert '<context name="user_prompt" source="user">\nthe invoice\n</context>' in content
    assert '<context name="result:t1 (Extract)" source="model:haiku">' in content
    assert content.endswith("<task>\nDo the task.\n</task>")


def test_cache_breakpoint_goes_on_the_last_context_block(registry: ModelRegistry) -> None:
    req = request(registry).model_copy(update={"cache_context": True})
    blocks = AnthropicBackend.build_params(req)["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["text", "text", "text"]
    assert "cache_control" not in blocks[0]
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}  # end of the shared context
    assert "cache_control" not in blocks[2] and blocks[2]["text"].startswith("<task>")
    assert "cache_control" not in AnthropicBackend.build_params(req)  # no automatic caching


def test_cached_tokens_are_priced_at_their_own_rates(registry: ModelRegistry) -> None:
    from subrouter.backend import Usage, usage_cost

    sonnet = registry.get("sonnet")  # $2 in, $10 out, reads 0.05x, writes 1.25x
    usage = Usage(input_tokens=1_000, output_tokens=100, cache_read_tokens=10_000, cache_write_tokens=2_000)
    expected = (1_000 * 2 + 10_000 * 2 * 0.05 + 2_000 * 2 * 1.25 + 100 * 10) / 1e6
    assert usage_cost(sonnet, usage) == pytest.approx(expected)
    haiku = registry.get("haiku")  # the long rate applies to the whole prompt, cached or not
    big = Usage(input_tokens=1_000, output_tokens=0, cache_read_tokens=150_000)
    assert usage_cost(haiku, big) == pytest.approx((1_000 * 0.50 + 150_000 * 0.50 * 0.1) / 1e6)


def test_no_output_config_without_schema_or_effort(registry: ModelRegistry) -> None:
    spec = registry.get("opus").model_copy(update={"effort": None})
    req = GenerationRequest(model=spec, instruction="x", max_tokens=10)
    params = AnthropicBackend.build_params(req)
    assert "output_config" not in params and "system" not in params
    assert render_user_content(req) == "<task>\nx\n</task>"


async def test_response_is_mapped(registry: ModelRegistry) -> None:
    usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 5}
    client = StubClient(message(usage=usage))
    result = await AnthropicBackend(client).generate(request(registry))
    assert result.text == '{"answer": "hi"}'  # thinking block skipped
    assert result.stop_reason is StopReason.END_TURN
    usage_out = result.usage
    assert (usage_out.input_tokens, usage_out.cache_read_tokens, usage_out.cache_write_tokens) == (100, 30, 5)
    assert (usage_out.prompt_tokens, usage_out.output_tokens) == (135, 20)
    assert result.model_name == "extract-ft" and result.api_model == "claude-haiku-5-5"


@pytest.mark.parametrize(
    ("api_reason", "expected"),
    [
        ("max_tokens", StopReason.MAX_TOKENS),
        ("refusal", StopReason.REFUSAL),
        ("stop_sequence", StopReason.STOP_SEQUENCE),
        ("pause_turn", StopReason.OTHER),
        ("model_context_window_exceeded", StopReason.OTHER),
        (None, StopReason.OTHER),
    ],
)
async def test_stop_reasons(registry: ModelRegistry, api_reason: str | None, expected: StopReason) -> None:
    client = StubClient(message(stop_reason=api_reason))
    result = await AnthropicBackend(client).generate(request(registry))
    assert result.stop_reason is expected


@pytest.mark.parametrize(
    ("error", "transient", "text"),
    [
        (anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=REQ), body=None), True, "429"),
        (anthropic.APIStatusError("overloaded", response=httpx2.Response(529, request=REQ), body=None), True, "HTTP 529"),
        (anthropic.InternalServerError("oops", response=httpx2.Response(500, request=REQ), body=None), True, "HTTP 500"),
        (anthropic.BadRequestError("bad schema", response=httpx2.Response(400, request=REQ), body=None), False, "HTTP 400"),
        (anthropic.AuthenticationError("no key", response=httpx2.Response(401, request=REQ), body=None), False, "HTTP 401"),
        (anthropic.APIConnectionError(request=REQ), True, "connection error"),
        (anthropic.APITimeoutError(request=REQ), True, "connection error"),
    ],
    ids=["429", "529", "500", "400", "401", "connection", "timeout"],
)
async def test_errors_become_backend_errors(
    registry: ModelRegistry, error: Exception, transient: bool, text: str
) -> None:
    backend = AnthropicBackend(StubClient(error))
    with pytest.raises(BackendError, match=text) as info:
        await backend.generate(request(registry))
    assert info.value.transient is transient


async def test_dispatch_by_provider(registry: ModelRegistry) -> None:
    client = StubClient(message())
    dispatch = DispatchBackend({"anthropic": AnthropicBackend(client)})
    assert (await dispatch.generate(request(registry))).text
    other = registry.get("haiku").model_copy(update={"provider": "local-gpu"})
    with pytest.raises(BackendError, match="no backend for provider 'local-gpu'") as info:
        await dispatch.generate(GenerationRequest(model=other, instruction="x", max_tokens=1))
    assert info.value.transient is False
    with pytest.raises(BackendError, match="cannot serve provider"):
        await AnthropicBackend(client).generate(GenerationRequest(model=other, instruction="x", max_tokens=1))


def test_client_ignores_an_inherited_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ANTHROPIC_BASE_URL set by another tool for its own traffic must not be followed."""
    from subrouter.anthropic_backend import BASE_URL_ENV, make_client

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9/claude-code-proxy")
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    monkeypatch.setenv(API_KEY_ENV, "sk-ant-test-not-real")
    client = make_client(timeout_s=5)
    assert str(client.base_url).startswith("https://api.anthropic.com")
    monkeypatch.setenv(BASE_URL_ENV, "https://example.test")
    assert str(make_client(timeout_s=5).base_url).startswith("https://example.test")


def test_credentials_source_never_reveals_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    for name in (API_KEY_ENV, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert credentials_source() is None
    monkeypatch.setenv(API_KEY_ENV, "sk-ant-secret-value")
    source = credentials_source()
    assert source == f"environment variable {API_KEY_ENV}"
    assert "secret" not in source
