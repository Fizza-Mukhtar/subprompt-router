"""The fake provider behaves exactly as scripted, so later tests can rely on it."""

from __future__ import annotations

import asyncio

import pytest

from subrouter.backend import (
    BackendError,
    ContextItem,
    GenerationRequest,
    ModelBackend,
    StopReason,
)
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.registry import ModelRegistry


def make_request(registry: ModelRegistry, model: str, instruction: str = "Do it") -> GenerationRequest:
    return GenerationRequest(
        model=registry.get(model),
        instruction=instruction,
        context=(ContextItem(label="user_prompt", text="some context"),),
        max_tokens=100,
    )


def test_fake_backend_satisfies_the_protocol() -> None:
    backend: ModelBackend = FakeBackend(default=FakeReply())
    assert backend is not None


async def test_replies_are_used_in_order_then_last_repeats(registry: ModelRegistry) -> None:
    backend = FakeBackend().on(
        model="haiku",
        replies=[
            FakeReply(text="cut", stop_reason=StopReason.MAX_TOKENS),
            FakeReply(text="full answer"),
        ],
    )
    results = [await backend.generate(make_request(registry, "haiku")) for _ in range(3)]
    assert [r.stop_reason for r in results] == [
        StopReason.MAX_TOKENS,
        StopReason.END_TURN,
        StopReason.END_TURN,
    ]
    assert results[2].text == "full answer"
    assert results[0].model_name == "haiku"
    assert results[0].api_model == "claude-haiku-5-5"


async def test_rules_match_by_model_and_text(registry: ModelRegistry) -> None:
    backend = (
        FakeBackend()
        .on(model="haiku", contains="refuse me", replies=FakeReply(stop_reason=StopReason.REFUSAL))
        .on(model="haiku", replies=FakeReply(text="normal"))
        .on(model="opus", replies=FakeReply(text="big"))
    )
    refused = await backend.generate(make_request(registry, "haiku", "please refuse me"))
    normal = await backend.generate(make_request(registry, "haiku", "hello"))
    big = await backend.generate(make_request(registry, "opus"))
    assert refused.stop_reason is StopReason.REFUSAL
    assert normal.text == "normal"
    assert big.text == "big"
    assert len(backend.calls) == 3
    assert len(backend.calls_to("haiku")) == 2


async def test_unmatched_call_fails_loudly_without_default(registry: ModelRegistry) -> None:
    with pytest.raises(LookupError, match="no rule matched"):
        await FakeBackend().generate(make_request(registry, "sonnet"))


async def test_scripted_errors_are_raised(registry: ModelRegistry) -> None:
    backend = FakeBackend().on(
        model="sonnet", replies=FakeReply(error=BackendError("rate limited", transient=True))
    )
    with pytest.raises(BackendError) as info:
        await backend.generate(make_request(registry, "sonnet"))
    assert info.value.transient is True


async def test_delay_makes_timeouts_testable(registry: ModelRegistry) -> None:
    backend = FakeBackend().on(model="haiku", replies=FakeReply(delay_s=1.0))
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await backend.generate(make_request(registry, "haiku"))


async def test_responder_builds_reply_from_request(registry: ModelRegistry) -> None:
    backend = FakeBackend(default=lambda req: FakeReply(text=req.instruction.upper()))
    result = await backend.generate(make_request(registry, "opus", "shout"))
    assert result.text == "SHOUT"


async def test_usage_is_estimated_unless_scripted(registry: ModelRegistry) -> None:
    backend = (
        FakeBackend()
        .on(model="haiku", replies=FakeReply(text="x" * 40))
        .on(model="opus", replies=FakeReply(input_tokens=1234, output_tokens=56))
    )
    estimated = await backend.generate(make_request(registry, "haiku"))
    scripted = await backend.generate(make_request(registry, "opus"))
    assert estimated.usage.output_tokens == 10
    assert estimated.usage.input_tokens > 0
    assert (scripted.usage.input_tokens, scripted.usage.output_tokens) == (1234, 56)


def test_full_text_includes_standin_system_prompt(registry: ModelRegistry) -> None:
    request = make_request(registry, "extract-ft")
    assert "extraction specialist" in request.full_text()
    assert "some context" in request.full_text()
