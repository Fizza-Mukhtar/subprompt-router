"""A deterministic, scriptable model provider for tests and offline demos.

No network and no cost. Tests describe how the "model" should behave (answer,
be slow, get truncated, refuse, raise an error) and then check what the harness
did about it.

    backend = FakeBackend()
    backend.on(model="haiku", replies=[FakeReply(stop_reason=StopReason.MAX_TOKENS)])
    backend.on(model="sonnet", replies=FakeReply(text="42"))

Rules are checked in the order they were added; the first matching rule answers.
A rule's replies are used in order and the last one repeats after that. A rule can
also take a function that builds the reply from the request.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from subrouter.backend import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    StopReason,
    Usage,
)
from subrouter.tokens import estimate_tokens


@dataclass(frozen=True)
class FakeReply:
    """One scripted model behaviour."""

    text: str = "fake answer"
    stop_reason: StopReason = StopReason.END_TURN
    delay_s: float = 0.0
    error: BackendError | None = None
    input_tokens: int | None = None  # default: estimated from the request text
    output_tokens: int | None = None  # default: estimated from the reply text
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


Matcher = Callable[[GenerationRequest], bool]
Responder = Callable[[GenerationRequest], FakeReply]


@dataclass
class _Rule:
    matcher: Matcher
    replies: Sequence[FakeReply] | Responder
    used: int = field(default=0)

    def next_reply(self, request: GenerationRequest) -> FakeReply:
        self.used += 1
        if callable(self.replies):
            return self.replies(request)
        index = min(self.used - 1, len(self.replies) - 1)
        return self.replies[index]


class FakeBackend:
    """Implements ``ModelBackend`` with scripted replies."""

    def __init__(self, default: FakeReply | Responder | None = None) -> None:
        self._rules: list[_Rule] = []
        self._default = default
        self.calls: list[GenerationRequest] = []

    def on(
        self,
        *,
        model: str | None = None,
        contains: str | None = None,
        matcher: Matcher | None = None,
        replies: FakeReply | Sequence[FakeReply] | Responder,
    ) -> FakeBackend:
        """Add a rule. All given conditions must hold for the rule to match."""

        def match(request: GenerationRequest) -> bool:
            if model is not None and request.model.name != model:
                return False
            if contains is not None and contains not in request.full_text():
                return False
            return matcher is None or matcher(request)

        if isinstance(replies, FakeReply):
            replies = [replies]
        if not callable(replies) and len(replies) == 0:
            raise ValueError("a rule needs at least one reply")
        self._rules.append(_Rule(matcher=match, replies=replies))
        return self

    def calls_to(self, model_name: str) -> list[GenerationRequest]:
        return [c for c in self.calls if c.model.name == model_name]

    def _pick(self, request: GenerationRequest) -> FakeReply:
        for rule in self._rules:
            if rule.matcher(request):
                return rule.next_reply(request)
        if self._default is None:
            raise LookupError(
                f"FakeBackend: no rule matched a call to {request.model.name!r} "
                f"(instruction starts: {request.instruction[:60]!r})"
            )
        if isinstance(self._default, FakeReply):
            return self._default
        return self._default(request)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls.append(request)
        reply = self._pick(request)
        started = time.perf_counter()
        if reply.delay_s > 0:
            await asyncio.sleep(reply.delay_s)
        if reply.error is not None:
            raise reply.error
        input_tokens = (
            reply.input_tokens
            if reply.input_tokens is not None
            else estimate_tokens(request.full_text())
        )
        output_tokens = (
            reply.output_tokens if reply.output_tokens is not None else estimate_tokens(reply.text)
        )
        return GenerationResult(
            text=reply.text,
            stop_reason=reply.stop_reason,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=reply.cache_read_tokens,
                cache_write_tokens=reply.cache_write_tokens,
            ),
            latency_s=time.perf_counter() - started,
            model_name=request.model.name,
            api_model=request.model.api_model,
        )
