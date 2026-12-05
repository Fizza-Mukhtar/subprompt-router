"""The model backend interface.

The executor talks to models only through ``ModelBackend.generate``. Real providers,
the fake provider used in tests, and any future backend implement this one method.

Context is passed as structured ``ContextItem`` objects, not as one pre-rendered
string, and each item records which model produced it. A text backend renders the
items into the prompt (the receiving model must prefill them again). A future
cache-transfer backend could instead import the KV cache of the model that produced
an item and skip that prefill. That backend is NOT implemented here; the interface
only keeps the door open.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from subrouter.registry import ModelSpec


class ContextItem(BaseModel):
    """One piece of context handed to a model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1, description="e.g. 'user_prompt' or 'result:t1'")
    text: str
    produced_by: str | None = Field(
        default=None,
        description="Registry name of the model that wrote this text; None if it came from the user.",
    )


class GenerationRequest(BaseModel):
    """Everything a backend needs for one model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelSpec
    system: str = ""
    context: tuple[ContextItem, ...] = ()
    instruction: str = Field(min_length=1)
    max_tokens: int = Field(gt=0)
    output_schema: dict[str, Any] | None = Field(
        default=None, description="JSON schema the reply must follow (structured output)."
    )
    cache_context: bool = Field(
        default=False,
        description="Ask the provider to cache the prompt up to the end of the context (multi-turn chat).",
    )

    def full_text(self) -> str:
        """All text the model will read, for offline token estimates."""
        parts = [self.system, self.model.system_prompt or ""]
        parts.extend(item.text for item in self.context)
        parts.append(self.instruction)
        return "\n".join(p for p in parts if p)


class StopReason(StrEnum):
    """Why the model stopped. Mirrors the provider's stop reasons we care about."""

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"  # output was cut off: truncated
    REFUSAL = "refusal"  # the model declined
    STOP_SEQUENCE = "stop_sequence"
    OTHER = "other"


class Usage(BaseModel):
    """Token usage of one call. ``input_tokens`` is the uncached part of the prompt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)

    @property
    def prompt_tokens(self) -> int:
        """The whole prompt: uncached + read from cache + written to cache."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


def usage_cost(model: ModelSpec, usage: Usage) -> float:
    """USD cost of one call, with cache reads and writes at their own rates."""
    return model.cost_usd(
        usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens
    )


class GenerationResult(BaseModel):
    """What came back from one model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    stop_reason: StopReason
    usage: Usage
    latency_s: float = Field(ge=0)
    model_name: str
    api_model: str


class BackendError(Exception):
    """A call failed before producing a result (network, rate limit, bad request...).

    ``transient`` tells the executor whether retrying the same model can help.
    """

    def __init__(self, message: str, *, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient


class ModelBackend(Protocol):
    """Anything that can run one model call."""

    async def generate(self, request: GenerationRequest) -> GenerationResult: ...
