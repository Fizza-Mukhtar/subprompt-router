"""Model registry: every model the router is allowed to pick.

Each entry declares what the router needs to know to choose it: capability tier
(size), specialties (task types it was finetuned for), context limit and price.
Entries come from configuration only, so adding a finetuned model never needs a
code change.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelKind = Literal["base", "finetuned", "finetuned_standin"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Pricing(BaseModel):
    """USD per million tokens, with an optional long-prompt rate card.

    Some models (for example claude-haiku-5-5) charge a higher rate for the whole
    request once the prompt is longer than a threshold. When ``long_context_threshold``
    is set, a request whose input exceeds it is billed at the ``long_*`` rates.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    long_context_threshold: int | None = Field(default=None, gt=0)
    long_input_per_mtok: float | None = Field(default=None, ge=0)
    long_output_per_mtok: float | None = Field(default=None, ge=0)
    # Prompt caching: reads and (5-minute) writes as multiples of the input rate,
    # and the shortest prefix the provider will cache for this model.
    cache_read_multiplier: float = Field(default=0.1, ge=0)
    cache_write_multiplier: float = Field(default=1.25, ge=0)
    min_cache_tokens: int = Field(default=512, ge=0)

    @model_validator(mode="after")
    def _long_rates_all_or_nothing(self) -> Pricing:
        long_fields = (
            self.long_context_threshold,
            self.long_input_per_mtok,
            self.long_output_per_mtok,
        )
        if any(v is not None for v in long_fields) and any(v is None for v in long_fields):
            raise ValueError(
                "long_context_threshold, long_input_per_mtok and long_output_per_mtok "
                "must be set together or not at all"
            )
        return self

    def rates(self, prompt_tokens: int) -> tuple[float, float]:
        """(input, output) USD per million tokens for a prompt of this total size."""
        if (
            self.long_context_threshold is not None
            and self.long_input_per_mtok is not None
            and self.long_output_per_mtok is not None
            and prompt_tokens > self.long_context_threshold
        ):
            return self.long_input_per_mtok, self.long_output_per_mtok
        return self.input_per_mtok, self.output_per_mtok

    def cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Cost of one request in USD.

        ``input_tokens`` is the uncached part of the prompt; the rate card is chosen
        by the whole prompt (uncached + cache reads + cache writes).
        """
        prompt = input_tokens + cache_read_tokens + cache_write_tokens
        in_rate, out_rate = self.rates(prompt)
        return (
            input_tokens * in_rate
            + cache_read_tokens * in_rate * self.cache_read_multiplier
            + cache_write_tokens * in_rate * self.cache_write_multiplier
            + output_tokens * out_rate
        ) / 1_000_000


class ModelSpec(BaseModel):
    """One routable model.

    ``name`` is the registry key used in policy rules and traces. ``api_model`` is
    the provider's model id. Two entries may share an ``api_model`` (for example a
    stand-in for a finetuned model that runs on a base model with its own prompt).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    provider: str = "anthropic"
    api_model: str = Field(min_length=1)
    kind: ModelKind = "base"
    tier: int = Field(ge=1, description="Capability rank: 1 = small; higher = stronger.")
    latency_rank: int = Field(ge=1, description="Speed rank set by hand: 1 = fastest.")
    context_limit: int = Field(gt=0, description="Max input tokens we allow for this entry.")
    specialties: tuple[str, ...] = ()
    pricing: Pricing
    effort: Effort | None = None
    system_prompt: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _standins_are_labelled(self) -> ModelSpec:
        if self.kind == "finetuned_standin":
            if not self.note:
                raise ValueError(
                    f"model {self.name!r}: a finetuned_standin must have a 'note' saying "
                    "what it really is, so it is never presented as a finetuned model"
                )
            if not self.specialties:
                raise ValueError(f"model {self.name!r}: a finetuned_standin needs specialties")
        if self.kind == "finetuned" and not self.specialties:
            raise ValueError(f"model {self.name!r}: a finetuned model needs specialties")
        return self

    @property
    def is_standin(self) -> bool:
        return self.kind == "finetuned_standin"

    @property
    def is_specialist(self) -> bool:
        """Finetuned models (and their stand-ins) serve only their specialties."""
        return self.kind != "base"

    @property
    def display_name(self) -> str:
        """Name for traces and reports; stand-ins are always visibly labelled."""
        return f"{self.name} [STAND-IN]" if self.is_standin else self.name

    def cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        return self.pricing.cost_usd(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)


class ModelRegistry:
    """Read-only lookup over the configured models."""

    def __init__(self, models: Iterable[ModelSpec]) -> None:
        self._models: dict[str, ModelSpec] = {}
        for model in models:
            if model.name in self._models:
                raise ValueError(f"duplicate model name in registry: {model.name!r}")
            self._models[model.name] = model

    def get(self, name: str) -> ModelSpec:
        try:
            return self._models[name]
        except KeyError:
            known = ", ".join(sorted(self._models))
            raise KeyError(f"unknown model {name!r}; known models: {known}") from None

    def all(self) -> tuple[ModelSpec, ...]:
        """All models, weakest tier first, then by name (a stable order for routing)."""
        return tuple(sorted(self._models.values(), key=lambda m: (m.tier, m.name)))

    def specialists_for(self, task_type: str) -> tuple[ModelSpec, ...]:
        """Models that declare ``task_type`` as a specialty."""
        return tuple(m for m in self.all() if task_type in m.specialties)

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def __len__(self) -> int:
        return len(self._models)
