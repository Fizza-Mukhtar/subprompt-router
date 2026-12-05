"""Registry lookups and cost math."""

from __future__ import annotations

import pytest

from subrouter.registry import ModelRegistry, ModelSpec, Pricing
from subrouter.tokens import estimate_tokens


def test_cost_flat_rate(registry: ModelRegistry) -> None:
    sonnet = registry.get("sonnet")  # $2 in / $10 out per million tokens
    assert sonnet.cost_usd(1_000_000, 0) == pytest.approx(2.0)
    assert sonnet.cost_usd(1_000, 500) == pytest.approx(0.002 + 0.005)


def test_cost_long_prompt_rate_card(registry: ModelRegistry) -> None:
    """Haiku 5.5 bills the whole request at the long rate above 100K prompt tokens."""
    haiku = registry.get("haiku")
    at_threshold = haiku.cost_usd(100_000, 1_000)
    over_threshold = haiku.cost_usd(100_001, 1_000)
    assert at_threshold == pytest.approx(100_000 * 0.10 / 1e6 + 1_000 * 0.50 / 1e6)
    assert over_threshold == pytest.approx(100_001 * 0.50 / 1e6 + 1_000 * 2.50 / 1e6)
    assert over_threshold > 4 * at_threshold


def test_registry_order_and_lookup(registry: ModelRegistry) -> None:
    tiers = [m.tier for m in registry.all()]
    assert tiers == sorted(tiers)
    assert "opus" in registry
    assert "gpt" not in registry
    with pytest.raises(KeyError, match="unknown model 'gpt'"):
        registry.get("gpt")


def test_registry_rejects_duplicates() -> None:
    spec = ModelSpec(
        name="a",
        api_model="x",
        tier=1,
        latency_rank=1,
        context_limit=10,
        pricing=Pricing(input_per_mtok=1, output_per_mtok=1),
    )
    with pytest.raises(ValueError, match="duplicate"):
        ModelRegistry([spec, spec])


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 4000) == 1000
