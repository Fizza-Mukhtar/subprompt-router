"""Routing policy: every rule in [routing] has a test that shows its effect."""

from __future__ import annotations

from dataclasses import replace

import pytest

from subrouter.config import RoutingPolicy, Settings
from subrouter.plan import Difficulty
from subrouter.registry import ModelRegistry, ModelSpec, Pricing
from subrouter.router import RouteDecision, RouteRequest, Router


@pytest.fixture
def router(settings: Settings) -> Router:
    return Router(settings.registry(), settings.routing)


def request(
    task_type: str = "general",
    difficulty: Difficulty = "low",
    *,
    exact_output: bool = False,
    tokens: int = 1_000,
    budget: float | None = None,
) -> RouteRequest:
    return RouteRequest(
        subtask_id="t1",
        task_type=task_type,
        difficulty=difficulty,
        exact_output=exact_output,
        est_input_tokens=tokens,
        max_output_tokens=4_000,
        budget_remaining_usd=budget,
    )


def chosen(decision: RouteDecision) -> str | None:
    return decision.model.name if decision.model else None


def rejection(decision: RouteDecision, model: str) -> str:
    candidate = next(c for c in decision.candidates if c.model == model)
    return "; ".join(candidate.rejections)


@pytest.mark.parametrize(
    ("difficulty", "expected"),
    [("low", "haiku"), ("medium", "sonnet"), ("high", "opus")],
)
def test_difficulty_sets_the_tier_floor(router: Router, difficulty: Difficulty, expected: str) -> None:
    decision = router.route(request(difficulty=difficulty))
    assert chosen(decision) == expected
    assert f"difficulty={difficulty}" in decision.floor_reasons[0]


def test_cheapest_eligible_model_wins(router: Router) -> None:
    decision = router.route(request(difficulty="medium"))
    assert "cheapest of 2 eligible models (objective=cost)" in decision.reason
    assert "tier 1 < required 2" in rejection(decision, "haiku")


def test_task_type_floor(router: Router) -> None:
    decision = router.route(request("code", "low"))
    assert chosen(decision) == "sonnet"
    assert "task_type=code -> tier 2" in decision.floor_reasons


def test_exact_output_floor(router: Router) -> None:
    decision = router.route(request("general", "low", exact_output=True))
    assert chosen(decision) == "sonnet"
    assert "exact_output -> tier 2" in decision.floor_reasons


def test_specialist_is_preferred_for_its_task_type(router: Router) -> None:
    decision = router.route(request("extraction", "medium", exact_output=True))
    assert chosen(decision) == "extract-ft"
    assert "specialist for extraction" in decision.reason
    assert "[STAND-IN]" in decision.reason
    assert decision.chosen is not None and decision.chosen.effective_tier == 2


def test_specialist_is_not_trusted_with_hard_tasks(router: Router) -> None:
    decision = router.route(request("extraction", "high"))
    assert chosen(decision) == "opus"
    assert "tier 2 (tier 1 + 1 specialist credit) < required 3" in rejection(decision, "extract-ft")


def test_specialist_serves_only_its_task_types(router: Router) -> None:
    decision = router.route(request("writing", "low"))
    assert chosen(decision) == "haiku"
    assert "specialist for extraction, not writing" in rejection(decision, "extract-ft")


def test_context_size_rejects_small_windows(router: Router) -> None:
    # extract-ft declares a 32K window; 90% headroom leaves 28,800 usable tokens.
    decision = router.route(request("extraction", "medium", tokens=40_000))
    assert chosen(decision) == "sonnet"
    assert "context ~40,000 tokens > usable 28,800" in rejection(decision, "extract-ft")


def test_long_prompt_rate_card_is_used_in_estimates(router: Router, registry: ModelRegistry) -> None:
    decision = router.route(request(tokens=150_000))
    haiku = next(c for c in decision.candidates if c.model == "haiku")
    assert haiku.est_cost_usd == pytest.approx(registry.get("haiku").cost_usd(150_000, 1_000))
    assert haiku.est_cost_usd == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)


def test_escalation_climbs_until_nothing_is_left(router: Router) -> None:
    first = router.route(request())
    assert chosen(first) == "haiku"

    second_request = router.escalation_request(first, "output truncated")
    assert second_request is not None
    second = router.route(second_request)
    assert chosen(second) == "sonnet"
    assert any("escalation (haiku failed: output truncated)" in r for r in second.floor_reasons)
    assert "already failed" in rejection(second, "haiku")

    third_request = router.escalation_request(second, "invalid output")
    assert third_request is not None
    third = router.route(third_request)
    assert chosen(third) == "opus"

    last_request = router.escalation_request(third, "refused")
    assert last_request is not None
    last = router.route(last_request)
    assert not last.routed
    assert "no eligible model" in last.reason
    assert not last.blocked_by_budget


def test_escalation_from_specialist_goes_one_model_size_up(router: Router) -> None:
    first = router.route(request("extraction", "medium"))
    assert chosen(first) == "extract-ft"
    nxt = router.escalation_request(first, "invalid output")
    assert nxt is not None and nxt.min_tier == 2  # extract-ft is tier 1 underneath
    second = router.route(nxt)
    assert chosen(second) == "sonnet"
    assert "already failed" in rejection(second, "extract-ft")


def test_escalation_floor_never_goes_down(router: Router) -> None:
    first = router.route(request(difficulty="high"))
    assert chosen(first) == "opus"
    nxt = router.escalation_request(first, "refused")
    assert nxt is not None and nxt.min_tier == 4
    assert not router.route(nxt).routed


def test_budget_blocks_but_never_lowers_the_floor(router: Router) -> None:
    # Enough money for haiku, not for opus: a high-difficulty task must NOT fall back to haiku.
    decision = router.route(request(difficulty="high", budget=0.01))
    assert not decision.routed
    assert decision.blocked_by_budget
    assert "would exceed the remaining budget" in decision.reason
    assert "worst-case cost" in rejection(decision, "opus")


def test_budget_can_exclude_expensive_eligible_models(router: Router) -> None:
    # Medium task: sonnet and opus are both strong enough; only sonnet fits a small budget.
    decision = router.route(request(difficulty="medium", budget=0.05))
    assert chosen(decision) == "sonnet"
    assert "worst-case cost" in rejection(decision, "opus")


def test_decisions_are_deterministic_and_explained(router: Router) -> None:
    a = router.route(request("extraction", "medium", exact_output=True))
    b = router.route(request("extraction", "medium", exact_output=True))
    assert a == b
    text = a.explain()
    assert text.startswith("[t1] task_type=extraction difficulty=medium exact_output=yes")
    assert "required tier 2" in text
    for model in ("haiku", "sonnet", "opus", "extract-ft"):
        assert model in text  # every candidate is listed, chosen or not
    record = a.as_dict()
    assert record["model"] == "extract-ft" and record["stand_in"] is True
    assert len(record["candidates"]) == 4


# -- policy switches, on a small custom registry -------------------------------


def spec(name: str, *, tier: int, latency: int, price: float, specialties: tuple[str, ...] = ()) -> ModelSpec:
    return ModelSpec(
        name=name,
        api_model=name,
        kind="finetuned" if specialties else "base",
        tier=tier,
        latency_rank=latency,
        context_limit=100_000,
        specialties=specialties,
        pricing=Pricing(input_per_mtok=price, output_per_mtok=price),
    )


def test_objective_switches_between_cost_and_latency(settings: Settings) -> None:
    registry = ModelRegistry(
        [spec("cheap-slow", tier=1, latency=3, price=1.0), spec("pricey-fast", tier=1, latency=1, price=5.0)]
    )
    cost_router = Router(registry, settings.routing)
    latency_router = Router(registry, settings.routing.model_copy(update={"objective": "latency"}))
    assert chosen(cost_router.route(request())) == "cheap-slow"
    decision = latency_router.route(request())
    assert chosen(decision) == "pricey-fast"
    assert "objective=latency" in decision.reason


def test_prefer_specialists_switch(settings: Settings) -> None:
    registry = ModelRegistry(
        [
            spec("base", tier=2, latency=1, price=1.0),
            spec("summ-ft", tier=2, latency=1, price=3.0, specialties=("summarization",)),
        ]
    )
    prefer = Router(registry, settings.routing)
    no_prefer = Router(registry, settings.routing.model_copy(update={"prefer_specialists": False}))
    assert chosen(prefer.route(request("summarization", "medium"))) == "summ-ft"
    assert chosen(no_prefer.route(request("summarization", "medium"))) == "base"


def test_new_finetuned_model_is_routed_without_code_changes(settings: Settings) -> None:
    """A config-only finetuned model takes its task type at tiers it can serve."""
    summ = spec("summ-ft", tier=1, latency=1, price=0.05, specialties=("summarization",))
    registry = ModelRegistry([*settings.models, summ])
    router = Router(registry, settings.routing)
    assert chosen(router.route(request("summarization", "medium"))) == "summ-ft"
    assert chosen(router.route(request("writing", "medium"))) == "sonnet"


def test_route_request_from_subtask() -> None:
    from subrouter.plan import Subtask

    subtask = Subtask(
        id="t7",
        title="Sum",
        instruction="Add the numbers.",
        task_type="math",
        difficulty="low",
        exact_output=True,
        needs_user_prompt=False,
    )
    req = RouteRequest.for_subtask(subtask, est_input_tokens=50, max_output_tokens=500)
    assert (req.subtask_id, req.task_type, req.exact_output, req.min_tier) == ("t7", "math", True, 1)
    assert replace(req, min_tier=3).min_tier == 3
