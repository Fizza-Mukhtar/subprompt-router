"""The router: picks a model for one subtask using the policy in configuration.

This is plain, deterministic code. No LLM call is involved in choosing a model:
the planner only *labels* each subtask (task type, difficulty, exact output), and
the router turns those labels into a choice using the [routing] rules. That makes
every decision cheap, repeatable, testable and explainable.

For each request the router:
  1. computes the required tier: the highest floor among the rules that apply
     (difficulty, task type, exact output, escalation);
  2. checks every registered model and records why it is or is not eligible
     (too weak, context too small, specialist for another task type, already
     failed on this subtask, would exceed the remaining budget);
  3. picks an eligible specialist for the task type if the policy prefers
     specialists, otherwise the best eligible model by the policy objective.

Escalation after a failure is the same procedure with the floor raised above the
model that failed. The budget can block a call but never lowers the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from subrouter.config import RoutingPolicy
from subrouter.plan import Difficulty, Subtask
from subrouter.registry import ModelRegistry, ModelSpec

BUDGET_REJECTION_PREFIX = "worst-case cost"


@dataclass(frozen=True)
class RouteRequest:
    """The features of one subtask call that routing depends on."""

    subtask_id: str
    task_type: str
    difficulty: Difficulty
    exact_output: bool
    est_input_tokens: int
    max_output_tokens: int
    min_tier: int = 1  # raised by escalation
    exclude: frozenset[str] = field(default_factory=frozenset)  # models that failed this subtask
    budget_remaining_usd: float | None = None
    escalation_reason: str | None = None

    @classmethod
    def for_subtask(
        cls,
        subtask: Subtask,
        *,
        est_input_tokens: int,
        max_output_tokens: int,
        budget_remaining_usd: float | None = None,
    ) -> RouteRequest:
        return cls(
            subtask_id=subtask.id,
            task_type=subtask.task_type,
            difficulty=subtask.difficulty,
            exact_output=subtask.exact_output,
            est_input_tokens=est_input_tokens,
            max_output_tokens=max_output_tokens,
            budget_remaining_usd=budget_remaining_usd,
        )


@dataclass(frozen=True)
class Candidate:
    """How one registered model fared for one request."""

    model: str
    display_name: str
    effective_tier: int
    latency_rank: int
    est_cost_usd: float  # with the policy's expected output size
    worst_case_cost_usd: float  # with max_output_tokens
    rejections: tuple[str, ...]  # empty means eligible

    @property
    def eligible(self) -> bool:
        return not self.rejections

    @property
    def over_budget_only(self) -> bool:
        return len(self.rejections) == 1 and self.rejections[0].startswith(BUDGET_REJECTION_PREFIX)


@dataclass(frozen=True)
class RouteDecision:
    request: RouteRequest
    model: ModelSpec | None  # None: no eligible model
    required_tier: int
    floor_reasons: tuple[str, ...]
    reason: str
    candidates: tuple[Candidate, ...]

    @property
    def routed(self) -> bool:
        return self.model is not None

    @property
    def chosen(self) -> Candidate | None:
        if self.model is None:
            return None
        return next(c for c in self.candidates if c.model == self.model.name)

    @property
    def blocked_by_budget(self) -> bool:
        """No model was eligible, and at least one would have been if not for the budget."""
        return not self.routed and any(c.over_budget_only for c in self.candidates)

    def explain(self) -> str:
        """Multi-line, human-readable account of the decision."""
        r = self.request
        lines = [
            f"[{r.subtask_id}] task_type={r.task_type} difficulty={r.difficulty} "
            f"exact_output={'yes' if r.exact_output else 'no'} ~{r.est_input_tokens:,} input tokens",
            f"  required tier {self.required_tier}  <- " + "; ".join(self.floor_reasons),
            f"  decision: {self.reason}",
        ]
        width = max(len(c.display_name) for c in self.candidates)
        for c in self.candidates:
            mark = "*" if self.model is not None and c.model == self.model.name else (
                "+" if c.eligible else "-"
            )
            status = "eligible" if c.eligible else "; ".join(c.rejections)
            lines.append(
                f"    {mark} {c.display_name:<{width}}  tier {c.effective_tier}  "
                f"est ${c.est_cost_usd:.5f}  {status}"
            )
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable form for traces."""
        return {
            "subtask_id": self.request.subtask_id,
            "model": self.model.name if self.model else None,
            "api_model": self.model.api_model if self.model else None,
            "stand_in": self.model.is_standin if self.model else None,
            "required_tier": self.required_tier,
            "floor_reasons": list(self.floor_reasons),
            "reason": self.reason,
            "escalation_reason": self.request.escalation_reason,
            "est_input_tokens": self.request.est_input_tokens,
            "candidates": [
                {
                    "model": c.model,
                    "effective_tier": c.effective_tier,
                    "est_cost_usd": c.est_cost_usd,
                    "eligible": c.eligible,
                    "rejections": list(c.rejections),
                }
                for c in self.candidates
            ],
        }


class Router:
    def __init__(self, registry: ModelRegistry, policy: RoutingPolicy) -> None:
        self._registry = registry
        self._policy = policy

    @property
    def policy(self) -> RoutingPolicy:
        return self._policy

    def route(self, request: RouteRequest) -> RouteDecision:
        required_tier, floor_reasons = self._required_tier(request)
        candidates = tuple(
            self._assess(model, request, required_tier) for model in self._registry.all()
        )
        eligible = [c for c in candidates if c.eligible]
        if not eligible:
            return RouteDecision(
                request=request,
                model=None,
                required_tier=required_tier,
                floor_reasons=floor_reasons,
                reason=self._no_route_reason(candidates),
                candidates=candidates,
            )

        objective = self._policy.objective
        specialists = [c for c in eligible if self._registry.get(c.model).is_specialist]
        if self._policy.prefer_specialists and specialists:
            pick = min(specialists, key=self._rank_key)
            why = f"specialist for {request.task_type} (prefer_specialists=true)"
        else:
            pick = min(eligible, key=self._rank_key)
            why = (
                f"cheapest of {len(eligible)} eligible models (objective=cost)"
                if objective == "cost"
                else f"fastest of {len(eligible)} eligible models (objective=latency)"
            )
        model = self._registry.get(pick.model)
        return RouteDecision(
            request=request,
            model=model,
            required_tier=required_tier,
            floor_reasons=floor_reasons,
            reason=(
                f"{model.display_name}: {why}; meets required tier {required_tier} "
                f"with tier {pick.effective_tier}; est ${pick.est_cost_usd:.5f}"
            ),
            candidates=candidates,
        )

    def escalation_request(self, failed: RouteDecision, why: str) -> RouteRequest | None:
        """The request to route after ``failed.model`` failed: the next model size up.

        The floor becomes the failed model's real tier + 1 and the failed model is
        excluded. A specialist's tier credit only buys it the first attempt; once it
        has failed, escalation follows plain model size (extract-ft -> sonnet, not
        straight to opus). Returns None if the failed decision had no model.
        """
        if failed.model is None:
            return None
        chosen = failed.model
        return replace(
            failed.request,
            min_tier=max(failed.request.min_tier, chosen.tier + 1),
            exclude=failed.request.exclude | {chosen.name},
            escalation_reason=f"{chosen.name} failed: {why}",
        )

    # -- internals -----------------------------------------------------------

    def _required_tier(self, request: RouteRequest) -> tuple[int, tuple[str, ...]]:
        policy = self._policy
        floors: list[tuple[int, str]] = []
        tier = policy.min_tier_by_difficulty[request.difficulty]
        floors.append((tier, f"difficulty={request.difficulty} -> tier {tier}"))
        if request.task_type in policy.min_tier_by_task_type:
            tier = policy.min_tier_by_task_type[request.task_type]
            floors.append((tier, f"task_type={request.task_type} -> tier {tier}"))
        if request.exact_output:
            tier = policy.exact_output_min_tier
            floors.append((tier, f"exact_output -> tier {tier}"))
        if request.min_tier > 1:
            floors.append(
                (request.min_tier, f"escalation ({request.escalation_reason}) -> tier {request.min_tier}")
            )
        required = max(t for t, _ in floors)
        return required, tuple(reason for _, reason in floors)

    def _assess(self, model: ModelSpec, request: RouteRequest, required_tier: int) -> Candidate:
        policy = self._policy
        rejections: list[str] = []
        serves_task = request.task_type in model.specialties

        if model.name in request.exclude:
            rejections.append("already failed on this subtask")
        if model.is_specialist and not serves_task:
            rejections.append(f"specialist for {', '.join(model.specialties)}, not {request.task_type}")

        credit = policy.specialist_tier_credit if (model.is_specialist and serves_task) else 0
        effective_tier = model.tier + credit
        if effective_tier < required_tier:
            detail = f" (tier {model.tier} + {credit} specialist credit)" if credit else ""
            rejections.append(f"tier {effective_tier}{detail} < required {required_tier}")

        usable = int(model.context_limit * policy.context_headroom)
        if request.est_input_tokens > usable:
            rejections.append(
                f"context ~{request.est_input_tokens:,} tokens > usable {usable:,} "
                f"({policy.context_headroom:.0%} of {model.context_limit:,})"
            )

        expected_output = min(policy.expected_output_tokens, request.max_output_tokens)
        est_cost = model.cost_usd(request.est_input_tokens, expected_output)
        worst_case = model.cost_usd(request.est_input_tokens, request.max_output_tokens)
        budget = request.budget_remaining_usd
        if budget is not None and worst_case > budget:
            rejections.append(
                f"{BUDGET_REJECTION_PREFIX} ${worst_case:.4f} > remaining budget ${budget:.4f}"
            )

        return Candidate(
            model=model.name,
            display_name=model.display_name,
            effective_tier=effective_tier,
            latency_rank=model.latency_rank,
            est_cost_usd=est_cost,
            worst_case_cost_usd=worst_case,
            rejections=tuple(rejections),
        )

    def _rank_key(self, c: Candidate) -> tuple[float, float, int, str]:
        if self._policy.objective == "latency":
            return (c.latency_rank, c.est_cost_usd, c.effective_tier, c.model)
        return (c.est_cost_usd, c.latency_rank, c.effective_tier, c.model)

    @staticmethod
    def _no_route_reason(candidates: tuple[Candidate, ...]) -> str:
        if any(c.over_budget_only for c in candidates):
            return "no eligible model: every model strong enough would exceed the remaining budget"
        return "no eligible model: " + "; ".join(
            f"{c.model} ({c.rejections[0]})" for c in candidates
        )
