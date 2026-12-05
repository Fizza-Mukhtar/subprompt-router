"""The planner: user prompt -> validated plan (a dependency graph of subtasks).

One structured-output call to the configured planner model. If the output is
invalid (bad JSON, unknown task type, cycle, oversized, truncated, refused, timed
out, provider error) the planner retries with the problems as feedback. After
``max_attempts`` it falls back to a single-subtask plan, so a planner failure
degrades the run instead of ending it. Every attempt is kept for the trace.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from subrouter.backend import (
    BackendError,
    ContextItem,
    GenerationRequest,
    GenerationResult,
    ModelBackend,
    StopReason,
    usage_cost,
)
from subrouter.config import Settings
from subrouter.ledger import RunLedger
from subrouter.registry import ModelSpec
from subrouter.plan import (
    PlanValidationError,
    ValidatedPlan,
    parse_plan,
    plan_json_schema,
    single_task_plan,
    validate_plan,
)

PLANNER_SYSTEM_PROMPT = """\
You plan how a team of AI subagents will answer a user's request. You do not \
answer the request yourself.

Decide first whether to split the request:
- Do NOT split simple requests: a single question, a single short task, or anything \
one capable model can answer well in one go. Return decompose=false and exactly \
one subtask whose instruction is the whole request.
- Split only when the request has clearly separate parts, or steps whose results \
feed later steps (for example: extract facts, then compute with them, then write).

Rules for subtasks:
- At most {max_subtasks} subtasks. Use ids t1, t2, t3, ...
- Keep subtasks coarse: one subtask per distinct kind of work. Each subagent can \
split its own subtask further (for example the same work for several items), so \
do not split repetitive per-item work yourself.
- Each instruction must be self-contained. A subagent sees only its own \
instruction, the outputs of the subtasks it depends on, and the original user \
prompt only if needs_user_prompt is true.
- Set needs_user_prompt=true only if the subagent needs material from the user's \
prompt that you did not copy into the instruction (for example a long document).
- depends_on lists the ids whose outputs this subtask needs. No cycles. Subtasks \
without dependencies between them will run in parallel.
- task_type is one of: {task_types}.
- difficulty: low = lookup, copying or a simple transform; medium = standard \
multi-step work; high = hard reasoning, tricky code, or high stakes.
- exact_output=true if the result must contain exact strings, numbers, quotes or \
code that must be precisely right.
- Do not add a final "combine the results" subtask; that happens automatically.
"""

PLANNER_INSTRUCTION = (
    "Write the plan for the user's request above. Reply with JSON that follows the schema."
)


@dataclass(frozen=True)
class PlannerAttempt:
    """One planner call. ``result`` is None if the call itself failed."""

    number: int
    result: GenerationResult | None
    problems: tuple[str, ...]  # empty when the plan was accepted
    cost_usd: float = 0.0


@dataclass(frozen=True)
class PlanOutcome:
    plan: ValidatedPlan
    attempts: tuple[PlannerAttempt, ...]
    fallback_reason: str | None  # set when the single-task fallback plan was used

    @property
    def used_fallback(self) -> bool:
        return self.fallback_reason is not None


class Planner:
    def __init__(self, backend: ModelBackend, settings: Settings) -> None:
        self._backend = backend
        self._config = settings.planner
        self._model = settings.registry().get(settings.planner.model)
        self._task_types = settings.task_types
        self._schema = plan_json_schema(settings.task_types)
        self._system = PLANNER_SYSTEM_PROMPT.format(
            max_subtasks=settings.planner.max_subtasks,
            task_types=", ".join(settings.task_types),
        )

    def build_request(self, user_prompt: str, feedback: tuple[str, ...] = ()) -> GenerationRequest:
        instruction = PLANNER_INSTRUCTION
        if feedback:
            listed = "\n".join(f"- {p}" for p in feedback)
            instruction += (
                f"\n\nYour previous plan was rejected for these reasons:\n{listed}\n"
                "Return a corrected plan."
            )
        return GenerationRequest(
            model=self._model,
            system=self._system,
            context=(ContextItem(label="user_prompt", text=user_prompt),),
            instruction=instruction,
            max_tokens=self._config.max_tokens,
            output_schema=self._schema,
        )

    @property
    def model(self) -> ModelSpec:
        return self._model

    async def plan(self, user_prompt: str, ledger: RunLedger | None = None) -> PlanOutcome:
        """Plan ``user_prompt``. With a ledger, planner calls count and are charged."""
        attempts: list[PlannerAttempt] = []
        feedback: tuple[str, ...] = ()
        for number in range(1, self._config.max_attempts + 1):
            if ledger is not None and not ledger.start_call():
                attempts.append(
                    PlannerAttempt(number=number, result=None, problems=("run call limit reached",))
                )
                break
            result: GenerationResult | None = None
            cost = 0.0
            try:
                async with asyncio.timeout(self._config.timeout_s):
                    result = await self._backend.generate(self.build_request(user_prompt, feedback))
                cost = usage_cost(self._model, result.usage)
                if ledger is not None:
                    ledger.charge(cost)
                validated = self._check(result)
            except PlanValidationError as exc:
                problems = exc.problems
            except TimeoutError:
                problems = (f"planner call timed out after {self._config.timeout_s}s",)
            except BackendError as exc:
                problems = (f"planner call failed: {exc}",)
            else:
                attempts.append(PlannerAttempt(number=number, result=result, problems=(), cost_usd=cost))
                return PlanOutcome(plan=validated, attempts=tuple(attempts), fallback_reason=None)
            attempts.append(PlannerAttempt(number=number, result=result, problems=problems, cost_usd=cost))
            feedback = problems

        reason = (
            f"planner failed after {len(attempts)} attempt(s); last problems: "
            + "; ".join(attempts[-1].problems)
        )
        fallback = validate_plan(
            single_task_plan(reason),
            task_types=self._task_types,
            max_subtasks=self._config.max_subtasks,
        )
        return PlanOutcome(plan=fallback, attempts=tuple(attempts), fallback_reason=reason)

    def _check(self, result: GenerationResult) -> ValidatedPlan:
        if result.stop_reason is StopReason.MAX_TOKENS:
            raise PlanValidationError(["planner output was truncated (hit max_tokens)"])
        if result.stop_reason is StopReason.REFUSAL:
            raise PlanValidationError(["planner refused to plan this request"])
        plan = parse_plan(result.text)
        return validate_plan(
            plan, task_types=self._task_types, max_subtasks=self._config.max_subtasks
        )
