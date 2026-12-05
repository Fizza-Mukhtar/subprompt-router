"""The executor: runs a validated plan's subtasks and drives each to a terminal state.

What it guarantees:
- Independent subtasks run concurrently; a semaphore caps model calls in flight
  (held per call, never while waiting, so nested sub-prompts cannot deadlock it).
- A subtask sees only the context it needs: the outputs of the subtasks it
  depends on, plus the user's prompt only when the plan says it needs it.
- Every model call has a timeout, counts against the run's call limit, and is
  routed with the remaining budget.
- Every subtask and sub-prompt ends in exactly one terminal state: SUCCEEDED,
  FAILED, REFUSED or SKIPPED (with a cause). Unexpected exceptions become FAILED,
  never a hang or a silently missing item.

Sub-prompting (depth limit ``max_depth``, 2 by default):
- A depth-1 subagent (a planner subtask) may answer, or instead return 2 to
  ``max_subprompts`` smaller sub-prompts. Each sub-prompt is routed on its own
  labels, runs concurrently with its siblings through the same retry/escalation
  machinery, and becomes a child run at depth 2.
- The parent is then called again (same model) with the children's results and
  must answer; it cannot delegate twice.
- At the depth limit the sub-prompt option is removed from the output schema and
  the system prompt, and a reply that delegates anyway is rejected.

Failure handling (what happens after a rejected reply):

    failure            same-model retry?            change on retry
    timeout            yes                           -
    provider error     only if transient             -
    truncated          yes, while below the cap      double max_tokens
    invalid output     yes                           tell the model what was wrong
    refused            no                            -

Same-model retries are limited by ``max_retries_per_model``. After that the
subtask escalates: the router picks the next model size up. Two refusals from
different models end the subtask as REFUSED.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from subrouter.backend import BackendError, ContextItem, GenerationRequest, ModelBackend, usage_cost
from subrouter.config import ExecutorConfig
from subrouter.ledger import RunLedger
from subrouter.plan import SubPrompt, Subtask, ValidatedPlan
from subrouter.router import RouteDecision, RouteRequest, Router
from subrouter.tokens import estimate_tokens
from subrouter.verifier import FailureKind, ReplyRules, Verdict, check_reply, reply_schema

SUBAGENT_ROLE = """\
You are a subagent working on one part of a larger task. Do only the task you \
are given. Use the context provided: outputs of earlier subtasks, and the \
user's original request when it is included. If something you need is \
missing, say so in your answer instead of guessing."""

# Used when the subagent may not split (at the depth limit, or after it already did).
SUBAGENT_SYSTEM_PROMPT = SUBAGENT_ROLE + '\nReply with JSON: put your complete answer in the "answer" field.'

# Used below the depth limit. It must not also say "put your complete answer in
# answer": real models followed that line and never split (found in real runs).
SPLITTABLE_SYSTEM_PROMPT = SUBAGENT_ROLE + (
    '\nReply with JSON that has two fields: "subprompts" (a list, possibly empty) '
    'and "answer" (a string, empty if you split).'
)

DELEGATION_GUIDE = """

You may split your task instead of answering it now. Do this only when the task \
contains clearly separate pieces that are better done independently (for \
example the same work for several items, or parts that need different skills). \
To split: leave "answer" empty and list 2-{max_subprompts} sub-prompts in \
"subprompts". Each sub-prompt must be self-contained; set needs_parent_context \
to true only if it must see the context you were given. You will then receive \
their results and write the final answer yourself. Otherwise answer directly \
and leave "subprompts" empty. Do not split simple tasks."""

PREFER_DELEGATION_GUIDE = """

Splitting policy for this run: if your task contains two or more independent \
parts (for example the same work for several items, or parts that need \
different skills), you must split it, even if you could do it all yourself. \
Leave "answer" empty and put one self-contained sub-prompt per part, \
2-{max_subprompts} in total, in "subprompts" (group parts if there are more). \
Each sub-prompt is routed to a model chosen for it and they run in parallel. \
Set needs_parent_context to true only if a sub-prompt must see the context you \
were given. You will then receive their results and write the final answer \
yourself. Answer directly only if the task has no independent parts."""

PREFER_DELEGATION_REMINDER = (
    "\n\nSplitting policy: if this task has two or more independent parts, return "
    'sub-prompts (one per part) and leave "answer" empty.'
)

MAX_REFUSALS = 2


class SubtaskStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REFUSED = "refused"
    SKIPPED = "skipped"


TERMINAL_STATUSES = frozenset(
    {SubtaskStatus.SUCCEEDED, SubtaskStatus.FAILED, SubtaskStatus.REFUSED, SubtaskStatus.SKIPPED}
)


class SkipCause(StrEnum):
    UPSTREAM_FAILED = "upstream_failed"
    BUDGET = "budget"
    CALL_LIMIT = "call_limit"


@dataclass(frozen=True)
class ContextUse:
    """One context item a call received (for the trace)."""

    label: str
    produced_by: str | None
    est_tokens: int


@dataclass(frozen=True)
class Attempt:
    """One model call for one subtask."""

    number: int
    decision: RouteDecision
    max_tokens: int
    outcome: str  # "ok", "delegated", or a FailureKind value
    detail: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    context: tuple[ContextUse, ...] = ()

    @property
    def model(self) -> str:
        assert self.decision.model is not None
        return self.decision.model.name


@dataclass
class SubtaskRun:
    """Everything that happened to one subtask or sub-prompt."""

    subtask: Subtask
    depth: int = 1
    parent: str | None = None  # id of the subtask that created this sub-prompt
    status: SubtaskStatus = SubtaskStatus.PENDING
    detail: str = ""
    skip_cause: SkipCause | None = None
    output: str | None = None
    model: str | None = None  # the model whose answer was accepted
    attempts: list[Attempt] = field(default_factory=list)
    context: tuple[ContextUse, ...] = ()  # context at the start
    unrouted: RouteDecision | None = None  # the last decision, if it found no model
    children: list[SubtaskRun] = field(default_factory=list)  # sub-prompts it created

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def cost_usd(self) -> float:
        """This run's own calls (children are counted on their own runs)."""
        return sum(a.cost_usd for a in self.attempts)

    @property
    def models_tried(self) -> list[str]:
        seen: list[str] = []
        for attempt in self.attempts:
            if attempt.model not in seen:
                seen.append(attempt.model)
        return seen

    @property
    def escalations(self) -> int:
        return max(0, len(self.models_tried) - 1)

    @property
    def retries(self) -> int:
        """Failed attempts that were followed by another attempt on the same model."""
        count = 0
        for before, after in zip(self.attempts, self.attempts[1:], strict=False):
            if before.outcome not in ("ok", "delegated") and before.model == after.model:
                count += 1
        return count

    def walk(self) -> Iterator[SubtaskRun]:
        """This run, then its sub-prompts (depth first)."""
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(frozen=True)
class ExecutionReport:
    runs: tuple[SubtaskRun, ...]  # the planner's subtasks, in plan order

    def all_runs(self) -> tuple[SubtaskRun, ...]:
        """Subtasks and every sub-prompt under them."""
        return tuple(r for top in self.runs for r in top.walk())

    def get(self, subtask_id: str) -> SubtaskRun:
        return next(r for r in self.all_runs() if r.subtask.id == subtask_id)

    @property
    def all_terminal(self) -> bool:
        return all(r.terminal for r in self.all_runs())

    @property
    def not_succeeded(self) -> tuple[SubtaskRun, ...]:
        return tuple(r for r in self.all_runs() if r.status is not SubtaskStatus.SUCCEEDED)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.all_runs())


class Executor:
    def __init__(
        self,
        *,
        backend: ModelBackend,
        router: Router,
        config: ExecutorConfig,
        ledger: RunLedger,
        task_types: Sequence[str],
    ) -> None:
        self._backend = backend
        self._router = router
        self._config = config
        self._ledger = ledger
        self._task_types = tuple(task_types)
        self._calls_in_flight = asyncio.Semaphore(config.max_concurrency)

    async def run(self, plan: ValidatedPlan, user_prompt: str) -> ExecutionReport:
        runs = {s.id: SubtaskRun(subtask=s) for s in plan.subtasks}
        finished = {s.id: asyncio.Event() for s in plan.subtasks}

        async def drive(subtask: Subtask) -> None:
            run = runs[subtask.id]
            try:
                for dep in subtask.depends_on:
                    await finished[dep].wait()
                blocked = [d for d in subtask.depends_on if runs[d].status is not SubtaskStatus.SUCCEEDED]
                if blocked:
                    listed = ", ".join(f"{d} ({runs[d].status.value})" for d in blocked)
                    self._finish(
                        run,
                        SubtaskStatus.SKIPPED,
                        f"depends on subtasks that did not succeed: {listed}",
                        skip_cause=SkipCause.UPSTREAM_FAILED,
                    )
                else:
                    await self._guarded(run, self._context_for(subtask, runs, user_prompt))
            finally:
                if not run.terminal:  # safety net; _guarded already covers execution errors
                    self._finish(run, SubtaskStatus.FAILED, "stopped before reaching a result")
                finished[subtask.id].set()

        await asyncio.gather(*(drive(s) for s in plan.subtasks))
        return ExecutionReport(runs=tuple(runs[s.id] for s in plan.subtasks))

    async def _guarded(self, run: SubtaskRun, context: tuple[ContextItem, ...]) -> None:
        """Run one subtask or sub-prompt; whatever happens, it ends in a terminal state."""
        try:
            await self._execute(run, context)
        except Exception as exc:  # completeness: an unexpected error is a FAILED run
            if not run.terminal:
                self._finish(run, SubtaskStatus.FAILED, f"internal error: {type(exc).__name__}: {exc}")
        finally:
            if not run.terminal:  # e.g. cancelled
                self._finish(run, SubtaskStatus.FAILED, "stopped before reaching a result")
            for child in run.children:  # a child left behind by an error is not silently lost
                for item in child.walk():
                    if not item.terminal:
                        self._finish(item, SubtaskStatus.FAILED, "stopped because its parent stopped")

    # -- context ---------------------------------------------------------------

    @staticmethod
    def _context_for(
        subtask: Subtask, runs: dict[str, SubtaskRun], user_prompt: str
    ) -> tuple[ContextItem, ...]:
        """Only what this subtask needs: its dependencies' outputs (+ the prompt if asked)."""
        items: list[ContextItem] = []
        if subtask.needs_user_prompt:
            items.append(ContextItem(label="user_prompt", text=user_prompt))
        for dep in subtask.depends_on:
            dep_run = runs[dep]
            items.append(
                ContextItem(
                    label=f"result:{dep} ({dep_run.subtask.title})",
                    text=dep_run.output or "",
                    produced_by=dep_run.model,
                )
            )
        return tuple(items)

    @staticmethod
    def _uses(context: tuple[ContextItem, ...]) -> tuple[ContextUse, ...]:
        return tuple(
            ContextUse(label=i.label, produced_by=i.produced_by, est_tokens=estimate_tokens(i.text))
            for i in context
        )

    # -- one subtask -------------------------------------------------------------

    async def _execute(self, run: SubtaskRun, context: tuple[ContextItem, ...]) -> None:
        subtask = run.subtask
        cfg = self._config
        run.context = self._uses(context)
        rules = ReplyRules(
            allow_subprompts=run.depth < cfg.max_depth,
            task_types=self._task_types,
            max_subprompts=cfg.max_subprompts,
        )
        system = SUBAGENT_SYSTEM_PROMPT
        if rules.allow_subprompts:
            guide = PREFER_DELEGATION_GUIDE if cfg.delegation == "prefer" else DELEGATION_GUIDE
            system = SPLITTABLE_SYSTEM_PROMPT + guide.format(max_subprompts=cfg.max_subprompts)
        base_instruction = f"Subtask {subtask.id}: {subtask.title}\n\n{subtask.instruction}"
        instruction = base_instruction
        if rules.allow_subprompts and cfg.delegation == "prefer":
            instruction += PREFER_DELEGATION_REMINDER
        est_input = estimate_tokens("\n".join([system, *(i.text for i in context), instruction]))
        decision = self._router.route(
            RouteRequest.for_subtask(
                subtask,
                est_input_tokens=est_input,
                max_output_tokens=cfg.max_output_tokens,
                budget_remaining_usd=self._ledger.remaining_usd(),
            )
        )
        max_tokens = cfg.max_output_tokens
        feedback = ""
        retries_on_model = 0
        refusals = 0
        last: Verdict | None = None

        while True:
            if decision.model is None:
                self._finish_unroutable(run, decision, last)
                return
            if not self._ledger.start_call():
                if last is None and not run.attempts:
                    self._finish(
                        run,
                        SubtaskStatus.SKIPPED,
                        f"run call limit ({self._ledger.max_calls}) reached before this subtask started",
                        skip_cause=SkipCause.CALL_LIMIT,
                    )
                else:
                    before = self._describe(last) if last else "waiting to answer after its sub-prompts"
                    self._finish(
                        run, SubtaskStatus.FAILED, f"{before}; run call limit reached, no further attempts"
                    )
                return

            verdict = await self._attempt(
                run, decision, system, context, instruction + feedback, max_tokens, rules
            )
            if verdict.delegated:
                children = await self._run_subprompts(run, verdict.subprompts, context)
                context = context + tuple(
                    ContextItem(
                        label=f"subresult:{c.subtask.id} ({c.subtask.title})",
                        text=c.output or "",
                        produced_by=c.model,
                    )
                    for c in children
                    if c.status is SubtaskStatus.SUCCEEDED
                )
                instruction = self._continuation(base_instruction, children)
                rules = replace(rules, allow_subprompts=False)  # no second delegation
                system = SUBAGENT_SYSTEM_PROMPT
                feedback = ""
                retries_on_model = 0
                last = None
                continue
            if verdict.ok:
                assert verdict.answer is not None
                run.output = verdict.answer
                run.model = decision.model.name
                self._finish(run, SubtaskStatus.SUCCEEDED, f"answered by {decision.model.display_name}")
                return

            last = verdict
            if verdict.kind is FailureKind.REFUSED:
                refusals += 1
                if refusals >= MAX_REFUSALS:
                    self._finish(
                        run,
                        SubtaskStatus.REFUSED,
                        f"refused by {refusals} models: {', '.join(run.models_tried)}",
                    )
                    return

            if retries_on_model < cfg.max_retries_per_model and self._retry_can_help(verdict, max_tokens):
                retries_on_model += 1
                if verdict.kind is FailureKind.TRUNCATED:
                    max_tokens = min(cfg.max_output_tokens_cap, max_tokens * 2)
                if verdict.kind is FailureKind.INVALID:
                    feedback = (
                        f"\n\nYour previous reply was rejected: {verdict.detail}. "
                        "Reply again with JSON that follows the schema."
                    )
                continue

            escalation = self._router.escalation_request(decision, self._describe(verdict))
            assert escalation is not None  # decision.model is set here
            decision = self._router.route(
                replace(escalation, budget_remaining_usd=self._ledger.remaining_usd())
            )
            retries_on_model = 0
            feedback = ""

    # -- sub-prompts ---------------------------------------------------------------

    async def _run_subprompts(
        self, parent: SubtaskRun, subprompts: tuple[SubPrompt, ...], parent_context: tuple[ContextItem, ...]
    ) -> list[SubtaskRun]:
        """Run a parent's sub-prompts concurrently, each routed on its own labels."""
        children = [
            SubtaskRun(
                subtask=sp.to_subtask(f"{parent.subtask.id}.{n}"),
                depth=parent.depth + 1,
                parent=parent.subtask.id,
            )
            for n, sp in enumerate(subprompts, start=1)
        ]
        parent.children.extend(children)
        await asyncio.gather(
            *(
                self._guarded(child, parent_context if sp.needs_parent_context else ())
                for child, sp in zip(children, subprompts, strict=True)
            )
        )
        return children

    @staticmethod
    def _continuation(base_instruction: str, children: list[SubtaskRun]) -> str:
        text = (
            f"{base_instruction}\n\nYou split this task into sub-prompts. Their results are in "
            "the context above (labelled subresult:...). Now write your complete answer to the "
            "task. Do not split it again."
        )
        missing = [c for c in children if c.status is not SubtaskStatus.SUCCEEDED]
        if missing:
            listed = "\n".join(
                f"- {c.subtask.id} ({c.subtask.title}): {c.status.value}: {c.detail}" for c in missing
            )
            text += (
                f"\n\nThese sub-prompts did not complete:\n{listed}\n"
                "Do the missing parts yourself if you can; otherwise say clearly what is missing."
            )
        return text

    # -- one call ------------------------------------------------------------------

    def _retry_can_help(self, verdict: Verdict, max_tokens: int) -> bool:
        match verdict.kind:
            case FailureKind.TIMEOUT | FailureKind.INVALID:
                return True
            case FailureKind.PROVIDER_ERROR:
                return verdict.transient
            case FailureKind.TRUNCATED:
                return max_tokens < self._config.max_output_tokens_cap
            case _:
                return False

    async def _attempt(
        self,
        run: SubtaskRun,
        decision: RouteDecision,
        system: str,
        context: tuple[ContextItem, ...],
        instruction: str,
        max_tokens: int,
        rules: ReplyRules,
    ) -> Verdict:
        model = decision.model
        assert model is not None
        request = GenerationRequest(
            model=model,
            system=system,
            context=context,
            instruction=instruction,
            max_tokens=max_tokens,
            output_schema=reply_schema(rules),
        )
        input_tokens = output_tokens = 0
        cost = 0.0
        async with self._calls_in_flight:
            started = time.perf_counter()
            try:
                async with asyncio.timeout(self._config.call_timeout_s):
                    result = await self._backend.generate(request)
            except TimeoutError:
                verdict = Verdict.reject(
                    FailureKind.TIMEOUT, f"no reply within {self._config.call_timeout_s}s"
                )
            except BackendError as exc:
                verdict = Verdict(
                    ok=False, kind=FailureKind.PROVIDER_ERROR, detail=str(exc), transient=exc.transient
                )
            else:
                verdict = check_reply(result, run.subtask, rules)
                input_tokens = result.usage.prompt_tokens
                output_tokens = result.usage.output_tokens
                cost = usage_cost(model, result.usage)
            latency = time.perf_counter() - started

        self._ledger.charge(cost)
        if verdict.delegated:
            ids = ", ".join(f"{run.subtask.id}.{n}" for n in range(1, len(verdict.subprompts) + 1))
            outcome, detail = "delegated", f"created {len(verdict.subprompts)} sub-prompts: {ids}"
        else:
            outcome, detail = ("ok" if verdict.ok else str(verdict.kind)), verdict.detail
        run.attempts.append(
            Attempt(
                number=len(run.attempts) + 1,
                decision=decision,
                max_tokens=max_tokens,
                outcome=outcome,
                detail=detail,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
                latency_s=latency,
                context=self._uses(context),
            )
        )
        return verdict

    # -- terminal states ---------------------------------------------------------

    @staticmethod
    def _describe(verdict: Verdict) -> str:
        return f"{verdict.kind}: {verdict.detail}"

    def _finish_unroutable(self, run: SubtaskRun, decision: RouteDecision, last: Verdict | None) -> None:
        run.unrouted = decision
        if last is None:
            if decision.blocked_by_budget and not run.attempts:
                self._finish(run, SubtaskStatus.SKIPPED, decision.reason, skip_cause=SkipCause.BUDGET)
            else:
                self._finish(run, SubtaskStatus.FAILED, decision.reason)
            return
        why = (
            "not enough budget left to escalate"
            if decision.blocked_by_budget
            else "no stronger model left to escalate to"
        )
        status = SubtaskStatus.REFUSED if last.kind is FailureKind.REFUSED else SubtaskStatus.FAILED
        tried = " -> ".join(run.models_tried)
        self._finish(run, status, f"{self._describe(last)}; {why} (tried {tried})")

    @staticmethod
    def _finish(
        run: SubtaskRun,
        status: SubtaskStatus,
        detail: str,
        *,
        skip_cause: SkipCause | None = None,
    ) -> None:
        assert status in TERMINAL_STATUSES
        run.status = status
        run.detail = detail
        run.skip_cause = skip_cause
