"""The synthesizer: subtask results -> the final answer, with a completeness guarantee.

Modes:
- passthrough: the plan had one subtask and it succeeded; its answer is the final
  answer (no extra model call).
- synthesized: one model call combines the successful results. It is routed by
  the same policy as subtasks and may use the budget reserve.
- fallback: the synthesis call failed; the successful results are listed as they
  are, so finished work is never lost.
- nothing_to_synthesize: no subtask succeeded; no model call.

The completeness guarantee is enforced by code, not by asking the model nicely:
whatever the body says, ``compose_final_answer`` appends a section that lists every
subtask that did not succeed, with its state and reason.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Literal

from subrouter.backend import (
    BackendError,
    ContextItem,
    GenerationRequest,
    ModelBackend,
    StopReason,
    usage_cost,
)
from subrouter.config import ExecutorConfig
from subrouter.executor import ContextUse, ExecutionReport, SubtaskRun, SubtaskStatus
from subrouter.ledger import RunLedger
from subrouter.plan import DIFFICULTIES, ValidatedPlan
from subrouter.router import RouteDecision, RouteRequest, Router
from subrouter.tokens import estimate_tokens

SYNTHESIS_SYSTEM_PROMPT = """\
You write the final answer to a user's request from results that other \
assistants produced for parts of it. Use only the request and those results. \
Answer the user directly and do not describe this process. If some parts could \
not be completed, do not make up their content: tell the user plainly which \
parts are missing."""

SynthesisMode = Literal["passthrough", "synthesized", "fallback", "nothing_to_synthesize"]


@dataclass(frozen=True)
class SynthesisRecord:
    mode: SynthesisMode
    detail: str
    decision: RouteDecision | None = None
    called: bool = False  # whether a synthesis model call was made
    context: tuple[ContextUse, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


def describe_run(run: SubtaskRun) -> str:
    """One line: id, title, state and reason (sub-prompts name their parent)."""
    state = run.status.value.upper()
    if run.skip_cause is not None:
        state += f" ({run.skip_cause.value})"
    origin = f" (sub-prompt of {run.parent})" if run.parent else ""
    return f'{run.subtask.id}{origin} "{run.subtask.title}": {state}: {run.detail}'


def completeness_section(report: ExecutionReport) -> str:
    """Deterministic list of every subtask that did not succeed ("" if none)."""
    missing = report.not_succeeded
    if not missing:
        return ""
    total = len(report.all_runs())
    noun = "subtasks and sub-prompts" if total > len(report.runs) else "subtasks"
    lines = [
        "---",
        f"Incomplete: {len(missing)} of {total} {noun} did not complete.",
    ]
    lines.extend(f"- {describe_run(run)}" for run in missing)
    return "\n".join(lines)


def compose_final_answer(body: str, report: ExecutionReport) -> str:
    section = completeness_section(report)
    if not body.strip():
        body = "The request could not be completed."
    return f"{body.rstrip()}\n\n{section}" if section else body.rstrip()


def fallback_body(report: ExecutionReport, why: str) -> str:
    done = [r for r in report.runs if r.status is SubtaskStatus.SUCCEEDED]
    parts = [f"The final combining step failed ({why}), so the completed parts are listed as they are."]
    for run in done:
        parts.append(f"## {run.subtask.id}: {run.subtask.title}\n{run.output}")
    return "\n\n".join(parts)


class Synthesizer:
    def __init__(
        self,
        *,
        backend: ModelBackend,
        router: Router,
        config: ExecutorConfig,
        ledger: RunLedger,
    ) -> None:
        self._backend = backend
        self._router = router
        self._config = config
        self._ledger = ledger

    async def synthesize(
        self, user_prompt: str, plan: ValidatedPlan, report: ExecutionReport
    ) -> tuple[str, SynthesisRecord]:
        """Return the answer body (without the completeness section) and a record."""
        done = [r for r in report.runs if r.status is SubtaskStatus.SUCCEEDED]
        if not done:
            return "", SynthesisRecord(mode="nothing_to_synthesize", detail="no subtask succeeded")
        if plan.is_single:
            assert done[0].output is not None
            return done[0].output, SynthesisRecord(
                mode="passthrough", detail="single-subtask plan: its answer is the final answer"
            )

        context = (
            ContextItem(label="user_prompt", text=user_prompt),
            *(
                ContextItem(
                    label=f"result:{r.subtask.id} ({r.subtask.title})",
                    text=r.output or "",
                    produced_by=r.model,
                )
                for r in done
            ),
        )
        instruction = "Write the final answer to the user's request above, using the results."
        if report.not_succeeded:
            listed = "\n".join(f"- {describe_run(r)}" for r in report.not_succeeded)
            instruction += f"\n\nThese parts could not be completed:\n{listed}"

        hardest = max(plan.subtasks, key=lambda s: DIFFICULTIES.index(s.difficulty)).difficulty
        decision = self._router.route(
            RouteRequest(
                subtask_id="synthesis",
                task_type="general",
                difficulty=hardest,
                exact_output=any(s.exact_output for s in plan.subtasks),
                est_input_tokens=estimate_tokens(
                    "\n".join([SYNTHESIS_SYSTEM_PROMPT, *(c.text for c in context), instruction])
                ),
                max_output_tokens=self._config.max_output_tokens,
                budget_remaining_usd=self._ledger.remaining_usd(use_reserve=True),
            )
        )
        if decision.model is None:
            why = f"no model for synthesis: {decision.reason}"
            return fallback_body(report, why), SynthesisRecord(mode="fallback", detail=why, decision=decision)
        if not self._ledger.start_call():
            why = "run call limit reached before synthesis"
            return fallback_body(report, why), SynthesisRecord(mode="fallback", detail=why, decision=decision)

        model = decision.model
        context_uses = tuple(
            ContextUse(label=c.label, produced_by=c.produced_by, est_tokens=estimate_tokens(c.text))
            for c in context
        )
        request = GenerationRequest(
            model=model,
            system=SYNTHESIS_SYSTEM_PROMPT,
            context=context,
            instruction=instruction,
            max_tokens=self._config.max_output_tokens,
        )
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self._config.call_timeout_s):
                result = await self._backend.generate(request)
        except (TimeoutError, BackendError) as exc:
            why = (
                f"synthesis call timed out after {self._config.call_timeout_s}s"
                if isinstance(exc, TimeoutError)
                else f"synthesis call failed: {exc}"
            )
            return fallback_body(report, why), SynthesisRecord(
                mode="fallback",
                detail=why,
                decision=decision,
                called=True,
                context=context_uses,
                latency_s=time.perf_counter() - started,
            )

        cost = usage_cost(model, result.usage)
        self._ledger.charge(cost)

        def record(mode: SynthesisMode, detail: str) -> SynthesisRecord:
            return SynthesisRecord(
                mode=mode,
                detail=detail,
                decision=decision,
                called=True,
                context=context_uses,
                input_tokens=result.usage.prompt_tokens,
                output_tokens=result.usage.output_tokens,
                cost_usd=cost,
                latency_s=result.latency_s,
            )

        problem = None
        if result.stop_reason is StopReason.MAX_TOKENS:
            problem = "synthesis was cut off at max_tokens"
        elif result.stop_reason is StopReason.REFUSAL:
            problem = "synthesis model refused"
        elif not result.text.strip():
            problem = "synthesis returned an empty answer"
        if problem is not None:
            return fallback_body(report, problem), record("fallback", problem)
        return result.text.strip(), record("synthesized", f"combined by {model.display_name}")
