"""Structured trace of one run, as plain JSON.

For every model call the trace records: which model, why the router chose it
(with every candidate and why it was or was not eligible), tokens, cost, latency,
outcome, retries and escalations. It also records the plan, which context each
subtask received, the synthesis step and run totals.

Re-prefill (estimated tokens, char/4):
- ``prompt_tokens``: the user's prompt read again by subagents and the synthesizer
  after the planner already read it once.
- ``cross_model_tokens``: subtask outputs read by a different model from the one
  that wrote them.
Both are text handed between models that the receiving model must prefill again,
which is the work a KV-cache transfer backend would target. Not implemented.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from subrouter.executor import Attempt, ContextUse, SubtaskRun
from subrouter.harness import RunResult

TRACE_VERSION = 1


def _attempt_dict(attempt: Attempt) -> dict[str, Any]:
    model = attempt.decision.model
    assert model is not None
    return {
        "number": attempt.number,
        "model": model.name,
        "api_model": model.api_model,
        "stand_in": model.is_standin,
        "route": attempt.decision.as_dict(),
        "max_tokens": attempt.max_tokens,
        "outcome": attempt.outcome,
        "detail": attempt.detail,
        "input_tokens": attempt.input_tokens,
        "output_tokens": attempt.output_tokens,
        "cost_usd": attempt.cost_usd,
        "latency_s": round(attempt.latency_s, 4),
        "context": _context_dict(attempt.context),
    }


def _context_dict(uses: tuple[ContextUse, ...]) -> list[dict[str, Any]]:
    return [
        {"label": c.label, "produced_by": c.produced_by, "est_tokens": c.est_tokens} for c in uses
    ]


def _run_dict(run: SubtaskRun) -> dict[str, Any]:
    s = run.subtask
    return {
        "id": s.id,
        "depth": run.depth,
        "parent": run.parent,
        "title": s.title,
        "instruction": s.instruction,
        "task_type": s.task_type,
        "difficulty": s.difficulty,
        "exact_output": s.exact_output,
        "needs_user_prompt": s.needs_user_prompt,
        "depends_on": list(s.depends_on),
        "status": run.status.value,
        "skip_cause": run.skip_cause.value if run.skip_cause else None,
        "detail": run.detail,
        "model": run.model,
        "models_tried": run.models_tried,
        "retries": run.retries,
        "escalations": run.escalations,
        "cost_usd": run.cost_usd,
        "context": _context_dict(run.context),
        "attempts": [_attempt_dict(a) for a in run.attempts],
        "unrouted": run.unrouted.as_dict() if run.unrouted else None,
        "output": run.output,
        "children": [_run_dict(child) for child in run.children],
    }


def _reprefill(uses: tuple[ContextUse, ...], reader: str) -> tuple[int, int]:
    prompt = sum(c.est_tokens for c in uses if c.label == "user_prompt")
    cross = sum(c.est_tokens for c in uses if c.produced_by and c.produced_by != reader)
    return prompt, cross


def build_trace(result: RunResult, *, backend: str) -> dict[str, Any]:
    """``backend`` names the provider backend used, e.g. "anthropic" or "fake"."""
    top_level = result.execution.runs
    runs = result.execution.all_runs()  # subtasks and their sub-prompts
    prompt_tokens = cross_tokens = 0
    for run in runs:
        for attempt in run.attempts:
            p, c = _reprefill(attempt.context, attempt.model)
            prompt_tokens += p
            cross_tokens += c
    syn = result.synthesis
    if syn.called and syn.decision is not None and syn.decision.model is not None:
        p, c = _reprefill(syn.context, syn.decision.model.name)
        prompt_tokens += p
        cross_tokens += c

    planner_attempts = [
        {
            "number": a.number,
            "accepted": not a.problems,
            "problems": list(a.problems),
            "input_tokens": a.result.usage.prompt_tokens if a.result else 0,
            "output_tokens": a.result.usage.output_tokens if a.result else 0,
            "cost_usd": a.cost_usd,
            "latency_s": round(a.result.latency_s, 4) if a.result else None,
        }
        for a in result.plan.attempts
    ]
    all_attempts = [a for r in runs for a in r.attempts]
    planner_results = [a.result for a in result.plan.attempts if a.result is not None]
    input_tokens = (
        sum(r.usage.prompt_tokens for r in planner_results)
        + sum(a.input_tokens for a in all_attempts)
        + syn.input_tokens
    )
    output_tokens = (
        sum(r.usage.output_tokens for r in planner_results)
        + sum(a.output_tokens for a in all_attempts)
        + syn.output_tokens
    )
    plan = result.plan.plan
    return {
        "trace_version": TRACE_VERSION,
        "run_id": result.run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": backend,
        "prompt": result.user_prompt,
        "complete": result.complete,
        "final_answer": result.final_answer,
        "planner": {
            "model": result.planner_model,
            "attempts": planner_attempts,
            "fallback_reason": result.plan.fallback_reason,
            "decompose": plan.plan.decompose,
            "reason": plan.plan.reason,
            "layers": [list(layer) for layer in plan.layers],
        },
        "subtasks": [_run_dict(r) for r in top_level],  # sub-prompts nested under "children"
        "synthesis": {
            "mode": syn.mode,
            "detail": syn.detail,
            "called": syn.called,
            "model": syn.decision.model.name if syn.decision and syn.decision.model else None,
            "route": syn.decision.as_dict() if syn.decision else None,
            "context": _context_dict(syn.context),
            "input_tokens": syn.input_tokens,
            "output_tokens": syn.output_tokens,
            "cost_usd": syn.cost_usd,
            "latency_s": round(syn.latency_s, 4),
        },
        "totals": {
            "cost_usd": result.spent_usd,
            "budget_usd": result.budget_usd,
            "calls": result.calls,
            "max_calls": result.max_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "retries": sum(r.retries for r in runs),
            "escalations": sum(r.escalations for r in runs),
            "duration_s": round(result.duration_s, 3),
            "subtasks": len(top_level),
            "subprompts": len(runs) - len(top_level),
            "max_depth_reached": max((r.depth for r in runs), default=0),
            "status_counts": {  # subtasks and sub-prompts together
                status: sum(1 for r in runs if r.status.value == status)
                for status in ("succeeded", "failed", "refused", "skipped")
            },
            "reprefill_est_tokens": {"prompt_tokens": prompt_tokens, "cross_model_tokens": cross_tokens},
        },
    }


def write_trace(trace: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = directory / f"{stamp}-{trace['run_id']}.json"
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_trace(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
