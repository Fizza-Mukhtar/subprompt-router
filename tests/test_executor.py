"""Executor: concurrency, context passing, timeouts, retries, escalation, budget,
call limit, partial failure, and the terminal-state guarantee."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from subrouter.backend import BackendError, StopReason
from subrouter.config import Settings
from subrouter.executor import ExecutionReport, Executor, SkipCause, SubtaskStatus
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.ledger import RunLedger
from subrouter.plan import Plan, ValidatedPlan, validate_plan
from subrouter.router import Router
from tests.plans import subtask

S = SubtaskStatus


def ok(text: str, **kwargs: Any) -> FakeReply:
    return FakeReply(text=json.dumps({"answer": text}), **kwargs)


def make_plan(settings: Settings, *subtasks: dict[str, Any]) -> ValidatedPlan:
    plan = Plan.model_validate(
        {"decompose": len(subtasks) > 1, "reason": "test", "subtasks": list(subtasks)}
    )
    return validate_plan(plan, task_types=settings.task_types, max_subtasks=20)


def make_executor(
    settings: Settings, backend: FakeBackend, **limits: Any
) -> tuple[Executor, RunLedger]:
    config = settings.executor.model_copy(update=limits)
    ledger = RunLedger(
        budget_usd=config.budget_usd,
        max_calls=config.max_total_calls,
        reserve_usd=config.synthesis_reserve_usd,
    )
    router = Router(settings.registry(), settings.routing)
    executor = Executor(
        backend=backend, router=router, config=config, ledger=ledger, task_types=settings.task_types
    )
    return executor, ledger


def assert_complete(report: ExecutionReport) -> None:
    """The completeness guarantee: every subtask is in a terminal state with a reason."""
    assert report.all_terminal
    for run in report.runs:
        assert run.detail, f"{run.subtask.id} has no explanation"
        if run.status is S.SUCCEEDED:
            assert run.output and run.model
        if run.status is S.SKIPPED:
            assert run.skip_cause is not None


def step(id: str, **kwargs: Any) -> dict[str, Any]:
    return subtask(id, difficulty=kwargs.pop("difficulty", "low"), **kwargs)


async def test_independent_subtasks_run_concurrently(settings: Settings) -> None:
    backend = FakeBackend(default=ok("done", delay_s=0.3))
    plan = make_plan(settings, step("t1"), step("t2"), step("t3"))

    executor, _ = make_executor(settings, backend, max_concurrency=4)
    started = time.perf_counter()
    report = await executor.run(plan, "prompt")
    parallel = time.perf_counter() - started
    assert_complete(report)
    assert all(r.status is S.SUCCEEDED for r in report.runs)
    assert parallel < 0.75  # three 0.3s calls overlapped

    executor, _ = make_executor(settings, FakeBackend(default=ok("done", delay_s=0.3)), max_concurrency=1)
    started = time.perf_counter()
    await executor.run(plan, "prompt")
    assert time.perf_counter() - started >= 0.85  # the cap forces them one at a time


async def test_dependencies_wait_and_get_only_their_inputs(settings: Settings) -> None:
    backend = (
        FakeBackend()
        .on(contains="Subtask t1:", replies=ok("FACTS-FROM-T1"))
        .on(contains="Subtask t2:", replies=ok("UNRELATED-T2"))
        .on(contains="Subtask t3:", replies=ok("final"))
    )
    plan = make_plan(
        settings,
        step("t1", needs_user_prompt=True),
        step("t2"),
        step("t3", depends_on=["t1"]),
    )
    executor, _ = make_executor(settings, backend)
    report = await executor.run(plan, "THE-USER-PROMPT")
    assert_complete(report)

    t3_request = next(c for c in backend.calls if "Subtask t3:" in c.instruction)
    t3_text = t3_request.full_text()
    assert "FACTS-FROM-T1" in t3_text
    assert "UNRELATED-T2" not in t3_text  # not a dependency, so not passed
    assert "THE-USER-PROMPT" not in t3_text  # needs_user_prompt is false
    assert t3_request.context[0].produced_by == "haiku"  # provenance for re-prefill accounting

    t1_request = next(c for c in backend.calls if "Subtask t1:" in c.instruction)
    assert "THE-USER-PROMPT" in t1_request.full_text()
    assert [c.label for c in report.get("t3").context] == ["result:t1 (Subtask t1)"]


async def test_timeout_is_retried_on_the_same_model(settings: Settings) -> None:
    backend = FakeBackend().on(model="haiku", replies=[FakeReply(delay_s=1.0), ok("second try")])
    executor, _ = make_executor(settings, backend, call_timeout_s=0.1)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert run.status is S.SUCCEEDED and run.output == "second try"
    assert [a.outcome for a in run.attempts] == ["timeout", "ok"]
    assert run.retries == 1 and run.escalations == 0


async def test_truncated_reply_is_retried_with_more_tokens(settings: Settings) -> None:
    backend = FakeBackend().on(
        model="haiku",
        replies=[FakeReply(text='{"answer": "cut', stop_reason=StopReason.MAX_TOKENS), ok("whole")],
    )
    executor, _ = make_executor(settings, backend, max_output_tokens=1000, max_output_tokens_cap=4000)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert run.status is S.SUCCEEDED
    assert [a.max_tokens for a in run.attempts] == [1000, 2000]
    assert [c.max_tokens for c in backend.calls] == [1000, 2000]


async def test_invalid_output_retries_with_feedback_then_escalates(settings: Settings) -> None:
    backend = (
        FakeBackend()
        .on(model="haiku", replies=FakeReply(text="plain text, not JSON"))
        .on(model="sonnet", replies=ok("sonnet fixed it"))
    )
    executor, _ = make_executor(settings, backend)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert run.status is S.SUCCEEDED and run.model == "sonnet"
    assert [(a.model, a.outcome) for a in run.attempts] == [
        ("haiku", "invalid"),
        ("haiku", "invalid"),
        ("sonnet", "ok"),
    ]
    assert "previous reply was rejected" in backend.calls[1].instruction
    assert "previous reply was rejected" not in backend.calls[2].instruction
    escalated = run.attempts[2].decision
    assert any("escalation (haiku failed: invalid" in r for r in escalated.floor_reasons)
    assert run.escalations == 1


async def test_two_refusals_end_as_refused(settings: Settings) -> None:
    backend = FakeBackend(default=FakeReply(text="", stop_reason=StopReason.REFUSAL))
    executor, _ = make_executor(settings, backend)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert_complete(report)
    assert run.status is S.REFUSED
    assert run.models_tried == ["haiku", "sonnet"]  # refusal is not retried on the same model
    assert "refused by 2 models" in run.detail


async def test_failure_on_every_model_ends_as_failed(settings: Settings) -> None:
    backend = FakeBackend(default=FakeReply(error=BackendError("bad request", transient=False)))
    executor, _ = make_executor(settings, backend)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert run.status is S.FAILED
    assert run.models_tried == ["haiku", "sonnet", "opus"]  # non-transient: no same-model retries
    assert len(run.attempts) == 3
    assert "no stronger model left" in run.detail and "haiku -> sonnet -> opus" in run.detail


async def test_partial_failure_skips_only_dependents(settings: Settings) -> None:
    backend = (
        FakeBackend()
        .on(contains="Subtask t1:", replies=FakeReply(error=BackendError("down", transient=False)))
        .on(replies=ok("fine"))
    )
    plan = make_plan(
        settings,
        step("t1"),
        step("t2"),
        step("t3", depends_on=["t1"]),
        step("t4", depends_on=["t3", "t2"]),
    )
    executor, _ = make_executor(settings, backend)
    report = await executor.run(plan, "p")
    assert_complete(report)
    status = {r.subtask.id: r.status for r in report.runs}
    assert status == {"t1": S.FAILED, "t2": S.SUCCEEDED, "t3": S.SKIPPED, "t4": S.SKIPPED}
    assert report.get("t3").skip_cause is SkipCause.UPSTREAM_FAILED
    assert "t1 (failed)" in report.get("t3").detail
    assert "t3 (skipped)" in report.get("t4").detail
    assert not any("Subtask t3:" in c.instruction for c in backend.calls)


async def test_budget_too_small_skips_without_calling(settings: Settings) -> None:
    backend = FakeBackend(default=ok("x"))
    executor, ledger = make_executor(settings, backend, budget_usd=0.002, synthesis_reserve_usd=0.0)
    report = await executor.run(make_plan(settings, step("t1", difficulty="high")), "p")
    run = report.get("t1")
    assert run.status is S.SKIPPED and run.skip_cause is SkipCause.BUDGET
    assert backend.calls == [] and ledger.spent_usd == 0


async def test_budget_spent_by_one_subtask_skips_the_next(settings: Settings) -> None:
    # t1 (sonnet) costs $1.00, leaving $0.05 outside the reserve; t2 then cannot
    # afford sonnet's worst case (8,000 output tokens = $0.08).
    backend = (
        FakeBackend()
        .on(contains="Subtask t1:", replies=ok("big", input_tokens=500_000, output_tokens=0))
        .on(replies=ok("small"))
    )
    plan = make_plan(settings, step("t1", difficulty="medium"), step("t2", depends_on=["t1"], difficulty="medium"))
    executor, ledger = make_executor(settings, backend, budget_usd=1.15, synthesis_reserve_usd=0.1)
    report = await executor.run(plan, "p")
    assert_complete(report)
    assert report.get("t1").status is S.SUCCEEDED
    assert report.get("t2").skip_cause is SkipCause.BUDGET
    assert ledger.spent_usd == pytest.approx(1.0)
    assert ledger.remaining_usd() < 0.1


async def test_call_limit_is_enforced(settings: Settings) -> None:
    backend = FakeBackend(default=ok("x"))
    plan = make_plan(settings, step("t1"), step("t2"), step("t3"))
    executor, ledger = make_executor(settings, backend, max_total_calls=2)
    report = await executor.run(plan, "p")
    assert_complete(report)
    statuses = sorted(r.status.value for r in report.runs)
    assert statuses == ["skipped", "succeeded", "succeeded"]
    assert len(backend.calls) == 2 and ledger.calls_started == 2
    skipped = next(r for r in report.runs if r.status is S.SKIPPED)
    assert skipped.skip_cause is SkipCause.CALL_LIMIT


async def test_call_limit_mid_retries_fails_with_reason(settings: Settings) -> None:
    backend = FakeBackend(default=FakeReply(text="not json"))
    executor, _ = make_executor(settings, backend, max_total_calls=1)
    report = await executor.run(make_plan(settings, step("t1")), "p")
    run = report.get("t1")
    assert run.status is S.FAILED
    assert "call limit" in run.detail and "invalid" in run.detail


async def test_unexpected_error_becomes_failed_not_crash(settings: Settings) -> None:
    def explode(_: Any) -> FakeReply:
        raise RuntimeError("bug in a backend")

    backend = FakeBackend().on(contains="Subtask t1:", replies=explode).on(replies=ok("fine"))
    executor, _ = make_executor(settings, backend)
    report = await executor.run(make_plan(settings, step("t1"), step("t2")), "p")
    assert_complete(report)
    assert report.get("t1").status is S.FAILED
    assert "internal error: RuntimeError: bug in a backend" in report.get("t1").detail
    assert report.get("t2").status is S.SUCCEEDED


async def test_costs_are_charged_to_the_ledger(settings: Settings, registry: Any) -> None:
    backend = FakeBackend(default=ok("x", input_tokens=10_000, output_tokens=2_000))
    executor, ledger = make_executor(settings, backend)
    report = await executor.run(make_plan(settings, step("t1"), step("t2", difficulty="medium")), "p")
    expected = registry.get("haiku").cost_usd(10_000, 2_000) + registry.get("sonnet").cost_usd(10_000, 2_000)
    assert report.cost_usd == pytest.approx(expected)
    assert ledger.spent_usd == pytest.approx(expected)
    assert ledger.calls_started == 2


async def test_specialist_routing_flows_through_execution(settings: Settings) -> None:
    backend = FakeBackend(default=ok("INV-001: 42.00"))
    plan = make_plan(settings, step("t1", task_type="extraction", difficulty="medium", exact_output=True))
    executor, _ = make_executor(settings, backend)
    report = await executor.run(plan, "p")
    run = report.get("t1")
    assert run.model == "extract-ft"
    assert "[STAND-IN]" in run.detail
    assert backend.calls[0].model.system_prompt is not None
