"""End-to-end runs with a fake provider: planner -> executor -> synthesizer.

Includes a randomized test of the completeness guarantee: across many random
plans and failure patterns, every subtask ends in a terminal state and every
subtask that did not succeed is named in the final answer.
"""

from __future__ import annotations

import random

import pytest

from subrouter.backend import BackendError, StopReason
from subrouter.config import Settings
from subrouter.executor import SubtaskStatus
from subrouter.fake_backend import FakeReply
from subrouter.harness import Harness
from tests.plans import plan_json, subtask
from tests.world import ok, world

S = SubtaskStatus


async def test_simple_prompt_is_one_subtask_and_passes_through(settings: Settings) -> None:
    backend = world(plan_json(subtask("t1", difficulty="low"), decompose=False)).on(
        contains="Subtask t1:", replies=ok("Paris")
    )
    result = await Harness(settings, backend).run("What is the capital of France?")
    assert result.final_answer == "Paris"
    assert result.synthesis.mode == "passthrough"
    assert result.complete
    assert result.calls == 2  # planner + one subagent, no synthesis call
    assert result.execution.get("t1").model == "haiku"


async def test_decomposed_prompt_is_synthesized(settings: Settings) -> None:
    plan = plan_json(
        subtask("t1", task_type="extraction", exact_output=True, needs_user_prompt=True),
        subtask("t2", task_type="math", depends_on=["t1"], exact_output=True),
        subtask("t3", task_type="writing", difficulty="low"),
    )
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=ok("A=10, B=32"))
        .on(contains="Subtask t2:", replies=ok("42"))
        .on(contains="Subtask t3:", replies=ok("A short intro."))
    )
    result = await Harness(settings, backend).run("Extract A and B, add them, and write an intro.")
    assert result.complete
    assert result.final_answer == "SYNTHESIZED ANSWER"
    assert result.synthesis.mode == "synthesized"
    assert {r.subtask.id: r.model for r in result.execution.runs} == {
        "t1": "extract-ft",  # specialist (stand-in)
        "t2": "sonnet",  # math floor
        "t3": "haiku",  # low difficulty
    }
    synthesis_call = backend.calls[-1]
    assert "42" in synthesis_call.full_text() and "A short intro." in synthesis_call.full_text()
    assert result.calls == 5  # planner + 3 subagents + synthesis
    assert result.spent_usd > 0


async def test_partial_failure_is_reported_even_if_synthesis_ignores_it(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), subtask("t2"), subtask("t3", depends_on=["t2"]))
    backend = (
        world(plan, synthesis=FakeReply(text="Everything went great!"))  # the model "forgets"
        .on(contains="Subtask t1:", replies=ok("part one"))
        .on(contains="Subtask t2:", replies=FakeReply(error=BackendError("down", transient=False)))
    )
    result = await Harness(settings, backend).run("Do three things.")
    assert not result.complete
    answer = result.final_answer
    assert answer.startswith("Everything went great!")
    assert "Incomplete: 2 of 3 subtasks did not complete." in answer
    assert 't2 "Subtask t2": FAILED' in answer
    assert 't3 "Subtask t3": SKIPPED (upstream_failed)' in answer
    # The synthesis model was also told what is missing.
    assert "could not be completed" in backend.calls[-1].instruction


async def test_failed_synthesis_falls_back_to_listing_results(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), subtask("t2"))
    backend = world(plan, synthesis=FakeReply(text="cut", stop_reason=StopReason.MAX_TOKENS)).on(
        replies=ok("result text")
    )
    result = await Harness(settings, backend).run("Two things.")
    assert result.synthesis.mode == "fallback"
    assert "cut off at max_tokens" in result.final_answer
    assert result.final_answer.count("result text") == 2
    assert result.complete  # the subtasks themselves all succeeded


async def test_broken_code_is_caught_and_retried_with_feedback(settings: Settings) -> None:
    plan = plan_json(subtask("t1", task_type="code", exact_output=True), decompose=False)
    backend = world(plan).on(
        contains="Subtask t1:",
        replies=[ok("```python\ndef add(a, b)\n    return a + b\n```"), ok("```python\ndef add(a, b):\n    return a + b\n```")],
    )
    result = await Harness(settings, backend).run("Write add(a, b) in Python.")
    run = result.execution.get("t1")
    assert run.status is S.SUCCEEDED and run.model == "sonnet"
    assert [a.outcome for a in run.attempts] == ["invalid", "ok"]
    assert "syntax error" in run.attempts[0].detail
    assert "syntax error" in backend.calls[2].instruction  # feedback reached the model


async def test_nothing_succeeded(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), subtask("t2"))
    backend = world(plan).on(replies=FakeReply(text="", stop_reason=StopReason.REFUSAL))
    result = await Harness(settings, backend).run("Two things.")
    assert result.synthesis.mode == "nothing_to_synthesize"
    assert result.final_answer.startswith("The request could not be completed.")
    assert "REFUSED" in result.final_answer
    assert not any(c.system.startswith("You write the final answer") for c in backend.calls)


async def test_planner_failure_degrades_to_single_task(settings: Settings) -> None:
    backend = world("not a plan").on(contains="Subtask t1:", replies=ok("direct answer"))
    result = await Harness(settings, backend).run("Hard question.")
    assert result.plan.used_fallback
    assert result.final_answer == "direct answer"
    assert result.execution.get("t1").model == "opus"  # unknown prompt -> treated as high difficulty


async def test_synthesis_can_use_the_reserve(settings: Settings) -> None:
    # Budget $1.00 with a $0.20 reserve. Two sonnet subtasks cost $0.395 each, leaving
    # $0.01 outside the reserve: less than sonnet's worst case for synthesis
    # (8,000 output tokens = $0.08). Synthesis may use the reserve, so it still runs.
    plan = plan_json(subtask("t1", difficulty="medium"), subtask("t2", difficulty="medium"))
    backend = world(plan).on(replies=ok("x", input_tokens=197_500, output_tokens=0))
    result = await Harness(settings, backend, budget_usd=1.0).run("p")
    assert result.spent_usd - result.synthesis.cost_usd == pytest.approx(0.79 + result.plan.attempts[0].cost_usd)
    assert result.synthesis.mode == "synthesized"
    decision = result.synthesis.decision
    assert decision is not None and decision.model is not None and decision.model.name == "sonnet"


async def test_small_budget_override_scales_the_reserve(settings: Settings) -> None:
    """--budget 0.10 is below the configured $0.20 reserve; the reserve must scale down."""
    backend = world(plan_json(subtask("t1", difficulty="low"), decompose=False)).on(replies=ok("x"))
    harness = Harness(settings, backend, budget_usd=0.10)
    ledger = harness.new_ledger()
    share = settings.executor.synthesis_reserve_usd / settings.executor.budget_usd
    assert ledger.budget_usd == 0.10
    assert ledger.reserve_usd == pytest.approx(0.10 * share)
    assert (await harness.run("p")).complete


async def test_call_limit_covers_planner_subtasks_and_synthesis(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), subtask("t2"), subtask("t3"))
    backend = world(plan).on(replies=ok("x"))
    result = await Harness(settings, backend, max_total_calls=3).run("p")
    assert result.calls == 3  # planner + 2 subagents; the 3rd subtask and synthesis are blocked
    assert sum(r.status is S.SKIPPED for r in result.execution.runs) == 1
    assert result.synthesis.mode == "fallback"
    assert "call limit" in result.final_answer


@pytest.mark.parametrize("seed", range(40))
async def test_completeness_guarantee_randomized(settings: Settings, seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(1, 6)
    ids = [f"t{i}" for i in range(1, n + 1)]
    subtasks = [
        subtask(
            tid,
            depends_on=rng.sample(ids[:i], k=rng.randint(0, min(2, i))),
            difficulty=rng.choice(["low", "medium", "high"]),
        )
        for i, tid in enumerate(ids)
    ]
    behaviours = {
        "ok": ok("fine"),
        "invalid": FakeReply(text="not json"),
        "refuse": FakeReply(text="", stop_reason=StopReason.REFUSAL),
        "error": FakeReply(error=BackendError("boom", transient=rng.random() < 0.5)),
        "truncate": FakeReply(text="{", stop_reason=StopReason.MAX_TOKENS),
    }
    backend = world(plan_json(*subtasks, decompose=n > 1))
    for tid in ids:
        backend.on(contains=f"Subtask {tid}:", replies=behaviours[rng.choice(list(behaviours))])

    max_calls = rng.randint(2, 25)
    result = await Harness(settings, backend, max_total_calls=max_calls).run("random prompt")

    assert result.execution.all_terminal
    assert result.calls <= max_calls
    assert len(backend.calls) == result.calls
    for run in result.execution.runs:
        assert run.detail
        if run.status is not S.SUCCEEDED:
            assert f'{run.subtask.id} "{run.subtask.title}": {run.status.value.upper()}' in result.final_answer
    assert result.complete == ("Incomplete:" not in result.final_answer)
