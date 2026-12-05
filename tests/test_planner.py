"""Planner behaviour against a scripted fake model."""

from __future__ import annotations

from subrouter.backend import BackendError, StopReason
from subrouter.config import Settings
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.planner import Planner
from tests.plans import plan_json, subtask

PLANNER_MODEL = "sonnet"


def planner_with(settings: Settings, *replies: FakeReply) -> tuple[Planner, FakeBackend]:
    backend = FakeBackend().on(model=PLANNER_MODEL, replies=list(replies))
    return Planner(backend, settings), backend


async def test_valid_decomposed_plan_is_accepted_first_try(settings: Settings) -> None:
    text = plan_json(
        subtask("t1", task_type="extraction", exact_output=True, needs_user_prompt=True),
        subtask("t2", depends_on=["t1"], task_type="math", exact_output=True),
    )
    planner, backend = planner_with(settings, FakeReply(text=text))
    outcome = await planner.plan("Extract the invoice totals and add them up.")
    assert not outcome.used_fallback
    assert len(outcome.attempts) == 1
    assert outcome.plan.layers == (("t1",), ("t2",))

    request = backend.calls[0]
    assert request.model.name == settings.planner.model
    assert request.output_schema is not None
    assert request.context[0].label == "user_prompt"
    assert request.context[0].produced_by is None
    assert "Extract the invoice totals" in request.context[0].text


async def test_simple_prompt_stays_single(settings: Settings) -> None:
    text = plan_json(subtask("t1", difficulty="low"), decompose=False)
    planner, _ = planner_with(settings, FakeReply(text=text))
    outcome = await planner.plan("What is the capital of France?")
    assert outcome.plan.is_single
    assert outcome.plan.subtasks[0].difficulty == "low"


async def test_invalid_plan_is_retried_with_feedback(settings: Settings) -> None:
    cyclic = plan_json(subtask("t1", depends_on=["t2"]), subtask("t2", depends_on=["t1"]))
    fixed = plan_json(subtask("t1"), subtask("t2", depends_on=["t1"]))
    planner, backend = planner_with(settings, FakeReply(text=cyclic), FakeReply(text=fixed))
    outcome = await planner.plan("Two steps please.")
    assert not outcome.used_fallback
    assert [a.problems != () for a in outcome.attempts] == [True, False]
    assert "dependency cycle" in outcome.attempts[0].problems[0]
    # The second call tells the model exactly what was wrong.
    retry_instruction = backend.calls[1].instruction
    assert "previous plan was rejected" in retry_instruction
    assert "dependency cycle: t1 -> t2 -> t1" in retry_instruction


async def test_repeated_failure_falls_back_to_single_task(settings: Settings) -> None:
    planner, backend = planner_with(settings, FakeReply(text="this is not json"))
    outcome = await planner.plan("Anything.")
    assert outcome.used_fallback
    assert len(backend.calls) == settings.planner.max_attempts
    assert outcome.plan.is_single
    assert outcome.plan.subtasks[0].needs_user_prompt
    assert outcome.fallback_reason is not None and "not valid JSON" in outcome.fallback_reason


async def test_truncated_and_refused_outputs_are_not_parsed(settings: Settings) -> None:
    good = plan_json(subtask("t1"), decompose=False)
    planner, _ = planner_with(
        settings,
        FakeReply(text='{"decompose": tr', stop_reason=StopReason.MAX_TOKENS),
        FakeReply(text=good),
    )
    outcome = await planner.plan("x")
    assert "truncated" in outcome.attempts[0].problems[0]
    assert not outcome.used_fallback

    planner, _ = planner_with(settings, FakeReply(text="", stop_reason=StopReason.REFUSAL))
    outcome = await planner.plan("x")
    assert outcome.used_fallback
    assert "refused" in outcome.attempts[0].problems[0]


async def test_timeout_and_provider_errors_fall_back(settings: Settings) -> None:
    fast = settings.model_copy(
        update={"planner": settings.planner.model_copy(update={"timeout_s": 0.05})}
    )
    planner, _ = planner_with(
        fast,
        FakeReply(delay_s=1.0),
        FakeReply(error=BackendError("overloaded", transient=True)),
    )
    outcome = await planner.plan("x")
    assert outcome.used_fallback
    assert "timed out" in outcome.attempts[0].problems[0]
    assert outcome.attempts[0].result is None
    assert "overloaded" in outcome.attempts[1].problems[0]
