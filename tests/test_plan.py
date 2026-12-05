"""Plan parsing and graph validation."""

from __future__ import annotations

import pytest

from subrouter.config import Settings
from subrouter.plan import (
    PlanValidationError,
    ValidatedPlan,
    parse_plan,
    plan_json_schema,
    single_task_plan,
    validate_plan,
)
from tests.plans import plan_json, subtask


def check(settings: Settings, text: str) -> ValidatedPlan:
    return validate_plan(
        parse_plan(text),
        task_types=settings.task_types,
        max_subtasks=settings.planner.max_subtasks,
    )


def problems_of(settings: Settings, text: str) -> str:
    with pytest.raises(PlanValidationError) as info:
        check(settings, text)
    return " | ".join(info.value.problems)


def test_valid_plan_gets_parallel_layers(settings: Settings) -> None:
    validated = check(
        settings,
        plan_json(
            subtask("t1", task_type="extraction"),
            subtask("t2", task_type="math"),
            subtask("t3", depends_on=["t1", "t2"], task_type="writing"),
        ),
    )
    assert validated.layers == (("t1", "t2"), ("t3",))
    assert not validated.is_single
    assert validated.get("t3").depends_on == ("t1", "t2")


def test_single_subtask_plan(settings: Settings) -> None:
    validated = check(settings, plan_json(subtask("t1"), decompose=False))
    assert validated.is_single
    assert validated.layers == (("t1",),)


def test_cycle_is_rejected(settings: Settings) -> None:
    text = plan_json(subtask("t1", depends_on=["t2"]), subtask("t2", depends_on=["t1"]))
    assert "dependency cycle: t1 -> t2 -> t1" in problems_of(settings, text)


def test_unknown_and_self_dependencies_are_rejected(settings: Settings) -> None:
    text = plan_json(subtask("t1", depends_on=["t9"]), subtask("t2", depends_on=["t2"]))
    problems = problems_of(settings, text)
    assert "'t1' depends on unknown subtasks ['t9']" in problems
    assert "'t2' depends on itself" in problems


def test_oversized_plan_is_rejected(settings: Settings) -> None:
    limit = settings.planner.max_subtasks
    text = plan_json(*(subtask(f"t{i}") for i in range(limit + 1)))
    assert f"oversized: {limit + 1} subtasks, the limit is {limit}" in problems_of(settings, text)


def test_all_problems_are_reported_together(settings: Settings) -> None:
    text = plan_json(
        subtask("t1", task_type="poetry"),
        subtask("t1"),
        subtask("t3", depends_on=["nope"]),
        decompose=False,
    )
    problems = problems_of(settings, text)
    assert "unknown task_type 'poetry'" in problems
    assert "duplicate subtask ids: ['t1']" in problems
    assert "unknown subtasks ['nope']" in problems
    assert "decompose is false but the plan has 3 subtasks" in problems


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("not json at all", "not valid JSON"),
        ('{"decompose": true, "reason": "x", "subtasks": []}', "subtasks"),
        ('{"decompose": true, "reason": "x"}', "subtasks: Field required"),
        (
            plan_json(subtask("t1", difficulty="extreme")),
            "subtasks.0.difficulty",
        ),
        (plan_json(subtask("has space")), "subtasks.0.id"),
        (plan_json(subtask("t1", instruction="   ")), "subtasks.0.instruction"),
    ],
    ids=["not-json", "empty-subtasks", "missing-field", "bad-difficulty", "bad-id", "blank-instruction"],
)
def test_schema_problems_are_readable(settings: Settings, text: str, expected: str) -> None:
    assert expected in problems_of(settings, text)


def test_extra_fields_are_rejected(settings: Settings) -> None:
    text = plan_json(subtask("t1")).replace('"decompose"', '"model": "opus", "decompose"')
    assert "model" in problems_of(settings, text)


def test_fallback_plan_is_valid(settings: Settings) -> None:
    validated = validate_plan(
        single_task_plan("planner failed"),
        task_types=settings.task_types,
        max_subtasks=settings.planner.max_subtasks,
    )
    only = validated.subtasks[0]
    assert validated.is_single
    assert only.needs_user_prompt and only.difficulty == "high"


def test_schema_uses_configured_task_types_and_strict_objects(settings: Settings) -> None:
    schema = plan_json_schema(settings.task_types)
    item = schema["properties"]["subtasks"]["items"]
    assert item["properties"]["task_type"]["enum"] == list(settings.task_types)
    assert schema["additionalProperties"] is False and item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])
