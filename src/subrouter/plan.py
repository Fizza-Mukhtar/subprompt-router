"""Plan schema and validation.

The planner (an LLM) only *describes* subtasks: what to do, what kind of task it is,
how hard it is, whether exact strings/numbers/code matter, and what it depends on.
It never picks a model; the router does that from these features.

Everything the LLM returns is checked here before anything runs: JSON shape, known
task types, unique ids, known dependencies, no cycles, and a size limit.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from subrouter.dag import find_cycle, topological_layers

Difficulty = Literal["low", "medium", "high"]
DIFFICULTIES: tuple[Difficulty, ...] = ("low", "medium", "high")
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")  # "." for sub-prompt ids such as t2.1


class Subtask(BaseModel):
    """One unit of work for a subagent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    title: str
    instruction: str
    task_type: str
    difficulty: Difficulty
    exact_output: bool
    needs_user_prompt: bool
    depends_on: tuple[str, ...] = ()

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not _ID_RE.match(value):
            raise ValueError("id must be 1-32 characters of letters, digits, '_', '-' or '.'")
        return value

    @field_validator("title", "instruction")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()


class SubPrompt(BaseModel):
    """A smaller task that a subagent asks the harness to run for it.

    Like a planner subtask, it carries labels for the router; the harness assigns
    its id (``<parent>.<n>``) and depth.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    instruction: str
    task_type: str
    difficulty: Difficulty
    exact_output: bool
    needs_parent_context: bool

    @field_validator("title", "instruction")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    def to_subtask(self, subtask_id: str) -> Subtask:
        return Subtask(
            id=subtask_id,
            title=self.title,
            instruction=self.instruction,
            task_type=self.task_type,
            difficulty=self.difficulty,
            exact_output=self.exact_output,
            needs_user_prompt=False,  # a sub-prompt gets its parent's context only if it asks
        )


class Plan(BaseModel):
    """The planner's output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decompose: bool
    reason: str
    subtasks: tuple[Subtask, ...] = Field(min_length=1)


class PlanValidationError(ValueError):
    """A plan was rejected. ``problems`` lists every reason, for retry feedback."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class ValidatedPlan:
    """A plan that passed every check, plus its execution layers."""

    plan: Plan
    layers: tuple[tuple[str, ...], ...]

    @property
    def subtasks(self) -> tuple[Subtask, ...]:
        return self.plan.subtasks

    @property
    def is_single(self) -> bool:
        """True when the prompt was not decomposed (one subtask, no synthesis needed)."""
        return len(self.plan.subtasks) == 1

    def get(self, subtask_id: str) -> Subtask:
        for subtask in self.plan.subtasks:
            if subtask.id == subtask_id:
                return subtask
        raise KeyError(subtask_id)


def parse_plan(text: str) -> Plan:
    """Parse the planner's raw text into a Plan, or raise PlanValidationError."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlanValidationError([f"output is not valid JSON ({exc.msg} at char {exc.pos})"]) from exc
    try:
        return Plan.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise PlanValidationError(problems) from exc


def validate_plan(plan: Plan, *, task_types: Sequence[str], max_subtasks: int) -> ValidatedPlan:
    """Check graph-level rules. Reports all problems at once."""
    problems: list[str] = []
    subtasks = plan.subtasks

    if len(subtasks) > max_subtasks:
        problems.append(f"plan is oversized: {len(subtasks)} subtasks, the limit is {max_subtasks}")
    if not plan.decompose and len(subtasks) > 1:
        problems.append(f"decompose is false but the plan has {len(subtasks)} subtasks")

    ids = [s.id for s in subtasks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        problems.append(f"duplicate subtask ids: {duplicates}")

    known = set(ids)
    graph_ok = not duplicates
    for subtask in subtasks:
        if subtask.task_type not in task_types:
            problems.append(
                f"subtask {subtask.id!r}: unknown task_type {subtask.task_type!r} "
                f"(allowed: {', '.join(task_types)})"
            )
        if subtask.id in subtask.depends_on:
            problems.append(f"subtask {subtask.id!r} depends on itself")
            graph_ok = False
        unknown = [d for d in subtask.depends_on if d not in known]
        if unknown:
            problems.append(f"subtask {subtask.id!r} depends on unknown subtasks {unknown}")
            graph_ok = False

    edges = {s.id: s.depends_on for s in subtasks}
    if graph_ok:
        cycle = find_cycle(edges)
        if cycle is not None:
            problems.append(f"dependency cycle: {' -> '.join(cycle)}")

    if problems:
        raise PlanValidationError(problems)
    return ValidatedPlan(plan=plan, layers=topological_layers(edges))


def single_task_plan(reason: str, *, difficulty: Difficulty = "high") -> Plan:
    """A one-subtask plan that answers the whole prompt directly.

    Used when the planner fails. Difficulty defaults to "high" because we know
    nothing about the prompt, and a wrong cheap answer is worse than a costly one.
    """
    return Plan(
        decompose=False,
        reason=reason,
        subtasks=(
            Subtask(
                id="t1",
                title="Answer the request",
                instruction="Answer the user's request in full.",
                task_type="general",
                difficulty=difficulty,
                exact_output=False,
                needs_user_prompt=True,
            ),
        ),
    )


def plan_json_schema(task_types: Sequence[str]) -> dict[str, Any]:
    """JSON schema sent to the model as a structured-output format.

    Kept to the subset structured outputs support (no length or count limits);
    those limits are enforced in ``validate_plan`` instead.
    """
    subtask = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Short unique id such as t1, t2."},
            "title": {"type": "string", "description": "A few words naming the subtask."},
            "instruction": {
                "type": "string",
                "description": "Self-contained instruction for the subagent that runs it.",
            },
            "task_type": {"type": "string", "enum": list(task_types)},
            "difficulty": {"type": "string", "enum": list(DIFFICULTIES)},
            "exact_output": {
                "type": "boolean",
                "description": "True if exact strings, numbers, quotes or code must be right.",
            },
            "needs_user_prompt": {
                "type": "boolean",
                "description": "True if the subagent must read the original user prompt.",
            },
            "depends_on": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of subtasks whose outputs this subtask needs.",
            },
        },
        "required": [
            "id",
            "title",
            "instruction",
            "task_type",
            "difficulty",
            "exact_output",
            "needs_user_prompt",
            "depends_on",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "decompose": {"type": "boolean"},
            "reason": {"type": "string", "description": "Why the prompt was or was not split."},
            "subtasks": {"type": "array", "items": subtask},
        },
        "required": ["decompose", "reason", "subtasks"],
        "additionalProperties": False,
    }
