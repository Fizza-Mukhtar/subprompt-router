"""Helpers to build planner JSON in tests."""

from __future__ import annotations

import json
from typing import Any


def subtask(
    id: str,
    *,
    depends_on: list[str] | None = None,
    task_type: str = "general",
    difficulty: str = "medium",
    exact_output: bool = False,
    needs_user_prompt: bool = False,
    instruction: str | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "title": f"Subtask {id}",
        "instruction": instruction or f"Do part {id}.",
        "task_type": task_type,
        "difficulty": difficulty,
        "exact_output": exact_output,
        "needs_user_prompt": needs_user_prompt,
        "depends_on": depends_on or [],
    }


def plan_json(*subtasks: dict[str, Any], decompose: bool | None = None) -> str:
    if decompose is None:
        decompose = len(subtasks) > 1
    return json.dumps({"decompose": decompose, "reason": "test plan", "subtasks": list(subtasks)})
