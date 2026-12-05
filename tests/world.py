"""A scripted fake 'world' for end-to-end tests: planner, subagents and synthesizer."""

from __future__ import annotations

import json
from typing import Any

from subrouter.backend import GenerationRequest
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.synthesizer import SYNTHESIS_SYSTEM_PROMPT


def ok(text: str, **kwargs: Any) -> FakeReply:
    """A valid subagent reply."""
    return FakeReply(text=json.dumps({"answer": text}), **kwargs)


def is_planner(request: GenerationRequest) -> bool:
    schema = request.output_schema or {}
    return "subtasks" in schema.get("properties", {})


def is_synthesis(request: GenerationRequest) -> bool:
    return request.system == SYNTHESIS_SYSTEM_PROMPT


def world(plan_text: str, synthesis: FakeReply | None = None) -> FakeBackend:
    """Planner returns ``plan_text``; synthesis returns ``synthesis`` (default: fixed text).

    Add subagent rules with ``.on(contains="Subtask t1:", ...)`` before calling run;
    rules added later are checked after these two.
    """
    return (
        FakeBackend()
        .on(matcher=is_planner, replies=FakeReply(text=plan_text))
        .on(matcher=is_synthesis, replies=synthesis or FakeReply(text="SYNTHESIZED ANSWER"))
    )
