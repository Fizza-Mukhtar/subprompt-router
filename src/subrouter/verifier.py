"""Checks on a subagent's reply.

Two layers, both deterministic and free (no LLM judge):

1. Mechanical checks for every reply: the model finished normally (not cut off at
   max_tokens, not a refusal) and returned the agreed JSON with a non-empty answer.
2. Requirement checks driven by the subtask's labels: fenced ``python`` code must
   parse, fenced ``json`` must be valid JSON, and an exact math answer must
   contain a number.

Every rejection has a kind, because the executor reacts differently to each kind
(see executor.py). An LLM-as-judge verifier was considered and left out for time
and cost; see the README.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from subrouter.backend import GenerationResult, StopReason
from subrouter.plan import DIFFICULTIES, SubPrompt, Subtask


class FailureKind(StrEnum):
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"  # the call raised (network, rate limit, bad request...)
    TRUNCATED = "truncated"  # stop_reason == max_tokens
    REFUSED = "refused"  # stop_reason == refusal
    INVALID = "invalid"  # finished, but the reply is not usable


@dataclass(frozen=True)
class Verdict:
    ok: bool
    answer: str | None = None
    subprompts: tuple[SubPrompt, ...] = ()  # set when the subagent delegated instead of answering
    kind: FailureKind | None = None
    detail: str = ""
    transient: bool = False  # provider errors only: may a same-model retry help?

    @property
    def delegated(self) -> bool:
        return self.ok and bool(self.subprompts)

    @classmethod
    def accept(cls, answer: str) -> Verdict:
        return cls(ok=True, answer=answer)

    @classmethod
    def reject(cls, kind: FailureKind, detail: str) -> Verdict:
        return cls(ok=False, kind=kind, detail=detail)


@dataclass(frozen=True)
class ReplyRules:
    """What a reply may contain at this point in the run."""

    allow_subprompts: bool = False
    task_types: tuple[str, ...] = ()
    max_subprompts: int = 0


# The JSON shape a subagent must reply with when it may not delegate.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Your complete answer to the task."},
    },
    "required": ["answer"],
    "additionalProperties": False,
}


def reply_schema(rules: ReplyRules) -> dict[str, Any]:
    """Structured-output schema for a subagent reply under ``rules``.

    Below the depth limit the schema also offers ``subprompts``; at the limit the
    option is simply not in the schema.
    """
    if not rules.allow_subprompts:
        return ANSWER_SCHEMA
    subprompt = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "instruction": {"type": "string", "description": "Self-contained instruction."},
            "task_type": {"type": "string", "enum": list(rules.task_types)},
            "difficulty": {"type": "string", "enum": list(DIFFICULTIES)},
            "exact_output": {"type": "boolean"},
            "needs_parent_context": {
                "type": "boolean",
                "description": "True if the sub-prompt must see the context you were given.",
            },
        },
        "required": [
            "title",
            "instruction",
            "task_type",
            "difficulty",
            "exact_output",
            "needs_parent_context",
        ],
        "additionalProperties": False,
    }
    # "subprompts" comes first on purpose: the model writes JSON fields in schema
    # order, so it decides whether to split before it has written an answer.
    return {
        "type": "object",
        "properties": {
            "subprompts": {
                "type": "array",
                "items": subprompt,
                "description": f"Empty, or 2-{rules.max_subprompts} smaller tasks to run first.",
            },
            "answer": {
                "type": "string",
                "description": "Your complete answer; empty if you listed sub-prompts.",
            },
        },
        "required": ["subprompts", "answer"],
        "additionalProperties": False,
    }

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)


def fenced_blocks(text: str) -> list[tuple[str, str]]:
    """(language, body) for every fenced code block in ``text``."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE_RE.finditer(text)]


def requirement_problem(answer: str, subtask: Subtask) -> str | None:
    """The first requirement the answer breaks, or None."""
    for language, body in fenced_blocks(answer):
        if language in ("python", "py"):
            try:
                ast.parse(body)
            except SyntaxError as exc:
                return f"python code block has a syntax error on line {exc.lineno}: {exc.msg}"
        elif language == "json":
            try:
                json.loads(body)
            except json.JSONDecodeError as exc:
                return f"json code block is not valid JSON ({exc.msg})"
    if subtask.task_type == "math" and subtask.exact_output and not re.search(r"\d", answer):
        return "an exact math answer must contain a number"
    return None


def _check_subprompts(raw: Any, answer: str, rules: ReplyRules) -> Verdict:
    """A reply that lists sub-prompts: accept it as a delegation or say why not."""
    if not rules.allow_subprompts:
        return Verdict.reject(
            FailureKind.INVALID, "sub-prompts are not allowed here (depth limit); answer directly"
        )
    if answer:
        return Verdict.reject(FailureKind.INVALID, "give either an answer or sub-prompts, not both")
    if not isinstance(raw, list):
        return Verdict.reject(FailureKind.INVALID, '"subprompts" must be a list')
    if len(raw) < 2:
        return Verdict.reject(FailureKind.INVALID, "use at least 2 sub-prompts, or answer directly")
    if len(raw) > rules.max_subprompts:
        return Verdict.reject(
            FailureKind.INVALID, f"{len(raw)} sub-prompts; the limit is {rules.max_subprompts}"
        )
    try:
        subprompts = tuple(SubPrompt.model_validate(item) for item in raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "<item>"
        return Verdict.reject(FailureKind.INVALID, f"invalid sub-prompt ({where}: {first['msg']})")
    unknown = sorted({s.task_type for s in subprompts} - set(rules.task_types))
    if unknown:
        return Verdict.reject(FailureKind.INVALID, f"sub-prompts use unknown task types {unknown}")
    return Verdict(ok=True, subprompts=subprompts)


def check_reply(
    result: GenerationResult,
    subtask: Subtask | None = None,
    rules: ReplyRules = ReplyRules(),
) -> Verdict:
    """Accept or reject one subagent reply (an answer, or a delegation if allowed)."""
    if result.stop_reason is StopReason.MAX_TOKENS:
        return Verdict.reject(FailureKind.TRUNCATED, "reply was cut off at max_tokens")
    if result.stop_reason is StopReason.REFUSAL:
        return Verdict.reject(FailureKind.REFUSED, "model refused the task")
    try:
        data = json.loads(result.text)
    except json.JSONDecodeError as exc:
        return Verdict.reject(FailureKind.INVALID, f"reply is not valid JSON ({exc.msg})")
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return Verdict.reject(FailureKind.INVALID, 'reply is not an object with a string "answer"')
    answer = data["answer"].strip()
    raw_subprompts = data.get("subprompts")
    if raw_subprompts:
        return _check_subprompts(raw_subprompts, answer, rules)
    if not answer:
        return Verdict.reject(FailureKind.INVALID, "answer is empty")
    if subtask is not None:
        problem = requirement_problem(answer, subtask)
        if problem is not None:
            return Verdict.reject(FailureKind.INVALID, problem)
    return Verdict.accept(answer)
