"""Reply checks: mechanical and requirement-driven."""

from __future__ import annotations

import json

import pytest

from subrouter.backend import GenerationResult, StopReason, Usage
from subrouter.plan import Subtask
from subrouter.verifier import FailureKind, check_reply, fenced_blocks


def reply(answer: str | None = None, *, text: str | None = None, stop: StopReason = StopReason.END_TURN) -> GenerationResult:
    return GenerationResult(
        text=text if text is not None else json.dumps({"answer": answer}),
        stop_reason=stop,
        usage=Usage(input_tokens=1, output_tokens=1),
        latency_s=0.0,
        model_name="haiku",
        api_model="claude-haiku-5-5",
    )


def task(task_type: str = "general", *, exact: bool = False) -> Subtask:
    return Subtask(
        id="t1",
        title="T",
        instruction="Do it.",
        task_type=task_type,
        difficulty="low",
        exact_output=exact,
        needs_user_prompt=False,
    )


@pytest.mark.parametrize(
    ("result", "kind", "detail"),
    [
        (reply("x", stop=StopReason.MAX_TOKENS), FailureKind.TRUNCATED, "cut off"),
        (reply("x", stop=StopReason.REFUSAL), FailureKind.REFUSED, "refused"),
        (reply(text="no json here"), FailureKind.INVALID, "not valid JSON"),
        (reply(text='{"result": "x"}'), FailureKind.INVALID, 'string "answer"'),
        (reply(text='["answer"]'), FailureKind.INVALID, 'string "answer"'),
        (reply("   "), FailureKind.INVALID, "empty"),
    ],
    ids=["truncated", "refused", "not-json", "wrong-key", "not-object", "empty"],
)
def test_mechanical_rejections(result: GenerationResult, kind: FailureKind, detail: str) -> None:
    verdict = check_reply(result)
    assert not verdict.ok and verdict.kind is kind and detail in verdict.detail


def test_good_reply_is_accepted_and_trimmed() -> None:
    verdict = check_reply(reply("  Paris  "), task())
    assert verdict.ok and verdict.answer == "Paris"


def test_python_block_must_parse() -> None:
    bad = "Here:\n```python\ndef f(:\n    return 1\n```"
    good = "Here:\n```python\ndef f():\n    return 1\n```"
    verdict = check_reply(reply(bad), task("code", exact=True))
    assert verdict.kind is FailureKind.INVALID and "syntax error on line 1" in verdict.detail
    assert check_reply(reply(good), task("code", exact=True)).ok


def test_json_block_must_parse() -> None:
    verdict = check_reply(reply('```json\n{"a": 1,}\n```'), task("extraction"))
    assert verdict.kind is FailureKind.INVALID and "json code block" in verdict.detail
    assert check_reply(reply('```json\n{"a": 1}\n```'), task("extraction")).ok


def test_exact_math_needs_a_number() -> None:
    assert check_reply(reply("forty-two"), task("math", exact=True)).kind is FailureKind.INVALID
    assert check_reply(reply("42"), task("math", exact=True)).ok
    assert check_reply(reply("forty-two"), task("math", exact=False)).ok


def test_other_languages_and_prose_are_not_judged() -> None:
    js = "```javascript\nconst x = ;\n```"
    assert check_reply(reply(js), task("code")).ok
    assert fenced_blocks("a\n```py\nx = 1\n```\nb\n```\nplain\n```") == [("py", "x = 1\n"), ("", "plain\n")]
