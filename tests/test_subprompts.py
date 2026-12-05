"""Nested sub-prompting: delegation, per-sub-prompt routing, depth limit, call
limit, failures inside sub-prompts, and the completeness guarantee."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from subrouter.backend import BackendError, GenerationRequest, GenerationResult, StopReason, Usage
from subrouter.config import Settings
from subrouter.executor import DELEGATION_GUIDE, SubtaskStatus
from subrouter.fake_backend import FakeReply
from subrouter.harness import Harness
from subrouter.verifier import FailureKind, ReplyRules, check_reply, reply_schema
from tests.plans import plan_json, subtask
from tests.world import ok, world

S = SubtaskStatus
RULES = ReplyRules(allow_subprompts=True, task_types=("general", "extraction", "math", "writing"), max_subprompts=3)


def sp(
    title: str,
    *,
    task_type: str = "general",
    difficulty: str = "low",
    exact: bool = False,
    parent_context: bool = False,
) -> dict[str, Any]:
    return {
        "title": title,
        "instruction": f"Do {title}.",
        "task_type": task_type,
        "difficulty": difficulty,
        "exact_output": exact,
        "needs_parent_context": parent_context,
    }


def delegate(*subprompts: dict[str, Any], answer: str = "") -> FakeReply:
    return FakeReply(text=json.dumps({"answer": answer, "subprompts": list(subprompts)}))


def result_of(payload: dict[str, Any]) -> GenerationResult:
    return GenerationResult(
        text=json.dumps(payload),
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=1, output_tokens=1),
        latency_s=0,
        model_name="haiku",
        api_model="claude-haiku-5-5",
    )


# -- reply checks ----------------------------------------------------------------


def test_delegation_reply_is_parsed() -> None:
    verdict = check_reply(result_of({"answer": "", "subprompts": [sp("a"), sp("b", task_type="math")]}), rules=RULES)
    assert verdict.ok and verdict.delegated
    assert [s.title for s in verdict.subprompts] == ["a", "b"]
    assert verdict.answer is None


@pytest.mark.parametrize(
    ("payload", "rules", "message"),
    [
        ({"answer": "", "subprompts": [sp("a"), sp("b")]}, ReplyRules(), "not allowed here (depth limit)"),
        ({"answer": "done", "subprompts": [sp("a"), sp("b")]}, RULES, "either an answer or sub-prompts"),
        ({"answer": "", "subprompts": [sp("a")]}, RULES, "at least 2"),
        ({"answer": "", "subprompts": [sp(str(i)) for i in range(4)]}, RULES, "4 sub-prompts; the limit is 3"),
        ({"answer": "", "subprompts": [sp("a", task_type="poetry"), sp("b")]}, RULES, "unknown task types"),
        ({"answer": "", "subprompts": [sp("a"), {"title": "b"}]}, RULES, "invalid sub-prompt"),
        ({"answer": "", "subprompts": "do it later"}, RULES, "must be a list"),
    ],
    ids=["depth-limit", "both", "only-one", "too-many", "unknown-type", "malformed", "not-a-list"],
)
def test_bad_delegations_are_rejected(payload: dict[str, Any], rules: ReplyRules, message: str) -> None:
    verdict = check_reply(result_of(payload), rules=rules)
    assert not verdict.ok and verdict.kind is FailureKind.INVALID
    assert message in verdict.detail


def test_empty_subprompt_list_is_a_normal_answer() -> None:
    verdict = check_reply(result_of({"answer": "42", "subprompts": []}), rules=RULES)
    assert verdict.ok and not verdict.delegated and verdict.answer == "42"


def test_schema_offers_subprompts_only_below_the_depth_limit() -> None:
    assert "subprompts" in reply_schema(RULES)["properties"]
    item = reply_schema(RULES)["properties"]["subprompts"]["items"]
    assert item["properties"]["task_type"]["enum"] == list(RULES.task_types)
    assert item["additionalProperties"] is False
    assert "subprompts" not in reply_schema(ReplyRules())["properties"]


# -- end to end -------------------------------------------------------------------


def calls_for(backend: Any, marker: str) -> list[GenerationRequest]:
    return [c for c in backend.calls if marker in c.instruction]


async def test_subagent_splits_its_task_and_each_subprompt_is_routed(settings: Settings) -> None:
    plan = plan_json(subtask("t1", task_type="writing", difficulty="medium", needs_user_prompt=True), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=[delegate(
            sp("pull the figures", task_type="extraction", difficulty="medium", exact=True, parent_context=True),
            sp("write a headline", task_type="writing", difficulty="low"),
        ), ok("Report: revenue 12M. Headline: Growth!")])
        .on(contains="Subtask t1.1:", replies=ok("revenue=12M"))
        .on(contains="Subtask t1.2:", replies=ok("Growth!"))
    )
    result = await Harness(settings, backend).run("THE-DOCUMENT: revenue 12M ...")
    assert result.complete
    assert result.final_answer == "Report: revenue 12M. Headline: Growth!"

    parent = result.execution.get("t1")
    assert [a.outcome for a in parent.attempts] == ["delegated", "ok"]
    child1, child2 = parent.children
    # Each sub-prompt is routed on its own labels.
    assert (child1.subtask.id, child1.model, child1.depth, child1.parent) == ("t1.1", "extract-ft", 2, "t1")
    assert (child2.subtask.id, child2.model) == ("t1.2", "haiku")
    assert "specialist for extraction" in child1.attempts[0].decision.reason

    # Context: only the sub-prompt that asked for it gets the parent's context.
    c1, c2 = calls_for(backend, "Subtask t1.1:")[0], calls_for(backend, "Subtask t1.2:")[0]
    assert "THE-DOCUMENT" in c1.full_text() and "THE-DOCUMENT" not in c2.full_text()

    # Sub-prompts are at the depth limit: no option to split again.
    assert "subprompts" not in (c1.output_schema or {})["properties"]
    assert "You may split" not in c1.system
    # The parent's first call could split; its second call could not.
    first, second = calls_for(backend, "Subtask t1:")
    assert "subprompts" in (first.output_schema or {})["properties"]
    assert "subprompts" not in (second.output_schema or {})["properties"]
    assert second.model.name == first.model.name == "sonnet"  # same model continues
    assert [c.label for c in second.context][1:] == ["subresult:t1.1 (pull the figures)", "subresult:t1.2 (write a headline)"]
    assert second.context[1].produced_by == "extract-ft"
    assert result.calls == 5  # planner + delegate + 2 sub-prompts + continuation (passthrough, no synthesis)


async def test_depth_limit_is_enforced_even_if_a_model_ignores_the_schema(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=[delegate(sp("a"), sp("b")), ok("parent done")])
        .on(contains="Subtask t1.1:", replies=[delegate(sp("x"), sp("y")), ok("a done")])  # tries to go deeper
        .on(contains="Subtask t1.2:", replies=ok("b done"))
    )
    result = await Harness(settings, backend).run("p")
    child = result.execution.get("t1.1")
    assert child.status is S.SUCCEEDED
    assert [a.outcome for a in child.attempts] == ["invalid", "ok"]
    assert "not allowed here (depth limit)" in child.attempts[0].detail
    assert child.children == []
    assert all(r.depth <= 2 for r in result.execution.all_runs())


async def test_max_depth_one_disables_subprompting(settings: Settings) -> None:
    flat = settings.model_copy(update={"executor": settings.executor.model_copy(update={"max_depth": 1})})
    plan = plan_json(subtask("t1"), decompose=False)
    backend = world(plan).on(contains="Subtask t1:", replies=[delegate(sp("a"), sp("b")), ok("direct")])
    result = await Harness(flat, backend).run("p")
    run = result.execution.get("t1")
    assert [a.outcome for a in run.attempts] == ["invalid", "ok"] and run.children == []
    assert DELEGATION_GUIDE.strip()[:20] not in backend.calls[1].system


async def test_delegation_policy_changes_only_the_guidance(settings: Settings) -> None:
    from subrouter.executor import PREFER_DELEGATION_GUIDE

    plan = plan_json(subtask("t1"), decompose=False)
    for policy, guide in (("when_useful", DELEGATION_GUIDE), ("prefer", PREFER_DELEGATION_GUIDE)):
        backend = world(plan).on(contains="Subtask t1:", replies=ok("done"))
        await Harness(settings, backend, delegation=policy).run("p")
        system = calls_for(backend, "Subtask t1:")[0].system
        assert guide.format(max_subprompts=settings.executor.max_subprompts) in system
    with pytest.raises(Exception, match="delegation"):
        Harness(settings, backend, delegation="always")


async def test_parent_cannot_delegate_twice(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=[delegate(sp("a"), sp("b")), delegate(sp("c"), sp("d")), ok("final")])
        .on(contains="Subtask t1.", replies=ok("piece"))
    )
    result = await Harness(settings, backend).run("p")
    run = result.execution.get("t1")
    assert [a.outcome for a in run.attempts] == ["delegated", "invalid", "ok"]
    assert len(run.children) == 2


async def test_failed_subprompt_is_reported_even_when_the_parent_succeeds(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=[delegate(sp("first"), sp("second")), ok("partial answer")])
        .on(contains="Subtask t1.1:", replies=ok("first done"))
        .on(contains="Subtask t1.2:", replies=FakeReply(error=BackendError("down", transient=False)))
    )
    result = await Harness(settings, backend).run("p")
    assert result.execution.get("t1").status is S.SUCCEEDED
    assert result.execution.get("t1.2").status is S.FAILED
    assert not result.complete
    # The parent was told what is missing ...
    continuation = calls_for(backend, "Subtask t1:")[1].instruction
    assert "did not complete" in continuation and "t1.2 (second): failed" in continuation
    # ... and the final answer names it, whatever the parent wrote.
    assert result.final_answer.startswith("partial answer")
    assert "Incomplete: 1 of 3 subtasks and sub-prompts did not complete." in result.final_answer
    assert 't1.2 (sub-prompt of t1) "second": FAILED' in result.final_answer


async def test_call_limit_covers_subprompts(settings: Settings) -> None:
    plan = plan_json(subtask("t1"), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", replies=[delegate(sp("a"), sp("b"), sp("c")), ok("final")])
        .on(contains="Subtask t1.", replies=ok("piece"))
    )
    # planner + delegate + 1 sub-prompt = 3; the other sub-prompts and the continuation are blocked.
    result = await Harness(settings, backend, max_total_calls=3).run("p")
    assert result.calls == 3 and len(backend.calls) == 3
    statuses = sorted(r.status.value for r in result.execution.get("t1").children)
    assert statuses == ["skipped", "skipped", "succeeded"]
    parent = result.execution.get("t1")
    assert parent.status is S.FAILED and "call limit" in parent.detail
    assert result.execution.all_terminal
    for run in result.execution.not_succeeded:
        assert run.subtask.id in result.final_answer


async def test_parent_escalation_after_delegation_keeps_the_results(settings: Settings) -> None:
    plan = plan_json(subtask("t1", difficulty="low"), decompose=False)
    backend = (
        world(plan)
        .on(contains="Subtask t1:", model="haiku", replies=[
            delegate(sp("a"), sp("b")),
            FakeReply(text="", stop_reason=StopReason.REFUSAL),
        ])
        .on(contains="Subtask t1:", model="sonnet", replies=ok("sonnet finished it"))
        .on(contains="Subtask t1.", replies=ok("piece"))
    )
    result = await Harness(settings, backend).run("p")
    run = result.execution.get("t1")
    assert run.status is S.SUCCEEDED and run.model == "sonnet"
    sonnet_call = backend.calls_to("sonnet")[-1]
    assert any(c.label.startswith("subresult:t1.1") for c in sonnet_call.context)


@pytest.mark.parametrize("seed", range(30))
async def test_completeness_with_subprompts_randomized(settings: Settings, seed: int) -> None:
    rng = random.Random(1000 + seed)
    n = rng.randint(1, 4)
    ids = [f"t{i}" for i in range(1, n + 1)]
    subtasks = [subtask(tid, depends_on=rng.sample(ids[:i], k=rng.randint(0, min(1, i)))) for i, tid in enumerate(ids)]

    def behaviour() -> FakeReply:
        return rng.choice(
            [
                ok("fine"),
                FakeReply(text="not json"),
                FakeReply(text="", stop_reason=StopReason.REFUSAL),
                FakeReply(error=BackendError("boom", transient=False)),
            ]
        )

    backend = world(plan_json(*subtasks, decompose=n > 1))
    for tid in ids:
        k = rng.randint(2, 3)
        if rng.random() < 0.6:
            backend.on(contains=f"Subtask {tid}:", replies=[delegate(*(sp(f"{tid}-{j}") for j in range(k))), behaviour()])
            for j in range(1, k + 1):
                backend.on(contains=f"Subtask {tid}.{j}:", replies=behaviour())
        else:
            backend.on(contains=f"Subtask {tid}:", replies=behaviour())

    max_calls = rng.randint(3, 30)
    result = await Harness(settings, backend, max_total_calls=max_calls).run("random")
    assert result.execution.all_terminal
    assert result.calls <= max_calls
    for run in result.execution.all_runs():
        assert run.depth <= settings.executor.max_depth
        if run.status is not S.SUCCEEDED:
            assert f"{run.subtask.id}" in result.final_answer
            assert run.status.value.upper() in result.final_answer
    assert result.complete == ("Incomplete:" not in result.final_answer)
