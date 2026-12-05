"""Inter-prompt routing: per-turn decisions, switching cost, policies, failures."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from subrouter import cli
from subrouter.backend import BackendError, GenerationRequest, StopReason
from subrouter.config import Settings
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.session import (
    CHAT_SYSTEM_PROMPT,
    ChatSession,
    TurnLabels,
    parse_script,
    render_session_report,
    session_trace,
)

LOW = TurnLabels("general", "low", False, "given")
MEDIUM = TurnLabels("general", "medium", False, "given")
HIGH = TurnLabels("reasoning", "high", True, "given")


def is_chat(request: GenerationRequest) -> bool:
    return request.system == CHAT_SYSTEM_PROMPT


def chat_backend(**per_model: FakeReply | list[FakeReply]) -> FakeBackend:
    backend = FakeBackend(default=FakeReply(text="reply"))
    for model, replies in per_model.items():
        backend.on(model=model, matcher=is_chat, replies=replies)
    return backend


async def test_model_is_re_decided_every_turn(settings: Settings) -> None:
    session = ChatSession(settings, chat_backend())
    await session.send("hi", labels=LOW)
    await session.send("prove it", labels=HIGH)
    await session.send("thanks, summarize", labels=LOW)
    actions = [(t.model, t.decision.action) for t in session.turns if t.decision]
    assert actions == [("haiku", "start"), ("opus", "switch_up"), ("haiku", "switch")]
    up = session.turns[1].decision
    assert up is not None and "haiku cannot take this turn (tier 1 < required 3)" in up.reason
    down = session.turns[2].decision
    assert down is not None and "switch opus -> haiku" in down.reason and "re-read" in down.reason


async def test_long_history_makes_staying_cheaper_than_a_cheaper_model(settings: Settings) -> None:
    """Re-reading 200K history tokens on Haiku (long-prompt rate, cache write) costs more
    over the horizon than reading them from Sonnet's cache. A KV transfer would flip it."""
    backend = chat_backend(sonnet=FakeReply(text="long answer", input_tokens=200_000, output_tokens=500))
    session = ChatSession(settings, backend)
    await session.send("read this long document", labels=MEDIUM)
    second = await session.send("a small follow-up", labels=LOW)
    decision = second.decision
    assert decision is not None
    assert decision.history_tokens == 200_500  # measured: previous prompt + reply
    assert (decision.model, decision.action) == ("sonnet", "stay")
    assert "which would first re-read 200,500 history tokens" in decision.reason
    assert decision.whatif_model == "haiku"  # with cheap transfer, switching down would pay
    options = {o.model: o for o in decision.options}
    assert options["haiku"].history_cost_usd > options["sonnet"].history_cost_usd


async def test_history_is_append_only_and_cached(settings: Settings) -> None:
    backend = chat_backend()
    session = ChatSession(settings, backend)
    for message, labels in (("one", LOW), ("two", HIGH), ("three", LOW)):
        await session.send(message, labels=labels)
    calls = [c for c in backend.calls if is_chat(c)]
    assert all(c.cache_context for c in calls)
    assert [len(c.context) for c in calls] == [0, 2, 4]
    assert calls[2].context[:2] == calls[1].context  # earlier turns are never rewritten
    assert [i.produced_by for i in calls[2].context] == [None, "haiku", None, "opus"]


async def test_first_turn_policy_keeps_the_first_model(settings: Settings) -> None:
    labeller = FakeBackend(default=FakeReply(text="ok")).on(
        matcher=lambda r: not is_chat(r),
        replies=FakeReply(text=json.dumps({"task_type": "general", "difficulty": "low", "exact_output": False})),
    )
    session = ChatSession(settings, labeller, policy="first_turn")
    await session.send("hi")
    await session.send("prove something hard")
    assert [t.model for t in session.turns] == ["haiku", "haiku"]
    assert sum(1 for c in labeller.calls if not is_chat(c)) == 1  # labelled once, like first-turn routers
    second = session.turns[1].decision
    assert second is not None and second.labels.source == "not needed" and second.whatif_model is None


async def test_first_turn_policy_flags_turns_below_the_required_tier(settings: Settings) -> None:
    session = ChatSession(settings, chat_backend(), policy="first_turn")
    await session.send("hi", labels=LOW)
    await session.send("prove it", labels=HIGH)
    second = session.turns[1].decision
    assert second is not None and second.model == "haiku" and second.below_required_tier
    assert "below the required tier 3" in second.reason


async def test_fixed_policy_never_labels_or_switches(settings: Settings) -> None:
    backend = chat_backend()
    session = ChatSession(settings, backend, policy="fixed", fixed_model="opus")
    await session.send("hi")
    await session.send("more")
    assert [t.model for t in session.turns] == ["opus", "opus"]
    assert all(is_chat(c) for c in backend.calls)
    with pytest.raises(ValueError, match="needs fixed_model"):
        ChatSession(settings, backend, policy="fixed")
    with pytest.raises(KeyError):
        ChatSession(settings, backend, policy="fixed", fixed_model="gpt")


@pytest.mark.parametrize(
    "labeller_reply",
    [
        FakeReply(text="not json"),
        FakeReply(text=json.dumps({"task_type": "poetry", "difficulty": "low", "exact_output": False})),
        FakeReply(error=BackendError("down", transient=True)),
    ],
    ids=["not-json", "unknown-type", "error"],
)
async def test_labeller_failure_falls_back(settings: Settings, labeller_reply: FakeReply) -> None:
    backend = FakeBackend(default=FakeReply(text="reply")).on(matcher=lambda r: not is_chat(r), replies=labeller_reply)
    session = ChatSession(settings, backend)
    record = await session.send("hello")
    assert record.status == "ok"
    assert record.decision is not None and record.decision.labels.source == "fallback"
    assert record.model == "sonnet"  # fallback labels are medium difficulty


async def test_failed_reply_escalates_and_failed_turns_leave_history(settings: Settings) -> None:
    backend = chat_backend(
        haiku=FakeReply(text="cut", stop_reason=StopReason.MAX_TOKENS),
        sonnet=[FakeReply(text="sonnet ok"), FakeReply(error=BackendError("bad", transient=False))],
        opus=FakeReply(error=BackendError("bad", transient=False)),
    )
    session = ChatSession(settings, backend)
    first = await session.send("hi", labels=LOW)
    assert first.status == "ok" and first.model == "sonnet"
    assert [a.outcome for a in first.attempts] == ["truncated", "ok"]
    second = await session.send("again", labels=MEDIUM)
    assert second.status == "failed" and "tried sonnet -> opus" in second.detail
    third = await session.send("third", labels=LOW)
    chat_calls = [c for c in backend.calls if is_chat(c)]
    assert [i.text for i in chat_calls[-1].context] == ["hi", "sonnet ok"]  # the failed turn is not history
    assert third.turn == 3


async def test_budget_skips_a_turn(settings: Settings) -> None:
    session = ChatSession(settings, chat_backend(), budget_usd=0.0001)
    record = await session.send("prove it", labels=HIGH)
    assert record.status == "skipped" and "budget" in record.detail
    assert record.attempts == []


def test_parse_script() -> None:
    script = "Hi\n>>> check: Tokyo\n---\nSecond turn\nline two\n---\n\n"
    assert parse_script(script) == [("Hi", ("Tokyo",)), ("Second turn\nline two", ())]


async def test_trace_and_report(settings: Settings) -> None:
    backend = chat_backend(sonnet=FakeReply(text="Tokyo answer", input_tokens=200_000, output_tokens=500))
    session = ChatSession(settings, backend)
    await session.send("first", labels=MEDIUM, checks=["tokyo"])
    await session.send("second", labels=LOW)
    trace = json.loads(json.dumps(session_trace(session, backend="fake")))
    totals = trace["totals"]
    assert totals["turns_ok"] == 2 and totals["checks_passed"] == 1 and totals["whatif_differs"] == 1
    assert trace["turns"][1]["decision"]["options"][0]["horizon_cost_usd"] > 0
    text = render_session_report(trace, explain=True)
    assert "stay on sonnet" in text and "with KV-cache transfer (what-if, not implemented): would use haiku" in text
    assert "over horizon" in text


def test_cli_chat_compare_fake(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "chat.txt"
    script.write_text("Hi\n---\nPlease prove this.\n---\nTranslate it.\n", encoding="utf-8")
    assert cli.main(["chat", "--file", str(script), "--fake", "--policy", "compare", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for policy in ("per_turn", "first_turn", "fixed:haiku", "fixed:opus"):
        assert f"| {policy} |" in out
    saved = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert len(saved["sessions"]) == 4
    with pytest.raises(SystemExit, match="--policy"):
        cli.main(["chat", "--file", str(script), "--fake", "--policy", "sometimes"])

