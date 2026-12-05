"""Trace contents, the text report, and the CLI commands (all offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from subrouter import cli
from subrouter.config import Settings
from subrouter.demo import DEMO_PROMPT, demo_backend
from subrouter.harness import Harness
from subrouter.report import render_report
from subrouter.trace import build_trace, load_trace, write_trace


@pytest.fixture
async def demo_trace(settings: Settings) -> dict[str, object]:
    result = await Harness(settings, demo_backend()).run(DEMO_PROMPT)
    return build_trace(result, backend="fake")


async def test_trace_records_every_call_with_model_reason_and_cost(demo_trace: dict[str, object]) -> None:
    trace = json.loads(json.dumps(demo_trace))  # must be plain JSON
    subtasks = {s["id"]: s for s in trace["subtasks"]}
    assert [s["model"] for s in trace["subtasks"]] == ["extract-ft", "sonnet", "sonnet", "sonnet"]

    for s in trace["subtasks"]:
        assert s["status"] == "succeeded"
        for attempt in s["attempts"]:
            for key in ("model", "outcome", "input_tokens", "output_tokens", "cost_usd", "latency_s"):
                assert key in attempt
            assert attempt["route"]["reason"]
            assert len(attempt["route"]["candidates"]) == 4

    t1_attempt = subtasks["t1"]["attempts"][0]
    assert t1_attempt["stand_in"] is True and "specialist for extraction" in t1_attempt["route"]["reason"]

    t3 = subtasks["t3"]
    assert [a["outcome"] for a in t3["attempts"]] == ["truncated", "truncated", "ok"]
    assert [a["max_tokens"] for a in t3["attempts"]] == [8000, 16000, 16000]
    assert t3["retries"] == 1 and t3["escalations"] == 1
    assert "haiku failed: truncated" in t3["attempts"][2]["route"]["escalation_reason"]

    t2 = subtasks["t2"]
    assert [a["outcome"] for a in t2["attempts"]] == ["delegated", "ok"]
    assert t2["attempts"][0]["detail"] == "created 2 sub-prompts: t2.1, t2.2"
    assert [c["label"] for c in t2["context"]] == ["result:t1 (Extract line items)"]
    assert t2["context"][0]["produced_by"] == "extract-ft"
    # The second t2 call receives its sub-prompts' results.
    second_call_labels = [c["label"] for c in t2["attempts"][1]["context"]]
    assert second_call_labels[1:] == ["subresult:t2.1 (Total for NW-1042)", "subresult:t2.2 (Total for NW-1077)"]

    children = {c["id"]: c for c in t2["children"]}
    assert set(children) == {"t2.1", "t2.2"}
    for child in children.values():
        assert child["parent"] == "t2" and child["depth"] == 2 and child["status"] == "succeeded"
        assert child["children"] == []
        assert child["attempts"][0]["route"]["reason"]  # every sub-prompt is routed with a reason
    assert [a["outcome"] for a in children["t2.2"]["attempts"]] == ["invalid", "ok"]

    totals = trace["totals"]
    assert totals["calls"] == 12  # planner + t1 + t2(2) + t2.1 + t2.2(2) + t3(3) + t4 + synthesis
    assert (totals["subtasks"], totals["subprompts"], totals["max_depth_reached"]) == (4, 2, 2)
    assert totals["retries"] == 2 and totals["escalations"] == 1
    assert totals["status_counts"]["succeeded"] == 6

    def every_attempt(runs: list[dict[str, object]]) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        for r in runs:
            found.extend(r["attempts"])  # type: ignore[arg-type]
            found.extend(every_attempt(r["children"]))  # type: ignore[arg-type]
        return found

    all_costs = (
        sum(a["cost_usd"] for a in trace["planner"]["attempts"])
        + sum(a["cost_usd"] for a in every_attempt(trace["subtasks"]))  # type: ignore[misc]
        + trace["synthesis"]["cost_usd"]
    )
    assert totals["cost_usd"] == pytest.approx(all_costs)
    reprefill = totals["reprefill_est_tokens"]
    assert reprefill["prompt_tokens"] > 0 and reprefill["cross_model_tokens"] > 0
    assert trace["planner"]["layers"] == [["t1", "t3"], ["t2"], ["t4"]]


async def test_report_and_saved_trace_round_trip(demo_trace: dict[str, object], tmp_path: Path) -> None:
    path = write_trace(demo_trace, tmp_path)
    loaded = load_trace(path)
    text = render_report(loaded, explain=True)
    assert "backend: fake" in text and "COMPLETE" in text
    assert "runs as: [t1, t3] -> [t2] -> [t4]" in text
    assert "SUCCEEDED on extract-ft [STAND-IN]" in text
    assert "escalated because: haiku failed: truncated" in text
    assert "created 2 sub-prompts: t2.1, t2.2" in text
    assert "| t2.1  Total for NW-1042  [math | low | exact]  (sub-prompt of t2, depth 2)" in text
    assert "given its sub-prompts' results: subresult:t2.1 (from sonnet), subresult:t2.2 (from sonnet)" in text
    assert "4 subtasks + 2 sub-prompts (max depth 2)" in text
    assert "required tier" in text  # --explain shows candidate tables
    assert text == render_report(demo_trace, explain=True)


def test_cli_demo_writes_a_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo", "--trace-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "FINAL ANSWER" in out and "Trace:" in out
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert cli.main(["trace", str(files[0])]) == 0
    assert "FINAL ANSWER" in capsys.readouterr().out


def test_cli_route_and_models(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["route", "--task-type", "extraction", "--difficulty", "medium", "--exact"]) == 0
    out = capsys.readouterr().out
    assert "extract-ft [STAND-IN]: specialist for extraction" in out
    assert "If it fails, escalation goes to: sonnet" in out
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "extract-ft [STAND-IN]" in out and "Not a finetuned model" in out


def test_cli_real_run_refuses_without_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("subrouter.anthropic_backend.credentials_source", lambda: None)
    with pytest.raises(SystemExit) as info:
        cli.main(["run", "hello"])
    assert "no Anthropic API credentials found" in str(info.value)
    assert "Nothing was sent" in str(info.value)


def test_cli_bad_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("task_types = [", encoding="utf-8")
    assert cli.main(["--config", str(bad), "models"]) == 2
    assert "not valid TOML" in capsys.readouterr().err
