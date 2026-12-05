"""Benchmark graders, runner and report (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from subrouter import bench, cli
from subrouter.backend import BackendError
from subrouter.config import Settings
from subrouter.fake_backend import FakeBackend, FakeReply

TASKS = {t.id: t for t in bench.BENCH_TASKS}


@pytest.mark.parametrize("task_id", list(TASKS))
def test_reference_answers_pass_every_check(task_id: str) -> None:
    """The graders agree with the ground truth (computed in Python, see the fake answers)."""
    task = TASKS[task_id]
    correct = next(v[1] for k, v in bench._FAKE_CORRECT.items() if k in task.prompt)
    score, failed = bench.grade(task, correct)
    assert (score, failed) == (1.0, [])


@pytest.mark.parametrize(
    ("task_id", "answer", "expected_failed"),
    [
        ("capital", "Sydney", ["says Canberra"]),
        ("trains", "It arrives at 13:52.", ["13:47"]),
        ("dates", "Saturday, 285 days", ["Sunday"]),
        ("orders", "#A-1093: 4280.50\n#A-1101: 615.00\n#B-0007: 12,004.95", ["4,280.50 exact"]),
        ("tickets", "1: billing\n2: feature\n3: feature\n4: account\n5: billing", ["2 bug"]),
    ],
)
def test_wrong_answers_fail_the_right_checks(task_id: str, answer: str, expected_failed: list[str]) -> None:
    score, failed = bench.grade(TASKS[task_id], answer)
    assert failed == expected_failed
    assert score == pytest.approx(1 - len(expected_failed) / len(TASKS[task_id].checks))


def test_numbers_are_matched_with_or_without_separators() -> None:
    check = bench.contains("6434.50")
    assert check("Combined: $6,434.50") and check("combined 6434.50") and not check("6,434.05")


def test_code_grader_runs_the_tests_in_a_subprocess() -> None:
    task = TASKS["isbn"]
    broken = "```python\ndef is_valid_isbn10(s):\n    return True\n```"
    syntax_error = "```python\ndef is_valid_isbn10(s)\n    return True\n```"
    no_code = "Use the mod 11 checksum."
    for answer in (broken, syntax_error, no_code):
        assert bench.grade(task, answer)[0] == 0.0
    slow = bench.python_tests_pass("f", "f()", timeout_s=0.5)
    assert not slow("```python\ndef f():\n    while True:\n        pass\n```")


async def test_run_bench_offline_produces_one_result_per_pair(settings: Settings) -> None:
    strategies = ["routed", "direct:haiku", "direct:opus"]
    seen: list[bench.BenchResult] = []
    results = await bench.run_bench(
        settings, bench.fake_bench_backend(), strategies=strategies, max_total_usd=10,
        per_run_budget_usd=0.4, backend_name="fake", progress=seen.append,
    )
    assert len(results) == len(bench.BENCH_TASKS) * 3 == len(seen)
    by = {(r.task_id, r.strategy): r for r in results}
    assert by[("isbn", "direct:opus")].score == 1.0
    assert by[("isbn", "direct:haiku")].score == 0.0
    routed = by[("isbn", "routed")]
    assert routed.trace is not None and routed.calls == 2 and "1 subtask(s)" in routed.note
    assert all(r.cost_usd > 0 for r in results if r.strategy != "direct:haiku")
    summary = bench.summarize(results, strategies)
    assert summary["direct:opus"]["fully_correct"] == len(bench.BENCH_TASKS)


async def test_benchmark_budget_stops_new_runs_and_records_them(settings: Settings) -> None:
    results = await bench.run_bench(
        settings, bench.fake_bench_backend(), strategies=["direct:opus"], max_total_usd=0.0005,
        per_run_budget_usd=0.4, backend_name="fake",
    )
    assert not results[0].skipped
    assert any(r.skipped for r in results)
    assert all("budget" in r.note for r in results if r.skipped)


async def test_crashed_run_scores_zero_and_is_reported(settings: Settings) -> None:
    backend = FakeBackend(default=FakeReply(error=BackendError("auth failed", transient=False)))
    results = await bench.run_bench(
        settings, backend, strategies=["direct:haiku"], tasks=[TASKS["capital"]],
        max_total_usd=1, per_run_budget_usd=0.4, backend_name="fake",
    )
    assert results[0].score == 0 and results[0].error and "auth failed" in results[0].error


def test_routing_losses_are_listed() -> None:
    def r(task: str, strategy: str, score: float, cost: float, latency: float) -> bench.BenchResult:
        return bench.BenchResult(task_id=task, strategy=strategy, score=score, cost_usd=cost, latency_s=latency)

    results = [
        r("a", "routed", 0.5, 0.01, 2.0), r("a", "direct:opus", 1.0, 0.02, 1.0),
        r("b", "routed", 1.0, 0.03, 1.0), r("b", "direct:opus", 1.0, 0.02, 3.0),
        r("c", "routed", 1.0, 0.01, 1.0), r("c", "direct:opus", 0.5, 0.02, 3.0),
    ]
    losses = bench.routing_losses(results, ["routed", "direct:opus"])
    assert losses == [
        "a: lower score than direct:opus (0.50 vs 1.00)",
        "a: slower than direct:opus (2.00s vs 1.00s)",
        "b: same score as direct:opus (1.00) but cost more ($0.0300 vs $0.0200)",
    ]


async def test_report_and_files(settings: Settings, tmp_path: Path) -> None:
    strategies = ["routed", "direct:haiku"]
    results = await bench.run_bench(
        settings, bench.fake_bench_backend(), strategies=strategies, tasks=[TASKS["trains"], TASKS["capital"]],
        max_total_usd=1, per_run_budget_usd=0.4, backend_name="fake",
    )
    md_path, json_path = bench.save_results(results, strategies, tmp_path, "fake")
    text = md_path.read_text(encoding="utf-8")
    assert "FAKE BACKEND" in text and "## Where routing did worse" in text
    assert "| trains | reasoning |" in text
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["results"]) == 4 and data["meta"]["backend"] == "fake"


def test_cli_bench_fake(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["bench", "--fake", "--tasks", "capital,trains", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "FAKE benchmark" in out and "Saved:" in out
    with pytest.raises(SystemExit, match="unknown strategy"):
        cli.main(["bench", "--fake", "--strategies", "routed,direct:gpt"])
    with pytest.raises(SystemExit, match="unknown task ids"):
        cli.main(["bench", "--fake", "--tasks", "nope"])


async def test_routed_only_run_does_not_claim_no_losses(settings: Settings, tmp_path: Path) -> None:
    results = await bench.run_bench(
        settings, bench.fake_bench_backend(), strategies=["routed"], tasks=[TASKS["capital"]],
        max_total_usd=1, per_run_budget_usd=0.4, backend_name="fake",
    )
    md_path, json_path = bench.save_results(results, ["routed"], tmp_path, "fake", "lean")
    text = md_path.read_text(encoding="utf-8")
    assert "nowhere in this run" not in text and "not computed" in text
    assert "config: lean" in text and md_path.name.endswith("-fake-lean.md")
    loaded, strategies, meta = bench.load_results(json_path)
    assert strategies == ["routed"] and meta["config"] == "lean" and loaded[0].task_id == "capital"
