"""A small benchmark: routed harness vs always-small vs always-large.

Strategies
- ``routed``: the full harness (planner, router, subagents, sub-prompts,
  verifier, synthesizer) with the default config.
- ``direct:<model>``: one plain call to that registry model with the prompt. This
  is what you would do without a router: always the small model, or always the
  large one.

Each task has deterministic graders that check only what can be checked
automatically (numbers, dates, exact strings, unit tests for code). The score of
a run is the fraction of checks it passes. Cost comes from the API's token usage
and the registry prices; latency is wall-clock time for the whole strategy.

Limits, stated plainly: 8 tasks, one run per (task, strategy), no confidence
intervals; graders ignore writing quality. Ground truth was computed in Python,
not taken from a model.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from subrouter.backend import GenerationRequest, ModelBackend, StopReason, usage_cost
from subrouter.config import PROJECT_ROOT, Settings
from subrouter.demo import DEMO_PROMPT
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.harness import Harness
from subrouter.trace import build_trace
from subrouter.verifier import fenced_blocks

DIRECT_SYSTEM_PROMPT = "Answer the user's request completely and accurately."


# -- graders ---------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    description: str
    passes: Callable[[str], bool]


def _norm(text: str) -> str:
    """Lower-case, drop thousands separators and currency signs, squeeze spaces."""
    return " ".join(text.lower().replace(",", "").replace("$", "").split())


def contains(*needles: str) -> Callable[[str], bool]:
    """True if any needle appears (after normalising both sides)."""
    return lambda answer: any(_norm(n) in _norm(answer) for n in needles)


def contains_verbatim(*needles: str) -> Callable[[str], bool]:
    """True if any needle appears exactly (only whitespace is squeezed)."""
    return lambda answer: any(" ".join(n.split()) in " ".join(answer.split()) for n in needles)


def numbered_label(number: int, label: str) -> Callable[[str], bool]:
    pattern = re.compile(rf"(?im)^\W*{number}\b.*\b{re.escape(label)}\b")
    return lambda answer: bool(pattern.search(answer))


def python_tests_pass(function_name: str, tests: str, timeout_s: float = 10.0) -> Callable[[str], bool]:
    """Run the answer's Python code block plus ``tests`` in an isolated subprocess.

    This executes model-written code on this machine: isolated mode (-I), a temp
    directory, a timeout, and only the code block that defines ``function_name``.
    """

    def check(answer: str) -> bool:
        blocks = [body for lang, body in fenced_blocks(answer) if lang in ("python", "py")]
        code = next((b for b in blocks if f"def {function_name}" in b), None)
        if code is None:
            return False
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "solution_test.py"
            script.write_text(code + "\n\n" + tests + "\n", encoding="utf-8")
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    cwd=tmp,
                    capture_output=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False
        return completed.returncode == 0

    return check


@dataclass(frozen=True)
class BenchTask:
    id: str
    category: str
    prompt: str
    checks: tuple[Check, ...]


def grade(task: BenchTask, answer: str) -> tuple[float, list[str]]:
    """(score in [0, 1], descriptions of the checks that failed)."""
    failed = [c.description for c in task.checks if not c.passes(answer)]
    return 1 - len(failed) / len(task.checks), failed


REVIEWS_PROMPT = (PROJECT_ROOT / "examples" / "reviews.txt").read_text(encoding="utf-8")

BENCH_TASKS: tuple[BenchTask, ...] = (
    BenchTask(
        id="capital",
        category="simple fact",
        prompt="What is the capital city of Australia? Reply with just the city name.",
        checks=(Check("says Canberra", contains("canberra")),),
    ),
    BenchTask(
        id="invoices",
        category="multi-part: extraction + math + dates",
        prompt=DEMO_PROMPT + "\n\nWrite all dates as YYYY-MM-DD.",
        checks=(
            Check("NW-1042 total 4,722.00", contains("4722.00", "4722")),
            Check("NW-1077 total 1,712.50", contains("1712.50", "1712.5")),
            Check("combined 6,434.50", contains("6434.50", "6434.5")),
            Check("NW-1042 due 2026-12-03", contains("2026-12-03")),
            Check("NW-1042 discount by 2026-11-13", contains("2026-11-13")),
            Check("NW-1077 due 2027-01-03", contains("2027-01-03")),
        ),
    ),
    BenchTask(
        id="orders",
        category="exact extraction",
        prompt=(
            "Order log: #A-1093 shipped to Oslo, total NOK 4,280.50. #A-1101 cancelled "
            "(refund NOK 615.00). #B-0007 shipped to Bergen, total NOK 12,004.95.\n\n"
            "List each order ID with its amount, exactly as written in the log, one per "
            "line as `<id>: <amount>`."
        ),
        checks=(
            Check("#A-1093 exact", contains_verbatim("#A-1093")),
            Check("4,280.50 exact", contains_verbatim("4,280.50")),
            Check("#A-1101 exact", contains_verbatim("#A-1101")),
            Check("615.00 exact", contains_verbatim("615.00")),
            Check("#B-0007 exact", contains_verbatim("#B-0007")),
            Check("12,004.95 exact", contains_verbatim("12,004.95")),
        ),
    ),
    BenchTask(
        id="isbn",
        category="code",
        prompt=(
            "Write a Python function is_valid_isbn10(s: str) -> bool that returns True for a "
            "valid ISBN-10 and False otherwise. Hyphens may appear and are ignored; the last "
            "character may be 'X' (value 10); anything else is invalid. Put the code in one "
            "```python block."
        ),
        checks=(
            Check(
                "unit tests pass",
                python_tests_pass(
                    "is_valid_isbn10",
                    "assert is_valid_isbn10('0-306-40615-2')\n"
                    "assert is_valid_isbn10('080442957X')\n"
                    "assert is_valid_isbn10('3-598-21508-8')\n"
                    "assert not is_valid_isbn10('0-306-40615-3')\n"
                    "assert not is_valid_isbn10('12345')\n"
                    "assert not is_valid_isbn10('X123456789')",
                ),
            ),
        ),
    ),
    BenchTask(
        id="dates",
        category="date reasoning",
        prompt=(
            "What day of the week is 2026-03-15? And how many days are there from 2026-03-15 "
            "to 2026-12-25 (count 2026-12-25 but not 2026-03-15)?"
        ),
        checks=(
            Check("Sunday", contains("sunday")),
            Check("285 days", contains("285")),
        ),
    ),
    BenchTask(
        id="reviews",
        category="multi-part, per-item work",
        prompt=REVIEWS_PROMPT,
        checks=(
            Check("Priya 2026-10-02", lambda a: "Priya" in a and "2026-10-02" in a),
            Check("Tom 2026-10-11", lambda a: "Tom" in a and "2026-10-11" in a),
            Check("Lena 2026-10-20", lambda a: "Lena" in a and "2026-10-20" in a),
            Check(
                "review A sentence verbatim",
                contains_verbatim("the lid hinge snapped after two weeks", "Support took 9 days to reply"),
            ),
            Check(
                "review B sentence verbatim",
                contains_verbatim("Love the temperature presets", "The 80 C setting is perfect for green tea"),
            ),
            Check(
                "review C sentence verbatim",
                contains_verbatim("Water tastes like plastic for the first few uses", "Returned it"),
            ),
        ),
    ),
    BenchTask(
        id="tickets",
        category="classification",
        prompt=(
            "Label each support ticket with exactly one of: billing, bug, feature, account. "
            "Answer one line per ticket as `<number>: <label>`.\n"
            "1. I was charged twice for my March subscription.\n"
            "2. The export button crashes the app on Android 15.\n"
            "3. Could you add a dark mode to the dashboard?\n"
            "4. I can't log in after resetting my password.\n"
            "5. Please refund the duplicate charge from April 2."
        ),
        checks=(
            Check("1 billing", numbered_label(1, "billing")),
            Check("2 bug", numbered_label(2, "bug")),
            Check("3 feature", numbered_label(3, "feature")),
            Check("4 account", numbered_label(4, "account")),
            Check("5 billing", numbered_label(5, "billing")),
        ),
    ),
    BenchTask(
        id="trains",
        category="reasoning",
        prompt=(
            "Train A leaves at 09:40 and arrives at 14:05 the same day. Train B leaves at "
            "10:15 on the same route and travels 25% faster than train A. At what time does "
            "train B arrive? Give the time as HH:MM."
        ),
        checks=(Check("13:47", contains("13:47")),),
    ),
)


# -- a fake world, to exercise the pipeline offline --------------------------------

_FAKE_CORRECT: dict[str, tuple[str, str, str]] = {
    # keyword in prompt: (task_type for the fake planner, correct answer, small-model answer)
    "capital city of Australia": ("general", "Canberra", "Canberra"),
    "Northwind": (
        "math",
        "NW-1042: $4,722.00, due 2026-12-03 (2% off by 2026-11-13). NW-1077: $1,712.50, due "
        "2027-01-03. Combined $6,434.50.",
        "NW-1042: $4,722.00, due 2026-12-03. NW-1077: $1,712.50, due 2027-01-04. Combined $6,434.50.",
    ),
    "Order log": (
        "extraction",
        "#A-1093: NOK 4,280.50\n#A-1101: NOK 615.00\n#B-0007: NOK 12,004.95",
        "#A-1093: NOK 4,280.50\n#A-1101: NOK 615.00\n#B-0007: NOK 12,004.95",
    ),
    "is_valid_isbn10": (
        "code",
        "```python\ndef is_valid_isbn10(s: str) -> bool:\n    s = s.replace('-', '')\n"
        "    if len(s) != 10:\n        return False\n    total = 0\n    for i, c in enumerate(s):\n"
        "        if c == 'X' and i == 9:\n            v = 10\n        elif c.isdigit():\n"
        "            v = int(c)\n        else:\n            return False\n"
        "        total += v * (10 - i)\n    return total % 11 == 0\n```",
        "```python\ndef is_valid_isbn10(s: str) -> bool:\n    return len(s.replace('-', '')) == 10\n```",
    ),
    "day of the week": ("reasoning", "Sunday; 285 days.", "Saturday; 285 days."),
    "Model X kettle": (
        "extraction",
        'Priya, 2026-10-02, mixed: "Boils fast, but the lid hinge snapped after two weeks."\n'
        'Tom, 2026-10-11, positive: "Love the temperature presets."\n'
        'Lena, 2026-10-20, negative: "Water tastes like plastic for the first few uses."\n'
        "Fix the lid hinge first.",
        "Priya (2026-10-02) mixed; Tom (2026-10-11) positive; Lena (2026-10-20) negative.",
    ),
    "support ticket": (
        "classification",
        "1: billing\n2: bug\n3: feature\n4: account\n5: billing",
        "1: billing\n2: bug\n3: feature\n4: account\n5: billing",
    ),
    "Train A": ("reasoning", "13:47", "13:52"),
}


def _fake_lookup(text: str) -> tuple[str, str, str]:
    for keyword, entry in _FAKE_CORRECT.items():
        if keyword in text:
            return entry
    return ("general", "I don't know.", "I don't know.")


def fake_bench_backend() -> FakeBackend:
    """Scripted answers: the 'small' model is wrong on a few tasks. Measures nothing real."""

    def respond(request: GenerationRequest) -> FakeReply:
        task_type, correct, small = _fake_lookup(request.full_text())
        if "subtasks" in (request.output_schema or {}).get("properties", {}):  # planner
            plan = {
                "decompose": False,
                "reason": "fake planner: one subtask",
                "subtasks": [
                    {
                        "id": "t1",
                        "title": "Answer",
                        "instruction": "Answer the user's request.",
                        "task_type": task_type,
                        "difficulty": "low",
                        "exact_output": task_type in ("math", "code", "extraction"),
                        "needs_user_prompt": True,
                        "depends_on": [],
                    }
                ],
            }
            return FakeReply(text=json.dumps(plan))
        answer = small if request.model.tier == 1 and not request.model.is_specialist else correct
        if request.output_schema is not None:  # a subagent
            return FakeReply(text=json.dumps({"answer": answer}))
        return FakeReply(text=answer)  # a direct call

    return FakeBackend(default=respond)


# -- running ----------------------------------------------------------------------


@dataclass
class BenchResult:
    task_id: str
    strategy: str
    score: float = 0.0
    failed_checks: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    calls: int = 0
    models: list[str] = field(default_factory=list)
    note: str = ""
    error: str | None = None
    skipped: bool = False
    answer: str = ""
    trace: dict[str, Any] | None = None  # routed runs only


async def _run_direct(
    settings: Settings, backend: ModelBackend, model_name: str, prompt: str
) -> tuple[str, float, int, list[str], str]:
    spec = settings.registry().get(model_name)
    request = GenerationRequest(
        model=spec,
        system=DIRECT_SYSTEM_PROMPT,
        instruction=prompt,
        max_tokens=settings.executor.max_output_tokens_cap,
    )
    async with asyncio.timeout(settings.executor.call_timeout_s):
        result = await backend.generate(request)
    cost = usage_cost(spec, result.usage)
    note = "" if result.stop_reason is StopReason.END_TURN else f"stop_reason={result.stop_reason.value}"
    return result.text, cost, 1, [spec.name], note


async def run_one(
    settings: Settings,
    backend: ModelBackend,
    task: BenchTask,
    strategy: str,
    *,
    per_run_budget_usd: float,
    backend_name: str,
) -> BenchResult:
    out = BenchResult(task_id=task.id, strategy=strategy)
    started = time.perf_counter()
    try:
        if strategy == "routed":
            harness = Harness(settings, backend, budget_usd=per_run_budget_usd)
            result = await harness.run(task.prompt)
            trace = build_trace(result, backend=backend_name)
            out.answer, out.cost_usd, out.calls = result.final_answer, result.spent_usd, result.calls
            out.models = sorted({a.model for r in result.execution.all_runs() for a in r.attempts})
            t = trace["totals"]
            out.note = (
                f"{t['subtasks']} subtask(s), {t['subprompts']} sub-prompt(s), "
                f"synthesis={result.synthesis.mode}" + ("" if result.complete else ", INCOMPLETE")
            )
            out.trace = trace
        elif strategy.startswith("direct:"):
            model = strategy.removeprefix("direct:")
            out.answer, out.cost_usd, out.calls, out.models, out.note = await _run_direct(
                settings, backend, model, task.prompt
            )
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
    except Exception as exc:  # a crashed run scores 0 and is reported, not hidden
        out.error = f"{type(exc).__name__}: {exc}"
    out.latency_s = time.perf_counter() - started
    out.score, out.failed_checks = grade(task, out.answer) if out.error is None else (0.0, ["run failed"])
    return out


async def run_bench(
    settings: Settings,
    backend: ModelBackend,
    *,
    strategies: Sequence[str],
    tasks: Sequence[BenchTask] = BENCH_TASKS,
    max_total_usd: float,
    per_run_budget_usd: float,
    backend_name: str,
    progress: Callable[[BenchResult], None] | None = None,
) -> list[BenchResult]:
    """Run every (task, strategy) once, one at a time (so latencies don't interfere).

    Stops starting new runs once ``max_total_usd`` has been spent; those are
    recorded as skipped, never silently dropped.
    """
    results: list[BenchResult] = []
    spent = 0.0
    for task in tasks:
        for strategy in strategies:
            if spent >= max_total_usd:
                result = BenchResult(task_id=task.id, strategy=strategy, skipped=True,
                                     note=f"benchmark budget ${max_total_usd:.2f} used up")
            else:
                result = await run_one(
                    settings, backend, task, strategy,
                    per_run_budget_usd=per_run_budget_usd, backend_name=backend_name,
                )
                spent += result.cost_usd
            results.append(result)
            if progress is not None:
                progress(result)
    return results


# -- report -----------------------------------------------------------------------


def usd(value: float) -> str:
    """Enough decimals that cheap calls do not show as $0.0000."""
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"


def summarize(results: Sequence[BenchResult], strategies: Sequence[str]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        rows = [r for r in results if r.strategy == strategy and not r.skipped]
        if not rows:
            continue
        summary[strategy] = {
            "runs": len(rows),
            "mean_score": sum(r.score for r in rows) / len(rows),
            "fully_correct": sum(1 for r in rows if r.score == 1.0),
            "total_cost_usd": sum(r.cost_usd for r in rows),
            "mean_latency_s": sum(r.latency_s for r in rows) / len(rows),
            "total_calls": sum(r.calls for r in rows),
            "errors": sum(1 for r in rows if r.error),
        }
    return summary


def routing_losses(results: Sequence[BenchResult], strategies: Sequence[str]) -> list[str]:
    """Every task where ``routed`` did worse than a baseline, in plain words."""
    lines: list[str] = []
    baselines = [s for s in strategies if s != "routed"]
    by_key = {(r.task_id, r.strategy): r for r in results if not r.skipped}
    for task_id in dict.fromkeys(r.task_id for r in results):
        routed = by_key.get((task_id, "routed"))
        if routed is None:
            continue
        for base in baselines:
            other = by_key.get((task_id, base))
            if other is None:
                continue
            if routed.score < other.score:
                lines.append(f"{task_id}: lower score than {base} ({routed.score:.2f} vs {other.score:.2f})")
            elif routed.score == other.score and routed.cost_usd > other.cost_usd:
                lines.append(
                    f"{task_id}: same score as {base} ({routed.score:.2f}) but cost more "
                    f"({usd(routed.cost_usd)} vs {usd(other.cost_usd)})"
                )
            if routed.latency_s > other.latency_s:
                lines.append(
                    f"{task_id}: slower than {base} ({routed.latency_s:.2f}s vs {other.latency_s:.2f}s)"
                )
    return lines


def render_markdown(results: Sequence[BenchResult], strategies: Sequence[str], meta: dict[str, Any]) -> str:
    out: list[str] = [
        f"# Benchmark results ({meta['date']}, backend: {meta['backend']}, "
        f"config: {meta.get('config', 'default')})",
        "",
    ]
    if meta["backend"] == "fake":
        out += ["**FAKE BACKEND: scripted answers. These numbers measure nothing about any model.**", ""]
    out += [
        f"Strategies: {', '.join(strategies)}. Tasks: {meta['tasks']}. One run per task and strategy "
        "(no repeats, no confidence intervals). Cost from API token usage x registry prices. "
        "Latency is wall-clock per run, runs executed one at a time.",
        "",
        "## Summary",
        "",
        "| strategy | mean score | fully correct | total cost | mean latency | model calls | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for strategy, s in summarize(results, strategies).items():
        out.append(
            f"| {strategy} | {s['mean_score']:.2f} | {int(s['fully_correct'])}/{int(s['runs'])} | "
            f"{usd(s['total_cost_usd'])} | {s['mean_latency_s']:.1f}s | {int(s['total_calls'])} | {int(s['errors'])} |"
        )
    out += ["", "## Per task (score / cost / latency)", ""]
    out.append("| task | category | " + " | ".join(strategies) + " |")
    out.append("|---|---|" + "---|" * len(strategies))
    categories = {t.id: t.category for t in BENCH_TASKS}
    for task_id in dict.fromkeys(r.task_id for r in results):
        cells = []
        for strategy in strategies:
            r = next((x for x in results if x.task_id == task_id and x.strategy == strategy), None)
            if r is None or r.skipped:
                cells.append("skipped")
            elif r.error:
                cells.append(f"error ({r.error[:40]})")
            else:
                cells.append(f"{r.score:.2f} / {usd(r.cost_usd)} / {r.latency_s:.1f}s")
        out.append(f"| {task_id} | {categories.get(task_id, '')} | " + " | ".join(cells) + " |")
    out += ["", "## Where routing did worse", ""]
    if "routed" not in strategies or len(strategies) < 2:
        out += ["- not computed: this run has no routed-vs-baseline pair to compare"]
    else:
        losses = routing_losses(results, strategies)
        out += [f"- {line}" for line in losses] if losses else ["- nowhere in this run"]
    out += ["", "## Routed runs: what the harness did", ""]
    for r in results:
        if r.strategy == "routed" and not r.skipped:
            failed = f"; failed checks: {', '.join(r.failed_checks)}" if r.failed_checks else ""
            out.append(f"- {r.task_id}: models {', '.join(r.models) or '-'}; {r.note}{failed}")
    out += ["", "## Failed checks (all strategies)", ""]
    any_failed = False
    for r in results:
        if r.failed_checks and not r.skipped:
            any_failed = True
            out.append(f"- {r.task_id} / {r.strategy}: {', '.join(r.failed_checks)}")
    if not any_failed:
        out.append("- none")
    return "\n".join(out) + "\n"


def load_results(path: Path) -> tuple[list[BenchResult], list[str], dict[str, Any]]:
    """Read a saved JSON results file back (to re-render or compare runs)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [BenchResult(**r) for r in data["results"]], list(data["strategies"]), dict(data["meta"])


def save_results(
    results: Sequence[BenchResult],
    strategies: Sequence[str],
    directory: Path,
    backend: str,
    config: str = "default",
) -> tuple[Path, Path]:
    """Write the markdown report and the raw JSON; ``config`` names the config file used."""
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    meta = {
        "date": now.strftime("%Y-%m-%d %H:%M UTC"),
        "backend": backend,
        "config": config,
        "tasks": len({r.task_id for r in results}),
    }
    suffix = backend if config == "default" else f"{backend}-{config}"
    md_path = directory / f"{stamp}-{suffix}.md"
    json_path = directory / f"{stamp}-{suffix}.json"
    md_path.write_text(render_markdown(results, strategies, meta), encoding="utf-8")
    json_path.write_text(
        json.dumps({"meta": meta, "strategies": list(strategies), "results": [asdict(r) for r in results]},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return md_path, json_path
