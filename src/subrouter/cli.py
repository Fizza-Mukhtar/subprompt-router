"""Command-line interface.

    subrouter demo                     offline scripted run (fake backend, free)
    subrouter run "PROMPT"             real run against the Anthropic API (costs money)
    subrouter plan "PROMPT"            real planner call + routing dry run (1 call)
    subrouter route --task-type ...    explain a routing decision (offline, free)
    subrouter models                   show the model registry (offline, free)
    subrouter trace FILE               print a saved trace

Every run writes a JSON trace to runs/ unless --no-trace is given.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from subrouter.config import PROJECT_ROOT, ConfigError, Settings, load_settings
from subrouter.plan import DIFFICULTIES
from subrouter.registry import ModelRegistry
from subrouter.report import candidates_table, render_report
from subrouter.router import RouteRequest, Router
from subrouter.tokens import estimate_tokens
from subrouter.trace import build_trace, load_trace, write_trace

DEFAULT_TRACE_DIR = PROJECT_ROOT / "runs"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subrouter", description="Sub-prompt routing harness.")
    parser.add_argument("--config", type=Path, default=None, help="config TOML (default: config/default.toml)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--budget", type=float, default=None, help="USD limit for this run")
        p.add_argument("--max-calls", type=int, default=None, help="model-call limit for this run")
        p.add_argument("--explain", action="store_true", help="show every candidate model per call")
        p.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
        p.add_argument("--no-trace", action="store_true", help="do not write a trace file")
        p.add_argument(
            "--delegation",
            choices=("when_useful", "prefer"),
            default=None,
            help="how strongly subagents are asked to split into sub-prompts (default: config)",
        )

    demo = sub.add_parser("demo", help="offline scripted run with the fake backend (free)")
    add_run_options(demo)

    run = sub.add_parser("run", help="run a prompt against the Anthropic API (costs money)")
    run.add_argument("prompt", nargs="?", help="the prompt (or use --file)")
    run.add_argument("--file", type=Path, help="read the prompt from a file")
    add_run_options(run)

    plan = sub.add_parser("plan", help="planner call + routing dry run, no execution (1 API call)")
    plan.add_argument("prompt", nargs="?")
    plan.add_argument("--file", type=Path)

    route = sub.add_parser("route", help="explain one routing decision (offline)")
    route.add_argument("--task-type", default="general")
    route.add_argument("--difficulty", choices=DIFFICULTIES, default="medium")
    route.add_argument("--exact", action="store_true", help="exact strings/numbers/code needed")
    route.add_argument("--tokens", type=int, default=1_000, help="estimated input tokens")
    route.add_argument("--budget", type=float, default=None, help="remaining budget in USD")

    sub.add_parser("models", help="show the model registry (offline)")

    trace = sub.add_parser("trace", help="print a saved trace")
    trace.add_argument("file", type=Path)
    trace.add_argument("--explain", action="store_true")

    bench = sub.add_parser("bench", help="routed vs always-small vs always-large (real API costs money)")
    bench.add_argument("--fake", action="store_true", help="scripted offline answers; numbers mean nothing")
    bench.add_argument("--strategies", default="routed,direct:haiku,direct:opus")
    bench.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    bench.add_argument("--max-usd", type=float, default=1.50, help="stop starting runs after this spend")
    bench.add_argument("--per-run-budget", type=float, default=0.40, help="budget of each routed run")
    bench.add_argument("--out", type=Path, default=PROJECT_ROOT / "benchmark" / "results")

    chat = sub.add_parser("chat", help="multi-turn chat, model re-decided every turn (Milestone 2)")
    chat.add_argument("--file", type=Path, required=True, help="script: turns separated by a line ---")
    chat.add_argument(
        "--policy",
        default="per_turn",
        help="per_turn | first_turn | fixed:<model> | compare (all four, incl. fixed small and large)",
    )
    chat.add_argument("--fake", action="store_true", help="scripted offline replies; numbers mean nothing")
    chat.add_argument("--budget", type=float, default=0.30, help="USD limit per session")
    chat.add_argument("--explain", action="store_true", help="show every model's price per turn")
    chat.add_argument("--out", type=Path, default=PROJECT_ROOT / "benchmark" / "results")
    return parser


def _read_prompt(args: argparse.Namespace) -> str:
    if args.file is not None:
        return str(args.file.read_text(encoding="utf-8"))
    if args.prompt:
        return str(args.prompt)
    raise SystemExit("error: give a prompt or --file")


def _require_credentials() -> str:
    from subrouter.anthropic_backend import API_KEY_ENV, credentials_source

    source = credentials_source()
    if source is None:
        raise SystemExit(
            "error: no Anthropic API credentials found.\n"
            f"Set the user environment variable {API_KEY_ENV} to a Claude Console API key\n"
            "(or sign in with `ant auth login`), restart the terminal, and try again.\n"
            "Nothing was sent."
        )
    return source


def _print_result(trace: dict[str, Any], args: argparse.Namespace) -> None:
    print(render_report(trace, explain=args.explain))
    if not args.no_trace:
        path = write_trace(trace, args.trace_dir)
        print(f"\nTrace: {path}")


def cmd_demo(settings: Settings, args: argparse.Namespace) -> int:
    from subrouter.demo import DEMO_PROMPT, demo_backend
    from subrouter.harness import Harness

    harness = Harness(
        settings, demo_backend(), budget_usd=args.budget, max_total_calls=args.max_calls,
        delegation=args.delegation,
    )
    result = asyncio.run(harness.run(DEMO_PROMPT))
    _print_result(build_trace(result, backend="fake"), args)
    return 0


async def _real_run(settings: Settings, prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    from subrouter.anthropic_backend import AnthropicBackend, DispatchBackend, make_client
    from subrouter.harness import Harness

    async with make_client(timeout_s=settings.executor.call_timeout_s) as client:
        backend = DispatchBackend({"anthropic": AnthropicBackend(client)})
        harness = Harness(
            settings, backend, budget_usd=args.budget, max_total_calls=args.max_calls,
            delegation=args.delegation,
        )
        result = await harness.run(prompt)
    return build_trace(result, backend="anthropic")


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    prompt = _read_prompt(args)
    source = _require_credentials()
    budget = args.budget if args.budget is not None else settings.executor.budget_usd
    print(f"Real API run (credentials: {source}; budget cap ${budget:.2f})\n", flush=True)
    trace = asyncio.run(_real_run(settings, prompt, args))
    _print_result(trace, args)
    return 0 if trace["complete"] else 1


async def _real_plan(settings: Settings, prompt: str) -> str:
    from subrouter.anthropic_backend import AnthropicBackend, DispatchBackend, make_client
    from subrouter.planner import Planner

    async with make_client(timeout_s=settings.planner.timeout_s) as client:
        planner = Planner(DispatchBackend({"anthropic": AnthropicBackend(client)}), settings)
        outcome = await planner.plan(prompt)

    router = Router(settings.registry(), settings.routing)
    lines = [f"planner: {planner.model.name}, {len(outcome.attempts)} attempt(s)"]
    if outcome.fallback_reason:
        lines.append(f"FALLBACK: {outcome.fallback_reason}")
    lines.append(f"reason: {outcome.plan.plan.reason}")
    lines.append("runs as: " + " -> ".join("[" + ", ".join(layer) + "]" for layer in outcome.plan.layers))
    prompt_tokens = estimate_tokens(prompt)
    for subtask in outcome.plan.subtasks:
        # Dry run: dependencies' outputs are not known yet, so assume the expected size.
        tokens = estimate_tokens(subtask.instruction) + len(subtask.depends_on) * settings.routing.expected_output_tokens
        if subtask.needs_user_prompt:
            tokens += prompt_tokens
        decision = router.route(
            RouteRequest.for_subtask(subtask, est_input_tokens=tokens, max_output_tokens=settings.executor.max_output_tokens)
        )
        lines.append("")
        lines.append(f"{subtask.id}: {subtask.title}  (depends on: {', '.join(subtask.depends_on) or '-'})")
        lines.append(decision.explain())
    return "\n".join(lines)


def cmd_plan(settings: Settings, args: argparse.Namespace) -> int:
    prompt = _read_prompt(args)
    source = _require_credentials()
    print(f"Real API planner call (credentials: {source})\n", flush=True)
    print(asyncio.run(_real_plan(settings, prompt)))
    return 0


def cmd_route(settings: Settings, args: argparse.Namespace) -> int:
    if args.task_type not in settings.task_types:
        raise SystemExit(f"error: unknown task type; choose from {', '.join(settings.task_types)}")
    router = Router(settings.registry(), settings.routing)
    decision = router.route(
        RouteRequest(
            subtask_id="example",
            task_type=args.task_type,
            difficulty=args.difficulty,
            exact_output=args.exact,
            est_input_tokens=args.tokens,
            max_output_tokens=settings.executor.max_output_tokens,
            budget_remaining_usd=args.budget,
        )
    )
    print(decision.explain())
    if decision.model is not None:
        escalation = router.escalation_request(decision, "example failure")
        if escalation is not None:
            nxt = router.route(escalation)
            target = nxt.model.display_name if nxt.model else "nothing (no stronger model)"
            print(f"\nIf it fails, escalation goes to: {target}")
            if args.budget is None:
                print("\n".join(candidates_table(nxt.as_dict(), "  ")))
    return 0


def cmd_bench(settings: Settings, args: argparse.Namespace) -> int:
    from subrouter import bench

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    for strategy in strategies:
        if strategy != "routed" and not (
            strategy.startswith("direct:") and strategy.removeprefix("direct:") in settings.registry()
        ):
            raise SystemExit(f"error: unknown strategy {strategy!r} (use routed or direct:<model>)")
    tasks = list(bench.BENCH_TASKS)
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",")}
        unknown = wanted - {t.id for t in tasks}
        if unknown:
            raise SystemExit(f"error: unknown task ids {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in wanted]

    def progress(r: bench.BenchResult) -> None:
        state = "skipped" if r.skipped else (f"error: {r.error}" if r.error else f"score {r.score:.2f}")
        print(f"  {r.task_id:<10} {r.strategy:<14} {state:<12} {bench.usd(r.cost_usd):>10}  {r.latency_s:5.1f}s  {r.note}",
              flush=True)

    async def go(backend: object, name: str) -> list[bench.BenchResult]:
        return await bench.run_bench(
            settings, backend, strategies=strategies, tasks=tasks,  # type: ignore[arg-type]
            max_total_usd=args.max_usd, per_run_budget_usd=args.per_run_budget,
            backend_name=name, progress=progress,
        )

    if args.fake:
        print("FAKE benchmark (scripted answers, no API calls): checks the pipeline, measures nothing.\n")
        results = asyncio.run(go(bench.fake_bench_backend(), "fake"))
        name = "fake"
    else:
        source = _require_credentials()
        print(f"Real benchmark (credentials: {source}); stops starting runs after ${args.max_usd:.2f}\n",
              flush=True)

        async def real() -> list[bench.BenchResult]:
            from subrouter.anthropic_backend import AnthropicBackend, DispatchBackend, make_client

            async with make_client(timeout_s=settings.executor.call_timeout_s) as client:
                return await go(DispatchBackend({"anthropic": AnthropicBackend(client)}), "anthropic")

        results = asyncio.run(real())
        name = "anthropic"
    config_name = args.config.stem if args.config else "default"
    md_path, json_path = bench.save_results(results, strategies, args.out, name, config_name)
    print()
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved: {md_path}\n       {json_path}")
    return 0


def cmd_chat(settings: Settings, args: argparse.Namespace) -> int:
    import json
    from datetime import UTC, datetime

    from subrouter.session import parse_script, render_session_report, run_script, session_trace

    script = parse_script(args.file.read_text(encoding="utf-8"))
    if not script:
        raise SystemExit("error: the script has no turns")
    models = settings.registry().all()
    if args.policy == "compare":
        smallest = min(models, key=lambda m: (m.tier, m.is_specialist, m.name)).name
        largest = max(models, key=lambda m: (m.tier, not m.is_specialist)).name
        runs = [("per_turn", None), ("first_turn", None), ("fixed", smallest), ("fixed", largest)]
    elif args.policy.startswith("fixed:"):
        runs = [("fixed", args.policy.removeprefix("fixed:"))]
    elif args.policy in ("per_turn", "first_turn"):
        runs = [(args.policy, None)]
    else:
        raise SystemExit("error: --policy must be per_turn, first_turn, fixed:<model> or compare")

    async def go(backend: object, name: str) -> list[dict[str, Any]]:
        traces = []
        for policy, fixed in runs:
            session = await run_script(
                settings, backend, script, policy=policy, fixed_model=fixed, budget_usd=args.budget  # type: ignore[arg-type]
            )
            trace = session_trace(session, backend=name)
            print(render_session_report(trace, explain=args.explain), "\n", flush=True)
            traces.append(trace)
        return traces

    if args.fake:
        from subrouter.demo import fake_chat_backend

        traces = asyncio.run(go(fake_chat_backend(), "fake"))
        name = "fake"
    else:
        source = _require_credentials()
        print(f"Real chat (credentials: {source}; ${args.budget:.2f} per session)\n", flush=True)

        async def real() -> list[dict[str, Any]]:
            from subrouter.anthropic_backend import AnthropicBackend, DispatchBackend, make_client

            async with make_client(timeout_s=settings.executor.call_timeout_s) as client:
                return await go(DispatchBackend({"anthropic": AnthropicBackend(client)}), "anthropic")

        traces = asyncio.run(real())
        name = "anthropic"

    lines = [
        "| policy | cost | latency | turns ok | checks | switches | below required tier | KV what-if differs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in traces:
        tot = t["totals"]
        lines.append(
            f"| {t['policy']} | ${tot['cost_usd']:.5f} | {tot['latency_s']:.1f}s | {tot['turns_ok']}/{tot['turns']} | "
            f"{tot['checks_passed']}/{tot['checks']} | {tot['switches']} | {tot['turns_below_required_tier']} | "
            f"{tot['whatif_differs']} |"
        )
        lines.append("")
    table = "\n".join(lines[:2] + [line for line in lines[2:] if line])
    print(table)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = args.out / f"{stamp}-chat-{name}-{args.file.stem}.json"
    path.write_text(json.dumps({"script": str(args.file), "sessions": traces}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    (path.with_suffix(".md")).write_text(
        f"# Chat sessions ({stamp}, backend: {name}, script: {args.file.name})\n\n"
        + ("**FAKE BACKEND: scripted replies. These numbers measure nothing.**\n\n" if name == "fake" else "")
        + table + "\n\n"
        + "\n\n".join("```\n" + render_session_report(t) + "\n```" for t in traces) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved: {path}\n       {path.with_suffix('.md')}")
    return 0


def cmd_models(registry: ModelRegistry) -> int:
    print(f"{'name':<24}{'kind':<20}{'api_model':<20}{'tier':>5}{'speed':>6}{'context':>11}"
          f"{'$in/M':>8}{'$out/M':>8}  specialties")
    for m in registry.all():
        p = m.pricing
        print(
            f"{m.display_name:<24}{m.kind:<20}{m.api_model:<20}{m.tier:>5}{m.latency_rank:>6}"
            f"{m.context_limit:>11,}{p.input_per_mtok:>8.2f}{p.output_per_mtok:>8.2f}  "
            f"{', '.join(m.specialties) or '-'}"
        )
        if m.note:
            print(f"{'':<24}note: {m.note}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    match args.command:
        case "demo":
            return cmd_demo(settings, args)
        case "run":
            return cmd_run(settings, args)
        case "plan":
            return cmd_plan(settings, args)
        case "route":
            return cmd_route(settings, args)
        case "models":
            return cmd_models(settings.registry())
        case "trace":
            print(render_report(load_trace(args.file), explain=args.explain))
            return 0
        case "bench":
            return cmd_bench(settings, args)
        case "chat":
            return cmd_chat(settings, args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
