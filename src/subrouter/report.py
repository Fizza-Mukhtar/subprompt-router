"""Human-readable rendering of a run trace (the JSON produced by trace.py).

The CLI prints this after a run, and ``subrouter trace FILE`` prints it for a
saved trace, so both views come from the same data. Output is plain ASCII so it
works in any terminal.
"""

from __future__ import annotations

from typing import Any


def _short(text: str, limit: int = 160) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def _money(value: float) -> str:
    return f"${value:.5f}" if value < 0.01 else f"${value:.4f}"


def candidates_table(route: dict[str, Any], indent: str) -> list[str]:
    """The router's view of every model for one decision."""
    lines = [
        f"{indent}required tier {route['required_tier']} <- " + "; ".join(route["floor_reasons"])
    ]
    width = max(len(c["model"]) for c in route["candidates"])
    for c in route["candidates"]:
        if c["model"] == route["model"]:
            mark = "*"
        else:
            mark = "+" if c["eligible"] else "-"
        status = "eligible" if c["eligible"] else "; ".join(c["rejections"])
        lines.append(
            f"{indent}  {mark} {c['model']:<{width}}  tier {c['effective_tier']}  "
            f"est {_money(c['est_cost_usd'])}  {status}"
        )
    return lines


def _labels(subtask: dict[str, Any]) -> str:
    bits = [subtask["task_type"], subtask["difficulty"]]
    if subtask["exact_output"]:
        bits.append("exact")
    return " | ".join(bits)


def _context_line(subtask: dict[str, Any]) -> str:
    if not subtask["context"]:
        return "none (instruction only)"
    parts = []
    for c in subtask["context"]:
        source = f"from {c['produced_by']}" if c["produced_by"] else "from user"
        parts.append(f"{c['label']} (~{c['est_tokens']:,} tok, {source})")
    return ", ".join(parts)


def _render_run(s: dict[str, Any], indent: str, explain: bool, out: list[str]) -> None:
    """One subtask or sub-prompt, then its own sub-prompts one level deeper."""
    add = out.append
    pad = indent + "    "
    deps = f"  needs: {', '.join(s['depends_on'])}" if s["depends_on"] else ""
    origin = f"  (sub-prompt of {s['parent']}, depth {s['depth']})" if s["parent"] else ""
    add(f"{indent}{s['id']}  {s['title']}  [{_labels(s)}]{deps}{origin}")
    status = s["status"].upper() + (f" ({s['skip_cause']})" if s["skip_cause"] else "")
    cost = sum(a["cost_usd"] for a in s["attempts"])
    latency = sum(a["latency_s"] for a in s["attempts"])
    accepted = [a for a in s["attempts"] if a["outcome"] == "ok"]
    tag = " [STAND-IN]" if accepted and accepted[-1]["stand_in"] else ""
    where = f" on {s['model']}{tag}" if s["model"] else ""
    add(f"{pad}-> {status}{where}  ({len(s['attempts'])} call(s), {_money(cost)}, {latency:.2f}s)")
    if s["attempts"]:
        add(f"{pad}why: {_short(s['attempts'][0]['route']['reason'], 200)}")
    elif s["unrouted"]:
        add(f"{pad}why: {_short(s['unrouted']['reason'], 200)}")
    if s["status"] != "succeeded":
        add(f"{pad}detail: {_short(s['detail'], 200)}")
    add(f"{pad}context: {_context_line(s)}")
    if len(s["attempts"]) > 1 or explain:
        for a in s["attempts"]:
            stand_in = " [STAND-IN]" if a["stand_in"] else ""
            note = f"  {_short(a['detail'], 90)}" if a["detail"] else ""
            add(
                f"{pad}call {a['number']}: {a['model']}{stand_in}  {a['outcome']:<14} "
                f"max_tokens={a['max_tokens']}  in={a['input_tokens']:,} out={a['output_tokens']:,}  "
                f"{_money(a['cost_usd'])}  {a['latency_s']:.2f}s{note}"
            )
            if a["route"]["escalation_reason"]:
                add(f"{pad}  escalated because: {_short(a['route']['escalation_reason'], 150)}")
            received = [c for c in a.get("context", []) if c["label"].startswith("subresult:")]
            if received:
                listed = ", ".join(f"{c['label'].split(' ')[0]} (from {c['produced_by']})" for c in received)
                add(f"{pad}  given its sub-prompts' results: {listed}")
            if explain:
                out.extend(candidates_table(a["route"], pad + "  "))
    for child in s["children"]:
        _render_run(child, indent + "    | ", explain, out)


def render_report(trace: dict[str, Any], *, explain: bool = False) -> str:
    t = trace["totals"]
    planner = trace["planner"]
    subtasks = trace["subtasks"]
    out: list[str] = []
    add = out.append

    state = "COMPLETE" if trace["complete"] else "INCOMPLETE"
    add(f"=== Run {trace['run_id']} | backend: {trace['backend']} | {state} ===")
    if trace["backend"] == "fake":
        add("(fake backend: scripted replies, token counts are estimates, no money spent)")
    add(f"Prompt: {_short(trace['prompt'])}")
    add("")

    n = len(subtasks)
    shape = f"decomposed into {n} subtasks" if n > 1 else "not decomposed (1 subtask)"
    attempts = len(planner["attempts"])
    add(f"PLAN  planner: {planner['model']}, {attempts} attempt(s); {shape}")
    add(f"  reason: {_short(planner['reason'])}")
    if planner["fallback_reason"]:
        add(f"  FALLBACK: {_short(planner['fallback_reason'])}")
    for attempt in planner["attempts"]:
        if attempt["problems"]:
            add(f"  attempt {attempt['number']} rejected: {_short('; '.join(attempt['problems']))}")
    layers = " -> ".join("[" + ", ".join(layer) + "]" for layer in planner["layers"])
    add(f"  runs as: {layers}   (ids in one [...] run in parallel)")
    add("")

    add("SUBTASKS  (sub-prompts that a subagent created are indented under it)")
    for s in subtasks:
        _render_run(s, "  ", explain, out)
    add("")

    syn = trace["synthesis"]
    where = f" by {syn['model']}" if syn["model"] else ""
    add(f"SYNTHESIS  {syn['mode']}{where}  ({_money(syn['cost_usd'])}, {syn['latency_s']:.2f}s)")
    add(f"  {_short(syn['detail'], 200)}")
    if explain and syn["route"]:
        out.extend(candidates_table(syn["route"], "  "))
    add("")

    counts = ", ".join(f"{k} {v}" for k, v in t["status_counts"].items() if v)
    add(
        f"TOTALS  calls {t['calls']}/{t['max_calls']} | cost {_money(t['cost_usd'])} of "
        f"${t['budget_usd']:.2f} | tokens in {t['input_tokens']:,} / out {t['output_tokens']:,} | "
        f"{t['duration_s']:.2f}s"
    )
    add(
        f"        {t['subtasks']} subtasks + {t['subprompts']} sub-prompts (max depth "
        f"{t['max_depth_reached']}): {counts} | retries {t['retries']} | escalations {t['escalations']}"
    )
    rp = t["reprefill_est_tokens"]
    add(
        f"        re-prefill (est.): prompt re-read {rp['prompt_tokens']:,} tok, "
        f"cross-model handoffs {rp['cross_model_tokens']:,} tok"
    )
    add("")
    add("FINAL ANSWER")
    add(trace["final_answer"])  # printed as is: it may contain code or tables
    return "\n".join(out)
