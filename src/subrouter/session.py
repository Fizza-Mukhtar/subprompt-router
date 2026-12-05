"""Inter-prompt routing (Milestone 2): re-decide the model on every turn of a chat.

Most routers pick a model on the first prompt and keep it, because moving to
another model later means the new model must read the whole history again. This
session makes that trade-off explicit on every turn:

1. Label the new message (task type, difficulty, exact output) with a small
   model, and let the same ``Router`` compute the required tier and which models
   are eligible.
2. Price each eligible model over ``horizon_turns`` turns:
   - staying on the current model reads the history from the prompt cache
     (0.1x the input price, 0.05x on Sonnet/Opus 5.5);
   - switching makes the new model write the whole history to its cache
     (1.25x the input price) before later turns can read it cheaply;
   - histories shorter than the provider's cache minimum are read at full price
     either way.
3. Pick the cheapest eligible model over the horizon (ties keep the current
   model). A model below the turn's required tier is never kept: that is a
   forced switch up, whatever it costs.
4. Record a what-if: the choice if a KV-cache transfer made the history available
   to every model at its cache-read price. Not implemented; it shows how much
   cheap transfer would change the decisions.

The history is sent append-only as context items with an explicit cache
breakpoint at its end, so a model that stays reads it back from cache. Thinking
blocks are not carried between turns (only text), so switching models never
hits model-bound reasoning blocks. The cost model is an estimate: it assumes the
history keeps its current size over the horizon and uses the expected output
size from the routing policy.

Policies, for comparison: ``per_turn`` (above), ``first_turn`` (decide on turn 1,
then keep that model, what most routers do), ``fixed`` (always one model).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from subrouter.backend import (
    BackendError,
    ContextItem,
    GenerationRequest,
    ModelBackend,
    StopReason,
    Usage,
    usage_cost,
)
from subrouter.config import Settings
from subrouter.ledger import RunLedger
from subrouter.plan import DIFFICULTIES, Difficulty
from subrouter.registry import ModelSpec
from subrouter.router import Candidate, RouteRequest, Router
from subrouter.tokens import estimate_tokens

Policy = Literal["per_turn", "first_turn", "fixed"]
POLICIES: tuple[Policy, ...] = ("per_turn", "first_turn", "fixed")

CHAT_SYSTEM_PROMPT = (
    "You are a helpful assistant in a multi-turn conversation. Earlier turns are in "
    "the context blocks, oldest first. Reply to the latest message only."
)

LABELLER_SYSTEM_PROMPT = """\
You label one chat message so a router can pick a model for it. Do not answer it.
task_type: the kind of work the reply needs.
difficulty: low = a quick fact, chit-chat, a short rewrite or translation; \
medium = standard multi-step work; high = hard reasoning, proofs, tricky code, \
or high stakes.
exact_output: true only if the reply must contain exact numbers, quotes or code \
that must be precisely right."""


@dataclass(frozen=True)
class TurnLabels:
    task_type: str
    difficulty: Difficulty
    exact_output: bool
    source: str  # "labeller", "given", "fallback" or "not needed"


@dataclass(frozen=True)
class ModelOption:
    """One model's price for this turn and over the horizon."""

    model: str
    eligible: bool
    rejections: tuple[str, ...]
    history_cost_usd: float  # reading the history this turn
    turn_cost_usd: float  # this turn: history + new message + expected reply
    horizon_cost_usd: float  # this turn + the following turns, staying on this model
    whatif_horizon_cost_usd: float  # same, if a KV transfer made the history a cache read


@dataclass(frozen=True)
class TurnDecision:
    turn: int
    policy: str
    labels: TurnLabels
    required_tier: int
    floor_reasons: tuple[str, ...]
    previous_model: str | None
    model: str | None  # None: no model could be used (budget)
    action: str  # start | stay | switch_up | switch | keep | none
    reason: str
    history_tokens: int
    new_tokens: int
    below_required_tier: bool
    whatif_model: str | None
    options: tuple[ModelOption, ...]


@dataclass(frozen=True)
class TurnAttempt:
    model: str
    outcome: str  # ok | timeout | provider_error | truncated | refused | empty
    detail: str
    usage: Usage | None
    cost_usd: float
    latency_s: float


@dataclass
class TurnRecord:
    turn: int
    message: str
    checks: tuple[str, ...] = ()
    decision: TurnDecision | None = None
    status: str = "pending"  # ok | failed | skipped
    reply: str = ""
    model: str | None = None  # the model whose reply was kept
    detail: str = ""
    attempts: list[TurnAttempt] = field(default_factory=list)
    labeller_cost_usd: float = 0.0
    latency_s: float = 0.0

    @property
    def cost_usd(self) -> float:
        return self.labeller_cost_usd + sum(a.cost_usd for a in self.attempts)

    @property
    def checks_passed(self) -> int:
        reply = " ".join(self.reply.lower().replace(",", "").split())
        return sum(1 for c in self.checks if " ".join(c.lower().replace(",", "").split()) in reply)


def _label_schema(task_types: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "task_type": {"type": "string", "enum": list(task_types)},
            "difficulty": {"type": "string", "enum": list(DIFFICULTIES)},
            "exact_output": {"type": "boolean"},
        },
        "required": ["task_type", "difficulty", "exact_output"],
        "additionalProperties": False,
    }


class ChatSession:
    def __init__(
        self,
        settings: Settings,
        backend: ModelBackend,
        *,
        policy: Policy = "per_turn",
        fixed_model: str | None = None,
        budget_usd: float | None = None,
        max_calls: int | None = None,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")
        registry = settings.registry()
        if policy == "fixed":
            if fixed_model is None:
                raise ValueError("the fixed policy needs fixed_model")
            registry.get(fixed_model)  # fail early on an unknown name
        self._settings = settings
        self._backend = backend
        self._registry = registry
        self._router = Router(registry, settings.routing)
        self._labeller = registry.get(settings.session.labeller_model or settings.planner.model)
        self._label_schema = _label_schema(settings.task_types)
        self.policy: Policy = policy
        self.fixed_model = fixed_model
        self.horizon = settings.session.horizon_turns
        cfg = settings.executor
        self.ledger = RunLedger(
            budget_usd=budget_usd if budget_usd is not None else cfg.budget_usd,
            max_calls=max_calls if max_calls is not None else cfg.max_total_calls,
        )
        self.turns: list[TurnRecord] = []
        self.current: str | None = None  # model holding the history in its cache
        self._next_history_tokens: int | None = None  # measured after the last good turn

    # -- history -------------------------------------------------------------------

    def history(self) -> tuple[ContextItem, ...]:
        """Completed turns, oldest first, append-only (failed turns are not part of it)."""
        items: list[ContextItem] = []
        for t in self.turns:
            if t.status != "ok":
                continue
            items.append(ContextItem(label=f"turn {t.turn} user", text=t.message))
            items.append(ContextItem(label=f"turn {t.turn} assistant", text=t.reply, produced_by=t.model))
        return tuple(items)

    def history_tokens(self) -> int:
        """Tokens a model must read before the new message: measured when possible."""
        if self._next_history_tokens is not None:
            return self._next_history_tokens
        items = self.history()
        if not items:
            return 0
        return estimate_tokens("\n".join([CHAT_SYSTEM_PROMPT, *(i.text for i in items)]))

    # -- one turn ----------------------------------------------------------------------

    async def send(
        self, message: str, *, labels: TurnLabels | None = None, checks: Sequence[str] = ()
    ) -> TurnRecord:
        record = TurnRecord(turn=len(self.turns) + 1, message=message, checks=tuple(checks))
        started = time.perf_counter()
        try:
            await self._turn(record, labels)
        except Exception as exc:  # a turn always ends in a state; the session goes on
            if record.status == "pending":
                record.status, record.detail = "failed", f"internal error: {type(exc).__name__}: {exc}"
        finally:
            if record.status == "pending":
                record.status, record.detail = "failed", "stopped before a reply"
            record.latency_s = time.perf_counter() - started
            self.turns.append(record)
        return record

    async def _turn(self, record: TurnRecord, given: TurnLabels | None) -> None:
        needs_labels = self.policy == "per_turn" or (self.policy == "first_turn" and self.current is None)
        if given is not None:
            labels = given
        elif needs_labels:
            labels, record.labeller_cost_usd = await self._label(record.message)
        else:
            labels = TurnLabels("general", "medium", False, "not needed")

        decision = self.decide(record.turn, labels, self.history_tokens(), record.message)
        record.decision = decision
        if decision.model is None:
            record.status, record.detail = "skipped", decision.reason
            return

        model = self._registry.get(decision.model)
        tried: list[str] = []
        while True:
            tried.append(model.name)
            if not self.ledger.start_call():
                record.status = "skipped" if not record.attempts else "failed"
                record.detail = f"session call limit ({self.ledger.max_calls}) reached"
                return
            attempt, reply, usage = await self._call(model, record.message)
            record.attempts.append(attempt)
            if attempt.outcome == "ok" and usage is not None:
                record.status, record.reply, record.model = "ok", reply, model.name
                record.detail = f"answered by {model.display_name}"
                self.current = model.name
                self._next_history_tokens = usage.prompt_tokens + usage.output_tokens
                return
            nxt = self._escalation_target(decision, model, tried)
            if nxt is None or self.policy == "fixed":
                record.status = "failed"
                record.detail = f"{attempt.outcome}: {attempt.detail}; tried {' -> '.join(tried)}"
                return
            model = nxt

    # -- decision ------------------------------------------------------------------------

    def decide(self, turn: int, labels: TurnLabels, history_tokens: int, message: str) -> TurnDecision:
        cfg = self._settings.executor
        new_tokens = estimate_tokens(message) + 20  # + the instruction wrapper
        route = self._router.route(
            RouteRequest(
                subtask_id=f"turn{turn}",
                task_type=labels.task_type,
                difficulty=labels.difficulty,
                exact_output=labels.exact_output,
                est_input_tokens=history_tokens + new_tokens,
                max_output_tokens=cfg.max_output_tokens,
                budget_remaining_usd=self.ledger.remaining_usd(),
            )
        )
        options = tuple(self._price(c, history_tokens, new_tokens) for c in route.candidates)
        by_name = {o.model: o for o in options}
        eligible = [o for o in options if o.eligible]
        prev = self.current

        def rank(o: ModelOption, cost: float) -> tuple[float, int, int]:
            return (cost, 0 if o.model == prev else 1, self._registry.get(o.model).latency_rank)

        best = min(eligible, key=lambda o: rank(o, o.horizon_cost_usd)) if eligible else None
        whatif = min(eligible, key=lambda o: rank(o, o.whatif_horizon_cost_usd)) if eligible else None
        if labels.source == "not needed":  # placeholder labels: no meaningful what-if
            whatif = None

        policy_name = self.policy if self.policy != "fixed" else f"fixed:{self.fixed_model}"

        def make(model: str | None, action: str, reason: str, below: bool) -> TurnDecision:
            return TurnDecision(
                turn=turn,
                policy=policy_name,
                labels=labels,
                required_tier=route.required_tier,
                floor_reasons=route.floor_reasons,
                previous_model=prev,
                model=model,
                action=action,
                reason=reason,
                history_tokens=history_tokens,
                new_tokens=new_tokens,
                below_required_tier=below,
                whatif_model=whatif.model if whatif else None,
                options=options,
            )

        if self.policy == "fixed" or (self.policy == "first_turn" and prev is not None):
            keep = self.fixed_model if self.policy == "fixed" else prev
            assert keep is not None
            labelled = labels.source != "not needed"
            below = labelled and any("< required" in r for r in by_name[keep].rejections)
            note = f" (below the required tier {route.required_tier})" if below else ""
            return make(keep, "keep" if prev == keep else "start", f"{policy_name} policy uses {keep}{note}", below)

        if best is None:
            return make(None, "none", route.reason, False)

        horizon = f"{self.horizon} turn(s)"
        if prev is None:
            return make(
                best.model,
                "start",
                f"{best.model}: cheapest eligible over {horizon} (${best.horizon_cost_usd:.5f}); "
                f"required tier {route.required_tier}",
                False,
            )
        if best.model == prev:
            others = [o for o in eligible if o.model != prev]
            if not others:
                return make(prev, "stay", f"stay on {prev}: the only eligible model", False)
            alt = min(others, key=lambda o: o.horizon_cost_usd)
            return make(
                prev,
                "stay",
                f"stay on {prev}: ${best.horizon_cost_usd:.5f} over {horizon} vs "
                f"${alt.horizon_cost_usd:.5f} for {alt.model}, which would first re-read "
                f"{history_tokens:,} history tokens (${alt.history_cost_usd:.5f})",
                False,
            )
        if not by_name[prev].eligible:
            return make(
                best.model,
                "switch_up",
                f"{prev} cannot take this turn ({'; '.join(by_name[prev].rejections)}); "
                f"{best.model} is the cheapest eligible over {horizon} "
                f"(${best.horizon_cost_usd:.5f}, incl. re-reading {history_tokens:,} history "
                f"tokens for ${best.history_cost_usd:.5f})",
                False,
            )
        stay = by_name[prev]
        return make(
            best.model,
            "switch",
            f"switch {prev} -> {best.model}: ${best.horizon_cost_usd:.5f} vs "
            f"${stay.horizon_cost_usd:.5f} for staying over {horizon}, after paying "
            f"${best.history_cost_usd:.5f} to re-read {history_tokens:,} history tokens",
            False,
        )

    def _price(self, candidate: Candidate, history_tokens: int, new_tokens: int) -> ModelOption:
        model = self._registry.get(candidate.model)
        p = model.pricing
        expected_out = min(self._settings.routing.expected_output_tokens, self._settings.executor.max_output_tokens)
        in_rate, out_rate = p.rates(history_tokens + new_tokens)
        cacheable = history_tokens >= p.min_cache_tokens
        read_rate = in_rate * (p.cache_read_multiplier if cacheable else 1.0)
        if history_tokens == 0:
            history = 0.0
        elif model.name == self.current:
            history = history_tokens * read_rate  # the history is in this model's cache
        else:
            history = history_tokens * in_rate * (p.cache_write_multiplier if cacheable else 1.0)
        fresh = new_tokens * in_rate + expected_out * out_rate
        later = (self.horizon - 1) * (history_tokens * read_rate + fresh)
        turn_cost = (history + fresh) / 1_000_000
        whatif_turn = (history_tokens * read_rate + fresh) / 1_000_000
        return ModelOption(
            model=model.name,
            eligible=candidate.eligible,
            rejections=candidate.rejections,
            history_cost_usd=history / 1_000_000,
            turn_cost_usd=turn_cost,
            horizon_cost_usd=turn_cost + later / 1_000_000,
            whatif_horizon_cost_usd=whatif_turn + later / 1_000_000,
        )

    def _escalation_target(
        self, decision: TurnDecision, failed: ModelSpec, tried: list[str]
    ) -> ModelSpec | None:
        """The cheapest eligible model of a higher tier than the one that failed."""
        options = [
            o
            for o in decision.options
            if o.eligible and o.model not in tried and self._registry.get(o.model).tier > failed.tier
        ]
        if not options:
            return None
        return self._registry.get(min(options, key=lambda o: o.horizon_cost_usd).model)

    # -- model calls ------------------------------------------------------------------------

    async def _call(self, model: ModelSpec, message: str) -> tuple[TurnAttempt, str, Usage | None]:
        cfg = self._settings.executor
        request = GenerationRequest(
            model=model,
            system=CHAT_SYSTEM_PROMPT,
            context=self.history(),
            instruction=f"Latest message from the user:\n\n{message}",
            max_tokens=cfg.max_output_tokens,
            cache_context=True,
        )
        started = time.perf_counter()
        try:
            async with asyncio.timeout(cfg.call_timeout_s):
                result = await self._backend.generate(request)
        except TimeoutError:
            return TurnAttempt(model.name, "timeout", f"no reply within {cfg.call_timeout_s}s", None, 0.0,
                               time.perf_counter() - started), "", None
        except BackendError as exc:
            return TurnAttempt(model.name, "provider_error", str(exc), None, 0.0,
                               time.perf_counter() - started), "", None
        cost = usage_cost(model, result.usage)
        self.ledger.charge(cost)
        latency = time.perf_counter() - started
        if result.stop_reason is StopReason.MAX_TOKENS:
            outcome, detail = "truncated", "reply was cut off at max_tokens"
        elif result.stop_reason is StopReason.REFUSAL:
            outcome, detail = "refused", "model refused"
        elif not result.text.strip():
            outcome, detail = "empty", "empty reply"
        else:
            outcome, detail = "ok", ""
        attempt = TurnAttempt(model.name, outcome, detail, result.usage, cost, latency)
        return attempt, result.text.strip(), result.usage

    async def _label(self, message: str) -> tuple[TurnLabels, float]:
        fallback = TurnLabels("general", "medium", False, "fallback")
        if not self.ledger.start_call():
            return fallback, 0.0
        previous = [t.message for t in self.turns if t.status == "ok"][-1:]
        request = GenerationRequest(
            model=self._labeller,
            system=LABELLER_SYSTEM_PROMPT,
            context=tuple(ContextItem(label="previous user message", text=m) for m in previous),
            instruction=f"Label this message:\n\n{message}",
            max_tokens=2000,
            output_schema=self._label_schema,
        )
        try:
            async with asyncio.timeout(self._settings.executor.call_timeout_s):
                result = await self._backend.generate(request)
        except (TimeoutError, BackendError):
            return fallback, 0.0
        cost = usage_cost(self._labeller, result.usage)
        self.ledger.charge(cost)
        try:
            data = json.loads(result.text)
            labels = TurnLabels(
                task_type=str(data["task_type"]),
                difficulty=data["difficulty"],
                exact_output=bool(data["exact_output"]),
                source="labeller",
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            return fallback, cost
        if labels.task_type not in self._settings.task_types or labels.difficulty not in DIFFICULTIES:
            return fallback, cost
        return labels, cost


# -- scripts, traces and reports -------------------------------------------------------


def parse_script(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Turns separated by a line '---'; lines starting with '>>> check:' are expected substrings."""
    turns: list[tuple[str, tuple[str, ...]]] = []
    for chunk in text.split("\n---"):
        lines = chunk.strip("\n").splitlines()
        checks = tuple(l.split(":", 1)[1].strip() for l in lines if l.strip().startswith(">>> check:"))
        message = "\n".join(l for l in lines if not l.strip().startswith(">>> check:")).strip()
        if message:
            turns.append((message, checks))
    return turns


async def run_script(
    settings: Settings,
    backend: ModelBackend,
    script: Sequence[tuple[str, tuple[str, ...]]],
    *,
    policy: Policy,
    fixed_model: str | None = None,
    budget_usd: float | None = None,
) -> ChatSession:
    session = ChatSession(settings, backend, policy=policy, fixed_model=fixed_model, budget_usd=budget_usd)
    for message, checks in script:
        await session.send(message, checks=checks)
    return session


def session_trace(session: ChatSession, *, backend: str) -> dict[str, Any]:
    turns = []
    for t in session.turns:
        d = t.decision
        turns.append(
            {
                "turn": t.turn,
                "message": t.message,
                "status": t.status,
                "model": t.model,
                "detail": t.detail,
                "checks": list(t.checks),
                "checks_passed": t.checks_passed,
                "cost_usd": t.cost_usd,
                "labeller_cost_usd": t.labeller_cost_usd,
                "latency_s": round(t.latency_s, 3),
                "reply": t.reply,
                "decision": None
                if d is None
                else {
                    "labels": vars(d.labels),
                    "required_tier": d.required_tier,
                    "floor_reasons": list(d.floor_reasons),
                    "previous_model": d.previous_model,
                    "model": d.model,
                    "action": d.action,
                    "reason": d.reason,
                    "history_tokens": d.history_tokens,
                    "new_tokens": d.new_tokens,
                    "below_required_tier": d.below_required_tier,
                    "whatif_model": d.whatif_model,
                    "options": [vars(o) | {"rejections": list(o.rejections)} for o in d.options],
                },
                "attempts": [
                    {
                        "model": a.model,
                        "outcome": a.outcome,
                        "detail": a.detail,
                        "input_tokens": a.usage.input_tokens if a.usage else 0,
                        "cache_read_tokens": a.usage.cache_read_tokens if a.usage else 0,
                        "cache_write_tokens": a.usage.cache_write_tokens if a.usage else 0,
                        "output_tokens": a.usage.output_tokens if a.usage else 0,
                        "cost_usd": a.cost_usd,
                        "latency_s": round(a.latency_s, 3),
                    }
                    for a in t.attempts
                ],
            }
        )
    decisions = [t.decision for t in session.turns if t.decision is not None]
    return {
        "backend": backend,
        "policy": session.policy if session.policy != "fixed" else f"fixed:{session.fixed_model}",
        "horizon_turns": session.horizon,
        "turns": turns,
        "totals": {
            "cost_usd": sum(t.cost_usd for t in session.turns),
            "calls": session.ledger.calls_started,
            "latency_s": round(sum(t.latency_s for t in session.turns), 3),
            "turns_ok": sum(1 for t in session.turns if t.status == "ok"),
            "turns": len(session.turns),
            "checks_passed": sum(t.checks_passed for t in session.turns),
            "checks": sum(len(t.checks) for t in session.turns),
            "switches": sum(1 for d in decisions if d.action in ("switch", "switch_up")),
            "turns_below_required_tier": sum(1 for d in decisions if d.below_required_tier),
            "whatif_differs": sum(
                1 for d in decisions if d.whatif_model is not None and d.whatif_model != d.model
            ),
        },
    }


def render_session_report(trace: dict[str, Any], *, explain: bool = False) -> str:
    out = [f"=== Chat session | policy: {trace['policy']} | backend: {trace['backend']} ==="]
    if trace["backend"] == "fake":
        out.append("(fake backend: scripted replies, token counts are estimates, no money spent)")
    for t in trace["turns"]:
        d = t["decision"]
        labels = d["labels"] if d else {}
        if labels.get("source") == "not needed":
            tag = "[not labelled]"
        else:
            tag = f"[{labels.get('task_type')} | {labels.get('difficulty')}{' | exact' if labels.get('exact_output') else ''}]"
        action = d["action"] if d else "-"
        out.append(
            f"turn {t['turn']} {tag} -> {t['model'] or '-'} ({action}, {t['status']})  "
            f"${t['cost_usd']:.5f}  {t['latency_s']:.2f}s"
            + (f"  checks {t['checks_passed']}/{len(t['checks'])}" if t["checks"] else "")
        )
        out.append(f"    message: {' '.join(t['message'].split())[:100]}")
        if d:
            out.append(f"    why: {d['reason']}")
            if d["whatif_model"] and d["whatif_model"] != d["model"]:
                out.append(f"    with KV-cache transfer (what-if, not implemented): would use {d['whatif_model']}")
        for a in t["attempts"]:
            out.append(
                f"    call: {a['model']} {a['outcome']}  in={a['input_tokens']:,} cache_read={a['cache_read_tokens']:,} "
                f"cache_write={a['cache_write_tokens']:,} out={a['output_tokens']:,}  ${a['cost_usd']:.5f}"
            )
        if explain and d:
            out.append(f"    required tier {d['required_tier']} <- {'; '.join(d['floor_reasons'])}; history ~{d['history_tokens']:,} tok")
            for o in d["options"]:
                mark = "*" if o["model"] == d["model"] else ("+" if o["eligible"] else "-")
                status = "eligible" if o["eligible"] else "; ".join(o["rejections"])
                out.append(
                    f"      {mark} {o['model']:<11} history ${o['history_cost_usd']:.5f}  over horizon "
                    f"${o['horizon_cost_usd']:.5f} (what-if ${o['whatif_horizon_cost_usd']:.5f})  {status}"
                )
        if t["status"] != "ok":
            out.append(f"    {t['status'].upper()}: {t['detail']}")
    tot = trace["totals"]
    out.append(
        f"TOTALS  cost ${tot['cost_usd']:.5f} | {tot['calls']} calls | {tot['latency_s']:.1f}s | "
        f"turns ok {tot['turns_ok']}/{tot['turns']} | checks {tot['checks_passed']}/{tot['checks']} | "
        f"switches {tot['switches']} | below required tier {tot['turns_below_required_tier']} | "
        f"KV what-if would differ on {tot['whatif_differs']} turn(s)"
    )
    return "\n".join(out)
