"""The harness: one call that runs the whole flow for a prompt.

    user prompt -> planner -> validated plan -> executor (router + subagents +
    verifier) -> synthesizer -> final answer (with the completeness section)

One ``RunLedger`` is shared by every stage, so the budget and the call limit
cover the planner, all subagent attempts and the synthesis call together.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from subrouter.backend import ModelBackend
from subrouter.config import Settings
from subrouter.executor import ExecutionReport, Executor, SubtaskStatus
from subrouter.ledger import RunLedger
from subrouter.planner import PlanOutcome, Planner
from subrouter.router import Router
from subrouter.synthesizer import SynthesisRecord, Synthesizer, compose_final_answer


@dataclass(frozen=True)
class RunResult:
    run_id: str
    user_prompt: str
    final_answer: str
    planner_model: str
    plan: PlanOutcome
    execution: ExecutionReport
    synthesis: SynthesisRecord
    spent_usd: float
    calls: int
    budget_usd: float
    max_calls: int
    duration_s: float

    @property
    def complete(self) -> bool:
        """True only if every subtask and every sub-prompt succeeded."""
        return all(r.status is SubtaskStatus.SUCCEEDED for r in self.execution.all_runs())


class Harness:
    def __init__(
        self,
        settings: Settings,
        backend: ModelBackend,
        *,
        budget_usd: float | None = None,
        max_total_calls: int | None = None,
        delegation: str | None = None,
    ) -> None:
        updates: dict[str, float | int | str] = {}
        if delegation is not None:
            updates["delegation"] = delegation
        if budget_usd is not None:
            # Keep the synthesis reserve at the same share of the budget as in config.
            cfg = settings.executor
            updates["budget_usd"] = budget_usd
            updates["synthesis_reserve_usd"] = budget_usd * cfg.synthesis_reserve_usd / cfg.budget_usd
        if max_total_calls is not None:
            updates["max_total_calls"] = max_total_calls
        executor_config = settings.executor.model_copy(update=updates)
        # Re-validate the overridden limits (model_copy does not validate).
        self._executor_config = type(executor_config).model_validate(executor_config.model_dump())
        self._settings = settings
        self._backend = backend
        self._router = Router(settings.registry(), settings.routing)
        self._planner = Planner(backend, settings)

    @property
    def router(self) -> Router:
        return self._router

    @property
    def planner(self) -> Planner:
        return self._planner

    def new_ledger(self) -> RunLedger:
        cfg = self._executor_config
        return RunLedger(
            budget_usd=cfg.budget_usd,
            max_calls=cfg.max_total_calls,
            reserve_usd=cfg.synthesis_reserve_usd,
        )

    async def run(self, user_prompt: str) -> RunResult:
        started = time.perf_counter()
        ledger = self.new_ledger()

        plan_outcome = await self._planner.plan(user_prompt, ledger)
        executor = Executor(
            backend=self._backend,
            router=self._router,
            config=self._executor_config,
            ledger=ledger,
            task_types=self._settings.task_types,
        )
        report = await executor.run(plan_outcome.plan, user_prompt)
        synthesizer = Synthesizer(
            backend=self._backend, router=self._router, config=self._executor_config, ledger=ledger
        )
        body, synthesis = await synthesizer.synthesize(user_prompt, plan_outcome.plan, report)

        return RunResult(
            run_id=uuid.uuid4().hex[:12],
            user_prompt=user_prompt,
            final_answer=compose_final_answer(body, report),
            planner_model=self._planner.model.name,
            plan=plan_outcome,
            execution=report,
            synthesis=synthesis,
            spent_usd=ledger.spent_usd,
            calls=ledger.calls_started,
            budget_usd=ledger.budget_usd,
            max_calls=ledger.max_calls,
            duration_s=time.perf_counter() - started,
        )
