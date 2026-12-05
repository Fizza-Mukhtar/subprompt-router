"""Per-run accounting: money spent and model calls made.

Simple version, on purpose: one ``spent`` counter and one call counter. Before a
call, the router compares each model's worst-case cost with ``remaining_usd()``;
after the call, the real cost is charged. There is no reservation, so calls that
start at the same moment can together overshoot the budget by at most the cost
of the calls in flight. The call limit has no such gap: ``start_call`` checks and
counts in one step, with no ``await`` in between, so asyncio cannot interleave it.
"""

from __future__ import annotations


class RunLedger:
    def __init__(self, *, budget_usd: float, max_calls: int, reserve_usd: float = 0.0) -> None:
        if reserve_usd >= budget_usd:
            raise ValueError("reserve_usd must be smaller than budget_usd")
        self.budget_usd = budget_usd
        self.max_calls = max_calls
        self.reserve_usd = reserve_usd
        self.spent_usd = 0.0
        self.calls_started = 0

    def remaining_usd(self, *, use_reserve: bool = False) -> float:
        """Money left. Subtasks may not touch the reserve; the final synthesis may."""
        held_back = 0.0 if use_reserve else self.reserve_usd
        return max(0.0, self.budget_usd - self.spent_usd - held_back)

    @property
    def calls_left(self) -> int:
        return max(0, self.max_calls - self.calls_started)

    def start_call(self) -> bool:
        """Count a call if the limit allows it. False means: do not make the call."""
        if self.calls_started >= self.max_calls:
            return False
        self.calls_started += 1
        return True

    def charge(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd
