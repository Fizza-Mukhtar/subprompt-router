"""Run ledger: budget with a synthesis reserve, and a hard call limit."""

from __future__ import annotations

import pytest

from subrouter.ledger import RunLedger


def test_reserve_is_held_back_from_subtasks() -> None:
    ledger = RunLedger(budget_usd=1.0, max_calls=5, reserve_usd=0.2)
    assert ledger.remaining_usd() == pytest.approx(0.8)
    assert ledger.remaining_usd(use_reserve=True) == pytest.approx(1.0)
    ledger.charge(0.9)
    assert ledger.remaining_usd() == 0.0  # never negative
    assert ledger.remaining_usd(use_reserve=True) == pytest.approx(0.1)


def test_call_limit_counts_and_stops() -> None:
    ledger = RunLedger(budget_usd=1.0, max_calls=2)
    assert ledger.start_call() and ledger.start_call()
    assert not ledger.start_call()
    assert ledger.calls_started == 2 and ledger.calls_left == 0


def test_reserve_must_be_below_budget() -> None:
    with pytest.raises(ValueError):
        RunLedger(budget_usd=1.0, max_calls=1, reserve_usd=1.0)
