"""Engine-level invariants: completion is bounded, and IS matches a hand-checked case."""
import pytest

from frix import (ReplaySource, SimulatedVenue, ExecutionEngine,
                  TWAP, VWAP, POV, AlmgrenChriss, SubmitAndLeave, LLMStrategy)


def _flat_steps(make_step, n=10):
    return [make_step(bid=99.95, ask=100.05, bid_size=100.0, ask_size=100.0, volume=1.0, ts=i)
            for i in range(n)]


@pytest.mark.parametrize("name,build", [
    ("TWAP", lambda n: TWAP()),
    ("VWAP", lambda n: VWAP([1.0] * n)),
    ("POV", lambda n: POV(0.2)),
    ("Almgren-Chriss", lambda n: AlmgrenChriss(sigma=1.0, eta=1.0, lam=0.001)),
    ("Submit-and-leave", lambda n: SubmitAndLeave()),
    ("LLM-fallback", lambda n: LLMStrategy(cache_path="")),
])
def test_executed_qty_never_exceeds_parent(make_step, friction, name, build, monkeypatch):
    # LLM with no key falls back to a TWAP-equivalent (market-only) schedule.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    steps = _flat_steps(make_step, n=10)
    parent = 2.0

    engine = ExecutionEngine(ReplaySource(steps), SimulatedVenue(friction))
    res = engine.run(build(len(steps)), "buy", parent, len(steps))

    assert res.filled_qty <= parent + 1e-8, f"{name} over-executed"
    assert res.completion <= 1.0 + 1e-12      # fill% <= 100


def test_submit_and_leave_completes_exactly_parent_when_passive_never_fills(make_step, friction):
    # Rising market: a passive BUY rested at the initial touch is never eligible again
    # (the best bid climbs above its price), so it never fills. The horizon force-completion
    # must market out EXACTLY the parent (parent - filled), not double-count the cancelled
    # resting size (the old bug executed ~2x parent here).
    steps = []
    bid, ask = 100.0, 100.10
    for i in range(12):
        steps.append(make_step(bid=round(bid, 4), ask=round(ask, 4),
                               bid_size=100.0, ask_size=100.0, volume=1.0, ts=i))
        bid += 0.05
        ask += 0.05

    parent = 2.0
    res = ExecutionEngine(ReplaySource(steps), SimulatedVenue(friction)).run(
        SubmitAndLeave(), "buy", parent, len(steps))

    assert res.maker_ratio == 0.0                    # the passive order never filled
    assert abs(res.filled_qty - parent) < 1e-8       # completed EXACTLY the parent (not 2x)
    assert res.completion <= 1.0 + 1e-12             # fill% <= 100
    assert abs(res.completion - 1.0) < 1e-9          # fully completed via the market top-up


def test_implementation_shortfall_hand_checked(make_step, friction):
    # Single-step toy. Buy 1 unit; it crosses and fills at the ask.
    #   arrival mid   = (99.95 + 100.05) / 2 = 100.00
    #   price cost    = (100.05 - 100.00) / 100.00 * 1e4 = 5.0 bps   (half-spread)
    #   taker fee     = 100.05 * 5/1e4 = 0.050025 per unit -> 5.0025 bps of arrival mid
    #   IS            = 5.0 + 5.0025 = 10.0025 bps
    steps = [make_step(bid=99.95, ask=100.05, ask_size=10.0, ts=0)]
    engine = ExecutionEngine(ReplaySource(steps), SimulatedVenue(friction))
    res = engine.run(TWAP(), "buy", 1.0, 1)

    assert abs(res.filled_qty - 1.0) < 1e-12
    assert abs(res.avg_price - 100.05) < 1e-12
    assert abs(res.is_bps - 10.0025) < 1e-3
