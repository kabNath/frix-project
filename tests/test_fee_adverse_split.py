"""The reported fee must be a fee, and the shortfall must not have moved.

Until 2026-12-15 `SimulatedVenue.collect_resting_fills` added each passive
fill's adverse-selection cost into that fill's `fee` field. Implementation
shortfall was right -- it counted the sum, and adverse selection is a genuine
cost -- but every reported *fee* for a maker-heavy strategy was fee plus
adverse selection. On the synthetic book a 1 bps maker fee was reported as
6.045 bps.

These tests pin three things:

1. a fully passive fill is charged exactly the maker fee and nothing more in
   the fee field;
2. a taker fill is charged exactly the taker fee;
3. `price_bps + fees_bps + adverse_bps` reconstructs `is_bps`, so the split is
   a decomposition rather than a re-definition -- and the recorded pre-fix
   shortfall still comes out of the fixed code.
"""
from __future__ import annotations

import numpy as np
import pytest

from frix import (
    ExecutionEngine,
    FrictionModel,
    MarketStep,
    OrderBook,
    ReplaySource,
    SimulatedVenue,
    SubmitAndLeave,
    TWAP,
)

TICK = 0.01
N_LEVELS = 12


def synthetic_day(seed: int, n_steps: int = 60, base: float = 100.0):
    """The same book demo.py and app.py build, so the figures below are theirs."""
    rng = np.random.default_rng(seed)
    steps, mid = [], base
    for i in range(n_steps):
        mid += rng.normal(0, base * 0.0006)
        u = 1.0 + 1.5 * (abs(i - n_steps / 2) / (n_steps / 2)) ** 2
        vol = float(rng.lognormal(mean=np.log(18 * u), sigma=0.35))
        bids, asks = [], []
        for k in range(N_LEVELS):
            asks.append((round(mid + TICK * (0.5 + k), 2),
                         float(rng.lognormal(mean=np.log(25), sigma=0.4))))
            bids.append((round(mid - TICK * (0.5 + k), 2),
                         float(rng.lognormal(mean=np.log(25), sigma=0.4))))
        ob = OrderBook()
        ob.apply_snapshot(bids, asks, ts=i)
        steps.append(MarketStep(ts=i, book=ob, step_volume=vol))
    return steps


def run(strategy, seed, fm, qty=40.0, n_steps=60):
    steps = synthetic_day(seed, n_steps)
    engine = ExecutionEngine(ReplaySource(steps), SimulatedVenue(fm))
    return engine.run(strategy, "buy", qty, n_steps)


FM = FrictionModel(taker_fee_bps=5.0, maker_fee_bps=1.0,
                   adverse_selection_horizon_steps=5)


def test_passive_fill_is_charged_the_maker_fee_and_nothing_else():
    """Seed 1 is the case that exposed the bug: adverse selection was 5 bps."""
    res = run(SubmitAndLeave(), 1, FM)
    assert res.maker_ratio == pytest.approx(1.0), "expected a fully passive fill"
    # 0.99995 rather than 1.0 exactly: the fee is charged on the fill price
    # while bps are quoted against the arrival mid, and the two differ by half a
    # spread. A tolerance of 1e-3 admits that and still rejects the 6.045 bps
    # the conflated field reported.
    assert res.fees_bps == pytest.approx(1.0, abs=1e-3), (
        f"fee column reads {res.fees_bps:.4f} bps against a 1 bps maker fee; "
        f"adverse selection has leaked back into it"
    )
    assert res.adverse_bps > 1.0, (
        "this window is the adverse-selection case; if the cost has vanished "
        "the split dropped it rather than moving it"
    )


def test_taker_fill_is_charged_the_taker_fee():
    res = run(TWAP(), 1, FM)
    assert res.maker_ratio == pytest.approx(0.0)
    assert res.fees_bps == pytest.approx(5.0, abs=0.05)
    assert res.adverse_paid == 0.0, "a marketable order is not adversely selected here"


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("strategy_factory", [SubmitAndLeave, TWAP],
                         ids=["submit-and-leave", "twap"])
def test_decomposition_reconstructs_shortfall(seed, strategy_factory):
    res = run(strategy_factory(), seed, FM)
    if res.filled_qty <= 0:
        pytest.skip("no fills in this window")
    assert res.completion == pytest.approx(1.0), (
        "the identity below holds exactly only for a completed order"
    )
    recomposed = res.price_bps + res.fees_bps + res.adverse_bps
    assert recomposed == pytest.approx(res.is_bps, abs=1e-9), (
        f"decomposition {recomposed:.9f} != shortfall {res.is_bps:.9f}"
    )


def test_recorded_prefix_shortfall_is_unchanged():
    """The number measured before the split, reproduced after it.

    5.545203 bps came out of the code that folded adverse selection into the
    fee. Splitting them is a reporting change, so this figure must survive it
    byte for byte. If this test fails, the split altered the metric, which it
    must not.
    """
    res = run(SubmitAndLeave(), 1, FM)
    assert res.is_bps == pytest.approx(5.545203, abs=1e-5)
    # and the parts it was hiding
    assert res.fees_bps == pytest.approx(1.0, abs=1e-3)
    assert res.adverse_bps == pytest.approx(5.045, abs=1e-2)
    assert res.price_bps == pytest.approx(-0.4999, abs=1e-3)


def test_partial_fill_scales_adverse_cost_with_the_fee():
    """A capped fill must scale both, not the fee alone.

    The engine caps a resting fill at the remaining quantity and rescales. An
    earlier version rescaled only `fee`, which would charge the whole
    adverse-selection cost on a fraction of the quantity. Requesting a quantity
    small enough to be capped exercises that path.
    """
    res = run(SubmitAndLeave(), 1, FM, qty=3.0)
    assert res.filled_qty == pytest.approx(3.0, abs=1e-9)
    if res.adverse_paid > 0:
        per_unit = res.adverse_paid / res.filled_qty
        # The per-unit adverse cost is a price difference, so it cannot exceed
        # a few ticks on this book. An unscaled cost would be ~13x larger.
        assert per_unit < 1.0, (
            f"per-unit adverse cost {per_unit:.4f} is implausible for a book "
            f"with a {TICK} tick; the partial-fill path is not rescaling it"
        )
    assert res.fees_bps == pytest.approx(1.0, abs=1e-3)
