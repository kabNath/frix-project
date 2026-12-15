"""Friction-model unit tests: taker fee, maker fee, slippage, adverse selection.

All use tiny synthetic books and drive SimulatedVenue directly. No network, no key.
"""
import pytest

from frix import SimulatedVenue, Order, FrictionModel


def test_taker_market_order_pays_about_5bps(make_step, friction):
    venue = SimulatedVenue(friction)
    venue.on_step(make_step(bid=99.95, ask=100.05, ask_size=10.0))

    fills = venue.submit(Order("buy", 1.0, "market"))
    assert len(fills) == 1
    f = fills[0]
    assert f.liquidity == "taker"

    fee_bps = f.fee / (f.qty * f.price) * 1e4
    assert abs(fee_bps - 5.0) < 1e-9


def test_passive_maker_fill_pays_about_1bps(make_step, friction):
    # Flat book -> the future mid stays above the bid we buy at, so there is NO adverse
    # cost and the fee is the pure 1bps maker rebate side.
    steps = [make_step(bid=100.0, ask=100.10, bid_size=0.5, ask_size=10.0, volume=5.0, ts=i)
             for i in range(8)]
    venue = SimulatedVenue(friction)
    venue.prepare_steps(steps)

    venue.on_step(steps[0])
    assert venue.submit(Order("buy", 2.0, "limit", price=100.0)) == []  # rests, no immediate fill

    venue.on_step(steps[1])
    fills = venue.collect_resting_fills()
    assert fills, "passive order should fill from trade volume once its queue clears"
    f = fills[0]
    assert f.liquidity == "maker"

    fee_bps = f.fee / (f.qty * f.price) * 1e4
    assert abs(fee_bps - 1.0) < 1e-6


def test_large_marketable_order_walks_book_slippage_rises_with_size(make_step, friction):
    depth = dict(ask_size=1.0, extra_asks=[(100.1, 1.0), (100.2, 1.0), (100.3, 1.0)])
    best_ask = 100.0
    venue = SimulatedVenue(friction)

    venue.on_step(make_step(bid=99.9, ask=best_ask, **depth))
    small = venue.submit(Order("buy", 1.0, "market"))[0]

    venue.on_step(make_step(bid=99.9, ask=best_ask, **depth))
    big = venue.submit(Order("buy", 3.0, "market"))[0]

    assert big.qty == 3.0
    assert small.price < big.price  # the bigger order eats deeper, worse-priced levels

    slip_small = (small.price - best_ask) / best_ask * 1e4
    slip_big = (big.price - best_ask) / best_ask * 1e4
    assert slip_big > slip_small >= 0.0


def test_passive_fill_before_adverse_mid_move_is_penalized(make_step):
    fr = FrictionModel(taker_fee_bps=5.0, maker_fee_bps=1.0,
                       adverse_selection_horizon_steps=2)

    def fill_with_future(future_bid, future_ask):
        # Buy a passive limit at 99.0 at step 0; the mid then moves to the given future
        # book. The adverse cost is marked `adverse_selection_horizon_steps` ahead.
        steps = [make_step(bid=99.0, ask=101.0, bid_size=0.5, volume=5.0, ts=0)]
        steps += [make_step(bid=future_bid, ask=future_ask, ts=i) for i in range(1, 5)]
        venue = SimulatedVenue(fr)
        venue.prepare_steps(steps)
        venue.on_step(steps[0])
        venue.submit(Order("buy", 1.0, "limit", price=99.0))
        return venue.collect_resting_fills()[0]

    flat = fill_with_future(99.0, 101.0)     # future mid 100.0 > 99.0 -> no adverse cost
    adverse = fill_with_future(96.0, 97.0)   # future mid 96.5 < 99.0 -> bought high, mid fell

    # The penalty lands on `adverse_cost`, not on `fee`. Until 2026-12-15 this
    # test asserted `adverse.fee > flat.fee`, which passed only because the
    # venue folded the adverse-selection cost into the fee -- so the test was
    # pinning the conflation rather than the economics. The economics is the
    # same and is still asserted here; only the field has changed.
    assert adverse.total_cost > flat.total_cost
    assert adverse.fee == pytest.approx(flat.fee), (
        "the exchange fee does not depend on where the mid goes next"
    )

    flat_bps = flat.total_cost / (flat.qty * flat.price) * 1e4
    adverse_bps = adverse.total_cost / (adverse.qty * adverse.price) * 1e4
    assert abs(flat_bps - 1.0) < 1e-6          # flat == pure maker fee
    assert adverse_bps > 50.0                  # ~ (99-96.5)/99*1e4 ≈ 250bps penalty on top

    # And the fee column, read on its own, is now a fee in both cases.
    for f in (flat, adverse):
        assert f.fee / (f.qty * f.price) * 1e4 == pytest.approx(1.0, abs=1e-6)
    assert flat.adverse_cost == 0.0
    assert adverse.adverse_cost > 0.0
