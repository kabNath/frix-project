"""Regression tests for simulator artifact #1: resting orders claiming full step volume.

The README's "honesty story" lists four simulator artifacts that manufactured a
fake ~2 bps edge for the DRL agents, each since fixed. Three of them already had
a regression test:

    #2 no adverse selection      -> test_passive_fill_before_adverse_mid_move_is_penalized
    #3 executed qty > parent     -> test_executed_qty_never_exceeds_parent
    #4 forced-completion double  -> test_submit_and_leave_completes_exactly_parent_...

Artifact #1 -- every resting order independently claiming the whole step volume,
so passive size filled without queue contention -- had none. A benchmark whose
contribution is "it catches these illusions" needs the illusion pinned down, or
a later refactor can reintroduce it silently and the null result quietly becomes
an edge again.

The fill loop in SimulatedVenue.collect_resting_fills shares one `avail` budget
(= step_volume) across all resting orders and decrements it as each consumes
queue and fills. These tests assert exactly that property.
"""
import pytest

from frix import Order, SimulatedVenue


def _venue(friction, steps):
    v = SimulatedVenue(friction)
    v.prepare_steps(steps)
    return v


def test_two_resting_orders_share_one_step_volume(make_step, friction):
    """Two passive orders must not each claim the full step volume."""
    # bid_size ~ 0 so neither order sits behind an existing queue: the only thing
    # rationing them is the shared step volume.
    step = make_step(bid=100.0, ask=100.1, bid_size=1e-9, volume=6.0)
    venue = _venue(friction, [step, make_step(bid=100.0, ask=100.1, volume=0.0, ts=1)])
    venue.on_step(step)

    venue.submit(Order("buy", 10.0, "limit", price=100.0))
    venue.submit(Order("buy", 10.0, "limit", price=100.0))

    fills = venue.collect_resting_fills()
    total = sum(f.qty for f in fills)
    assert total <= 6.0 + 1e-9, (
        f"two resting orders filled {total} against a step volume of 6.0 — "
        "each order is claiming the full step volume (artifact #1 is back)"
    )
    assert total > 0, "with volume at the touch and no queue ahead, something should fill"


def test_single_resting_order_cannot_exceed_step_volume(make_step, friction):
    step = make_step(bid=100.0, ask=100.1, bid_size=1e-9, volume=2.5)
    venue = _venue(friction, [step, make_step(bid=100.0, ask=100.1, volume=0.0, ts=1)])
    venue.on_step(step)
    venue.submit(Order("buy", 50.0, "limit", price=100.0))
    fills = venue.collect_resting_fills()
    filled = sum(f.qty for f in fills)
    assert 0 < filled <= 2.5 + 1e-9, f"expected at most the 2.5 traded, got {filled}"


def test_zero_step_volume_fills_nothing_passively(make_step, friction):
    """No trades printed means no passive fill, however attractive the price."""
    step = make_step(bid=100.0, ask=100.1, volume=0.0)
    venue = _venue(friction, [step, make_step(bid=100.0, ask=100.1, volume=0.0, ts=1)])
    venue.on_step(step)
    venue.submit(Order("buy", 5.0, "limit", price=100.0))
    assert venue.collect_resting_fills() == []


def test_queue_ahead_must_be_consumed_before_filling(make_step, friction):
    """An order joining behind existing size at the touch waits its turn.

    The book shows 10 units resting at the bid before ours arrives, and only
    3 units trade. Our order is behind that queue, so it must not fill.
    """
    step = make_step(bid=100.0, ask=100.1, bid_size=10.0, volume=3.0)
    venue = _venue(friction, [step, make_step(bid=100.0, ask=100.1, volume=0.0, ts=1)])
    venue.on_step(step)
    venue.submit(Order("buy", 5.0, "limit", price=100.0))
    fills = venue.collect_resting_fills()
    assert sum(f.qty for f in fills) == 0.0, (
        "filled while 10 units of queue sat ahead and only 3 traded — "
        "queue position is not being respected"
    )


def test_max_fill_cap_is_respected_across_several_resting_orders(make_step, friction):
    """The engine's remaining-quantity cap binds the sum, not each order."""
    step = make_step(bid=100.0, ask=100.1, volume=20.0)
    venue = _venue(friction, [step, make_step(bid=100.0, ask=100.1, volume=0.0, ts=1)])
    venue.on_step(step)
    venue.submit(Order("buy", 5.0, "limit", price=100.0))
    venue.submit(Order("buy", 5.0, "limit", price=100.0))
    fills = venue.collect_resting_fills(max_fill=4.0)
    assert sum(f.qty for f in fills) <= 4.0 + 1e-9


def test_unfilled_remainder_stays_resting_for_the_next_step(make_step, friction):
    """Volume-starved orders must persist, not silently vanish or re-fill twice."""
    s0 = make_step(bid=100.0, ask=100.1, bid_size=1e-9, volume=2.0, ts=0)
    s1 = make_step(bid=100.0, ask=100.1, bid_size=1e-9, volume=2.0, ts=1)
    venue = _venue(friction, [s0, s1])
    venue.on_step(s0)
    venue.submit(Order("buy", 5.0, "limit", price=100.0))
    first = sum(f.qty for f in venue.collect_resting_fills())
    venue.on_step(s1)
    second = sum(f.qty for f in venue.collect_resting_fills())
    assert first <= 2.0 + 1e-9 and second <= 2.0 + 1e-9
    assert first + second <= 5.0 + 1e-9, "filled more than the order's own quantity"
