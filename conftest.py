"""Pytest fixtures and tiny synthetic-book builders shared across the offline suite.

The suite is fully offline: small in-memory order books, no network, no API key.
This file also guarantees the project root is importable (so `import frix` works when
running `pytest -q` from the repo root).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from frix import OrderBook, MarketStep, FrictionModel


def _make_book(bid, ask, bid_size=10.0, ask_size=10.0, ts=0,
               extra_bids=None, extra_asks=None):
    """A minimal L2 book. extra_bids/extra_asks are [(price, size), ...] for depth."""
    bids = {float(bid): float(bid_size)}
    asks = {float(ask): float(ask_size)}
    for p, s in (extra_bids or []):
        bids[float(p)] = float(s)
    for p, s in (extra_asks or []):
        asks[float(p)] = float(s)
    ob = OrderBook()
    ob.apply_snapshot(list(bids.items()), list(asks.items()), ts=ts)
    return ob


def _make_step(bid, ask, volume=0.0, ts=0, **book_kwargs):
    return MarketStep(ts=ts, book=_make_book(bid, ask, ts=ts, **book_kwargs),
                      step_volume=float(volume))


@pytest.fixture
def make_book():
    return _make_book


@pytest.fixture
def make_step():
    return _make_step


@pytest.fixture
def friction():
    """The benchmark's reference friction: 5bps taker, 1bps maker, 5-step adverse mark."""
    return FrictionModel(taker_fee_bps=5.0, maker_fee_bps=1.0,
                         adverse_selection_horizon_steps=5)
