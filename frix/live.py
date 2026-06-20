"""
frix.live — LIVE adapters implementing the SAME ABCs as the backtest.

This is the deployable-first payoff: swap ReplaySource -> LiveSource and
SimulatedVenue -> LiveVenue and the engine/strategies run UNCHANGED against a real
exchange (use the TESTNET first — zero capital at risk).

NOT executed in the sandbox (no exchange network access here). Run it in your own
environment after `pip install ccxt`. Start on testnet, then tiny real size.

Validation ladder:
    1. backtest  (ReplaySource + SimulatedVenue)   <- real historical data
    2. paper     (LiveSource  + SimulatedVenue)     <- real live book, simulated fills
    3. testnet   (LiveSource  + LiveVenue[testnet]) <- real live book, exchange-simulated fills
    4. tiny live (LiveSource  + LiveVenue[real])    <- real fills, real impact
"""
from __future__ import annotations
import time
from typing import Iterator

from .core import MarketDataSource, ExecutionVenue, MarketStep, OrderBook, Order, Fill


class LiveSource(MarketDataSource):
    """Polls a real exchange order book via ccxt and yields MarketSteps.
    For production use a websocket feed (ccxt.pro) instead of REST polling."""

    def __init__(self, exchange_id: str, symbol: str, depth: int = 20,
                 poll_s: float = 1.0, max_steps: int | None = None, testnet: bool = True):
        import ccxt  # local import: frix.core stays dependency-free
        self.symbol, self.depth, self.poll_s, self.max_steps = symbol, depth, poll_s, max_steps
        self.ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
        if testnet and self.ex.has.get("test"):
            self.ex.set_sandbox_mode(True)
        self._last_traded = 0.0

    def __iter__(self) -> Iterator[MarketStep]:
        i = 0
        while self.max_steps is None or i < self.max_steps:
            ob = self.ex.fetch_order_book(self.symbol, limit=self.depth)
            book = OrderBook()
            book.apply_snapshot(ob["bids"], ob["asks"], ts=int(time.time() * 1000))
            # recent traded volume since last poll (for VWAP/POV)
            trades = self.ex.fetch_trades(self.symbol, limit=100)
            vol = sum(t["amount"] for t in trades if t["timestamp"] >= self._last_traded)
            self._last_traded = trades[-1]["timestamp"] if trades else self._last_traded
            yield MarketStep(ts=book.ts, book=book, step_volume=vol)
            i += 1
            time.sleep(self.poll_s)


class LiveVenue(ExecutionVenue):
    """Routes real orders through ccxt. Same interface as SimulatedVenue."""

    def __init__(self, exchange_id: str, symbol: str, api_key: str, secret: str, testnet: bool = True):
        import ccxt
        self.symbol = symbol
        self.ex = getattr(ccxt, exchange_id)({"apiKey": api_key, "secret": secret,
                                              "enableRateLimit": True})
        if testnet and self.ex.has.get("test"):
            self.ex.set_sandbox_mode(True)
        self._open_ids: list[str] = []

    def on_step(self, step: MarketStep):
        pass  # live book is the exchange itself

    def submit(self, order: Order) -> list[Fill]:
        o = self.ex.create_order(self.symbol, order.type, order.side, order.qty,
                                 order.price if order.type == "limit" else None)
        if order.type == "limit":
            self._open_ids.append(o["id"])
            return []
        filled = o.get("filled", order.qty) or order.qty
        avg = o.get("average") or o.get("price")
        fee = (o.get("fee") or {}).get("cost", 0.0)
        return [Fill(order.side, filled, avg, fee, "taker", int(time.time() * 1000))]

    def collect_resting_fills(self) -> list[Fill]:
        fills = []
        for oid in list(self._open_ids):
            o = self.ex.fetch_order(oid, self.symbol)
            if o.get("filled", 0) > 0:
                fills.append(Fill(o["side"], o["filled"], o["average"] or o["price"],
                                  (o.get("fee") or {}).get("cost", 0.0), "maker",
                                  int(time.time() * 1000)))
            if o.get("status") in ("closed", "canceled"):
                self._open_ids.remove(oid)
        return fills

    def cancel_all(self) -> float:
        for oid in list(self._open_ids):
            try:
                self.ex.cancel_order(oid, self.symbol)
            except Exception:
                pass
        self._open_ids = []
        return 0.0
