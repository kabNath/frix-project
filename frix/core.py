"""
frix.core — deployable-first primitives.

Key design: strategies/agents talk only to two ABCs:
    MarketDataSource  -> ReplaySource (historical)  | LiveSource (ccxt/ws, see frix.live)
    ExecutionVenue    -> SimulatedVenue (friction)   | LiveVenue (ccxt, see frix.live)
Going live is a constructor swap, not a rewrite.

Phase-1 honesty notes are inline. The big counterfactual limit: historical replay
assumes YOUR orders don't move the book. Valid for sizes small vs depth; otherwise the
(optional) permanent-impact term is a modeling ASSUMPTION, not ground truth.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Optional


# ----------------------------- orders & fills -----------------------------
@dataclass
class Order:
    side: str                      # 'buy' | 'sell'
    qty: float
    type: str = "market"           # 'market' | 'limit'
    price: Optional[float] = None  # required for limit
    ts: int = 0
    oid: int = 0


@dataclass
class Fill:
    side: str
    qty: float
    price: float
    fee: float                     # EXCHANGE FEE ONLY, in quote currency
    liquidity: str                 # 'taker' | 'maker'
    ts: int = 0
    # Adverse-selection cost of this fill, in quote currency, kept SEPARATE from
    # the fee. Until 2026-12-15 the simulated venue added it into `fee`, so the
    # reported "fees" of any maker-heavy strategy was fee + adverse selection and
    # could exceed the maker fee several times over -- a 1 bps maker fee was
    # reported as 6 bps. Implementation shortfall was never affected: it counted
    # the sum either way, which is correct, because adverse selection is a real
    # cost. Only the DECOMPOSITION was wrong. See results/FEE_ADVERSE_SPLIT.md.
    adverse_cost: float = 0.0

    @property
    def total_cost(self) -> float:
        """What this fill cost beyond its price: fee plus adverse selection."""
        return self.fee + self.adverse_cost


# ----------------------------- order book ---------------------------------
class OrderBook:
    """L2 book (price->size). Supports snapshot, incremental diff, and market-order walking."""

    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.ts: int = 0

    def apply_snapshot(self, bids, asks, ts=0):
        self.bids = {float(p): float(s) for p, s in bids if s > 0}
        self.asks = {float(p): float(s) for p, s in asks if s > 0}
        self.ts = ts

    def apply_diff(self, side, price, size, ts=0):
        """For replaying real L2 dumps (snapshot + diffs)."""
        book = self.bids if side == "buy" else self.asks
        if size <= 0:
            book.pop(float(price), None)
        else:
            book[float(price)] = float(size)
        self.ts = ts

    def copy(self) -> "OrderBook":
        ob = OrderBook()
        ob.bids = dict(self.bids)
        ob.asks = dict(self.asks)
        ob.ts = self.ts
        return ob

    def best_bid(self): return max(self.bids) if self.bids else None
    def best_ask(self): return min(self.asks) if self.asks else None

    def mid(self):
        b, a = self.best_bid(), self.best_ask()
        return (b + a) / 2 if (b is not None and a is not None) else None

    def spread(self):
        b, a = self.best_bid(), self.best_ask()
        return (a - b) if (b is not None and a is not None) else None

    def top(self, side, n):
        if side == "buy":   # bids, best (highest) first
            return sorted(self.bids.items(), key=lambda x: -x[0])[:n]
        return sorted(self.asks.items(), key=lambda x: x[0])[:n]   # asks, best (lowest) first

    def microprice(self):
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None:
            return None
        bs, asz = self.bids[b], self.asks[a]
        return (a * bs + b * asz) / (bs + asz) if (bs + asz) > 0 else self.mid()

    def imbalance(self, levels=5):
        bsz = sum(s for _, s in self.top("buy", levels))
        asz = sum(s for _, s in self.top("sell", levels))
        tot = bsz + asz
        return (bsz - asz) / tot if tot > 0 else 0.0

    def walk(self, side, qty):
        """Marketable execution walking the book (slippage / book-walking).
        buy consumes asks (cheapest first); sell consumes bids (highest first).
        Returns (avg_price, filled_qty). Does NOT persist own-impact (counterfactual limit)."""
        levels = self.top("sell", 10 ** 9) if side == "buy" else self.top("buy", 10 ** 9)
        remaining, notional, filled = qty, 0.0, 0.0
        for price, size in levels:
            take = min(remaining, size)
            notional += take * price
            filled += take
            remaining -= take
            if remaining <= 1e-12:
                break
        return (notional / filled if filled > 0 else None), filled


# ----------------------------- market step --------------------------------
@dataclass
class MarketStep:
    ts: int
    book: OrderBook
    step_volume: float = 0.0       # traded volume during this step (for VWAP/POV/queue fills)


# ----------------------------- data source --------------------------------
class MarketDataSource(ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[MarketStep]: ...


class ReplaySource(MarketDataSource):
    """Phase-0 replay. Feed pre-built MarketSteps (from real dumps or the synthetic generator)."""
    def __init__(self, steps: list[MarketStep]):
        self._steps = steps

    def __iter__(self) -> Iterator[MarketStep]:
        return iter(self._steps)


# ----------------------------- friction -----------------------------------
@dataclass
class FrictionModel:
    taker_fee_bps: float = 5.0     # aggressive (market) orders
    maker_fee_bps: float = 1.0     # passive (limit) orders — the earn-vs-pay lever
    latency_steps: int = 0         # execution latency: an order decided at step t executes
                                   # against the book/trades at t+latency_steps. The market
                                   # data the agent OBSERVES stays as-of t. 0 = no latency.
    perm_impact_coef: float = 0.0  # square-root permanent impact; 0 = off (Phase-1 default)
    adverse_selection_horizon_steps: int = 5  # steps ahead to mark passive fills to mid


# ----------------------------- venue --------------------------------------
class ExecutionVenue(ABC):
    @abstractmethod
    def on_step(self, step: MarketStep): ...
    @abstractmethod
    def submit(self, order: Order) -> list[Fill]: ...
    @abstractmethod
    def collect_resting_fills(self, max_fill: float | None = None) -> list[Fill]: ...


class SimulatedVenue(ExecutionVenue):
    """Backtest venue applying the §3 friction model on real (or synthetic) LOB data."""

    def __init__(self, friction: FrictionModel):
        self.f = friction
        self.book: Optional[OrderBook] = None
        self._resting: list[dict] = []     # passive limit orders awaiting fill
        self._books: list[OrderBook] = []  # all step books, for execution-latency lookup
        self._future_mids: list[Optional[float]] = []
        self._step_idx: int = -1
        self._last_volume: float = 0.0

    def prepare_steps(self, steps: list[MarketStep]):
        self._books = [step.book for step in steps]
        self._future_mids = [step.book.mid() for step in steps]
        self._step_idx = -1

    def on_step(self, step: MarketStep):
        # The agent observes THIS step's book (the engine passes step.book into the
        # StrategyContext). Latency does not stale the observed data — it only delays
        # where OUR orders execute, to the book/trades at t+latency_steps (see _exec_idx).
        self._step_idx += 1
        self.book = step.book
        self._last_volume = step.step_volume

    def _exec_idx(self) -> int:
        """Step index whose book/trades an order decided now executes against (t+latency)."""
        idx = self._step_idx + max(0, self.f.latency_steps)
        if self._books:
            idx = min(idx, len(self._books) - 1)
        return idx

    def _exec_book(self) -> OrderBook:
        idx = self._exec_idx()
        if self._books and 0 <= idx < len(self._books):
            return self._books[idx]
        return self.book

    # --- aggressive path: market order ---
    def submit(self, order: Order) -> list[Fill]:
        if order.qty <= 0:
            return []
        if order.type == "market":
            # Execution latency: the marketable order lands on the book at t+latency_steps.
            book = self._exec_book()
            avg, filled = book.walk(order.side, order.qty)
            if filled <= 0:
                return []
            fee = filled * avg * self.f.taker_fee_bps / 1e4
            return [Fill(order.side, filled, avg, fee, "taker", book.ts)]
        # --- passive path: rest a limit order (simplified queue model) ---
        # The limit order also arrives late: it becomes active at t+latency_steps and
        # queues into that book.
        apply_idx = self._exec_idx()
        qa = self._queue_ahead_at(order.side, order.price, apply_idx)
        self._resting.append(dict(order=order, remaining=order.qty, queue_ahead=qa,
                                  apply_idx=apply_idx))
        return []

    def _queue_ahead(self, side, price):
        return self._queue_ahead_at(side, price, self._step_idx)

    def _queue_ahead_at(self, side, price, idx):
        book = self._books[idx] if (self._books and 0 <= idx < len(self._books)) else self.book
        b = book.bids if side == "buy" else book.asks
        return float(b.get(float(price), 0.0))

    def collect_resting_fills(self, max_fill: float | None = None, *args, **kwargs) -> list[Fill]:
        """Trade-stream-driven passive fills with adverse selection applied.

        A resting limit may only fill when market volume occurs at the touch price,
        and a future mid is used to charge an adverse-selection cost on each passive fill.
        """
        fills, still = [], []
        avail = self._last_volume
        total_returned = 0.0
        for r in self._resting:
            # Execution latency: a limit order is not active until it has arrived
            # (at t+latency_steps); keep it parked until then.
            if r.get("apply_idx", self._step_idx) > self._step_idx:
                still.append(r)
                continue
            o = r["order"]
            eligible = (o.side == "buy" and self.book.best_bid() is not None and o.price >= self.book.best_bid()) or \
                       (o.side == "sell" and self.book.best_ask() is not None and o.price <= self.book.best_ask())
            if eligible and avail > 0:
                eat = min(r["queue_ahead"], avail)
                r["queue_ahead"] -= eat
                avail -= eat
                if r["queue_ahead"] <= 1e-12 and avail > 0:
                    intended = min(r["remaining"], avail)
                    # Enforce a global max_fill if requested (engine passes remaining)
                    if max_fill is not None:
                        allowed = min(intended, max(0.0, max_fill - total_returned))
                    else:
                        allowed = intended
                    # reduce the resting remaining by the intended amount, then put back any disallowed portion
                    r["remaining"] -= intended
                    not_allowed = intended - allowed
                    if not_allowed > 0:
                        r["remaining"] += not_allowed
                        avail += not_allowed
                    if allowed > 0:
                        avail -= allowed
                        total_returned += allowed
                        fqty = allowed
                        fee = fqty * o.price * self.f.maker_fee_bps / 1e4
                        future_idx = min(self._step_idx + self.f.adverse_selection_horizon_steps,
                                         len(self._future_mids) - 1)
                        future_mid = self._future_mids[future_idx] if self._future_mids else None
                        if future_mid is None:
                            future_mid = self.book.mid() or o.price
                        if o.side == "buy":
                            adverse_unit = max(0.0, o.price - future_mid)
                        else:
                            adverse_unit = max(0.0, future_mid - o.price)
                        # Reported separately from the fee. Both enter the
                        # shortfall; only one of them is a fee.
                        adverse = adverse_unit * fqty
                        fills.append(Fill(o.side, fqty, o.price, fee, "maker",
                                          self.book.ts, adverse_cost=adverse))
            if r["remaining"] > 1e-12:
                still.append(r)
        self._resting = still
        return fills

    def cancel_all(self) -> float:
        unfilled = sum(r["remaining"] for r in self._resting)
        self._resting = []
        return unfilled
