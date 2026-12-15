"""
frix.engine — runs ONE parent order through (strategy x venue x data source) and
computes execution metrics. Same engine drives replay and live (the venue/source
swap is invisible here).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque

from .core import MarketDataSource, ExecutionVenue, SimulatedVenue, Order, Fill, OrderBook
from .strategies import ExecutionStrategy, StrategyContext


@dataclass
class ExecutionResult:
    strategy: str
    side: str
    parent_qty: float
    arrival_mid: float
    fills: list = field(default_factory=list)

    # ---- metrics ----
    @property
    def filled_qty(self):
        return sum(f.qty for f in self.fills)

    @property
    def avg_price(self):
        q = self.filled_qty
        return sum(f.qty * f.price for f in self.fills) / q if q > 0 else float("nan")

    @property
    def fees_paid(self):
        """Exchange fees only. Adverse selection is reported by `adverse_paid`."""
        return sum(f.fee for f in self.fills)

    @property
    def adverse_paid(self):
        """Adverse-selection cost on passive fills, in quote currency.

        Separate from `fees_paid` since 2026-12-15. Before that the venue folded
        it into each fill's fee, so a maker-heavy strategy's reported fee was
        fee + adverse selection: with a 1 bps maker fee, a fully passive
        strategy reported about 6 bps of "fees" on the synthetic book. Shortfall
        is unchanged -- it always counted both, which is right -- but any table
        that read the fee column for a maker-heavy strategy was reading a
        conflated number.
        """
        return sum(getattr(f, "adverse_cost", 0.0) for f in self.fills)

    @property
    def completion(self):
        raw = self.filled_qty / self.parent_qty if self.parent_qty else 0.0
        # Clamp to [0,1]
        return max(0.0, min(1.0, raw))

    @property
    def is_bps(self):
        """Implementation shortfall as a COST in bps (positive = worse than arrival mid),
        fees included."""
        if self.filled_qty <= 0:
            return float("nan")
        sign = 1.0 if self.side == "buy" else -1.0
        price_cost = sign * (self.avg_price - self.arrival_mid)
        # Fees and adverse selection both belong here: both are costs the trader
        # actually bears. Splitting them changed the reporting, not this total.
        per_unit = price_cost + (self.fees_paid + self.adverse_paid) / self.filled_qty
        return per_unit / self.arrival_mid * 1e4

    @property
    def fees_bps(self):
        """Exchange fees as bps of executed notional -- fees and nothing else."""
        notional = self.filled_qty * self.arrival_mid
        return self.fees_paid / notional * 1e4 if notional > 0 else 0.0

    @property
    def adverse_bps(self):
        """Adverse-selection cost as bps of executed notional."""
        notional = self.filled_qty * self.arrival_mid
        return self.adverse_paid / notional * 1e4 if notional > 0 else 0.0

    @property
    def price_bps(self):
        """Price paid against the arrival mid, fees and adverse selection aside.

        `price_bps + fees_bps + adverse_bps` reconstructs `is_bps` up to the
        difference between weighting by executed notional and by arrival
        notional, which is nil when the order completes.
        """
        if self.filled_qty <= 0:
            return float("nan")
        sign = 1.0 if self.side == "buy" else -1.0
        return sign * (self.avg_price - self.arrival_mid) / self.arrival_mid * 1e4

    @property
    def maker_ratio(self):
        n = len(self.fills)
        return sum(1 for f in self.fills if f.liquidity == "maker") / n if n else 0.0


class ExecutionEngine:
    def __init__(self, source: MarketDataSource, venue: ExecutionVenue, vol_window: int = 10):
        self.source = source
        self.venue = venue
        self.vol_window = vol_window

    def run(self, strategy: ExecutionStrategy, side: str, parent_qty: float,
            horizon_steps: int) -> ExecutionResult:
        steps = list(self.source)[:horizon_steps]
        if not steps:
            raise ValueError("no market data")
        arrival_mid = steps[0].book.mid()
        res = ExecutionResult(strategy.name, side, parent_qty, arrival_mid)
        if isinstance(self.venue, SimulatedVenue):
            self.venue.prepare_steps(steps)

        remaining = parent_qty
        recent = deque(maxlen=self.vol_window)
        n = len(steps)
        running_shortfall = 0.0
        cumulative_cost = 0.0
        cumulative_filled = 0.0

        for i, step in enumerate(steps):
            self.venue.on_step(step)

            # passive fills realized this step (resting limit orders)
            for f in self.venue.collect_resting_fills(max_fill=remaining):
                # Safety cap in engine as well
                fqty = min(f.qty, remaining)
                if fqty <= 0:
                    # no remaining demand; ensure venue cancels remaining resting orders
                    if hasattr(self.venue, 'cancel_all'):
                        self.venue.cancel_all()
                    break
                # scale fee AND adverse-selection cost proportionally if partial;
                # scaling only the fee would silently charge the full
                # adverse-selection cost on a fraction of the quantity.
                per_qty = max(1e-9, f.qty)
                fee = f.fee / per_qty * fqty
                adverse = getattr(f, "adverse_cost", 0.0) / per_qty * fqty
                res.fills.append(Fill(f.side, fqty, f.price, fee, f.liquidity, f.ts,
                                      adverse_cost=adverse))
                remaining -= fqty
                sign = 1.0 if f.side == "buy" else -1.0
                unit_price_cost = sign * (f.price - arrival_mid)
                cumulative_cost += (unit_price_cost
                                    + (fee + adverse) / max(1e-9, fqty)) * fqty
                cumulative_filled += fqty
            if cumulative_filled > 0:
                running_shortfall = cumulative_cost / (cumulative_filled * arrival_mid) * 1e4

            if remaining <= 1e-9:
                continue

            resting_size = 0.0
            if hasattr(self.venue, '_resting'):
                resting_size = sum(r['remaining'] for r in self.venue._resting)

            ctx = StrategyContext(
                step=i, n_steps=n, side=side, remaining=remaining,
                parent_qty=parent_qty, book=step.book,
                recent_volume=(sum(recent) / len(recent)) if recent else step.step_volume,
                arrival_mid=arrival_mid,
                resting_size=resting_size,
                running_shortfall=running_shortfall,
            )
            for order in strategy.decide(ctx):
                order.qty = min(order.qty, remaining)
                if order.qty <= 1e-9:
                    continue
                for f in self.venue.submit(order):
                    res.fills.append(f)
                    remaining -= f.qty
                    sign = 1.0 if f.side == "buy" else -1.0
                    unit_price_cost = sign * (f.price - arrival_mid)
                    cumulative_cost += (
                        unit_price_cost
                        + (f.fee + getattr(f, "adverse_cost", 0.0)) / max(1e-9, f.qty)
                    ) * f.qty
                    cumulative_filled += f.qty
            if cumulative_filled > 0:
                running_shortfall = cumulative_cost / (cumulative_filled * arrival_mid) * 1e4
            recent.append(step.step_volume)

        # force completion: cancel any resting orders, then market out the TRUE remainder.
        # `remaining` already equals parent_qty - filled (unfilled resting size was never
        # subtracted from it), so the top-up must be (parent_qty - already-executed qty).
        # Do NOT add cancel_all() back on top — that double-counts the unfilled resting size
        # and lets e.g. Submit-and-leave execute ~2x parent when the passive never fills.
        if isinstance(self.venue, SimulatedVenue):
            self.venue.cancel_all()
        top_up = parent_qty - res.filled_qty
        if top_up > 1e-9:
            for f in self.venue.submit(Order(side, top_up, "market")):
                res.fills.append(f)
        # Invariant (every episode): never execute more than the parent order.
        eps = 1e-8
        assert res.filled_qty <= parent_qty + eps, (
            f"Executed qty {res.filled_qty:.6f} exceeded parent_qty {parent_qty:.6f}"
        )
        return res
