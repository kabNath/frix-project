"""
frix.strategies — classical execution baselines.

All implement ExecutionStrategy.decide(ctx) -> list[Order] for the current step.
Scheduling baselines emit MARKET orders (standard). SubmitAndLeave emits a passive LIMIT.
No look-ahead: strategies use only past/known info (e.g. trailing volume), never the
current step's realized future volume.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import sinh
from typing import Optional

from .core import Order, OrderBook


@dataclass
class StrategyContext:
    step: int
    n_steps: int
    side: str
    remaining: float        # inventory still to execute
    parent_qty: float
    book: OrderBook
    recent_volume: float    # trailing avg step volume (look-ahead-free)
    arrival_mid: float
    resting_size: float = 0.0
    running_shortfall: float = 0.0


class ExecutionStrategy(ABC):
    name = "base"
    @abstractmethod
    def decide(self, ctx: StrategyContext) -> list[Order]: ...


class TWAP(ExecutionStrategy):
    name = "TWAP"
    def decide(self, ctx):
        slices_left = ctx.n_steps - ctx.step
        qty = ctx.remaining / max(1, slices_left)
        return [Order(ctx.side, qty, "market")]


class VWAP(ExecutionStrategy):
    """Trades proportional to a PROVIDED average volume profile (no look-ahead).
    profile: list summing to ~1, length n_steps. Pass a historical/average profile."""
    name = "VWAP"
    def __init__(self, profile: list[float]):
        s = sum(profile) or 1.0
        self.profile = [p / s for p in profile]
    def decide(self, ctx):
        remaining_profile = sum(self.profile[ctx.step:]) or 1e-9
        frac_now = self.profile[ctx.step] / remaining_profile
        qty = ctx.remaining * frac_now
        return [Order(ctx.side, qty, "market")]


class POV(ExecutionStrategy):
    """Percentage-of-volume: participate at rate `rho` of recent (trailing) volume."""
    name = "POV"
    def __init__(self, rho: float = 0.1):
        self.rho = rho
    def decide(self, ctx):
        target = self.rho * ctx.recent_volume
        slices_left = ctx.n_steps - ctx.step
        floor = ctx.remaining / max(1, slices_left)   # don't fall behind schedule
        qty = min(ctx.remaining, max(target, floor))
        return [Order(ctx.side, qty, "market")]


class AlmgrenChriss(ExecutionStrategy):
    """Closed-form optimal trajectory: x_j = X * sinh(k*(T-t_j)) / sinh(k*T),
    k = sqrt(lambda * sigma^2 / eta). lambda->0 reduces to TWAP (linear).
    sigma: per-step vol; eta: temporary-impact coef; lam: risk aversion."""
    name = "Almgren-Chriss"
    def __init__(self, sigma: float, eta: float, lam: float):
        self.sigma, self.eta, self.lam = sigma, eta, lam

    def _holdings_frac(self, n_steps):
        k2 = self.lam * self.sigma ** 2 / max(self.eta, 1e-12)
        k = k2 ** 0.5
        if k * n_steps < 1e-6:                          # lambda ~ 0 -> linear (TWAP)
            return [1 - j / n_steps for j in range(n_steps + 1)]
        denom = sinh(k * n_steps)
        return [sinh(k * (n_steps - j)) / denom for j in range(n_steps + 1)]

    def decide(self, ctx):
        if not hasattr(self, "_traj") or self._traj_n != ctx.n_steps:
            self._traj = self._holdings_frac(ctx.n_steps)
            self._traj_n = ctx.n_steps
        target_remaining = ctx.parent_qty * self._traj[min(ctx.step + 1, ctx.n_steps)]
        qty = max(0.0, ctx.remaining - target_remaining)
        return [Order(ctx.side, qty, "market")]


class SubmitAndLeave(ExecutionStrategy):
    """Naive passive baseline: rest the whole order at the touch; engine force-completes
    any unfilled remainder by market order at T. Exercises the (simplified) limit path."""
    name = "Submit-and-leave"
    def __init__(self):
        self._placed = False
    def decide(self, ctx):
        if self._placed:
            return []
        self._placed = True
        px = ctx.book.best_bid() if ctx.side == "buy" else ctx.book.best_ask()
        if px is None:
            return [Order(ctx.side, ctx.remaining, "market")]
        return [Order(ctx.side, ctx.remaining, "limit", price=px)]
