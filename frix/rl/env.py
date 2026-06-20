from __future__ import annotations

import numpy as np
from collections import deque
from typing import Iterable, Optional

import gymnasium as gym
from gymnasium import spaces

from frix.core import Order, FrictionModel, MarketStep, ReplaySource, SimulatedVenue
from frix.rl.features import build_observation


class ExecutionEnv(gym.Env):
    """Gymnasium environment wrapping replay + SimulatedVenue for liquidation."""

    metadata = {"render.modes": ["human"]}

    def __init__(self,
                 windows: list[list[MarketStep]],
                 side: str = "buy",
                 parent_qty: float = 1.0,
                 friction: Optional[FrictionModel] = None,
                 risk_lambda: float = 0.0,
                 force_complete_penalty: float = 50.0,
                 discrete: bool = False,
                 n_bins: int = 11,
                 seed: Optional[int] = None):
        self.windows = windows
        self.side = side
        self.parent_qty = parent_qty
        self.friction = friction or FrictionModel()
        self.risk_lambda = risk_lambda
        self.force_complete_penalty = force_complete_penalty
        self.discrete = discrete
        self.n_bins = n_bins
        self._rng = np.random.default_rng(seed)

        if discrete:
            raise NotImplementedError("Discrete action space is not supported for the current RL env")
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)

        self._current_window = None
        self._current_step = 0
        self._remaining = parent_qty
        self._arrival_mid = 1.0
        self._venue = None
        self._last_mid = None
        self._running_shortfall = 0.0
        self._notional_cost = 0.0
        self._filled_qty = 0.0
        self._total_fees = 0.0

    def seed(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.seed(seed)

        if not self.windows:
            raise ValueError("No market windows available for reset")

        self._current_window = self._rng.choice(self.windows)
        self._current_step = 0
        self._remaining = self.parent_qty
        self._arrival_mid = self._current_window[0].book.mid() or 1.0
        self._venue = SimulatedVenue(self.friction)
        self._last_mid = self._current_window[0].book.mid() or self._arrival_mid
        self._running_shortfall = 0.0
        self._notional_cost = 0.0
        self._filled_qty = 0.0
        self._total_fees = 0.0
        self._recent_volume = 0.0

        obs = self._make_observation(self._current_window[0])
        return obs, {}

    def step(self, action):
        if self._current_window is None:
            raise RuntimeError("Environment must be reset before stepping")

        step = self._current_window[self._current_step]
        self._venue.on_step(step)
        self._process_resting_fills()
        self._recent_volume = step.step_volume

        reward = 0.0

        if self._remaining > 1e-9:
            order = self._action_to_order(action)
            if order.qty > 1e-9:
                for f in self._venue.submit(order):
                    reward -= self._apply_fill(f)

        is_final = self._current_step == len(self._current_window) - 1
        if is_final and self._remaining > 1e-9:
            for f in self._venue.submit(Order(self.side, self._remaining, "market")):
                reward -= self._apply_fill(f)
            penalty = self.force_complete_penalty * (self._remaining / max(1e-9, self.parent_qty))
            reward -= penalty

        risk_cost = self.risk_lambda * (self._remaining / max(1e-9, self.parent_qty)) ** 2
        reward -= risk_cost

        self._current_step += 1
        terminated = is_final
        truncated = False
        obs = self._make_observation(step)
        info = {
            "remaining": self._remaining,
            "filled_qty": self._filled_qty,
            "arrival_mid": self._arrival_mid,
            "cumulative_shortfall_bps": self._running_shortfall,
        }
        return obs, float(reward), terminated, truncated, info

    def _action_to_order(self, action):
        action = np.asarray(action, dtype=np.float32).ravel()
        if action.size < 2:
            raise ValueError("Action must be a 2D vector [qty_frac, aggressiveness]")
        qty_frac = float(action[0])
        aggression = float(action[1])
        qty = max(0.0, min(1.0, qty_frac)) * self._remaining
        aggression = max(0.0, min(1.0, aggression))
        order_type = "market" if aggression >= 0.5 else "limit"
        if order_type == "limit":
            if self.side == "buy":
                px = self._venue.book.best_bid()
            else:
                px = self._venue.book.best_ask()
            if px is None:
                return Order(self.side, qty, "market")
            return Order(self.side, qty, "limit", price=px)
        return Order(self.side, qty, "market")

    def _process_resting_fills(self):
        for f in self._venue.collect_resting_fills():
            self._apply_fill(f)

    def _apply_fill(self, fill):
        sign = 1.0 if fill.side == "buy" else -1.0
        unit_price_cost = sign * (fill.price - self._arrival_mid)
        unit_fee = fill.fee / max(1e-9, fill.qty)
        notional_cost = (unit_price_cost + unit_fee) * fill.qty
        self._notional_cost += notional_cost
        self._total_fees += fill.fee
        self._filled_qty += fill.qty
        self._remaining = max(0.0, self._remaining - fill.qty)
        self._running_shortfall = (
            self._notional_cost / max(1e-9, self._filled_qty * self._arrival_mid) * 1e4
        )
        return notional_cost / (self.parent_qty * self._arrival_mid) * 1e4

    def _make_observation(self, step: MarketStep):
        trailing_return = 0.0
        current_mid = step.book.mid() or self._last_mid
        if self._last_mid and self._last_mid > 0:
            trailing_return = (current_mid - self._last_mid) / self._last_mid
        self._last_mid = current_mid

        ctx = type("_", (), {})()
        ctx.step = self._current_step
        ctx.n_steps = len(self._current_window)
        ctx.remaining = self._remaining
        ctx.parent_qty = self.parent_qty
        ctx.book = step.book
        ctx.recent_volume = self._recent_volume
        ctx.resting_size = sum(r["remaining"] for r in self._venue._resting) if self._venue else 0.0
        obs = build_observation(ctx, step.book,
                                running_shortfall=self._running_shortfall,
                                trailing_short_return=trailing_return,
                                resting_size=ctx.resting_size)
        return obs

    def render(self, mode="human"):
        print(f"step={self._current_step} remaining={self._remaining:.4f}")

    def close(self):
        pass
