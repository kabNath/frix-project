from __future__ import annotations

import pathlib

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm

from frix.strategies import ExecutionStrategy
from frix.strategies import StrategyContext
from frix.core import Order, OrderBook
from frix.rl.features import build_observation


class RLStrategy(ExecutionStrategy):
    name = "RL"

    def __init__(self, model_path: str, algo: str = "PPO"):
        self.model_path = model_path
        self.algo = algo.upper()
        self.model = self._load_model(model_path)
        self.name = f"RL-{self.algo}"

    def _resolve_model_path(self, path: str) -> pathlib.Path:
        model_path = pathlib.Path(path)
        if model_path.exists():
            return model_path
        alternative = model_path.with_suffix(".zip")
        if alternative.exists():
            return alternative
        raise FileNotFoundError(f"RL model not found: {path} or {alternative}")

    def _load_model(self, path: str) -> BaseAlgorithm:
        model_path = self._resolve_model_path(path)
        if self.algo == "PPO":
            return PPO.load(str(model_path), device="cpu")
        if self.algo == "SAC":
            return SAC.load(str(model_path), device="cpu")
        raise ValueError(f"Unsupported RL algorithm: {self.algo}")

    def decide(self, ctx: StrategyContext) -> list[Order]:
        obs = build_observation(ctx, ctx.book)
        action, _ = self.model.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32).ravel()
        if action.size < 2:
            raise ValueError("Expected a 2D action [qty_frac, aggressiveness]")
        qty_frac = float(action[0])
        aggression = float(action[1])
        qty = max(0.0, min(1.0, qty_frac)) * ctx.remaining
        order_type = "market" if aggression >= 0.5 else "limit"
        if order_type == "limit":
            if ctx.side == "buy":
                px = ctx.book.best_bid()
            else:
                px = ctx.book.best_ask()
            if px is None:
                return [Order(ctx.side, qty, "market")]
            return [Order(ctx.side, qty, "limit", price=px)]
        return [Order(ctx.side, qty, "market")]
