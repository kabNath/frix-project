from __future__ import annotations

import numpy as np

from frix.strategies import StrategyContext
from frix.core import OrderBook


def build_observation(ctx: StrategyContext, book: OrderBook,
                      running_shortfall: float = 0.0,
                      trailing_short_return: float = 0.0,
                      resting_size: float = 0.0) -> np.ndarray:
    """Build a normalized observation vector from the current execution state."""
    mid = book.mid() or 1.0
    spread = book.spread() or 0.0
    spread_bps = (spread / mid * 1e4) if mid else 0.0
    imbalances = [book.imbalance(levels=l) for l in (1, 5, 10)]
    micro = book.microprice() or mid
    micro_mid = ((micro - mid) / mid) if mid else 0.0

    time_remaining = max(0.0, (ctx.n_steps - ctx.step) / max(1, ctx.n_steps))
    inventory_remaining = ctx.remaining / max(1e-9, ctx.parent_qty)
    recent_volume_ratio = ctx.recent_volume / max(1e-9, ctx.parent_qty / max(1, ctx.n_steps))
    trailing_realized_vol = ctx.recent_volume / max(1e-9, ctx.parent_qty)
    resting_fraction = resting_size / max(1e-9, ctx.parent_qty)

    obs = np.asarray([
        time_remaining,
        inventory_remaining,
        spread_bps,
        *imbalances,
        micro_mid,
        trailing_short_return,
        trailing_realized_vol,
        recent_volume_ratio,
        running_shortfall,
        resting_fraction,
    ], dtype=np.float32)
    return obs
