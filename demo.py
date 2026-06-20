"""
FRIX demo — proves the harness runs end-to-end on synthetic LOB data.

Swap `make_synthetic_day(...)` / ReplaySource for real Binance/Bybit dumps (Phase 0),
or for frix.live.LiveSource to go live — the engine and strategies are unchanged.

Synthetic data only proves the MACHINERY (book-walking, friction, fills, metrics,
baseline comparison) works. It is NOT evidence of any edge.
"""
import numpy as np

from frix import (
    OrderBook, MarketStep, ReplaySource,
    FrictionModel, SimulatedVenue, ExecutionEngine,
    TWAP, VWAP, POV, AlmgrenChriss, SubmitAndLeave,
)

TICK = 0.01
N_STEPS = 60
N_LEVELS = 12


def make_synthetic_day(seed, n_steps=N_STEPS, base=100.0):
    rng = np.random.default_rng(seed)
    steps = []
    mid = base
    for i in range(n_steps):
        mid += rng.normal(0, base * 0.0006)            # mid random walk
        # U-shaped intraday volume (busier at open/close)
        u = 1.0 + 1.5 * (abs(i - n_steps / 2) / (n_steps / 2)) ** 2
        vol = float(rng.lognormal(mean=np.log(18 * u), sigma=0.35))
        bids, asks = [], []
        for k in range(N_LEVELS):
            ap = round(mid + TICK * (0.5 + k), 2)
            bp = round(mid - TICK * (0.5 + k), 2)
            asz = float(rng.lognormal(mean=np.log(25), sigma=0.4))
            bsz = float(rng.lognormal(mean=np.log(25), sigma=0.4))
            asks.append((ap, asz)); bids.append((bp, bsz))
        ob = OrderBook(); ob.apply_snapshot(bids, asks, ts=i)
        steps.append(MarketStep(ts=i, book=ob, step_volume=vol))
    return steps


def avg_volume_profile(seeds, n_steps=N_STEPS):
    """Average profile from INDEPENDENT days (no look-ahead into the test day)."""
    prof = np.zeros(n_steps)
    for s in seeds:
        prof += np.array([st.step_volume for st in make_synthetic_day(s, n_steps)])
    return (prof / len(seeds)).tolist()


def run():
    test = make_synthetic_day(seed=42)
    profile = avg_volume_profile(range(100, 110))
    friction = FrictionModel(taker_fee_bps=5.0, maker_fee_bps=1.0)

    SIDE, QTY = "buy", 180.0
    strategies = [
        TWAP(),
        VWAP(profile),
        POV(rho=0.20),
        AlmgrenChriss(sigma=1.0, eta=1.0, lam=0.001),  # lam>0 -> front-loaded vs TWAP
        SubmitAndLeave(),
    ]

    arrival = test[0].book.mid()
    print(f"Parent order: {SIDE} {QTY:.0f} over {N_STEPS} steps | arrival mid = {arrival:.4f}")
    print(f"Friction: taker {friction.taker_fee_bps} bps / maker {friction.maker_fee_bps} bps\n")
    print(f"{'Strategy':<18}{'IS (bps)':>10}{'fees(bps)':>11}{'maker%':>9}{'fill%':>8}{'avg px':>10}")
    print("-" * 66)
    for strat in strategies:
        venue = SimulatedVenue(friction)
        eng = ExecutionEngine(ReplaySource(test), venue)
        r = eng.run(strat, SIDE, QTY, N_STEPS)
        print(f"{r.strategy:<18}{r.is_bps:>10.2f}{r.fees_bps:>11.2f}"
              f"{r.maker_ratio*100:>8.0f}%{r.completion*100:>7.0f}%{r.avg_price:>10.4f}")
    print("\nIS = implementation shortfall vs arrival mid, fees included (positive = costlier).")
    print("Reminder: synthetic data => this only proves the harness discriminates strategies.")


if __name__ == "__main__":
    run()
