"""
"Getting above the ~29.5 bps Taiwan intraday cost" — decomposed.

Key idea: the same gross signal is a loser or a winner depending almost entirely
on your COST STRUCTURE, not on signal cleverness. We hold the signal fixed (the
ML-gated VWAP-reversion from the pipeline) and only change how we pay.

Cost components (round-trip, fraction of notional):
  - day-trade securities transaction tax  = 15.0 bps  (sell side, the HARD FLOOR)
  - broker commission, 2 sides            =  8.55 bps retail / ~1.0 bps institutional
  - spread                                =  6.0 bps if you CROSS / 0 if you POST

The 15 bps tax is why intraday SCALPING is mathematically dead in TW and why
UC Capital leans on ETF-arb / market-making structures with tax advantages.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

SESSION_MIN, FLAT_BY, LATE_CUTOFF = 270, 265, 255
DAYTRADE_TAX, HALF_SPREAD = 0.0015, 3.0 / 1e4
P = dict(stop_z=1.5, lookback=30, max_trades=6, min_atr_pct=0.0004)
FEATURES = ["absz", "atr_pct", "rvol30", "minute", "ret5", "vol_ratio", "dist_open"]


def cost_frac(mode="retail", passive=False):
    comm_ps = 0.001425 * 0.30 if mode == "retail" else 0.00005
    spread  = 0.0 if passive else 2 * HALF_SPREAD
    return 2 * comm_ps + DAYTRADE_TAX + spread


def make_day(rng, base, reverting):
    n = SESSION_MIN
    if reverting:
        p = np.empty(n); p[0] = base
        for t in range(1, n):
            p[t] = p[t-1] + 0.05 * (base - p[t-1]) + rng.normal(0, base * 0.0011)
    else:
        drift = rng.choice([-1, 1]) * base * 0.00018
        p = base + np.cumsum(rng.normal(drift, base * 0.0016, n))
    return p, rng.lognormal(10.0, 0.4, n)


def load_minute_bars(n_days=320, seed=7):
    rng = np.random.default_rng(seed); base = 50.0; days = []
    for _ in range(n_days):
        p, v = make_day(rng, base, rng.random() < 0.6)
        days.append((p, v)); base = max(20.0, base * (1 + rng.normal(0, 0.004)))
    return days


def simulate_day(prices, vols, day_id, entry_z):
    """Stores GROSS return per trade so we can re-cost under any structure."""
    vwap  = np.cumsum(prices * vols) / np.cumsum(vols)
    sigma = pd.Series(prices).rolling(P["lookback"]).std(ddof=0).to_numpy()
    rets  = np.diff(prices, prepend=prices[0]) / prices
    rvol  = pd.Series(rets).rolling(30).std(ddof=0).to_numpy()
    atr   = pd.Series(np.abs(rets)).rolling(14).mean().to_numpy()
    vavg  = pd.Series(vols).rolling(30).mean().to_numpy()
    open_px = prices[0]
    trades, m, n_tr = [], P["lookback"], 0
    while m < LATE_CUTOFF and n_tr < P["max_trades"]:
        sig = sigma[m]
        if not np.isfinite(sig) or sig <= 0 or not np.isfinite(atr[m]) or atr[m] < P["min_atr_pct"]:
            m += 1; continue
        z = (prices[m] - vwap[m]) / sig
        if abs(z) < entry_z:
            m += 1; continue
        d, p0, sig0 = (-1 if z > 0 else 1), prices[m], sig
        feat = {"day": day_id, "absz": abs(z), "atr_pct": atr[m],
                "rvol30": rvol[m] if np.isfinite(rvol[m]) else 0.0, "minute": m,
                "ret5": (prices[m] - prices[max(0, m-5)]) / prices[max(0, m-5)],
                "vol_ratio": vols[m] / vavg[m] if (np.isfinite(vavg[m]) and vavg[m] > 0) else 1.0,
                "dist_open": (prices[m] - open_px) / open_px}
        exit_idx = FLAT_BY
        for k in range(m + 1, FLAT_BY + 1):
            if (d == 1 and (prices[k] >= vwap[k] or prices[k] <= p0 - P["stop_z"]*sig0)) or \
               (d == -1 and (prices[k] <= vwap[k] or prices[k] >= p0 + P["stop_z"]*sig0)):
                exit_idx = k; break
        feat["gross"] = d * (prices[exit_idx] - p0) / p0
        trades.append(feat); n_tr += 1; m = exit_idx + 1
    return trades


def gated_test_set(entry_z=2.0):
    days = load_minute_bars()
    df = pd.DataFrame([t for i, (p, v) in enumerate(days) for t in simulate_day(p, v, i, entry_z)])
    df["win"] = (df["gross"] - cost_frac("retail", False) > 0).astype(int)
    split = int(df["day"].quantile(0.60))
    train, test = df[df["day"] <= split], df[df["day"] > split].copy()
    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                         max_iter=250, l2_regularization=1.0, random_state=0)
    clf.fit(train[FEATURES], train["win"])
    test["p"] = clf.predict_proba(test[FEATURES])[:, 1]
    return df, test[test["p"] >= 0.55]


# ---- 1) Same gated signal, three cost structures ----
df, gated = gated_test_set(entry_z=2.0)
gross_bps = gated["gross"].mean() * 1e4
print(f"Gated signal gross capture / trade : {gross_bps:+.1f} bps  (n={len(gated)})\n")
print("Net / trade after costs, SAME signal:")
for label, mode, passive in [("Retail + cross spread", "retail", False),
                             ("Institutional + cross", "inst", False),
                             ("Institutional + PASSIVE", "inst", True)]:
    c = cost_frac(mode, passive) * 1e4
    net = gross_bps - c
    flag = "  <-- ABOVE COSTS" if net > 0 else ""
    print(f"  {label:<26} cost={c:5.1f}bps   net/trade={net:+6.1f}bps{flag}")

# ---- 2) Selectivity lever: bigger dislocations -> bigger gross capture ----
print("\nSelectivity lever (gross capture / trade, all signals):")
for ez in (2.0, 2.5, 3.0):
    g = pd.DataFrame([t for i, (p, v) in enumerate(load_minute_bars())
                      for t in simulate_day(p, v, i, ez)])
    print(f"  entry_z={ez}:  gross={g['gross'].mean()*1e4:+5.1f} bps   trades={len(g)}")
print("\nNote: tune entry_z on VALIDATION, never on the test set.")
