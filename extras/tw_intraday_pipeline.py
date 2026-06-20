"""
Taiwan intraday research pipeline
=================================
VWAP-reversion baseline + an ML "tradeable-regime" gate, validated walk-forward,
with a Taiwan day-trade (現股當沖) cost model.

Honest scope
------------
- Backend-agnostic: the strategy/backtest runs on a minute-bar DataFrame.
  The demo uses a SYNTHETIC generator so the file runs end-to-end with no data.
  Replace `load_minute_bars()` with Shioaji (Sinopac) / FinMind / TEJ for real
  TWSE data (QuantConnect does NOT carry TWSE intraday data).
- Taiwan reality baked in: session 09:00-13:30 (270 min), force-flat by 13:25,
  cost = broker commission (both sides) + day-trade securities-transaction tax
  (0.15%, the halved 當沖 rate, sell side) + assumed spread.
- The ML gate is only kept if it BEATS the baseline OUT-OF-SAMPLE. We test that
  explicitly. A gate that doesn't beat the baseline is noise — we say so.

This demonstrates intraday thinking + a correct ML-research loop.
It is NOT a production edge: synthetic data only proves the *mechanism*.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

# ----------------------- Taiwan market constants -----------------------
SESSION_MIN   = 270            # 09:00 -> 13:30 continuous trading
FLAT_BY       = 265            # force flat 5 min before the close (13:25)
LATE_CUTOFF   = 255            # do not OPEN a new trade after this minute
DAYTRADE_TAX  = 0.0015         # 現股當沖 securities transaction tax (halved), sell side
COMMISSION_PS = 0.001425 * 0.30  # broker fee per side after a ~3折 high-volume discount
HALF_SPREAD   = 3.0 / 1e4      # assumed half-spread paid per side (bps -> frac). TUNE.

def roundtrip_cost_frac() -> float:
    """Cost of one full round-trip as a fraction of notional."""
    fees   = COMMISSION_PS + (COMMISSION_PS + DAYTRADE_TAX)  # buy side + sell side
    spread = 2 * HALF_SPREAD                                  # cross spread twice
    return fees + spread

# ----------------------- Strategy parameters --------------------------
P = dict(entry_z=2.0, stop_z=1.5, lookback=30, max_trades=6, min_atr_pct=0.0004)

FEATURES = ["absz", "atr_pct", "rvol30", "minute", "ret5", "vol_ratio", "dist_open"]

# ----------------------- Synthetic data (replace me) ------------------
def make_day(rng, base, reverting):
    n = SESSION_MIN
    if reverting:                                   # quiet, mean-reverting tape
        theta, sig = 0.05, base * 0.0011
        p = np.empty(n); p[0] = base
        for t in range(1, n):
            p[t] = p[t-1] + theta * (base - p[t-1]) + rng.normal(0, sig)
    else:                                           # trending tape (reversion loses)
        drift = rng.choice([-1, 1]) * base * 0.00018
        p = base + np.cumsum(rng.normal(drift, base * 0.0016, n))
    vol = rng.lognormal(10.0, 0.4, n)
    return p, vol

def load_minute_bars(n_days=320, seed=7):
    """Demo loader. Returns list of (prices, volumes) per day. REPLACE for real data."""
    rng = np.random.default_rng(seed)
    base = 50.0
    days = []
    for _ in range(n_days):
        reverting = rng.random() < 0.6             # 60% reverting, 40% trending
        p, v = make_day(rng, base, reverting)
        days.append((p, v))
        base = max(20.0, base * (1 + rng.normal(0, 0.004)))  # slow level drift
    return days

# ----------------------- Backtest one session -------------------------
def simulate_day(prices, vols, day_id):
    vwap  = np.cumsum(prices * vols) / np.cumsum(vols)
    s     = pd.Series(prices)
    sigma = s.rolling(P["lookback"]).std(ddof=0).to_numpy()
    rets  = np.diff(prices, prepend=prices[0]) / prices
    rvol  = pd.Series(rets).rolling(30).std(ddof=0).to_numpy()
    atr   = pd.Series(np.abs(rets)).rolling(14).mean().to_numpy()    # atr% proxy
    vavg  = pd.Series(vols).rolling(30).mean().to_numpy()
    open_px, cost = prices[0], roundtrip_cost_frac()

    trades, m, n_tr = [], P["lookback"], 0
    while m < LATE_CUTOFF and n_tr < P["max_trades"]:
        sig = sigma[m]
        if not np.isfinite(sig) or sig <= 0 or not np.isfinite(atr[m]) or atr[m] < P["min_atr_pct"]:
            m += 1; continue
        z = (prices[m] - vwap[m]) / sig
        if abs(z) < P["entry_z"]:
            m += 1; continue

        direction, p0, sig0 = (-1 if z > 0 else 1), prices[m], sig
        feat = {
            "day": day_id, "absz": abs(z), "atr_pct": atr[m],
            "rvol30": rvol[m] if np.isfinite(rvol[m]) else 0.0,
            "minute": m, "ret5": (prices[m] - prices[max(0, m-5)]) / prices[max(0, m-5)],
            "vol_ratio": vols[m] / vavg[m] if (np.isfinite(vavg[m]) and vavg[m] > 0) else 1.0,
            "dist_open": (prices[m] - open_px) / open_px,
        }
        exit_idx = FLAT_BY                                  # default: time-exit
        for k in range(m + 1, FLAT_BY + 1):
            reverted = (direction == 1 and prices[k] >= vwap[k]) or \
                       (direction == -1 and prices[k] <= vwap[k])
            stopped  = (direction == 1 and prices[k] <= p0 - P["stop_z"] * sig0) or \
                       (direction == -1 and prices[k] >= p0 + P["stop_z"] * sig0)
            if reverted or stopped:
                exit_idx = k; break

        net = direction * (prices[exit_idx] - p0) / p0 - cost
        feat["net"], feat["win"] = net, int(net > 0)
        trades.append(feat)
        n_tr += 1
        m = exit_idx + 1
    return trades

# ----------------------- Metrics --------------------------------------
def metrics(tr: pd.DataFrame) -> dict:
    if len(tr) == 0:
        return dict(n=0, win=0, avg_bps=0, total=0, sharpe=0, maxdd=0)
    daily  = tr.groupby("day")["net"].sum()
    eq     = (1 + daily).cumprod()
    sharpe = daily.mean() / (daily.std(ddof=0) + 1e-12) * np.sqrt(252)
    maxdd  = (eq / eq.cummax() - 1).min()
    return dict(n=len(tr), win=tr["win"].mean(), avg_bps=tr["net"].mean() * 1e4,
                total=eq.iloc[-1] - 1, sharpe=sharpe, maxdd=maxdd)

def show(tag, m):
    print(f"  {tag:<16} trades={m['n']:<5} win={m['win']*100:5.1f}%  "
          f"net/trade={m['avg_bps']:+6.1f}bps  total={m['total']*100:+6.2f}%  "
          f"Sharpe={m['sharpe']:+5.2f}  maxDD={m['maxdd']*100:5.1f}%")

# ----------------------- Run ------------------------------------------
def main():
    print(f"Round-trip cost assumption: {roundtrip_cost_frac()*1e4:.1f} bps\n")

    days = load_minute_bars()
    all_tr = [t for i, (p, v) in enumerate(days) for t in simulate_day(p, v, i)]
    df = pd.DataFrame(all_tr)

    split = int(df["day"].quantile(0.60))            # temporal walk-forward split
    train, test = df[df["day"] <= split], df[df["day"] > split].copy()

    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                         max_iter=250, l2_regularization=1.0,
                                         random_state=0)
    clf.fit(train[FEATURES], train["win"])
    test["p"] = clf.predict_proba(test[FEATURES])[:, 1]

    thr   = 0.55                                     # only trade when P(win) >= 0.55
    gated = test[test["p"] >= thr]

    print("OUT-OF-SAMPLE (test days only):")
    show("Baseline (all)", metrics(test))
    show(f"ML-gated p>={thr}", metrics(gated))

    base_bps, gate_bps = metrics(test)["avg_bps"], metrics(gated)["avg_bps"]
    verdict = "GATE BEATS BASELINE OOS." if gate_bps > base_bps else \
              "Gate does NOT beat baseline -> it's noise, discard it."
    print(f"\n  Verdict: {verdict}")
    print(f"  Kept {len(gated)}/{len(test)} signals "
          f"({len(gated)/max(1,len(test))*100:.0f}%) by filtering.")

if __name__ == "__main__":
    main()
