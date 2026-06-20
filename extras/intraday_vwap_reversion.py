# region imports
from AlgorithmImports import *
# endregion


class IntradayVwapReversion(QCAlgorithm):
    """
    Intraday mean-reversion on liquid ETFs around the daily VWAP.

    What makes this 'solid' (the part an interviewer actually cares about):
      - NO overnight risk: every position is flat before the close (no gap risk).
      - Realistic frictions: explicit slippage model; assume you will pay the spread.
      - Volatility-scaled sizing + hard intraday risk limits (per-trade stop,
        per-day kill-switch, max round-trips/day).
      - A volatility-regime gate: don't trade dead tape where edge < costs.
      - DELIBERATELY simple signal. In intraday, complexity = overfitting.
        The sophistication lives in execution & risk, not in the alpha.

    HONEST DISCLAIMER: this exact signal on SPY/QQQ is largely arbitraged away
    and will likely be break-even-to-negative AFTER realistic costs. That is the
    point. This is a correct *skeleton*; a real edge comes from less-efficient
    instruments, better signals, or better execution — plugged into this frame.
    """

    def Initialize(self):
        self.SetStartDate(2021, 1, 1)
        self.SetEndDate(2024, 12, 31)
        self.SetCash(1_000_000)

        # --- Parameters (few on purpose; every extra knob is a way to fool yourself) ---
        self.entry_z     = 2.0      # enter when price is entry_z std-devs from VWAP
        self.stop_z      = 1.5      # stop if it moves stop_z further against the entry
        self.vol_target  = 0.10     # annualized vol target per position
        self.max_trades  = 6        # max round-trips per symbol per day
        self.daily_stop  = -0.01    # halt for the rest of the day if equity dd hits -1%
        self.lookback    = 30       # minutes for the rolling sigma (band width)
        self.min_atr_pct = 0.0005   # regime gate: skip ultra-quiet tape (edge < cost)
        self.name_cap    = 0.25     # hard cap on weight per name

        self.tickers = ["SPY", "QQQ"]   # swap for less-efficient ETFs to chase real edge
        self.symbols = {}
        for t in self.tickers:
            eq = self.AddEquity(t, Resolution.Minute)
            eq.SetDataNormalizationMode(DataNormalizationMode.Adjusted)
            sym = eq.Symbol
            self.symbols[sym] = {
                "vwap":  self.VWAP(sym),                                   # intraday, resets daily
                "atr":   self.ATR(sym, 14, MovingAverageType.Wilders, Resolution.Minute),
                "std":   self.STD(sym, self.lookback, Resolution.Minute),  # price std => band
                "trades": 0,
                "entry_price": None,
            }

        # Realistic-ish frictions. Tune to your broker. Defaults are conservative on purpose.
        self.Settings.MinimumOrderMarginPortfolioPercentage = 0
        self.SetSecurityInitializer(
            lambda s: s.SetSlippageModel(VolumeShareSlippageModel())
        )

        self.day_start_equity = self.Portfolio.TotalPortfolioValue
        self.halted = False

        # Reset state at the open; force flat 10 min before the close.
        self.Schedule.On(self.DateRules.EveryDay("SPY"),
                         self.TimeRules.AfterMarketOpen("SPY", 1),
                         self.OnSessionStart)
        self.Schedule.On(self.DateRules.EveryDay("SPY"),
                         self.TimeRules.BeforeMarketClose("SPY", 10),
                         self.OnSessionEnd)

    def OnSessionStart(self):
        self.halted = False
        self.day_start_equity = self.Portfolio.TotalPortfolioValue
        for d in self.symbols.values():
            d["trades"] = 0
            d["entry_price"] = None

    def OnSessionEnd(self):
        # No overnight risk: go flat before the bell.
        self.Liquidate()
        self.halted = True

    def OnData(self, data: Slice):
        if self.halted:
            return

        # Portfolio-level daily kill-switch.
        dd = (self.Portfolio.TotalPortfolioValue / self.day_start_equity) - 1.0
        if dd <= self.daily_stop:
            self.Liquidate()
            self.halted = True
            return

        for sym, d in self.symbols.items():
            if sym not in data or data[sym] is None:
                continue
            if not (d["vwap"].IsReady and d["std"].IsReady and d["atr"].IsReady):
                continue

            price = data[sym].Close
            vwap  = d["vwap"].Current.Value
            sigma = d["std"].Current.Value
            if sigma <= 0 or price <= 0:
                continue

            # Regime gate: skip dead tape where the edge can't clear costs.
            if (d["atr"].Current.Value / price) < self.min_atr_pct:
                continue

            z = (price - vwap) / sigma
            holding = self.Portfolio[sym]

            # ---- Exits first ----
            if holding.Invested:
                reverted = (holding.IsLong and price >= vwap) or \
                           (holding.IsShort and price <= vwap)
                entry = d["entry_price"]
                stopped = entry is not None and (
                    (holding.IsLong  and price <= entry - self.stop_z * sigma) or
                    (holding.IsShort and price >= entry + self.stop_z * sigma)
                )
                if reverted or stopped:
                    self.Liquidate(sym)
                    d["entry_price"] = None
                continue

            # ---- Entries ----
            if d["trades"] >= self.max_trades:
                continue

            if abs(z) >= self.entry_z:
                weight = self._size_by_vol(sigma, price)
                direction = -1 if z > 0 else 1          # fade the deviation
                if weight > 0:
                    self.SetHoldings(sym, direction * weight)
                    d["entry_price"] = price
                    d["trades"] += 1

    def _size_by_vol(self, sigma_per_min: float, price: float) -> float:
        """Annualize the per-minute price std and size to hit the vol target."""
        minutes_per_year = 390 * 252
        ann_vol = (sigma_per_min / price) * (minutes_per_year ** 0.5)
        if ann_vol <= 0:
            return 0.0
        w = self.vol_target / ann_vol
        return float(max(0.0, min(w, self.name_cap)))
