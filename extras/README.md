# extras — earlier, separate experiments

These are NOT part of the FRIX benchmark. They're earlier explorations kept for
reference. They need `pip install numpy scikit-learn`.

- `intraday_vwap_reversion.py` — a QuantConnect intraday VWAP-reversion strategy
  (runs on QuantConnect, not in this repo's harness).
- `tw_intraday_pipeline.py` — Taiwan intraday VWAP-reversion + an ML "tradeable-regime"
  gate, with a Taiwan day-trade cost model (self-contained, synthetic demo).
- `tw_cost_levers.py` — decomposition of the Taiwan ~29.5 bps round-trip cost, showing
  the same gated signal crossing above costs under institutional/passive execution.

Run any of them directly, e.g. `python extras/tw_cost_levers.py`.
