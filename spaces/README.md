---
title: FRIX — Execution Cost Laboratory
emoji: 📉
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
---

# FRIX — friction-realistic intraday execution

Four execution strategies run against a limit-order-book simulator with
explicit frictions: maker/taker fees, spread, finite depth, latency, permanent
impact and adverse selection. Every number is computed by the simulator on
request — no stored results.

## Tabs

1. **Execution lab** — run TWAP, POV, SubmitAndLeave and Almgren-Chriss against
   a configurable book and compare implementation shortfall.
2. **Cost anatomy** — the shortfall decomposed into fees, adverse selection and
   price drift. These three reconstitute `is_bps` to 1e-9 for a completed order.
3. **Friction sweep** — how each strategy responds as fees, latency or depth
   move.
4. **Selection protocol** — chronological split with an embargo, against the
   interleaved split that leaks on a time series.

## The decomposition is the point

An earlier version added the adverse-selection cost into the `fee` field. The
shortfall was right — `is_bps` summed both components — but the **published
`fees` column was wrong** for maker-heavy rows: PPO at 82.1 % maker implied
≈1.72 bps from the fee schedule while the column reported 4.15 bps.

`Fill.adverse_cost` is now separate and `ExecutionResult` exposes `fees_bps`,
`adverse_bps` and `price_bps`. Verified from the published PyPI wheel on
synthetic books, taker 5.0 bps / maker 1.0 bps:

| strategy | IS bps | fees | adverse | price | maker % |
|---|---:|---:|---:|---:|---:|
| TWAP | 1.464 | 4.998 | 0.000 | −3.535 | 0.0 |
| POV(0.10) | 1.861 | 4.998 | 0.000 | −3.138 | 0.0 |
| SubmitAndLeave | 9.373 | 1.000 | 9.373 | −1.000 | 100.0 |
| AlmgrenChriss | 1.464 | 4.998 | 0.000 | −3.535 | 0.0 |

The `fees` column now tracks the schedule: 4.998 bps against a 5.0 bps taker
fee, exactly 1.000 for the pure maker.

**A test used to encode the bug.**
`test_passive_fill_before_adverse_mid_move_is_penalized` asserted
`adverse.fee > flat.fee`, which passed *only* because of the confusion. That is
the second time in this repository a test pinned precisely what it should have
caught.

## Limitations stated plainly

- The books in this Space are **synthetic**. The BTC/USDT results in the
  repository README come from real data and a separate download step.
- The published IS tables are **provisional**: they have not been recomputed
  under the corrected selection protocol, which requires the real data.
- The `fees` column in those tables is flagged, not silently rewritten.

Code: [kabNath/frix-project](https://github.com/kabNath/frix-project) ·
`pip install frix`
