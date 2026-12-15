---
title: FRIX — Execution Cost Decomposed
emoji: 📉
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: mit
---

# FRIX — execution cost, decomposed

Four execution strategies — TWAP, POV, Submit-and-Leave and Almgren-Chriss — run
in your browser against a fixed 400-step limit-order book. Implementation
shortfall is split into the price paid against the arrival mid, the exchange
fees, and the adverse selection a passive order collects.

No server, no Python, no network calls after the page loads. The order book and
the Python engine's results ship with the page, so the JavaScript engine can be
held to the Python one on every run.

## What the page verifies, in front of you

- **The cost identity.** `price + fees + adverse` must reconstitute `IS` for
  every strategy. This is the check that matters for the reported columns: an
  earlier version of the Python engine folded the adverse-selection cost into
  each fill's fee, so the shortfall was right but the published `fees` column
  was wrong for any maker-heavy strategy.
- **Agreement with the Python engine.** At the reference settings, all four
  strategies are compared against `frix_reference.json` across six metrics each.
  The page reports the worst disagreement rather than asserting equivalence.

Both checks print their residual. A broken one says so in red.

## The book is synthetic

A deterministic 400-step replay generated from a fixed seed, shipped as data so
the numbers are reproducible and the two engines compare on identical input. It
is not market data, and none of this is a backtest of a real venue.

## Install

    pip install frix

- Package: https://pypi.org/project/frix/
- Source: https://github.com/kabNath/frix-project

MIT licensed.
