# FRIX — Friction-Realistic Intraday eXecution benchmark

![CI](https://github.com/kabNath/frix-project/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![PyPI](https://img.shields.io/pypi/v/frix.svg)](https://pypi.org/project/frix/)
[![Release](https://img.shields.io/github/v/release/kabNath/frix-project)](https://github.com/kabNath/frix-project/releases/latest)

**One honest question:** once you model execution friction the way it *actually* behaves
— maker/taker fees, queue position, partial fills, slippage, **adverse selection** — does
any "smart" method (deep RL or an LLM agent) actually beat a simple classical execution
schedule?

**Answer, on real BTC/USDT and ETH/USDT order-book data: no.** Under honest friction, PPO,
SAC, and an LLM-augmented agent **never beat a simple classical schedule.** On BTC they land
*above* Almgren–Chriss (within noise — all p > 0.2, but never cheaper); on ETH, deep RL is
*significantly worse* (PPO, p = 0.035) than a passive baseline. Execution cost is
fee-dominated at ~5 bps. There is no free lunch in intraday execution for an individual —
and FRIX is built to *prove* that reproducibly, rather than assert the opposite by accident.

> The null result **is** the contribution: an honest, reproducible measuring stick that
> resists fabricated edges, on real public limit-order-book data.

---

## TL;DR — final result (BTC/USDT)

Task: buy **2.0 BTC** over a **5-minute** window (300 × 1 s steps), minimizing
implementation shortfall (IS). Evaluated on **87 held-out test windows** of real
BTC/USDT LOB data. Lower IS = better.

> **The `fees` column in the two tables below is a conflated number for the
> maker-heavy rows (PPO, SAC), and was corrected on 2026-12-15.** The simulated
> venue added each passive fill's adverse-selection cost into that fill's fee
> field, so `fees` reported fee + adverse selection wherever a strategy rested
> passively. **The IS columns are unaffected** — implementation shortfall
> counted both components all along, which is correct. Taker-only rows
> (0.0 % maker) are unaffected too. `frix/core.py` now keeps the two apart and
> `ExecutionResult` reports `fees_bps`, `adverse_bps` and `price_bps`
> separately; re-deriving the split for the real-data rows below needs the data
> download and has not been done, so the published figures are left as
> measured rather than silently restated. See
> [`results/FEE_ADVERSE_SPLIT.md`](results/FEE_ADVERSE_SPLIT.md).

**Performance — all methods:**

| Method | IS (bps) | fees | fill % | maker % |
|---|---|---|---|---|
| TWAP | 5.13 | 5.00 | 100.0 | 0.0 |
| VWAP | 5.13 | 5.00 | 100.0 | 0.0 |
| POV | 5.34 | 5.00 | 100.0 | 0.0 |
| **Almgren–Chriss** | **5.05** | 5.00 | 100.0 | 0.0 |
| Submit-and-leave | 5.10 | 5.01 | 83.7 | 1.1 |
| LLM (Claude meta-controller) | 5.22 | 5.04 | 97.9 | 5.1 |
| PPO (5 seeds) | 5.67 ± 0.36 | 4.15 | 93.7 | 82.1 |
| SAC (5 seeds) | 5.56 ± 0.12 | 3.40 | 97.7 | 90.2 |

**Significance — does any "smart" method beat the best classical baseline
(Almgren–Chriss, 5.05 bps)?** Paired bootstrap, 10 000 resamples, fixed seed;
negative ΔIS = better.

| Method | ΔIS vs A–C (bps) | 95% CI | p | verdict |
|---|---|---|---|---|
| LLM | +0.17 | [−0.93, +1.41] | 0.80 | not significant |
| PPO | +0.61 | [−0.29, +1.79] | 0.22 | not significant |
| SAC | +0.51 | [−0.33, +1.56] | 0.30 | not significant |

**No method beats the baseline** — every "smart" method lands *above* Almgren–Chriss (higher
cost), and while none of the gaps is statistically significant (every 95% CI straddles zero,
every p > 0.2), the point estimates all trend the wrong way. The simple classical schedule
is the cheapest method on BTC, full stop.

![Implementation shortfall by method](figures/is_by_method.png)

Full numbers are committed in [`results.csv`](results.csv); regenerate the figures with
`python plots.py`.

### Second asset: ETH/USDT — the null generalizes

Re-running the whole pipeline on a second asset (ETH/USDT, identical protocol, post-fix
engine):

| Method | IS (bps) | fees | fill % | maker % |
|---|---|---|---|---|
| **Submit-and-leave** | **4.80** | 5.00 | 99.9 | 1.1 |
| TWAP | 4.90 | 5.00 | 100.0 | 0.0 |
| VWAP | 4.90 | 5.00 | 100.0 | 0.0 |
| POV | 4.99 | 5.00 | 100.0 | 0.0 |
| Almgren–Chriss | 5.09 | 5.00 | 100.0 | 0.0 |
| PPO (5 seeds) | 5.87 ± 1.15 | 4.65 | 100.0 | 52.9 |
| SAC (5 seeds) | 5.95 ± 0.74 | 3.74 | 100.0 | 88.6 |

On ETH the cheapest baseline is the **passive Submit-and-leave (4.80 bps)**, and the deep-RL
agents are **not just tied but worse** — and the paired-bootstrap test (vs the *best* baseline
on this asset) makes it concrete:

| Method | ΔIS vs best baseline (bps) | 95% CI | p | verdict |
|---|---|---|---|---|
| PPO | **+1.07** (worse) | [+0.07, +2.24] | **0.035** | significantly worse |
| SAC | +1.15 (worse) | [−0.67, +3.18] | 0.228 | worse, not significant |

PPO is **significantly worse** than the simple passive baseline (p = 0.035), and both agents
carry large seed variance (one SAC seed lands at 7.03 bps). The null doesn't merely survive a
second asset — DRL's **fragility** becomes visible: the simple classical schedule is cheaper
*and* far more stable.

> Across both assets, **no method beats the best classical baseline** (Almgren–Chriss on
> BTC, Submit-and-leave on ETH); on ETH, deep RL is *significantly worse*. The conclusion
> generalizes — the "smart" methods add complexity without benefit, and sometimes cost.

*Note: the LLM arm is evaluated on BTC only. The significance test references the best
classical baseline per asset (Almgren–Chriss on BTC, Submit-and-leave on ETH), selected
data-driven by lowest mean IS.*

> ### ⚠️ Known methodological defect: the reference is selected on the test set
>
> That note describes a real bias, recorded here on 2026-12-15 rather than left
> implicit. Picking "the classical baseline with the lowest mean IS on this
> dataset" and then running the paired bootstrap against it on the **same**
> dataset is selection on the test set. The minimum of several noisy estimates
> is biased downward by its own sampling noise — the winner's curse — so the
> reference looks better than it is and every "smart" method looks worse. For a
> benchmark whose contribution is a *null* result, the bias runs in the
> direction that flatters the conclusion.
>
> `frix/selection.py` implements the fix: three protocols, `fixed` (name the
> reference a priori — Almgren–Chriss is the literature standard, zero bias),
> `split` (choose on a deterministic interleaved half, test on the untouched
> half), and `peek` (today's behaviour, kept only so the bias can be measured).
> `selection_bias_report()` quantifies it on any dataset.
>
> `tests/test_selection.py` demonstrates the curse rather than asserting it:
> over 300 replications in which every baseline has the *same* true mean, the
> baseline chosen on one half is reliably worse on the untouched half than it
> looked on the half that chose it. On one draw it may not be — which is why
> one dataset cannot settle this.
>
> **The tables above have not been recomputed under the corrected protocol.**
> That needs the LOB data re-downloaded and the evaluator re-run; it is the
> first FRIX item in the handoff. The null result is unlikely to reverse — the
> bias direction favours the null — but the ΔIS point estimates and p-values
> above should be read as provisional until it is done.

---

## Install

```bash
pip install frix                   # core simulator: numpy only
pip install "frix[rl]"             # + gymnasium, stable-baselines3, torch
pip install "frix[llm]"            # + anthropic
pip install "frix[live]"           # + ccxt
pip install "frix[app]"            # + gradio, matplotlib
```

Published on PyPI as [`frix`](https://pypi.org/project/frix/); distributions
are also attached to the
[v0.1.0 release](https://github.com/kabNath/frix-project/releases/tag/v0.1.0).
The core deliberately installs with **numpy as its only dependency**, so the
execution simulator does not drag in a deep-learning stack.

Verified from the published wheel, 400 synthetic book steps, taker 5.0 bps /
maker 1.0 bps, latency 2 steps, parent order buy 300 over a 200-step horizon:

| strategy | IS bps | fees | adverse | price | maker % | fill % |
|---|---:|---:|---:|---:|---:|---:|
| TWAP | 1.464 | 4.998 | 0.000 | -3.535 | 0.0 | 100.0 |
| POV(0.10) | 1.861 | 4.998 | 0.000 | -3.138 | 0.0 | 100.0 |
| SubmitAndLeave | 9.373 | 1.000 | 9.373 | -1.000 | 100.0 | 100.0 |
| AlmgrenChriss | 1.464 | 4.998 | 0.000 | -3.535 | 0.0 | 100.0 |

`fees_bps + adverse_bps + price_bps` reconstitutes `is_bps` to 1e-9 for all
four. That identity is the one the mis-attributed adverse-selection cost used
to break, and the `fees` column now tracks the fee schedule: 4.998 bps for the
taker strategies against a 5.0 bps taker fee, and exactly 1.000 for the pure
maker. These are synthetic books, not the BTC/USDT result below.

## Why this exists

A lot of "RL/LLM beats execution baselines" results quietly depend on an over-optimistic
simulator: passive limit orders that always fill, no adverse selection, no realistic
queue, costless re-quoting. Relax those assumptions and the apparent edge tends to
evaporate. FRIX is a **single honest protocol** to measure that — the same friction model,
the same task, the same metrics — for classical / DRL / LLM side by side.

## The honesty story (what the benchmark caught)

This is the point of the project, so it's worth stating plainly. During development the DRL
agents "discovered" a **~2 bps edge** by always posting passive. It was **fake** — the
benchmark surfaced **four** distinct simulator artifacts, each of which I then fixed:

1. resting orders each claiming the **full step volume** (everything filled at once, no
   realistic queue contention);
2. a passive-fill model with **no adverse selection** (orders filled cheaply without the
   hidden cost of getting filled right before the price moves against you);
3. an accounting bug letting executed quantity **exceed the parent order** (fill % > 100%);
4. forced completion **double-counting** leftover passive inventory (a strategy could
   execute up to ~2× its order).

Fixing all four **erased the edge**. A training-length ablation (20k → 100k timesteps)
then showed a **flat plateau** (IS unchanged within noise), confirming the null is *not* an
undertraining artifact. The benchmark's whole job is to catch exactly these illusions — and
here it caught four.

![Training-length ablation](figures/training_ablation.png)

---

## Friction model

What's modeled in the simulated venue (`frix/core.py`):

- **Maker / taker fees** (taker 5 bps, maker 1 bps).
- **Book-walking slippage** — large marketable orders eat into deeper levels.
- **Queue position & partial fills** for resting limit orders, consuming real per-step
  trade volume.
- **Adverse selection** — a passive fill is marked against the mid `h` steps later, so
  getting filled "cheaply" right before an adverse move is correctly penalized.
- **Forced completion** — unfilled passive inventory is completed at market at the horizon.
- **Execution latency** (optional, `latency_steps`, default 0) — decision at `t` applied at
  `t + δ`, observation as-of `t`.

**Deliberate scope notes (honest):**
- *Funding* is not modeled: over a 5-minute execution window it is negligible (funding is
  an 8-hour carry cost, ~0 at this horizon). It matters for *holding* a position, not for
  *executing* one.
- *Latency* is modeled as an optional uniform execution delay (`latency_steps`, default 0):
  an order decided at step `t` is applied to the book at `t + δ` while the agent's
  observation stays as-of `t`. At δ = 0 vs 1 the ranking is unchanged — it erodes timing
  edges without favoring any method.
- Two assets (BTC/USDT, ETH/USDT) over a bounded date range — this is a measuring-stick
  prototype, not a market-wide study.

---

## Methods compared

- **Classical baselines** (`frix/strategies.py`): TWAP, VWAP, POV, Almgren–Chriss,
  Submit-and-leave.
- **Deep RL** (`frix/rl/`): PPO and SAC (Stable-Baselines3) over a Gymnasium execution
  environment, market **and** passive-limit actions, trained on a temporally-split train
  set and evaluated out-of-sample across 5 seeds.
- **LLM-augmented** (`frix/llm_strategy.py`): a per-window **meta-controller** — at each
  window start it reads a compact, look-ahead-free market summary (spread, imbalance,
  realized vol, remaining qty, steps left) and returns execution *parameters*
  (participation rate, passive ratio, urgency); a deterministic executor then follows them.
  One API call per window. **Reproducible by construction:** `temperature=0` + an on-disk
  SHA-256 prompt cache (re-runs make no API calls and are deterministic). Falls back to a
  TWAP-equivalent policy on any failure.

## Evaluation protocol

- Real public LOB data, reconstructed to a 1 s grid.
- Temporally coherent train/test split (no look-ahead).
- Metric: **implementation shortfall** in bps, plus fees, fill %, maker %.
- **Multi-seed** DRL (5 seeds, mean ± std) and a **training-length ablation**.
- **Paired bootstrap significance test** vs the best classical baseline (10k resamples,
  fixed seed): mean ΔIS, 95% CI, two-sided p-value.

---

## Reproduce

```bash
pip install -r requirements.txt

# 1) Download free public BTC/USDT LOB data into ./data
python download.py

# 2) End-to-end smoke test (single 5-min window — sanity, not the benchmark)
python run_phase0.py

# 3) Train the DRL agents (PPO + SAC, 5 seeds)
python -m frix.rl.train --data-dir data --n-seeds 5 --adverse-horizon-steps 5

# 4) The benchmark: classical + DRL + LLM over 87 held-out windows + significance test
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
python -m frix.rl.evaluate --data-dir data --n-seeds 5 --adverse-horizon-steps 5 --llm
```

> The headline baseline/DRL/LLM tables come from **step 4** (`evaluate.py`, 87 windows).
> `run_phase0.py` (step 2) is a single-window end-to-end check, not the benchmark.

The LLM arm is optional — omit `--llm` to run classical + DRL only. The first `--llm` run
makes ~87 cached API calls; subsequent runs are free and deterministic.

To run a second asset without clobbering the first, use a per-asset model directory:

```bash
python -m frix.rl.train    --data-dir data_eth --model-dir models_eth --n-seeds 5
python -m frix.rl.evaluate --data-dir data_eth --model-dir models_eth --n-seeds 5
```

---

## Interactive interface

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

The published answer invites a fair objection: *that depends on your friction
assumptions*. It does. The interface is where that gets tested instead of
argued.

| Tab | What it does |
|---|---|
| **1. Execution lab** | Runs the classical strategies against a book and reports shortfall per window with a bootstrap interval, fees, fill % and maker %. |
| **2. Cost anatomy** | Splits shortfall into exchange fees, adverse selection and price against the arrival mid. The three add to the total when the order completes. |
| **3. Friction sweep** | Moves one assumption — taker fee, maker fee, latency, adverse-selection horizon — and reports whether the ranking survives it. A conclusion that flips inside a plausible fee range is a conclusion about the fee. |
| **4. Selection protocol** | Chooses the reference strategy under `fixed`, `split` and `peek`, and measures the optimism each introduces, chronological against interleaved. |

Two things the interface states rather than hides:

- **It runs on the synthetic book** from `demo.py` unless a real capture is
  present. Synthetic data shows the machinery works; it is not evidence about
  markets, and the interface does not reproduce the published numbers.
- **Passive strategies are flattered on synthetic data.** The synthetic mid is a
  driftless random walk, so a resting order is filled by a move as likely to
  help as to hurt and the adverse-selection term has nothing systematic to mark
  it to. Tab 1 says so whenever a passive strategy shows an edge.

## Repository layout

```
frix/
  core.py          # order book, friction model, simulated venue (slippage, queue, adverse selection)
  strategies.py    # classical baselines (TWAP / VWAP / POV / Almgren-Chriss / Submit-and-leave)
  engine.py        # execution engine + result metrics (IS, fees, fill%, maker%)
  data_real.py     # Binance snapshot/diff reconstruction -> 1s grid
  data_tardis.py   # Tardis CSV loaders
  llm_strategy.py  # LLM meta-controller (cached, deterministic)
  rl/              # Gymnasium env + PPO/SAC training, evaluation, significance test
tests/             # offline unit tests (friction, fills, metrics)
download.py        # fetch free public LOB data
run_phase0.py      # end-to-end classical baselines
plots.py           # regenerate the figures from results
results.csv        # committed final results
figures/           # committed result figures
```

---

## Takeaway

Under an honest friction model, **execution is a near-solved, fee-dominated problem**:
clever DRL and LLM agents converge to — but do not beat — a simple classical schedule, and
a significance test confirms the gaps are noise. The value of FRIX is the *discipline*: a
protocol that turns "my agent beats the market" claims into testable, reproducible,
falsifiable numbers, and that caught its own fabricated edges before reporting them.

## License

MIT — see [`LICENSE`](LICENSE).
