# FRIX — Friction-Realistic Intraday eXecution Benchmark
### A reproducible benchmark comparing classical / DRL / LLM order execution on real public crypto LOB data

*(working codename — rename freely)*

---

## 0. The one-sentence contribution

> The first **unified, friction-realistic, multi-seed reproducible** benchmark that compares
> classical, deep-RL, and LLM-augmented **intraday execution** policies on **real public crypto
> limit-order-book data**, under one identical honest cost-and-evaluation protocol.

The deliverable is **a measuring stick + a finding**, not a new algorithm. The finding will be one
of: *"most published intraday DRL/LLM execution gains collapse under realistic friction"* or
*"configuration X robustly beats classical baselines under honest costs."* Both are publishable and
bulletproof, because the evidence is reproducible and the claim is narrow.

**Why it's defensible:** the rigour template exists only for *portfolio allocation* (RiskLens-style
multi-seed diagnostics); execution work is mostly *simulator-based* (ABIDES) and *cost-abstracted*;
LLM execution is essentially unbenchmarked. The unified-on-real-LOB version is the open crack.

> ⚠️ **Before committing:** run one final targeted novelty check for an exact prior combining
> *real crypto LOB + honest friction + multi-seed protocol + classical/DRL/LLM under one harness*.
> Components exist; the unified artifact plausibly does not. Confirm, don't assume.

---

## 1. Canonical task

Standard **optimal liquidation / acquisition** (Almgren–Chriss setup), so classical baselines apply directly.

- A **parent order**: side ∈ {buy, sell}, quantity `Q`, horizon `T` (sweep 5 / 15 / 60 min), decision step `Δt` (e.g. 1–10 s).
- **Goal:** execute all of `Q` within `T` minimizing **implementation shortfall** (cost vs arrival mid-price) under a risk penalty.
- `Q` sized as a fraction of horizon volume / visible depth, sweeping small → large to stress market impact.

---

## 2. MDP formulation

### State `s_t` (all computable from real LOB + trade stream; normalized for comparability)

| Group | Features |
|---|---|
| **Control (AC core)** | time remaining `(T−t)/T`, inventory remaining `q_t/Q` |
| **Microstructure** | top-K bid/ask prices & sizes (relative to arrival mid), spread, micro-price, order-book imbalance at depths {1,5,10} |
| **Flow / dynamics** | short-horizon returns, realized vol, signed trade flow / order-flow imbalance (OFI), trade intensity |
| **Own-order** | queue position of resting limit orders, unfilled size, running shortfall so far |

> Normalize prices to arrival mid, sizes to `Q` (or ADV). This is what makes episodes/assets comparable and enables transfer tests.

### Action `a_t` (support both, report both)

- **(A) Scheduling** — trade fraction of *remaining* inventory this step, with an aggressiveness choice: market order, or limit at depth `d` ticks. Discretized for DQN, continuous for SAC/PPO.
- **(B) Order placement** (richer) — per step choose `{order_type ∈ market/limit, price_offset (ticks), size}`. Enables passive (earn-the-spread) vs aggressive trade-offs.
- **Hard constraint:** unexecuted inventory at `T` is force-completed by a terminal market order (heavily penalized).

### Reward `r_t` (decomposable & auditable — no future leakage)

```
r_t  =  − (exec_price − arrival_mid) · filled_qty · sign      # implementation shortfall contribution
        − friction_cost_t                                    # from §3, the honest part
        − λ · inventory_risk_t                               # AC-style: penalize holding under vol
r_T += − terminal_penalty(unfilled_inventory)                # forced completion at adverse price
```

Keep components **separately logged** so you can attribute P&L to signal vs friction vs risk — central to the "honest" framing. Report results across a small grid of `λ` (risk aversion).

---

## 3. The friction model (the heart — what everyone abstracts away)

Every term **configurable and reported**, so you can ablate "honesty" (see §6).

1. **Fees** — maker vs taker, venue-specific (e.g. taker ≈ 4–7.5 bps, maker ≈ 0–2 bps). Passive limit = maker; aggressive market = taker. This *is* the earn-vs-pay lever.
2. **Slippage / book-walking** — large orders consume multiple levels; compute realized fill price from **actual LOB depth** at execution time, not a flat assumption.
3. **Market impact** — temporary impact via book consumption (direct); permanent impact via a calibrated square-root-law term for sizes non-trivial vs depth. **Label it a modeling assumption.**
4. **Queue position & partial fills** (limit orders, the hard honest part) — a resting limit fills only when cumulative traded volume at its price exceeds the queue ahead of it, derived from the **real trade stream**. Approximate but explicit.
5. **Latency** — fixed decision-to-execution delay (sweep 50 / 100 / 200 ms); agent acts on a slightly stale book.
6. **Funding** (perps only) — funding payments over horizon; negligible for short intraday but included for completeness.

---

## 4. Data

- **Source:** real public crypto LOB — Binance / Bybit historical L2 depth (incremental diffs + snapshots) **+ trade stream**. Public Bybit/Binance dumps are free; Tardis.dev for convenience. Reconstruct the full book from snapshot + diffs.
- **Assets:** BTC/USDT, ETH/USDT (deep), plus one mid-cap alt (thin) to test liquidity robustness.
- **Span:** several months covering distinct regimes (trending, ranging, a high-vol event). Fix exact date ranges + data hashes for reproducibility.
- **Why crypto:** the data is *public and free* → fully reproducible execution research that equity-LOB (gated data) work cannot match. This is a feasibility advantage, not a talent one.

---

## 5. Baselines

**Classical (must compare against):**
- TWAP (time-weighted)
- VWAP (historical volume profile)
- POV / participation-rate
- **Almgren–Chriss** closed-form optimal (the theoretical benchmark)
- Submit-and-leave naive limit
- Arrival-price / implementation-shortfall reference (Perold)

**Learned:**
- DRL: DQN/DDQN (discrete), PPO, SAC (continuous), optionally TD3 — with market+limit action space.
- **Re-implement 1–2 published architectures** (e.g. A3C-LSTM, Double-Dueling-Q) **under the identical protocol** → directly test whether their reported gains survive honest friction. *(This is a headline result on its own.)*
- **Offline RL** (CQL / IQL) — the realistic setting, since you can't explore live.

**LLM-augmented:**
- LLM as high-level controller / regime classifier / parameter-setter feeding a rule or DRL executor (LLM for decision/context, **not** raw numerics — per the FCLAgent hybrid lesson).
- Honest question: does the LLM layer beat the DRL/classical baseline under identical costs? A null result *is* a finding.

---

## 6. Evaluation protocol (RiskLens rigour, ported to intraday execution)

- **Splits:** strictly chronological train / val / test; **walk-forward** rolling windows across regimes. No shuffling, no look-ahead.
- **Multi-seed:** ≥10 seeds/method; report **full distribution (mean ± std)**, never the best run.
- **Primary metric:** implementation shortfall (bps vs arrival mid) + cost relative to each classical baseline.
- **Risk metrics:** variance and **CVaR** of cost; max adverse excursion.
- **Execution metrics:** fill/completion rate, turnover, order count, maker/taker ratio.
- **Statistical testing:** bootstrap CIs + paired tests across episodes; multiple-testing aware. No edge claim without significance.
- **Friction-honesty ablation (signature experiment):** report every method at increasing realism —
  `no-cost → +fees → +slippage → +queue/partial-fills → +latency` — to show **exactly where each claimed edge dies.**
- **Reproducibility package:** pinned data hashes, seeds, configs, Docker, public repo, one-command repro. *This package is the contribution.*
- **Compute honesty:** report training cost per method (feasibility transparency).

---

## 7. Honest caveats (state these in the paper)

- **Counterfactual replay:** historical replay assumes your orders don't move the market → valid only for sizes small vs depth; for larger sizes the impact model is an *assumption*, flagged as such.
- **Queue/fill simulation** is an approximation of true matching.
- **Offline only** — no live validation; results bound what's learnable from honest historical replay.
- **Novelty** of the *unified* artifact must be confirmed against an exact prior (see §0 warning).

---

## 8. Phased plan (each phase is independently shippable)

| Phase | Deliverable | Standalone value |
|---|---|---|
| **0** | Data pipeline (reconstruct LOB from dumps) + replay engine | reusable infra |
| **1** | Friction model + classical baselines + metrics/eval harness | already a reproducible execution sandbox (mini-paper) |
| **2** | DRL agents (offline + in-sim) under the harness | the core benchmark |
| **3** | LLM-augmented variant | the "frontier" angle |
| **4** | Friction ablation + multi-seed + stats → write-up | the paper / thesis chapter |

**Phase 1 alone** is a credible portfolio artifact and an interview centerpiece — it proves you know
where intraday money is really made and lost. Phases 2–4 turn it into the world-first.

---

## 9. Positioning notes
- **Thesis:** fits as a methods/benchmark chapter.
- **Portfolio / UC Capital:** a friction-realistic execution sandbox is *directly* their world (HFT + ETF-arb live on execution quality and cost structure). Far stronger than "another DRL agent."
- **Publication target:** ACM ICAIF, or a quantitative-finance / ML-for-finance venue; the reproducibility + honest-friction angle is the selling point.
