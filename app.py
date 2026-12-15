"""FRIX interactive interface.

FRIX exists to answer one question honestly: once execution friction is modelled
the way it actually behaves, does any "smart" method beat a simple schedule? The
repository's answer, on real BTC/USDT and ETH/USDT order-book data, is no.

A static answer invites a fair objection: *that depends on your friction
assumptions*. It does, and this interface is where that objection gets tested
instead of argued. Four tabs:

    1. Execution lab      run strategies against a book, see implementation
                          shortfall and where the cost came from
    2. Cost anatomy       decompose shortfall into fees, price impact, adverse
                          selection and the cost of not finishing
    3. Friction sweep     move one assumption and watch the ranking move --
                          the honest version of a sensitivity analysis
    4. Selection protocol choose a reference strategy three different ways and
                          measure the bias each way introduces

A note the interface repeats in several places, because it matters: the data
here is the synthetic book from `demo.py` unless a real capture is present.
Synthetic data proves the machinery runs; it is not evidence about markets. The
repository's headline numbers come from real captures, and this interface does
not reproduce them.

    python app.py                       # http://127.0.0.1:7860
    python app.py --share               # public Gradio link
"""
from __future__ import annotations

import argparse
import math

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frix import (
    AlmgrenChriss,
    ExecutionEngine,
    FrictionModel,
    MarketStep,
    OrderBook,
    POV,
    ReplaySource,
    SimulatedVenue,
    SubmitAndLeave,
    TWAP,
    VWAP,
)
from frix.selection import (
    autocorrelation_report,
    interleaved_bias_report,
    select_reference,
    selection_bias_report,
    split_windows,
)

TICK = 0.01
N_LEVELS = 12
BASE_PRICE = 100.0

SYNTHETIC_NOTE = (
    "**Synthetic order book.** These numbers demonstrate that the engine, the "
    "friction model and the metrics work. They say nothing about real markets. "
    "The repository's published result is measured on real BTC/USDT and "
    "ETH/USDT captures; this interface does not reproduce it."
)


# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------
def make_day(seed: int, n_steps: int, base: float = BASE_PRICE) -> list[MarketStep]:
    """The synthetic day from demo.py, so the interface and the demo agree."""
    rng = np.random.default_rng(seed)
    steps: list[MarketStep] = []
    mid = base
    for i in range(n_steps):
        mid += rng.normal(0, base * 0.0006)
        u = 1.0 + 1.5 * (abs(i - n_steps / 2) / (n_steps / 2)) ** 2
        vol = float(rng.lognormal(mean=np.log(18 * u), sigma=0.35))
        bids, asks = [], []
        for k in range(N_LEVELS):
            asks.append((round(mid + TICK * (0.5 + k), 2),
                         float(rng.lognormal(mean=np.log(25), sigma=0.4))))
            bids.append((round(mid - TICK * (0.5 + k), 2),
                         float(rng.lognormal(mean=np.log(25), sigma=0.4))))
        ob = OrderBook()
        ob.apply_snapshot(bids, asks, ts=i)
        steps.append(MarketStep(ts=i, book=ob, step_volume=vol))
    return steps


def volume_profile(seeds: list[int], n_steps: int) -> list[float]:
    """Averaged over INDEPENDENT days, so VWAP gets no look-ahead into its own."""
    prof = np.zeros(n_steps)
    for s in seeds:
        prof += np.array([st.step_volume for st in make_day(s, n_steps)])
    return (prof / len(seeds)).tolist()


def build_strategies(names: list[str], n_steps: int, profile: list[float]):
    """Strategies are constructed per run because some hold per-run state."""
    catalogue = {
        "TWAP": lambda: TWAP(),
        "VWAP": lambda: VWAP(profile),
        "POV": lambda: POV(rho=0.10),
        "Almgren-Chriss": lambda: AlmgrenChriss(sigma=0.0006, eta=1e-4, lam=1e-6),
        "Submit-and-leave": lambda: SubmitAndLeave(),
    }
    return [(n, catalogue[n]()) for n in names if n in catalogue]


def friction(taker, maker, latency, adverse_h, perm) -> FrictionModel:
    return FrictionModel(
        taker_fee_bps=float(taker),
        maker_fee_bps=float(maker),
        latency_steps=int(latency),
        adverse_selection_horizon_steps=int(adverse_h),
        perm_impact_coef=float(perm),
    )


def run_window(strategy, steps, fm, side, qty):
    venue = SimulatedVenue(fm)
    engine = ExecutionEngine(ReplaySource([s.copy() if hasattr(s, "copy") else s
                                           for s in steps]), venue)
    return engine.run(strategy, side, float(qty), len(steps))


def run_many(names, seeds, n_steps, fm, side, qty):
    """Returns {strategy: [is_bps per window]} plus the last result per strategy."""
    profile = volume_profile([s + 10_000 for s in seeds], n_steps)
    per_strategy: dict[str, list[float]] = {n: [] for n in names}
    last: dict[str, object] = {}
    for seed in seeds:
        steps = make_day(seed, n_steps)
        for name, strat in build_strategies(names, n_steps, profile):
            res = run_window(strat, steps, fm, side, qty)
            per_strategy[name].append(float(res.is_bps))
            last[name] = res
    return per_strategy, last


def mean_ci(values: list[float], n_boot: int = 2000, seed: int = 0):
    """Bootstrap percentile interval. Reported instead of a bare mean because a
    handful of windows cannot pin a cost to two decimals."""
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------
# Tab 1 - execution lab
# --------------------------------------------------------------------------
def tab_execution(names, n_windows, n_steps, side, qty,
                  taker, maker, latency, adverse_h, perm):
    if not names:
        return "Select at least one strategy.", None
    seeds = list(range(1, int(n_windows) + 1))
    fm = friction(taker, maker, latency, adverse_h, perm)
    per, last = run_many(names, seeds, int(n_steps), fm, side, qty)

    rows = ["| Strategy | IS (bps) | 95% CI | fees (bps) | fill % | maker % |",
            "|---|---:|---|---:|---:|---:|"]
    order = sorted(names, key=lambda n: mean_ci(per[n])[0])
    for n in order:
        m, lo, hi = mean_ci(per[n])
        r = last[n]
        ci = "n/a" if math.isnan(lo) else f"[{lo:.2f}, {hi:.2f}]"
        rows.append(f"| {n} | {m:.2f} | {ci} | {r.fees_bps:.2f} | "
                    f"{100 * r.completion:.1f} | {100 * r.maker_ratio:.1f} |")

    best, worst = order[0], order[-1]
    gap = mean_ci(per[worst])[0] - mean_ci(per[best])[0]
    _, blo, bhi = mean_ci(per[best])
    _, wlo, whi = mean_ci(per[worst])
    overlap = not (math.isnan(bhi) or math.isnan(wlo)) and bhi >= wlo

    verdict = (
        f"\n\n**{best}** is cheapest at {mean_ci(per[best])[0]:.2f} bps; "
        f"**{worst}** is dearest, {gap:.2f} bps above it. "
    )
    verdict += (
        "Their intervals overlap, so this ordering is not established at "
        f"{int(n_windows)} windows."
        if overlap else
        "Their intervals do not overlap at this window count, which is "
        "suggestive but is not a paired test."
    )
    note = (
        "\n\nFee-dominated: every taker strategy pays the taker fee on nearly "
        "the whole parent order, so the fee alone sets the floor. A strategy "
        "can only beat that floor by resting passively."
    )
    return (rows_to_text(rows) + verdict + note + passive_caveat(per, last, order),
            plot_distribution(per, order))


def passive_caveat(per, last, order) -> str:
    """Warn when a passive strategy looks free, because here it partly is.

    The synthetic mid is a driftless random walk, so a resting order is filled
    by a move that is as likely to be favourable as not. Real books do not work
    that way: the fills a passive order actually gets are selected -- you are
    filled precisely when the other side knows something. The engine models
    that through the adverse-selection horizon, but it can only mark a fill to a
    mid that moves; with a symmetric synthetic walk there is nothing systematic
    to mark it to. So passive strategies are flattered here by construction, and
    saying so is the difference between a demonstration and a sales pitch.
    """
    passive = [n for n in order if last[n].maker_ratio > 0.5]
    if not passive:
        return ""
    takers = [n for n in order if last[n].maker_ratio <= 0.5]
    if not takers:
        return ""
    # Compared on the means the table reports, not on the last window alone --
    # an earlier version used the last window and so could contradict its own
    # table.
    best_passive = min(passive, key=lambda n: mean_ci(per[n])[0])
    best_taker = min(takers, key=lambda n: mean_ci(per[n])[0])
    edge = mean_ci(per[best_taker])[0] - mean_ci(per[best_passive])[0]
    if edge <= 0 or math.isnan(edge):
        return ""
    return (
        f"\n\n**Treat the {edge:.2f} bps edge of {best_passive} as an artefact "
        f"of synthetic data.** Its fills are "
        f"{100 * last[best_passive].maker_ratio:.0f} % passive, and the mid here "
        f"is a driftless random walk, so a resting order is filled by a move as "
        f"likely to help as to hurt. In a real book the fills a passive order "
        f"gets are selected against it: you are filled when the other side is "
        f"better informed. The engine prices that through the "
        f"adverse-selection horizon, but it can only mark a fill to a mid that "
        f"systematically moves, and this one does not. On the repository's real "
        f"captures, passive strategies do **not** show this edge. Raise the "
        f"maker fee or load real data before reading anything into it."
    )


def rows_to_text(rows: list[str]) -> str:
    return SYNTHETIC_NOTE + "\n\n" + "\n".join(rows)


def plot_distribution(per, order):
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=130)
    data = [[x for x in per[n] if not math.isnan(x)] for n in order]
    if any(len(d) > 1 for d in data):
        ax.boxplot(data, tick_labels=order, widths=0.5)
        for i, d in enumerate(data, 1):
            ax.scatter(np.full(len(d), i) + np.random.uniform(-0.08, 0.08, len(d)),
                       d, s=12, alpha=0.5, zorder=3)
    else:
        ax.bar(order, [d[0] if d else np.nan for d in data])
    ax.set_ylabel("Implementation shortfall (bps)")
    ax.set_title("Cost per window, lower is better", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tab 2 - cost anatomy
# --------------------------------------------------------------------------
def tab_anatomy(name, n_windows, n_steps, side, qty,
                taker, maker, latency, adverse_h, perm):
    """Split shortfall into the four things that actually produce it."""
    seeds = list(range(1, int(n_windows) + 1))
    fm = friction(taker, maker, latency, adverse_h, perm)
    profile = volume_profile([s + 10_000 for s in seeds], int(n_steps))

    fees, adverse, price, unfilled, totals, maker_share = [], [], [], [], [], []
    for seed in seeds:
        steps = make_day(seed, int(n_steps))
        strat = build_strategies([name], int(n_steps), profile)[0][1]
        r = run_window(strat, steps, fm, side, qty)
        if r.filled_qty <= 0:
            continue
        fees.append(r.fees_bps)
        adverse.append(r.adverse_bps)
        price.append(r.price_bps)
        unfilled.append(100.0 * (1.0 - r.completion))
        totals.append(r.is_bps)
        maker_share.append(100.0 * r.maker_ratio)

    if not totals:
        return "No fills in any window with these settings.", None

    f_m, f_lo, f_hi = mean_ci(fees)
    a_m, a_lo, a_hi = mean_ci(adverse)
    p_m, p_lo, p_hi = mean_ci(price)
    t_m, t_lo, t_hi = mean_ci(totals)

    txt = SYNTHETIC_NOTE + f"\n\n### {name}, {len(totals)} windows\n\n"
    txt += "| Component | Mean (bps) | 95% CI | Share of total |\n|---|---:|---|---:|\n"
    for label, m, lo, hi in (("Exchange fees", f_m, f_lo, f_hi),
                             ("Adverse selection", a_m, a_lo, a_hi),
                             ("Price vs arrival mid", p_m, p_lo, p_hi)):
        ci = "n/a" if math.isnan(lo) else f"[{lo:.2f}, {hi:.2f}]"
        share = f"{100 * m / t_m:.0f} %" if abs(t_m) > 1e-9 else "n/a"
        txt += f"| {label} | {m:.2f} | {ci} | {share} |\n"
    tci = "n/a" if math.isnan(t_lo) else f"[{t_lo:.2f}, {t_hi:.2f}]"
    txt += f"| **Total shortfall** | **{t_m:.2f}** | {tci} | 100 % |\n"

    txt += (f"\nUnfilled at the horizon: **{np.mean(unfilled):.1f} %** of the "
            f"parent order. Passive fills: **{np.mean(maker_share):.1f} %**.\n")

    txt += (
        "\n**Reading the split.** The three components add to the total exactly "
        "when the order completes; `tests/test_fee_adverse_split.py` pins that "
        "identity. Quantity that never fills costs nothing in this metric, "
        "which is why a strategy can look cheap by simply not finishing -- the "
        "unfilled figure above is the part of the cost the bps number hides.\n"
        f"\n**Adverse selection is its own line**, marked "
        f"{int(adverse_h)} steps ahead of each passive fill. Until 2026-12-15 "
        f"this cost was added into the fee field, so a strategy resting at a "
        f"{maker:.1f} bps maker fee reported several times that in \"fees\". "
        f"Shortfall was right throughout -- it counted the sum -- but the "
        f"decomposition was not, and any fee column read for a maker-heavy "
        f"strategy was reading the two added together. See "
        f"`results/FEE_ADVERSE_SPLIT.md`."
    )
    if abs(a_m) < 1e-9 and np.mean(maker_share) > 50:
        txt += (
            "\n\n**Adverse selection is zero here**, which on a driftless "
            "synthetic walk is expected rather than reassuring: a resting order "
            "is filled by a move as likely to help as to hurt, so there is "
            "nothing systematic to mark it to. In a real book the fills a "
            "passive order gets are selected against it. Do not read this zero "
            "as evidence that resting is free."
        )
    if np.mean(unfilled) > 5:
        txt += (f"\n\n**Caution.** {np.mean(unfilled):.1f} % of the order went "
                f"unfilled, so this strategy's bps figure is not comparable with "
                f"a strategy that completed. Compare completion first.")
    return txt, plot_anatomy(name, f_m, a_m, p_m, t_m)


def plot_anatomy(name, fees, adverse, price, total):
    labels = ["Exchange fees", "Adverse selection", "Price vs arrival", "Total"]
    values = [fees, adverse, price, total]
    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=130)
    ax.barh(labels, values)
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlabel("bps")
    ax.set_title(f"{name}: where the cost comes from", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    span = max(abs(v) for v in values) or 1.0
    for i, v in enumerate(values):
        ax.text(v + 0.02 * span, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(min(0, min(values)) - 0.12 * span, max(0, max(values)) + 0.18 * span)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tab 3 - friction sweep
# --------------------------------------------------------------------------
SWEEPS = {
    "Taker fee (bps)": ("taker", [0.0, 1.0, 2.5, 5.0, 7.5, 10.0]),
    "Maker fee (bps)": ("maker", [-2.5, -1.0, 0.0, 1.0, 2.5]),
    "Latency (steps)": ("latency", [0, 1, 2, 5, 10]),
    "Adverse-selection horizon (steps)": ("adverse_h", [0, 1, 5, 10, 30]),
}


def tab_sweep(names, which, n_windows, n_steps, side, qty,
              taker, maker, latency, adverse_h, perm):
    if not names:
        return "Select at least one strategy.", None
    key, values = SWEEPS[which]
    seeds = list(range(1, int(n_windows) + 1))
    base = dict(taker=taker, maker=maker, latency=latency,
                adverse_h=adverse_h, perm=perm)

    curves = {n: [] for n in names}
    for v in values:
        kw = dict(base, **{key: v})
        fm = friction(**kw)
        per, _ = run_many(names, seeds, int(n_steps), fm, side, qty)
        for n in names:
            curves[n].append(mean_ci(per[n])[0])

    hdr = "| Strategy | " + " | ".join(str(v) for v in values) + " |"
    txt = SYNTHETIC_NOTE + f"\n\n### Mean shortfall (bps) against {which}\n\n"
    txt += hdr + "\n|---|" + "---:|" * len(values) + "\n"
    for n in names:
        txt += f"| {n} | " + " | ".join(f"{c:.2f}" for c in curves[n]) + " |\n"

    # Does the ranking change anywhere across the sweep?
    rankings = [tuple(sorted(names, key=lambda n: curves[n][i]))
                for i in range(len(values))]
    if len(set(rankings)) == 1:
        txt += (f"\nThe ranking is **unchanged** across every value of {which} "
                f"tested. On this data, the conclusion does not hinge on this "
                f"assumption.")
    else:
        txt += (f"\nThe ranking **changes** across {which}: it is "
                f"`{' < '.join(rankings[0])}` at {values[0]} and "
                f"`{' < '.join(rankings[-1])}` at {values[-1]}. Any claim that "
                f"one strategy is better must state the value assumed here.")
    txt += (
        "\n\nThese are means over a few synthetic windows, with no interval "
        "shown per cell. Treat a crossing as a hypothesis to test at a larger "
        "window count, not as a measured effect."
    )
    if key == "taker":
        txt += (
            "\n\nA row that is flat against the taker fee is a fully passive "
            "strategy: it never pays that fee. That is not an edge, it is the "
            "fee it pays instead -- sweep the maker fee to see its real cost "
            "curve, and read the adverse-selection caveat in tab 1."
        )
    return txt, plot_sweep(curves, values, which)


def plot_sweep(curves, values, which):
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=130)
    for n, ys in curves.items():
        ax.plot(values, ys, marker="o", label=n)
        ax.annotate(n, (values[-1], ys[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, va="center")
    ax.set_xlabel(which)
    ax.set_ylabel("Mean shortfall (bps)")
    ax.set_title("Does the ranking survive the assumption?", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tab 4 - selection protocol
# --------------------------------------------------------------------------
def _mean_over(values, idx):
    picked = [values[i] for i in idx if i < len(values) and not math.isnan(values[i])]
    return sum(picked) / len(picked) if picked else float("nan")


def tab_selection(names, n_windows, n_steps, side, qty, mode, frac, embargo,
                  taker, maker, latency, adverse_h, perm):
    if len(names) < 2:
        return ("Select at least two strategies: selection needs something to "
                "choose between.")
    seeds = list(range(1, int(n_windows) + 1))
    fm = friction(taker, maker, latency, adverse_h, perm)
    per, _ = run_many(names, seeds, int(n_steps), fm, side, qty)

    n = int(n_windows)
    try:
        sel, inf, emb = split_windows(n, float(frac), mode=mode, embargo=int(embargo))
    except ValueError as exc:
        return f"**Split rejected:** {exc}"

    txt = SYNTHETIC_NOTE + "\n\n### Windows\n\n"
    txt += (f"- selection: **{len(sel)}** windows\n"
            f"- inference: **{len(inf)}** windows\n"
            f"- embargoed, used by neither: **{len(emb)}**\n\n")

    series = [v for v in per[names[0]] if not math.isnan(v)]
    if len(series) >= 8:
        acf = autocorrelation_report(series)
        txt += (
            f"Dependence between windows for `{names[0]}`: "
            f"{acf['note']} (noise band +/- {acf['noise_band']:.3f} at "
            f"n={acf['n']}). Suggested embargo: "
            f"**{acf['suggested_embargo']}**; the control is set to "
            f"**{int(embargo)}**.\n"
        )
        if acf["isolated_significant_lags"]:
            txt += (
                f"\nLags {acf['isolated_significant_lags']} also clear the band "
                f"but are not contiguous from lag 1, so they do not raise the "
                f"embargo. With several lags tested against a 5 % band, an "
                f"independent series clears one of them often; only a "
                f"contiguous run from lag 1 evidences persistent dependence.\n"
            )
        txt += (
            "\n**Open item.** `suggested_embargo` above is computed from all "
            "windows, inference windows included. Sizing an embargo from data "
            "that includes the test set is the same class of error this tab "
            "exists to expose. Estimating it from the selection half alone is "
            "not yet implemented in this repository, and the figure above is "
            "diagnostic only.\n"
        )
    else:
        txt += (f"Fewer than 8 finite windows, so the autocorrelation report is "
                f"not computed. Raise the window count.\n")

    if mode == "interleaved":
        txt += ("\n**This split interleaves.** Neighbouring windows are "
                "correlated, so interleaving puts dependent windows on both "
                "sides of the split. It is offered so the leak can be measured, "
                "not because it is a valid protocol for a time series.\n")

    txt += "\n### The three protocols on the same data\n\n"
    txt += ("| Protocol | Reference chosen | Cost on its inference windows | Note |\n"
            "|---|---|---:|---|\n")
    for protocol in ("fixed", "split", "peek"):
        try:
            choice = select_reference(per, protocol=protocol,
                                      fixed_name=names[0],
                                      selection_frac=float(frac),
                                      split_mode=mode, embargo=int(embargo))
            cost = _mean_over(per[choice.name], choice.inference_windows)
            txt += (f"| `{protocol}` | {choice.name} | {cost:.3f} | "
                    f"{choice.note} |\n")
        except Exception as exc:
            txt += f"| `{protocol}` | — | — | {type(exc).__name__}: {exc} |\n"

    try:
        bias = selection_bias_report(per, selection_frac=float(frac),
                                     split_mode=mode, embargo=int(embargo))
        flattered = bias["optimism_bps"] < 0
        txt += (
            f"\n### Measured optimism\n\n"
            f"`{bias['chosen_on_selection_half']}` wins on the selection half. "
            f"On that half it costs {bias['mean_on_selection_half']:.3f} bps; "
            f"on the untouched inference half, "
            f"{bias['mean_on_inference_half']:.3f} bps. "
            f"Optimism: **{bias['optimism_bps']:+.3f} bps**, and since lower "
            f"cost is better, a negative figure means the half that chose it "
            f"flattered it"
            + (" — which is what happened here.\n" if flattered
               else ", which did not happen on this draw.\n")
        )
        txt += (
            f"\nPeeking at everything would have chosen "
            f"`{bias['chosen_by_peeking_at_everything']}` "
            f"({'the same strategy' if bias['same_choice'] else 'a different strategy'}). "
            f"A split that always agrees with peeking is doing no work.\n"
        )
        txt += (
            "\nOne draw cannot establish optimism: it is an expectation over "
            "datasets, and on any single draw the figure is as much noise as "
            "bias. `tests/test_selection.py` establishes it over 300 "
            "replications. An earlier version of that test asserted it on a "
            "single draw and failed, which is the same mistake in test form.\n"
        )
    except ValueError as exc:
        txt += f"\nBias report unavailable: {exc}\n"

    try:
        leak = interleaved_bias_report(per, selection_frac=float(frac),
                                       embargo=int(embargo))
        txt += (
            f"\n### Interleaved against chronological\n\n"
            f"| Split | Chosen | Optimism (bps) | Agrees with peeking |\n"
            f"|---|---|---:|---|\n"
            f"| chronological | {leak['chronological']['chosen_on_selection_half']} | "
            f"{leak['chronological']['optimism_bps']:+.3f} | "
            f"{'yes' if leak['chronological_agrees_with_peek'] else 'no'} |\n"
            f"| interleaved | {leak['interleaved']['chosen_on_selection_half']} | "
            f"{leak['interleaved']['optimism_bps']:+.3f} | "
            f"{'yes' if leak['interleaved_agrees_with_peek'] else 'no'} |\n"
            f"\nDifference in optimism: "
            f"**{leak['optimism_difference_bps']:+.3f} bps**. The agreement "
            f"column is the clearer tell: an interleaved split whose choice "
            f"matches peeking has not separated selection from evaluation at "
            f"all.\n"
        )
    except ValueError as exc:
        txt += f"\nInterleaved comparison unavailable: {exc}\n"

    txt += (
        "\n### Why this tab exists\n\n"
        "An earlier version of the evaluation code chose the reference strategy "
        "on the same windows it then reported results on "
        "(`frix/rl/evaluate.py:243`). That inflates whatever wins, by an amount "
        "nobody measured. The three protocols sit side by side here so the size "
        "of the effect is visible rather than asserted."
    )
    return txt


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
STRATEGY_NAMES = ["TWAP", "VWAP", "POV", "Almgren-Chriss", "Submit-and-leave"]


def friction_controls():
    with gr.Accordion("Friction assumptions", open=True):
        gr.Markdown(
            "Every number in this app depends on these. They are the "
            "assumptions, not the findings."
        )
        taker = gr.Slider(0, 15, value=5.0, step=0.5, label="Taker fee (bps)")
        maker = gr.Slider(-5, 5, value=1.0, step=0.5, label="Maker fee (bps), negative = rebate")
        latency = gr.Slider(0, 20, value=0, step=1, label="Latency (steps)")
        adverse = gr.Slider(0, 60, value=5, step=1,
                            label="Adverse-selection horizon (steps)")
        perm = gr.Slider(0.0, 0.01, value=0.0, step=0.0005,
                         label="Permanent impact coefficient")
    return taker, maker, latency, adverse, perm


def build_app() -> gr.Blocks:
    with gr.Blocks(title="FRIX — execution friction explorer") as demo:
        gr.Markdown(
            "# FRIX — friction-realistic intraday execution\n\n"
            "Does a smart execution method beat a simple schedule once friction "
            "is modelled honestly? Move the assumptions and find out. "
            f"\n\n{SYNTHETIC_NOTE}"
        )

        with gr.Tab("1. Execution lab"):
            with gr.Row():
                with gr.Column(scale=1):
                    names1 = gr.CheckboxGroup(STRATEGY_NAMES,
                                              value=["TWAP", "Almgren-Chriss",
                                                     "Submit-and-leave"],
                                              label="Strategies")
                    side1 = gr.Radio(["buy", "sell"], value="buy", label="Side")
                    qty1 = gr.Slider(1, 200, value=40, step=1,
                                     label="Parent quantity (units)")
                    steps1 = gr.Slider(30, 300, value=60, step=10,
                                       label="Horizon (steps)")
                    win1 = gr.Slider(1, 40, value=12, step=1,
                                     label="Windows (synthetic days)")
                    f1 = friction_controls()
                    go1 = gr.Button("Run", variant="primary")
                with gr.Column(scale=2):
                    out1 = gr.Markdown()
                    fig1 = gr.Plot()
            go1.click(tab_execution,
                      [names1, win1, steps1, side1, qty1, *f1],
                      [out1, fig1])

        with gr.Tab("2. Cost anatomy"):
            with gr.Row():
                with gr.Column(scale=1):
                    name2 = gr.Dropdown(STRATEGY_NAMES, value="Submit-and-leave",
                                        label="Strategy")
                    side2 = gr.Radio(["buy", "sell"], value="buy", label="Side")
                    qty2 = gr.Slider(1, 200, value=40, step=1, label="Parent quantity")
                    steps2 = gr.Slider(30, 300, value=60, step=10, label="Horizon (steps)")
                    win2 = gr.Slider(1, 40, value=12, step=1, label="Windows")
                    f2 = friction_controls()
                    go2 = gr.Button("Decompose", variant="primary")
                with gr.Column(scale=2):
                    out2 = gr.Markdown()
                    fig2 = gr.Plot()
            go2.click(tab_anatomy,
                      [name2, win2, steps2, side2, qty2, *f2],
                      [out2, fig2])

        with gr.Tab("3. Friction sweep"):
            gr.Markdown(
                "Sweep one assumption and watch whether the ordering survives "
                "it. A conclusion that flips inside a plausible range of fees "
                "or latency is a conclusion about the assumption, not about the "
                "strategies."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    names3 = gr.CheckboxGroup(STRATEGY_NAMES,
                                              value=["TWAP", "Almgren-Chriss",
                                                     "Submit-and-leave"],
                                              label="Strategies")
                    which3 = gr.Dropdown(list(SWEEPS), value="Taker fee (bps)",
                                         label="Assumption to sweep")
                    side3 = gr.Radio(["buy", "sell"], value="buy", label="Side")
                    qty3 = gr.Slider(1, 200, value=40, step=1, label="Parent quantity")
                    steps3 = gr.Slider(30, 300, value=60, step=10, label="Horizon (steps)")
                    win3 = gr.Slider(1, 20, value=8, step=1,
                                     label="Windows per sweep point")
                    f3 = friction_controls()
                    go3 = gr.Button("Sweep", variant="primary")
                with gr.Column(scale=2):
                    out3 = gr.Markdown()
                    fig3 = gr.Plot()
            go3.click(tab_sweep,
                      [names3, which3, win3, steps3, side3, qty3, *f3],
                      [out3, fig3])

        with gr.Tab("4. Selection protocol"):
            gr.Markdown(
                "Choosing which strategy to call the reference is itself a "
                "decision with a bias attached. This tab measures it."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    names4 = gr.CheckboxGroup(STRATEGY_NAMES,
                                              value=STRATEGY_NAMES,
                                              label="Candidate strategies")
                    mode4 = gr.Radio(["chronological", "interleaved"],
                                     value="chronological", label="Split mode")
                    frac4 = gr.Slider(0.2, 0.8, value=0.5, step=0.05,
                                      label="Fraction of windows for selection")
                    emb4 = gr.Slider(0, 10, value=2, step=1,
                                     label="Embargo (windows)")
                    side4 = gr.Radio(["buy", "sell"], value="buy", label="Side")
                    qty4 = gr.Slider(1, 200, value=40, step=1, label="Parent quantity")
                    steps4 = gr.Slider(30, 300, value=60, step=10, label="Horizon (steps)")
                    win4 = gr.Slider(6, 40, value=20, step=2, label="Windows")
                    f4 = friction_controls()
                    go4 = gr.Button("Compare protocols", variant="primary")
                with gr.Column(scale=2):
                    out4 = gr.Markdown()
            go4.click(tab_selection,
                      [names4, win4, steps4, side4, qty4, mode4, frac4, emb4, *f4],
                      [out4])

        gr.Markdown(
            "---\n"
            "Published result, for reference: on real BTC/USDT and ETH/USDT "
            "order-book captures, PPO, SAC and an LLM-augmented agent never "
            "beat a simple classical schedule, and on ETH deep RL is "
            "significantly worse. Reproducing that needs the data download "
            "(`download.py`, `download_eth.py`), not this interface."
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_app().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
