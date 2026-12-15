"""Choosing the reference baseline without peeking at the test set.

The defect this fixes
---------------------
`frix/rl/evaluate.py` picks the comparison baseline as "the classical baseline
with the lowest mean IS **on this dataset**", then runs the paired bootstrap
against that same dataset. The README says so plainly: the reference is
"selected data-driven by lowest mean IS" (Almgren-Chriss on BTC,
Submit-and-leave on ETH).

That is selection on the test set. The minimum of several noisy estimates is
biased downward by its own sampling noise -- the winner's curse -- so the chosen
baseline looks better than it is and every "smart" method looks worse. For a
benchmark whose contribution is a *null* result, the bias runs in the direction
that flatters the conclusion, so it has to be removed rather than noted.

Why the split must be chronological
-----------------------------------
These are consecutive execution windows on one order book, not independent
draws. Neighbouring windows share a volatility regime, share queue state, and
-- through the 5-step adverse-selection mark -- can literally share ticks. An
*interleaved* split (every other window) therefore puts each selection window
next to an inference window, which is the worst case: the half used to choose
the reference is maximally informative about the half used to test it. That is
leakage, and it makes the "unbiased" protocol only half-unbiased.

The default here is a **chronological split with an embargo**: the selection
half is the earlier windows, the inference half the later ones, and a gap of
`embargo` windows between them is discarded so no window in one half overlaps
or immediately abuts a window in the other. This is the standard purged /
embargoed split for financial series.

`autocorrelation_report` measures the dependence so the embargo can be chosen
from the data rather than guessed, and `interleaved_bias_report` quantifies
what the interleaved split would have cost.

Protocols, in increasing order of strictness:

``fixed``
    Name the reference before looking at anything (Almgren-Chriss is the
    literature's standard execution benchmark). Zero selection bias, full
    sample retained. Use this unless there is a reason not to.

``split``
    Choose the reference on the earlier windows, test on the later ones, with
    an embargo between. Unbiased, at the cost of sample size.

``peek``
    What the repo does today. Provided only so the bias can be *measured*
    rather than argued about.

Nothing here downloads data or changes any result; it operates on per-window
implementation-shortfall series the evaluator already computes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = ["ReferenceChoice", "select_reference", "split_windows",
           "selection_bias_report", "autocorrelation_report",
           "interleaved_bias_report", "LITERATURE_DEFAULT"]

LITERATURE_DEFAULT = "Almgren-Chriss"
DEFAULT_EMBARGO = 2


@dataclass(frozen=True)
class ReferenceChoice:
    name: str
    protocol: str
    selection_mean: float | None
    inference_windows: tuple[int, ...]
    embargoed_windows: tuple[int, ...] = ()
    split_mode: str = "chronological"
    note: str = ""

    def __str__(self) -> str:
        return (f"reference={self.name} protocol={self.protocol} "
                f"split={self.split_mode} n_inference={len(self.inference_windows)} "
                f"n_embargoed={len(self.embargoed_windows)}")


def _mean(xs: Sequence[float]) -> float:
    vals = [x for x in xs if x == x]          # drop NaN
    if not vals:
        raise ValueError("no finite values")
    return sum(vals) / len(vals)


def split_windows(
    n_windows: int,
    selection_frac: float = 0.5,
    mode: str = "chronological",
    embargo: int = DEFAULT_EMBARGO,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return (selection, inference, embargoed) window indices.

    ``mode="chronological"`` (default, correct for time series): earlier windows
    select, later windows test, ``embargo`` windows dropped between them.

    ``mode="interleaved"``: every k-th window selects. Kept only so its bias can
    be measured -- it places correlated neighbours on opposite sides of the
    split and leaks. Do not use it for a published result.
    """
    if not 0.0 < selection_frac < 1.0:
        raise ValueError("selection_frac must be in (0, 1)")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")

    if mode == "interleaved":
        step = max(2, round(1 / selection_frac))
        selection = tuple(i for i in range(n_windows) if i % step == 0)
        inference = tuple(i for i in range(n_windows) if i % step != 0)
        if not selection or not inference:
            raise ValueError(f"split leaves an empty half for n_windows={n_windows}")
        return selection, inference, ()

    if mode != "chronological":
        raise ValueError(f"unknown mode {mode!r}; use chronological or interleaved")

    cut = int(round(n_windows * selection_frac))
    selection = tuple(range(cut))
    embargoed = tuple(range(cut, min(cut + embargo, n_windows)))
    inference = tuple(range(min(cut + embargo, n_windows), n_windows))
    if not selection or not inference:
        raise ValueError(
            f"chronological split with embargo={embargo} leaves an empty half "
            f"for n_windows={n_windows}; reduce the embargo or the fraction")
    return selection, inference, embargoed


def autocorrelation_report(series: Sequence[float], max_lag: int = 10) -> dict:
    """Lag-k autocorrelation of a per-window series, to size the embargo.

    If the autocorrelation has decayed into the noise band (~2/sqrt(n)) by lag
    k, an embargo of k windows is enough. Returns the smallest such lag as
    ``suggested_embargo``.
    """
    vals = [x for x in series if x == x]
    n = len(vals)
    if n < 8:
        raise ValueError("need at least 8 finite windows")
    mu = sum(vals) / n
    denom = sum((v - mu) ** 2 for v in vals)
    if denom <= 0:
        return {"n": n, "acf": {}, "noise_band": 0.0, "suggested_embargo": 0,
                "note": "series is constant"}
    acf = {}
    for lag in range(1, min(max_lag, n - 2) + 1):
        num = sum((vals[i] - mu) * (vals[i + lag] - mu) for i in range(n - lag))
        acf[lag] = num / denom
    band = 2.0 / (n ** 0.5)
    # The embargo is how far dependence persists, so read the CONTIGUOUS run of
    # significant lags starting at lag 1 and stop at the first lag inside the
    # band. Taking the largest significant lag anywhere would be driven by
    # isolated exceedances: with 12 lags tested at a 5% band, an independent
    # series clears one roughly half the time.
    suggested = 0
    for lag in sorted(acf):
        if abs(acf[lag]) > band:
            suggested = lag
        else:
            break
    isolated = [lag for lag in sorted(acf) if abs(acf[lag]) > band and lag > suggested]
    return {"n": n, "acf": acf, "noise_band": band,
            "suggested_embargo": suggested,
            "isolated_significant_lags": isolated,
            "note": ("no dependence at lag 1; windows look independent"
                     if suggested == 0 else
                     f"dependence persists to lag {suggested}; use embargo >= {suggested}")}


def select_reference(
    baseline_is: Mapping[str, Sequence[float]],
    protocol: str = "fixed",
    fixed_name: str = LITERATURE_DEFAULT,
    selection_frac: float = 0.5,
    split_mode: str = "chronological",
    embargo: int = DEFAULT_EMBARGO,
) -> ReferenceChoice:
    """Pick the reference baseline under one of the three protocols."""
    if not baseline_is:
        raise ValueError("baseline_is is empty")
    n = min(len(v) for v in baseline_is.values())
    if n == 0:
        raise ValueError("baseline series are empty")

    if protocol == "fixed":
        if fixed_name not in baseline_is:
            raise KeyError(f"{fixed_name!r} not among baselines {sorted(baseline_is)}")
        return ReferenceChoice(fixed_name, "fixed", None, tuple(range(n)), (), "n/a",
                               "named before seeing results; no selection bias")

    if protocol == "peek":
        name = min(baseline_is, key=lambda k: _mean(baseline_is[k][:n]))
        return ReferenceChoice(name, "peek", _mean(baseline_is[name][:n]),
                               tuple(range(n)), (), "n/a",
                               "SELECTED ON THE TEST SET - biased, for measurement only")

    if protocol == "split":
        sel, inf, emb = split_windows(n, selection_frac, split_mode, embargo)
        name = min(baseline_is, key=lambda k: _mean([baseline_is[k][i] for i in sel]))
        note = ("chosen on the earlier windows, tested on the later ones, "
                f"{len(emb)} embargoed between")
        if split_mode == "interleaved":
            note = ("INTERLEAVED: neighbouring windows sit on opposite sides, "
                    "so the halves are not independent for a time series")
        return ReferenceChoice(name, "split",
                               _mean([baseline_is[name][i] for i in sel]),
                               inf, emb, split_mode, note)

    raise ValueError(f"unknown protocol {protocol!r}; use fixed, split or peek")


def selection_bias_report(baseline_is: Mapping[str, Sequence[float]],
                          selection_frac: float = 0.5,
                          split_mode: str = "chronological",
                          embargo: int = DEFAULT_EMBARGO) -> dict:
    """Quantify the winner's curse on this dataset.

    Returns the selected baseline's mean on the half that chose it versus its
    mean on the untouched half. The difference is the optimism that selecting on
    the test set would have injected into every comparison made against it.

    One dataset cannot establish the effect -- it is an expectation over
    datasets. See tests/test_selection.py for the replicated demonstration.
    """
    n = min(len(v) for v in baseline_is.values())
    sel, inf, emb = split_windows(n, selection_frac, split_mode, embargo)
    chosen = min(baseline_is, key=lambda k: _mean([baseline_is[k][i] for i in sel]))
    on_sel = _mean([baseline_is[chosen][i] for i in sel])
    on_inf = _mean([baseline_is[chosen][i] for i in inf])
    peek = min(baseline_is, key=lambda k: _mean(baseline_is[k][:n]))
    return {
        "split_mode": split_mode,
        "chosen_on_selection_half": chosen,
        "chosen_by_peeking_at_everything": peek,
        "same_choice": chosen == peek,
        "mean_on_selection_half": on_sel,
        "mean_on_inference_half": on_inf,
        "optimism_bps": on_sel - on_inf,   # negative = selection half flattered it
        "n_selection": len(sel),
        "n_inference": len(inf),
        "n_embargoed": len(emb),
    }


def interleaved_bias_report(baseline_is: Mapping[str, Sequence[float]],
                            selection_frac: float = 0.5,
                            embargo: int = DEFAULT_EMBARGO) -> dict:
    """What the interleaved split costs, relative to the chronological one.

    With temporally dependent windows, interleaving makes the two halves
    near-duplicates: the reference chosen on one half is almost guaranteed to
    be the one that also wins on the other, so the split stops protecting
    against the winner's curse. ``agreement_with_peek`` is the tell -- an
    interleaved split that always agrees with peeking is doing no work.
    """
    chrono = selection_bias_report(baseline_is, selection_frac, "chronological", embargo)
    inter = selection_bias_report(baseline_is, selection_frac, "interleaved", 0)
    return {
        "chronological": chrono,
        "interleaved": inter,
        "interleaved_agrees_with_peek": inter["same_choice"],
        "chronological_agrees_with_peek": chrono["same_choice"],
        "optimism_difference_bps": inter["optimism_bps"] - chrono["optimism_bps"],
    }
