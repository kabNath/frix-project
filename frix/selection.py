"""Choosing the reference baseline without peeking at the test set.

The defect this fixes
---------------------
`frix/rl/evaluate.py` picks the comparison baseline as "the classical baseline
with the lowest mean IS **on this dataset**", then runs the paired bootstrap
against that same dataset. The README says so plainly: the reference is
"selected data-driven by lowest mean IS" (Almgren-Chriss on BTC,
Submit-and-leave on ETH).

That is selection on the test set. Picking the minimum of several noisy
estimates and then testing against it is the winner's curse: the chosen
baseline's mean is biased downward by its own sampling noise, which makes every
"smart" method look worse than it is. For a benchmark whose contribution is a
*null* result, the bias runs in the direction that flatters the conclusion, so
it has to be removed rather than noted.

Three protocols, in increasing order of strictness:

``fixed``
    Name the reference before looking at anything (Almgren-Chriss is the
    literature's standard execution benchmark). Zero selection bias. Use this
    unless there is a reason not to.

``split``
    Deterministically split the windows. Choose the reference on the selection
    half, report the test on the inference half. Unbiased, at the cost of
    halving the inference sample.

``peek``
    What the repo does today. Provided only so the bias can be *measured*
    rather than argued about -- see :func:`selection_bias_report`.

Nothing here downloads data or changes any result; it operates on per-window
implementation-shortfall series that the evaluator already computes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

__all__ = ["ReferenceChoice", "select_reference", "split_windows",
           "selection_bias_report", "LITERATURE_DEFAULT"]

LITERATURE_DEFAULT = "Almgren-Chriss"


@dataclass(frozen=True)
class ReferenceChoice:
    name: str
    protocol: str
    selection_mean: float | None
    inference_windows: tuple[int, ...]
    note: str = ""

    def __str__(self) -> str:
        return (f"reference={self.name} protocol={self.protocol} "
                f"n_inference={len(self.inference_windows)}")


def _mean(xs: Sequence[float]) -> float:
    vals = [x for x in xs if x == x]          # drop NaN
    if not vals:
        raise ValueError("no finite values")
    return sum(vals) / len(vals)


def split_windows(n_windows: int, selection_frac: float = 0.5) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic, contiguous-interleaved split of window indices.

    Interleaved rather than a front/back cut: order-of-day effects (volatility
    regimes, session boundaries) would otherwise land entirely in one half.
    Deterministic rather than random so the protocol is pre-registrable -- the
    split cannot be re-rolled after seeing a result.
    """
    if not 0.0 < selection_frac < 1.0:
        raise ValueError("selection_frac must be in (0, 1)")
    step = round(1 / selection_frac) if selection_frac <= 0.5 else None
    if step is not None:
        selection = tuple(i for i in range(n_windows) if i % step == 0)
    else:
        step = round(1 / (1 - selection_frac))
        selection = tuple(i for i in range(n_windows) if i % step != 0)
    inference = tuple(i for i in range(n_windows) if i not in set(selection))
    if not selection or not inference:
        raise ValueError(f"split leaves an empty half for n_windows={n_windows}")
    return selection, inference


def select_reference(
    baseline_is: Mapping[str, Sequence[float]],
    protocol: str = "fixed",
    fixed_name: str = LITERATURE_DEFAULT,
    selection_frac: float = 0.5,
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
        return ReferenceChoice(fixed_name, "fixed", None, tuple(range(n)),
                               "named before seeing results; no selection bias")

    if protocol == "peek":
        name = min(baseline_is, key=lambda k: _mean(baseline_is[k][:n]))
        return ReferenceChoice(name, "peek", _mean(baseline_is[name][:n]), tuple(range(n)),
                               "SELECTED ON THE TEST SET - biased, for measurement only")

    if protocol == "split":
        sel, inf = split_windows(n, selection_frac)
        name = min(baseline_is, key=lambda k: _mean([baseline_is[k][i] for i in sel]))
        return ReferenceChoice(name, "split",
                               _mean([baseline_is[name][i] for i in sel]), inf,
                               "chosen on the selection half, tested on the inference half")

    raise ValueError(f"unknown protocol {protocol!r}; use fixed, split or peek")


def selection_bias_report(baseline_is: Mapping[str, Sequence[float]],
                          selection_frac: float = 0.5) -> dict:
    """Quantify the winner's curse on this dataset.

    Returns the selected baseline's mean on the half it was chosen on versus its
    mean on the untouched half. The difference is the optimism that selecting on
    the test set would have injected into every comparison made against it.
    """
    n = min(len(v) for v in baseline_is.values())
    sel, inf = split_windows(n, selection_frac)
    chosen = min(baseline_is, key=lambda k: _mean([baseline_is[k][i] for i in sel]))
    on_sel = _mean([baseline_is[chosen][i] for i in sel])
    on_inf = _mean([baseline_is[chosen][i] for i in inf])
    peek = min(baseline_is, key=lambda k: _mean(baseline_is[k][:n]))
    return {
        "chosen_on_selection_half": chosen,
        "chosen_by_peeking_at_everything": peek,
        "same_choice": chosen == peek,
        "mean_on_selection_half": on_sel,
        "mean_on_inference_half": on_inf,
        "optimism_bps": on_sel - on_inf,   # negative = selection half flattered it
        "n_selection": len(sel),
        "n_inference": len(inf),
    }
