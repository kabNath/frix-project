from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path
from statistics import mean, stdev
from typing import Optional

import numpy as np

from frix import (ExecutionEngine, FrictionModel, SimulatedVenue, ReplaySource,
                  TWAP, VWAP, POV, AlmgrenChriss, SubmitAndLeave, LLMStrategy)
from frix.data_tardis import load_tardis_book_snapshots, load_tardis_trades
from frix.data_real import build_steps_from_snapshots
from frix.rl.strategy import RLStrategy


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def find_data(data_dir: Optional[str] = None):
    data_dir = Path(data_dir or "./data")
    books = sorted(data_dir.glob("*book_snapshot*.csv*"))
    trades = sorted(data_dir.glob("*trades*.csv*"))
    if books and trades:
        return str(books[0]), str(trades[0])
    return None, None


def load_steps(book_csv, trades_csv, step_ms=1000, n_steps=None):
    snaps = load_tardis_book_snapshots(book_csv)
    trades = load_tardis_trades(trades_csv)
    return build_steps_from_snapshots(snaps, trades, step_ms=step_ms, n_steps=n_steps)


def build_windows(steps, horizon_steps: int, stride: int):
    return [steps[i:i + horizon_steps] for i in range(0, len(steps) - horizon_steps + 1, stride)]


def split_windows(windows, train_ratio: float):
    cutoff = int(len(windows) * train_ratio)
    return windows[:cutoff], windows[cutoff:]


def run_strategy_on_windows(strategy, windows, friction):
    results = []
    for window in windows:
        engine = ExecutionEngine(ReplaySource(window), SimulatedVenue(friction))
        result = engine.run(strategy, "buy", 2.0, len(window))
        results.append(result)
    return results


def summarize_results(results):
    metrics = {
        "is_bps": [r.is_bps for r in results],
        "fees_bps": [r.fees_bps for r in results],
        "fill_pct": [r.completion * 100 for r in results],
        "maker_pct": [r.maker_ratio * 100 for r in results],
    }
    return {k: (mean(v), stdev(v) if len(v) > 1 else 0.0) for k, v in metrics.items()}


def mean_diff(seed_results, baseline_mean):
    return mean([mean([r.is_bps for r in results]) - baseline_mean for results in seed_results])


def per_window_is(results):
    """Per-window IS in bps (dropping any NaN windows where nothing filled)."""
    return [r.is_bps for r in results if r.is_bps == r.is_bps]  # NaN != NaN


def paired_bootstrap(strategy_is, ref_is, n_boot=10000, seed=0):
    """Paired bootstrap of the per-window IS difference (strategy - reference baseline).

    Windows are shared across strategies, so the comparison is paired. Returns the mean
    paired difference (bps), a 95% CI, and a two-sided bootstrap p-value. Negative mean
    difference = the strategy beat the reference baseline (lower implementation shortfall).
    Deterministic given the seed (reproducible).
    """
    diffs = np.asarray(
        [s - a for s, a in zip(strategy_is, ref_is) if (s == s) and (a == a)], dtype=float
    )
    if diffs.size < 2:
        return None
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(diffs, size=(n_boot, diffs.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p = 2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean())
    return {"mean_diff": float(diffs.mean()), "ci": (float(lo), float(hi)), "p": float(min(1.0, p))}


def report_significance(label, strategy_is, ref_is):
    res = paired_bootstrap(strategy_is, ref_is)
    if res is None:
        print(f"  {label:<14} not enough paired windows for a significance test")
        return
    lo, hi = res["ci"]
    verdict = "significant" if (lo > 0 or hi < 0) else "not significant"
    direction = "better" if res["mean_diff"] < 0 else "worse"
    print(f"  {label:<14} dIS = {res['mean_diff']:+.2f} bps ({direction}), "
          f"95% CI [{lo:+.2f}, {hi:+.2f}], p = {res['p']:.3f} ({verdict})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate FRIX RL agents against classical baselines.")
    parser.add_argument("--data-dir", default="./data", help="Directory containing Tardis CSV book and trade files")
    parser.add_argument("--horizon-steps", type=int, default=300, help="Episode length in steps")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Fraction of windows reserved for training")
    parser.add_argument("--stride", type=int, default=300, help="Window stride for episode generation")
    parser.add_argument("--n-seeds", type=int, default=3, help="Number of RL seeds to evaluate")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODELS_DIR),
                        help="Directory to load RL models from (per-asset sets coexist, e.g. models_eth/)")
    parser.add_argument("--adverse-horizon-steps", type=int, default=5,
                        help="Horizon steps ahead for passive fill adverse-selection cost")
    parser.add_argument("--latency-steps", type=int, default=0,
                        help="Execution latency: an order decided at step t executes against "
                             "the book/trades at t+latency_steps (observation stays as-of t)")
    parser.add_argument("--llm", action="store_true",
                        help="Also evaluate the LLM meta-controller strategy (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--llm-model", default="claude-haiku-4-5-20251001",
                        help="Claude model for the LLM strategy")
    parser.add_argument("--llm-cache", default=None,
                        help="On-disk JSON cache of LLM responses (reused across runs for free "
                             "reproducibility). Defaults to <model-dir>/llm_cache.json")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    llm_cache = args.llm_cache or str(model_dir / "llm_cache.json")

    book_csv, trades_csv = find_data(args.data_dir)
    if book_csv is None or trades_csv is None:
        raise FileNotFoundError(f"Could not find Tardis book/trades CSVs in {args.data_dir}")

    steps = load_steps(book_csv, trades_csv, step_ms=1000)
    windows = build_windows(steps, args.horizon_steps, args.stride)
    _, test_windows = split_windows(windows, args.train_ratio)
    if not test_windows:
        raise ValueError("No test windows after split; adjust train_ratio or stride")

    friction = FrictionModel(
        taker_fee_bps=5.0,
        maker_fee_bps=1.0,
        latency_steps=args.latency_steps,
        adverse_selection_horizon_steps=args.adverse_horizon_steps,
    )
    baseline_strategies = [TWAP(), VWAP([1.0] * args.horizon_steps), POV(0.2),
                           AlmgrenChriss(sigma=1.0, eta=1.0, lam=0.001), SubmitAndLeave()]

    print(f"Evaluating on {len(test_windows)} test windows "
          f"(latency_steps={args.latency_steps}, model_dir={model_dir})")
    baseline_summary = {}
    baseline_best = None
    baseline_is = {}  # name -> per-window IS, source for the significance-test reference
    for strat in baseline_strategies:
        results = run_strategy_on_windows(strat, test_windows, friction)
        summary = summarize_results(results)
        baseline_summary[strat.name] = summary
        baseline_is[strat.name] = per_window_is(results)
        mean_is = summary["is_bps"][0]
        if baseline_best is None or mean_is < baseline_best[1]:
            baseline_best = (strat.name, mean_is)

    def print_row(name, summary):
        print(f"{name:<18}{summary['is_bps'][0]:>10.2f}{summary['fees_bps'][0]:>10.2f}"
              f"{summary['fill_pct'][0]:>10.1f}{summary['maker_pct'][0]:>10.1f}")

    print("\nBaseline results:")
    print(f"{'Strategy':<18}{'IS(bps)':>10}{'fees':>10}{'fill%':>10}{'maker%':>10}")
    for name, summary in baseline_summary.items():
        print_row(name, summary)

    # ---- LLM meta-controller strategy (optional) ----
    llm_is = None
    if args.llm:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("\n[LLM] ANTHROPIC_API_KEY not set — skipping the LLM strategy.")
        else:
            llm_strat = LLMStrategy(model=args.llm_model, cache_path=llm_cache)
            llm_results = run_strategy_on_windows(llm_strat, test_windows, friction)
            llm_summary = summarize_results(llm_results)
            llm_is = per_window_is(llm_results)
            print_row(llm_strat.name, llm_summary)

    def load_rl_seed(algo: str, seed: int):
        model_path = model_dir / f"{algo.lower()}_seed{seed}.zip"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model file: {model_path}")
        return RLStrategy(str(model_path), algo=algo)

    rl_is_by_algo = {}  # algo -> per-window IS (mean across valid seeds), for significance
    for algo in ("PPO", "SAC"):
        print(f"\nRL results for {algo}:")
        print(f"{'Seed':<6}{'IS(bps)':>10}{'fees':>10}{'fill%':>10}{'maker%':>10}")
        algo_seed_means = []
        algo_seed_makers = []
        algo_seed_results = []
        valid_seeds = 0
        for seed in range(args.n_seeds):
            model_path = model_dir / f"{algo.lower()}_seed{seed}.zip"
            if not model_path.exists():
                print(f"{seed:<6}{'[MISSING]':>10}")
                continue
            try:
                strat = RLStrategy(str(model_path), algo=algo)
            except Exception as e:
                print(f"{seed:<6}{'[ERROR]':>10}  ({e})")
                continue
            try:
                results = run_strategy_on_windows(strat, test_windows, friction)
            except Exception as e:
                print(f"{seed:<6}{'[SKIP]':>10}  ({type(e).__name__}: {e})")
                continue
            summary = summarize_results(results)
            seed_mean = summary["is_bps"][0]
            algo_seed_means.append(seed_mean)
            algo_seed_makers.append(summary["maker_pct"][0])
            algo_seed_results.append(results)
            valid_seeds += 1
            print(f"{seed:<6}{summary['is_bps'][0]:>10.2f}{summary['fees_bps'][0]:>10.2f}"
                  f"{summary['fill_pct'][0]:>10.1f}{summary['maker_pct'][0]:>10.1f}")

        if valid_seeds:
            avg = mean(algo_seed_means)
            std = stdev(algo_seed_means) if len(algo_seed_means) > 1 else 0.0
            avg_maker = mean(algo_seed_makers)
            print(f"{algo} mean IS over {valid_seeds} seeds = {avg:.2f} ± {std:.2f} bps")
            print(f"{algo} mean maker% over {valid_seeds} seeds = {avg_maker:.2f}%")
            print(f"Cost vs best baseline ({baseline_best[0]}) = {avg - baseline_best[1]:+.2f} bps")
            if avg >= baseline_best[1]:
                print(f"  NOTE: {algo} did not beat the best baseline on held-out data.")
            # Per-window IS averaged across valid seeds, paired by window for significance.
            n_win = min(len(r) for r in algo_seed_results)
            rl_is_by_algo[algo] = [
                mean([r[w].is_bps for r in algo_seed_results if r[w].is_bps == r[w].is_bps])
                for w in range(n_win)
            ]
        else:
            print(f"  WARNING: No valid seeds found for {algo}")

    # ---- Statistical significance vs the BEST classical baseline (paired bootstrap) ----
    # Reference = the classical baseline with the lowest mean IS on this dataset
    # (BTC -> Almgren-Chriss; ETH -> Submit-and-leave). Chosen per dataset, not hardcoded.
    ref_name = baseline_best[0]
    ref_is = baseline_is.get(ref_name, [])
    print(f"\nSignificance vs best classical baseline = {ref_name} "
          f"(lowest mean IS = {baseline_best[1]:.2f} bps; paired bootstrap, negative dIS = better):")
    if not ref_is:
        print(f"  {ref_name} reference unavailable; skipping.")
    else:
        if llm_is is not None:
            report_significance("LLM", llm_is, ref_is)
        for algo, is_list in rl_is_by_algo.items():
            report_significance(f"RL-{algo}", is_list, ref_is)
        if llm_is is None and not rl_is_by_algo:
            print("  No LLM or RL strategies evaluated; nothing to test.")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
