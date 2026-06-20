from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed

from frix.core import FrictionModel
from frix.data_tardis import load_tardis_book_snapshots, load_tardis_trades
from frix.data_real import build_steps_from_snapshots
from frix.rl.env import ExecutionEnv


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def find_data(data_dir: Optional[str] = None):
    data_dir = Path(data_dir or "./data")
    books = sorted(data_dir.glob("*book_snapshot*.csv*"))
    trades = sorted(data_dir.glob("*trades*.csv*"))
    if books and trades:
        return str(books[0]), str(trades[0])
    return None, None


def build_windows(steps, horizon_steps: int, stride: int):
    return [steps[i:i + horizon_steps] for i in range(0, len(steps) - horizon_steps + 1, stride)]


def load_steps(book_csv, trades_csv, step_ms=1000, n_steps=None):
    snaps = load_tardis_book_snapshots(book_csv)
    trades = load_tardis_trades(trades_csv)
    return build_steps_from_snapshots(snaps, trades, step_ms=step_ms, n_steps=n_steps)


def split_windows(windows, train_ratio: float):
    cutoff = int(len(windows) * train_ratio)
    return windows[:cutoff], windows[cutoff:]


def train_one(algo_name: str, windows, seed: int, config, model_dir: Path):
    model_name = f"{algo_name.lower()}_seed{seed}"

    env = DummyVecEnv([lambda: ExecutionEnv(
        windows=windows,
        side="buy",
        parent_qty=config["parent_qty"],
        friction=config["friction"],
        risk_lambda=config["risk_lambda"],
        force_complete_penalty=config["force_complete_penalty"],
        discrete=False,
        n_bins=config["n_bins"],
        seed=seed,
    )])
    # Seed global RNGs for reproducibility, then reset the VecEnv (no seed kwarg)
    set_random_seed(seed)
    env.reset()

    if algo_name == "PPO":
        model = PPO("MlpPolicy", env, verbose=1, seed=seed)
    elif algo_name == "SAC":
        model = SAC("MlpPolicy", env, verbose=1, seed=seed)
    else:
        raise ValueError(f"Unsupported algorithm: {algo_name}")

    model.learn(total_timesteps=config["total_timesteps"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = model_dir / model_name
    model.save(str(model_file))
    env.close()
    return model_file.with_suffix(".zip")


def main():
    parser = argparse.ArgumentParser(description="Train FRIX RL agents on historical replay.")
    parser.add_argument("--data-dir", default="./data", help="Directory containing Tardis CSV book and trade files")
    parser.add_argument("--horizon-steps", type=int, default=300, help="Episode length in steps")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Fraction of windows for training")
    parser.add_argument("--stride", type=int, default=300, help="Window stride for episode generation")
    parser.add_argument("--n-seeds", type=int, default=3, help="Number of random seeds to train")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODELS_DIR),
                        help="Directory to save trained models to (per-asset sets coexist, e.g. models_eth/)")
    parser.add_argument("--total-timesteps", type=int, default=20000, help="Training timesteps per seed")
    parser.add_argument("--risk-lambda", type=float, default=0.01, help="Inventory risk penalty")
    parser.add_argument("--adverse-horizon-steps", type=int, default=5,
                        help="Horizon steps ahead for passive fill adverse-selection cost")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    book_csv, trades_csv = find_data(args.data_dir)
    if book_csv is None or trades_csv is None:
        raise FileNotFoundError(f"Could not find Tardis book/trades CSVs in {args.data_dir}")

    print(f"Loading data from {book_csv} and {trades_csv}")
    steps = load_steps(book_csv, trades_csv, step_ms=1000)
    if len(steps) < args.horizon_steps:
        raise ValueError("Not enough market steps to build a single episode")

    windows = build_windows(steps, args.horizon_steps, args.stride)
    train_windows, _ = split_windows(windows, args.train_ratio)
    if not train_windows:
        raise ValueError("No training windows after split; adjust train_ratio or stride")

    config = {
        "parent_qty": 2.0,
        "friction": FrictionModel(
            taker_fee_bps=5.0,
            maker_fee_bps=1.0,
            adverse_selection_horizon_steps=args.adverse_horizon_steps,
        ),
        "risk_lambda": args.risk_lambda,
        "force_complete_penalty": 50.0,
        "n_bins": 11,
        "total_timesteps": args.total_timesteps,
    }
    print(f"Training on {len(train_windows)} windows, {len(steps)} total steps")
    print(f"Saving models to {model_dir}")
    print(f"Config: {json.dumps({k: v for k, v in config.items() if k != 'friction'}, indent=2)}")

    for algo in ("PPO", "SAC"):
        for seed in range(args.n_seeds):
            print(f"\nTraining {algo} seed={seed}")
            model_path = train_one(algo, train_windows, seed, config, model_dir)
            print(f"Saved {algo} model to {model_path}")

    metadata = {
        "horizon_steps": args.horizon_steps,
        "train_ratio": args.train_ratio,
        "stride": args.stride,
        "n_seeds": args.n_seeds,
        "total_timesteps": args.total_timesteps,
        "risk_lambda": args.risk_lambda,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "train_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print("Training complete.")


if __name__ == "__main__":
    main()
