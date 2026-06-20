"""
Phase 0 demo — proves the REAL-data pipeline end-to-end.

Since this sandbox has no exchange network access, we write tiny sample files in the
EXACT real formats (Binance depth snapshot + diffs, Bybit-style L2 snapshots, Binance
aggTrades CSV), then parse them, reconstruct the book, build MarketSteps, and run a
baseline. In your own environment you simply point the loaders at real dump files.
"""
import json
import os

from frix import ReplaySource, FrictionModel, SimulatedVenue, ExecutionEngine, TWAP
from frix.data_real import (
    load_book_snapshots_jsonl, load_binance_depth_snapshot, load_binance_diffs_jsonl,
    load_trades_csv, build_steps_from_snapshots, build_steps_from_diffs,
)

TMP = "/home/claude/_sample_data"
os.makedirs(TMP, exist_ok=True)


def write_samples():
    # (A) Bybit-style L2 snapshots: JSONL, one full/top-N book per line (ts in ms)
    with open(f"{TMP}/bybit_book.jsonl", "w") as f:
        base = 100.0
        for i in range(8):
            mid = round(base + 0.10 * i, 2)
            b = [[round(mid - 0.10 * (k + 1), 2), 20 + k] for k in range(5)]
            a = [[round(mid + 0.10 * (k + 1), 2), 20 + k] for k in range(5)]
            f.write(json.dumps({"ts": 1_700_000_000_000 + i * 1000, "b": b, "a": a}) + "\n")

    # (B) Binance depth snapshot (REST /depth) + diff stream (websocket depthUpdate)
    snap = {"lastUpdateId": 1000,
            "bids": [[str(round(100 - 0.10 * (k + 1), 2)), str(20 + k)] for k in range(5)],
            "asks": [[str(round(100 + 0.10 * (k + 1), 2)), str(20 + k)] for k in range(5)]}
    json.dump(snap, open(f"{TMP}/binance_snapshot.json", "w"))

    with open(f"{TMP}/binance_diffs.jsonl", "w") as f:
        uid, E = 1000, 1_700_000_000_000
        for i in range(8):
            uid_next = uid + 2
            if i < 3:   # lift the best ask: remove the lowest ask level each step
                a = [[str(round(100.10 + 0.10 * i, 2)), "0"]]
                b = []
            else:       # then refresh a bid size (both sides update over the stream)
                a = []
                b = [[str(round(99.90 - 0.10 * (i - 3), 2)), str(30 + i)]]
            ev = {"E": E + i * 1000, "U": uid + 1, "u": uid_next, "b": b, "a": a}
            f.write(json.dumps(ev) + "\n")
            uid = uid_next

    # Trades: Binance aggTrades CSV (headerless): aggId,price,qty,firstId,lastId,ts,isBuyerMaker,isBest
    with open(f"{TMP}/binance_aggtrades.csv", "w") as f:
        for i in range(40):
            ts = 1_700_000_000_000 + i * 200          # ~5 trades per 1s bucket
            f.write(f"{i},100.0{i%5},{2.0+i%3},{i},{i},{ts},true,true\n")


def main():
    write_samples()

    print("=== Path A: Bybit-style L2 snapshots ===")
    snaps = load_book_snapshots_jsonl(f"{TMP}/bybit_book.jsonl")
    trades = load_trades_csv(f"{TMP}/binance_aggtrades.csv", fmt="binance_aggtrades")
    steps_a = build_steps_from_snapshots(snaps, trades, step_ms=1000)
    print(f"  loaded {len(snaps)} snapshots, {len(trades)} trades -> {len(steps_a)} steps")
    s = steps_a[0]
    print(f"  step0: mid={s.book.mid():.4f} spread={s.book.spread():.4f} vol={s.step_volume:.1f}")

    print("\n=== Path B: Binance snapshot + diff reconstruction ===")
    snapshot = load_binance_depth_snapshot(f"{TMP}/binance_snapshot.json")
    diffs = load_binance_diffs_jsonl(f"{TMP}/binance_diffs.jsonl")
    steps_b = build_steps_from_diffs(snapshot, diffs, trades, step_ms=1000)
    print(f"  snapshot lastUpdateId={snapshot['lastUpdateId']}, {len(diffs)} diffs -> {len(steps_b)} steps")
    print(f"  book evolves: step0 ask={steps_b[0].book.best_ask()} -> "
          f"step{len(steps_b)-1} ask={steps_b[-1].book.best_ask()}  (diffs applied)")

    print("\n=== Run a baseline on the reconstructed real-format data ===")
    venue = SimulatedVenue(FrictionModel(taker_fee_bps=5.0))
    eng = ExecutionEngine(ReplaySource(steps_a), venue)
    r = eng.run(TWAP(), "buy", 30.0, len(steps_a))
    print(f"  TWAP buy 30 -> IS={r.is_bps:.2f} bps | fees={r.fees_bps:.2f} bps | "
          f"fill={r.completion*100:.0f}% | avg px={r.avg_price:.4f}")

    print("\nPhase 0 OK. For real data, point the loaders at:")
    print("  - Bybit L2 snapshots: public.bybit.com  (or Tardis book_snapshot_N)")
    print("  - Binance trades/diffs: data.binance.vision  (depth via your WS recording / Tardis)")


if __name__ == "__main__":
    main()
