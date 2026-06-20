"""
run_phase0.py — Phase 0 END TO END.

Flow:
    1) pip install tardis-dev numpy
    2) python download.py        # downloads free first-of-month BTCUSDT data into ./data
    3) python run_phase0.py      # auto-finds the files in ./data and runs the baselines

If no data is found in ./data, this writes a tiny Tardis-format SAMPLE and runs on it,
so it always works out of the box.
"""
import glob
import os
import tempfile

from frix import (
    ReplaySource, FrictionModel, SimulatedVenue, ExecutionEngine,
    TWAP, VWAP, POV, AlmgrenChriss, SubmitAndLeave,
)
from frix.data_tardis import load_tardis_book_snapshots, load_tardis_trades
from frix.data_real import build_steps_from_snapshots

STEP_MS    = 1000          # resample grid (1s). Use 100 for 100ms.
N_STEPS    = 300           # episode length (300 steps @ 1s = first 5 minutes of the file)
SIDE, QTY  = "buy", 2.0    # parent order (BTC)


def find_data():
    """Auto-discover Tardis files in ./data or the current dir (.csv and .csv.gz)."""
    for d in ("./data/", "./"):
        books  = sorted(glob.glob(d + "*book_snapshot*.csv*"))
        trades = sorted(glob.glob(d + "*trades*.csv*"))
        if books and trades:
            return books[0], trades[0]
    return None, None


def write_sample(book_path, trades_path):
    NLEV, t0 = 5, 1_714_521_600_000_000          # microseconds
    ask_hdr = ",".join(f"asks[{i}].price,asks[{i}].amount" for i in range(NLEV))
    bid_hdr = ",".join(f"bids[{i}].price,bids[{i}].amount" for i in range(NLEV))
    with open(book_path, "w") as f:
        f.write(f"exchange,symbol,timestamp,local_timestamp,{ask_hdr},{bid_hdr}\n")
        mid = 60000.0
        for s in range(400):
            mid += (1 if (s // 7) % 2 else -1) * 0.5
            ts = t0 + s * 1_000_000
            asks = ",".join(f"{round(mid + 0.5*(i+1),1)},{2.0+i}" for i in range(NLEV))
            bids = ",".join(f"{round(mid - 0.5*(i+1),1)},{2.0+i}" for i in range(NLEV))
            f.write(f"binance,BTCUSDT,{ts},{ts},{asks},{bids}\n")
    with open(trades_path, "w") as f:
        f.write("exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n")
        for s in range(2000):
            ts = t0 + s * 200_000
            f.write(f"binance,BTCUSDT,{ts},{ts},{s},buy,60000,{0.05 + (s % 4) * 0.02}\n")


def sanity_checks(steps):
    n = len(steps)
    span_s = (steps[-1].ts - steps[0].ts) / 1000 if n > 1 else 0
    spreads = [s.book.spread() / s.book.mid() * 1e4 for s in steps]
    crossed = sum(1 for s in steps if s.book.best_bid() >= s.book.best_ask())
    vols = [s.step_volume for s in steps]
    print(f"  steps={n} | span={span_s:.0f}s | avg spread={sum(spreads)/n:.2f} bps "
          f"| crossed books={crossed} | avg vol/step={sum(vols)/n:.3f}")
    assert crossed == 0, "crossed book -> data/reconstruction bug"
    assert all(s.book.mid() > 0 for s in steps), "non-positive mid"
    print("  sanity checks passed [OK]")


def run_baselines(steps):
    fr = FrictionModel(taker_fee_bps=5.0, maker_fee_bps=1.0)
    profile = [1.0] * len(steps)        # flat; replace with a historical volume profile
    strategies = [TWAP(), VWAP(profile), POV(0.2),
                  AlmgrenChriss(sigma=1.0, eta=1.0, lam=0.001), SubmitAndLeave()]
    arrival = steps[0].book.mid()
    print(f"\n  Parent: {SIDE} {QTY} | arrival mid={arrival:.2f}")
    print(f"  {'Strategy':<18}{'IS(bps)':>9}{'fees(bps)':>11}{'maker%':>9}{'fill%':>8}")
    print("  " + "-" * 53)
    for strat in strategies:
        venue = SimulatedVenue(fr)
        r = ExecutionEngine(ReplaySource(steps), venue).run(strat, SIDE, QTY, len(steps))
        print(f"  {r.strategy:<18}{r.is_bps:>9.2f}{r.fees_bps:>11.2f}"
              f"{r.maker_ratio*100:>8.0f}%{r.completion*100:>7.0f}%")


def main():
    book_csv, trades_csv = find_data()
    if book_csv:
        print(f"Found real data in ./data:\n  {os.path.basename(book_csv)}\n  {os.path.basename(trades_csv)}\n")
    else:
        d = tempfile.gettempdir()
        book_csv, trades_csv = os.path.join(d, "_tardis_book.csv"), os.path.join(d, "_tardis_trades.csv")
        print("No data in ./data -> writing a Tardis-format SAMPLE (run download.py for real data)\n")
        write_sample(book_csv, trades_csv)

    print("1) Load Tardis CSVs")
    snaps = load_tardis_book_snapshots(book_csv)
    trades = load_tardis_trades(trades_csv)
    print(f"   {len(snaps)} book snapshots, {len(trades)} trades")

    print("2) Build steps (resample to grid) + sanity checks")
    steps = build_steps_from_snapshots(snaps, trades, step_ms=STEP_MS, n_steps=N_STEPS)
    sanity_checks(steps)

    print("3) Run baselines under identical friction")
    run_baselines(steps)
    print("\nPhase 0 end-to-end OK.")


if __name__ == "__main__":
    main()
