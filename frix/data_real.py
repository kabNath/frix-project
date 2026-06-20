"""
frix.data_real — Phase 0: real crypto LOB dumps -> MarketStep stream -> ReplaySource.

Two real input paths (use whichever your data source gives you):

  (A) L2 SNAPSHOTS  — each record is a full/top-N book at a timestamp.
      Matches Bybit's public historical portal and Tardis `book_snapshot_N` exports.
      -> load_book_snapshots_jsonl() + build_steps_from_snapshots()

  (B) SNAPSHOT + DIFFS — one depth snapshot + a stream of incremental updates.
      Matches Binance @depth (websocket `depthUpdate`) recordings. We reconstruct the
      book with Binance's documented sequencing rules (drop u<=lastUpdateId, first
      applied event has U<=lastUpdateId+1<=u, then check continuity).
      -> BinanceDepthReconstructor + build_steps_from_diffs()

Trades (Binance aggTrades / raw trades CSV) are bucketed onto the same grid to give
`step_volume` (used by VWAP/POV and the passive-fill model).

HONEST DATA NOTE: Binance's *public* dumps give trades/klines/bookTicker easily, but
full historical L2 depth usually comes from your own websocket recording, Bybit's
snapshot portal, or Tardis.dev / Crypto Lake. Point the loaders at whichever you have.
"""
from __future__ import annotations
import csv
import json
from typing import Iterable, Optional

from .core import OrderBook, MarketStep


# ============================ loaders ============================
def load_book_snapshots_jsonl(path, ts_key="ts", bids_key="b", asks_key="a", ts_scale=1):
    """JSONL, one book snapshot per line: {ts, b:[[price,size],...], a:[[price,size],...]}.
    ts_scale: multiply timestamp to milliseconds (use 1000 if the dump is in seconds)."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ts = int(float(r[ts_key]) * ts_scale)
            bids = [(float(p), float(s)) for p, s in r[bids_key]]
            asks = [(float(p), float(s)) for p, s in r[asks_key]]
            out.append((ts, bids, asks))
    return out


def load_binance_depth_snapshot(path):
    """Binance REST /depth snapshot JSON: {lastUpdateId, bids, asks}."""
    r = json.load(open(path))
    return {
        "lastUpdateId": int(r["lastUpdateId"]),
        "bids": [(float(p), float(q)) for p, q in r["bids"]],
        "asks": [(float(p), float(q)) for p, q in r["asks"]],
    }


def load_binance_diffs_jsonl(path):
    """JSONL of Binance depthUpdate events: {E, U, u, b, a}."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.append({
                "E": int(r["E"]), "U": int(r["U"]), "u": int(r["u"]),
                "b": [(float(p), float(q)) for p, q in r["b"]],
                "a": [(float(p), float(q)) for p, q in r["a"]],
            })
    return out


_TRADE_COLS = {                       # (price_idx, qty_idx, ts_idx, ts_scale)
    "binance_aggtrades": (1, 2, 5, 1),     # data.binance.vision aggTrades (headerless)
    "binance_trades":    (1, 2, 4, 1),     # raw trades
    "bybit":             (4, 3, 0, 1000),  # public.bybit.com trading CSV (ts in seconds)
}


def load_trades_csv(path, fmt="binance_aggtrades"):
    """Return [(ts_ms, qty), ...]. Skips header/garbage rows automatically."""
    pi, qi, ti, scale = _TRADE_COLS[fmt]
    out = []
    with open(path) as f:
        for row in csv.reader(f):
            try:
                out.append((int(float(row[ti]) * scale), float(row[qi])))
            except (ValueError, IndexError):
                continue
    return out


# ===================== book reconstruction (B) =====================
class BinanceDepthReconstructor:
    """Reconstruct an L2 book from a snapshot + incremental diffs (Binance rules)."""

    def __init__(self):
        self.book = OrderBook()
        self.last_update_id: Optional[int] = None
        self.synced = False

    def init_snapshot(self, bids, asks, last_update_id):
        self.book.apply_snapshot(bids, asks)
        self.last_update_id = int(last_update_id)
        self.synced = False

    def apply(self, U, u, bids, asks, ts=0) -> bool:
        if u <= self.last_update_id:                 # stale event
            return False
        if not self.synced:
            if not (U <= self.last_update_id + 1 <= u):
                return False                         # not the right first event yet
            self.synced = True
        elif U != self.last_update_id + 1:           # sequence gap -> data integrity issue
            self.synced = False                      # caller may want to re-snapshot
        for p, q in bids:
            self.book.apply_diff("buy", p, q, ts)
        for p, q in asks:
            self.book.apply_diff("sell", p, q, ts)
        self.last_update_id = int(u)
        return True


# ===================== grid resampling -> MarketSteps =====================
def _bucket_volume(trades, t_lo, t_hi, state):
    """Sum trade qty in (t_lo, t_hi]; `state` carries the running index (monotonic grid)."""
    vol = 0.0
    i = state[0]
    while i < len(trades) and trades[i][0] <= t_hi:
        if trades[i][0] > t_lo:
            vol += trades[i][1]
        i += 1
    state[0] = i
    return vol


def build_steps_from_snapshots(snapshots, trades=None, step_ms=1000, n_steps=None):
    """snapshots: [(ts_ms, bids, asks)]. Resample to a regular grid -> [MarketStep]."""
    snaps = sorted(snapshots, key=lambda s: s[0])
    trades = sorted(trades or [])
    if not snaps:
        return []
    t0 = snaps[0][0]
    book = OrderBook()
    si, tstate, k, steps = 0, [0], 0, []
    while True:
        t_k = t0 + k * step_ms
        while si < len(snaps) and snaps[si][0] <= t_k:        # latest snapshot wins
            book.apply_snapshot(snaps[si][1], snaps[si][2], snaps[si][0]); si += 1
        vol = _bucket_volume(trades, t_k - step_ms, t_k, tstate)
        if book.mid() is not None:
            steps.append(MarketStep(ts=t_k, book=book.copy(), step_volume=vol))
        k += 1
        if (n_steps and len(steps) >= n_steps) or si >= len(snaps):
            break
    return steps


def build_steps_from_diffs(snapshot, diffs, trades=None, step_ms=1000, n_steps=None):
    """snapshot: dict from load_binance_depth_snapshot; diffs: from load_binance_diffs_jsonl.
    Integrated walk: apply diffs up to each grid time, then snapshot the book."""
    rec = BinanceDepthReconstructor()
    rec.init_snapshot(snapshot["bids"], snapshot["asks"], snapshot["lastUpdateId"])
    diffs = sorted(diffs, key=lambda d: d["E"])
    trades = sorted(trades or [])
    if not diffs:
        return []
    t0 = diffs[0]["E"]
    di, tstate, k, steps = 0, [0], 0, []
    while True:
        t_k = t0 + k * step_ms
        while di < len(diffs) and diffs[di]["E"] <= t_k:
            d = diffs[di]; rec.apply(d["U"], d["u"], d["b"], d["a"], d["E"]); di += 1
        vol = _bucket_volume(trades, t_k - step_ms, t_k, tstate)
        if rec.book.mid() is not None:
            steps.append(MarketStep(ts=t_k, book=rec.book.copy(), step_volume=vol))
        k += 1
        if (n_steps and len(steps) >= n_steps) or di >= len(diffs):
            break
    return steps
