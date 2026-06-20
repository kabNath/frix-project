"""
frix.data_tardis — adapters for Tardis.dev downloadable CSVs.

Tardis is the easiest free entry point: the dataset for the FIRST DAY OF EACH MONTH
downloads WITHOUT an API key (tardis-dev v4: `from tardis_dev import download_datasets`).

These loaders read the two CSV schemas you need:
  - book_snapshot_N : timestamp, local_timestamp, asks[0..N].price/amount, bids[0..N].price/amount
  - trades          : timestamp, local_timestamp, id, side, price, amount
Tardis timestamps are integer MICROSECONDS since epoch (we convert to ms).

Both loaders read PLAIN .csv AND gzipped .csv.gz transparently, and force UTF-8 so
Windows' default cp1252 encoding can't trip them up.
"""
from __future__ import annotations
import csv
import gzip
import re


def _open(path):
    """Open .csv or .csv.gz transparently as UTF-8 text."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return open(path, mode="rt", encoding="utf-8", newline="")


def _n_levels(fieldnames):
    n = 0
    for name in fieldnames or []:
        m = re.match(r"asks\[(\d+)\]\.price", name)
        if m:
            n = max(n, int(m.group(1)) + 1)
    return n


def load_tardis_book_snapshots(path, ts_unit_us=True):
    """Return [(ts_ms, bids, asks)] from a Tardis book_snapshot_N CSV (.csv or .csv.gz)."""
    out = []
    with _open(path) as f:
        rdr = csv.DictReader(f)
        nlev = _n_levels(rdr.fieldnames)
        for row in rdr:
            try:
                ts = int(row["timestamp"])
            except (KeyError, ValueError, TypeError):
                continue
            ts_ms = ts // 1000 if ts_unit_us else ts
            bids, asks = [], []
            for i in range(nlev):
                ap, az = row.get(f"asks[{i}].price"), row.get(f"asks[{i}].amount")
                bp, bz = row.get(f"bids[{i}].price"), row.get(f"bids[{i}].amount")
                if ap and az and float(az) > 0:
                    asks.append((float(ap), float(az)))
                if bp and bz and float(bz) > 0:
                    bids.append((float(bp), float(bz)))
            if bids and asks:
                out.append((ts_ms, bids, asks))
    return out


def load_tardis_trades(path, ts_unit_us=True):
    """Return [(ts_ms, qty)] from a Tardis trades CSV (.csv or .csv.gz)."""
    out = []
    with _open(path) as f:
        for row in csv.DictReader(f):
            try:
                ts = int(row["timestamp"])
                out.append((ts // 1000 if ts_unit_us else ts, float(row["amount"])))
            except (KeyError, ValueError, TypeError):
                continue
    return out
