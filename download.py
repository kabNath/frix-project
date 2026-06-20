"""
Download free first-of-month BTCUSDT order book + trades from Tardis.dev.

The FIRST DAY of each month is free and needs NO API key. Keep from_date on a 1st.
Run:  python download.py     then:   python run_phase0.py

NOTE: tardis-dev v4 uses the top-level `download_datasets(...)` function
(the old `datasets.download(...)` was removed in v3/v4).
"""
from tardis_dev import download_datasets

download_datasets(
    exchange="binance",                       # Binance spot
    data_types=["book_snapshot_25", "trades"],
    from_date="2026-05-01",                   # must be the 1st for the free tier
    to_date="2026-05-02",
    symbols=["BTCUSDT"],
    download_dir="./data",
)
print("\nDone. Files are in ./data  ->  now run:  python run_phase0.py")
