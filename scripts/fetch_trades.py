#!/usr/bin/env python3
"""Fetch a snapshot of real aggTrades from Binance and write a committed CSV.

    python3 scripts/fetch_trades.py --symbol SOLUSDT --limit 1000 --out data/sol_agg_trades.csv

Binance aggTrades fields:
    a  aggregate trade id
    p  price
    q  quantity (base asset)
    T  trade time (ms since epoch)
    m  isBuyerMaker — True means the BUYER was the maker, so the SELLER aggressed.

The committed CSV is real market data; CI never hits the network.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request

URL = "https://api.binance.com/api/v3/aggTrades"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SOLUSDT")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default="data/sol_agg_trades.csv")
    args = ap.parse_args()

    url = f"{URL}?symbol={args.symbol}&limit={args.limit}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw = json.loads(resp.read().decode())

    rows = []
    for t in raw:
        rows.append(
            {
                "agg_trade_id": t["a"],
                "price": t["p"],
                "qty": t["q"],
                "timestamp_ms": t["T"],
                "is_buyer_maker": str(bool(t["m"])),
            }
        )

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    span = (rows[-1]["timestamp_ms"] - rows[0]["timestamp_ms"]) / 1000
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(rows[0]["timestamp_ms"] / 1000))
    print(f"wrote {args.out}: {len(rows)} trades, span {span:.1f}s, first trade {stamp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
