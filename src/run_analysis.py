#!/usr/bin/env python3
"""Run the flow-toxicity analysis on the committed trade snapshot -> results.json.

    python3 -m src.run_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lee_ready import classification_accuracy, tick_rule_sign, true_side
from src.markout import HORIZONS_S, markout_table
from src.toxicity import summarise_flow

DATA = Path("data/sol_agg_trades.csv")
OUT = Path("results.json")


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower() == "true"
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float)
    df["timestamp_ms"] = df["timestamp_ms"].astype("int64")
    df["agg_trade_id"] = df["agg_trade_id"].astype("int64")
    # Trades can share a millisecond; without a secondary key the order is
    # unstable across pandas versions and metrics drift. agg_trade_id is unique.
    df = df.sort_values(["timestamp_ms", "agg_trade_id"], kind="mergesort")
    df = df.reset_index(drop=True)
    df["notional"] = df["price"] * df["qty"]
    df["side"] = true_side(df["is_buyer_maker"].to_numpy())
    return df


def main() -> int:
    df = load()

    lr_sign = tick_rule_sign(df["price"].to_numpy())
    lr_accuracy = classification_accuracy(lr_sign, df["side"].to_numpy())

    table, bounds, with_markout, counts, spreads = markout_table(df, HORIZONS_S)
    flow = summarise_flow(df, n_buckets=50)

    span_s = (df["timestamp_ms"].max() - df["timestamp_ms"].min()) / 1000
    first_ts = pd.to_datetime(df["timestamp_ms"].min(), unit="ms", utc=True)

    out = {
        "config": {
            "symbol": "SOLUSDT",
            "source": "Binance aggTrades (public REST snapshot)",
            "horizons_s": list(HORIZONS_S),
            "markout_reference": "last trade price at or before t+h",
            "side": "exchange aggressor from is_buyer_maker; Lee-Ready tick rule measured for comparison",
            "size_buckets": "terciles of trade notional",
        },
        "data": {
            "n_trades": int(len(df)),
            "span_seconds": round(float(span_s), 1),
            "first_trade_utc": first_ts.isoformat(),
            "buyer_maker_share": round(float(df["is_buyer_maker"].mean()), 4),
            "median_notional_usd": round(float(df["notional"].median()), 2),
        },
        "lee_ready": {
            "tick_rule_accuracy_vs_exchange": round(lr_accuracy, 4),
            "n_trades": int(len(df)),
        },
        "size_bucket_bounds_usd": [round(b, 2) for b in bounds],
        "markout_bps": table,
        "markout_counts": counts,
        "markout_spread": spreads,
        "flow": flow,
    }

    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    print("\nMean signed markout (bps) by size bucket:")
    for h, row in table.items():
        print(f"  {h:>4}s  " + "  ".join(f"{k}={v}" for k, v in row.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
