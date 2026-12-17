"""Signed markouts at fixed horizons, and size buckets.

Markout for a trade at time t, price p, horizon h:

    signed_markout_bps = side * (p_ref(t+h) - p) / p * 10_000

with side +1 for buyer-initiated and -1 for seller-initiated, and p_ref the last
trade price at or before t+h. A positive markout means the aggressor's direction
was right — the trade was "toxic" for whoever took the other side. Raw PnL would
confound direction with drift; the sign makes flow comparable across trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS_S = (1, 5, 30, 300)


def forward_reference_price(
    timestamps_ms: np.ndarray,
    prices: np.ndarray,
    horizon_s: float,
) -> np.ndarray:
    """Last trade price at or before t+h, per trade. NaN when no data lies ahead."""
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    p = np.asarray(prices, dtype=float)
    if len(ts) == 0:
        return np.array([])
    target = ts + int(horizon_s * 1000)
    # rightmost index with ts <= target
    idx = np.searchsorted(ts, target, side="right") - 1
    out = np.full(len(ts), np.nan)
    # Valid only if a later trade exists AND the sample actually extends to t+h,
    # otherwise we would silently measure a shorter horizon than requested.
    valid = (idx > np.arange(len(ts))) & (target <= ts[-1])
    out[valid] = p[idx[valid]]
    return out


def signed_markout_bps(
    timestamps_ms: np.ndarray,
    prices: np.ndarray,
    side: np.ndarray,
    horizon_s: float,
) -> np.ndarray:
    """Signed markout in basis points for each trade at horizon `horizon_s`."""
    p = np.asarray(prices, dtype=float)
    ref = forward_reference_price(timestamps_ms, prices, horizon_s)
    return np.asarray(side, dtype=float) * (ref - p) / p * 10_000.0


def size_buckets(notional: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Tercile buckets by trade notional. Returns (bucket_idx, [q33, q67])."""
    n = np.asarray(notional, dtype=float)
    q1, q2 = np.quantile(n, [1 / 3, 2 / 3])
    idx = np.where(n <= q1, 0, np.where(n <= q2, 1, 2))
    return idx.astype(int), [float(q1), float(q2)]


def markout_by_bucket(
    markouts: np.ndarray,
    bucket_idx: np.ndarray,
    labels: tuple[str, ...] = ("small", "medium", "large"),
) -> dict[str, float | None]:
    """Mean markout (bps) per size bucket; None when a bucket has no samples."""
    m = np.asarray(markouts, dtype=float)
    out: dict[str, float | None] = {}
    for i, name in enumerate(labels):
        vals = m[(bucket_idx == i) & ~np.isnan(m)]
        out[name] = round(float(vals.mean()), 4) if len(vals) else None
    vals_all = m[~np.isnan(m)]
    out["all"] = round(float(vals_all.mean()), 4) if len(vals_all) else None
    return out


def count_by_bucket(
    markouts: np.ndarray,
    bucket_idx: np.ndarray,
    labels: tuple[str, ...] = ("small", "medium", "large"),
) -> dict[str, int]:
    """Number of finite markout samples per size bucket."""
    m = np.asarray(markouts, dtype=float)
    return {
        name: int(np.sum((bucket_idx == i) & ~np.isnan(m)))
        for i, name in enumerate(labels)
    }


def markout_spread(
    markouts: np.ndarray,
    bucket_idx: np.ndarray,
) -> dict[str, float | None]:
    """Large-minus-small mean markout with a naive (i.i.d.) SE and t-stat.

    The two-sided SE assumes independent samples; markout windows overlap in
    time, so treat the t-stat as indicative rather than exact.
    """
    m = np.asarray(markouts, dtype=float)

    def stats(i: int) -> tuple[int, float, float]:
        v = m[(bucket_idx == i) & ~np.isnan(m)]
        if len(v) < 2:
            return len(v), float("nan"), float("nan")
        return len(v), float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))

    _, mean_l, se_l = stats(2)
    _, mean_s, se_s = stats(0)
    diff = mean_l - mean_s
    if np.isfinite(se_l) and np.isfinite(se_s):
        se = float((se_l**2 + se_s**2) ** 0.5)
    else:
        se = float("nan")
    t = float(diff / se) if np.isfinite(se) and se > 0 else float("nan")
    return {
        "large_minus_small_bps": round(diff, 4) if np.isfinite(diff) else None,
        "se_bps": round(se, 4) if np.isfinite(se) else None,
        "t_stat": round(t, 2) if np.isfinite(t) else None,
    }


def markout_table(
    trades: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS_S,
) -> tuple[dict, list[float], pd.DataFrame, dict, dict]:
    """Build {horizon: {bucket: mean bps}} + counts + spreads + per-trade cols."""
    ts = trades["timestamp_ms"].to_numpy()
    px = trades["price"].to_numpy(dtype=float)
    side = trades["side"].to_numpy()

    bucket_idx, bounds = size_buckets(trades["notional"].to_numpy())
    trades = trades.copy()
    table: dict[str, dict[str, float | None]] = {}
    counts: dict[str, dict[str, int]] = {}
    spreads: dict[str, dict[str, float | None]] = {}

    for h in horizons:
        mo = signed_markout_bps(ts, px, side, h)
        trades[f"markout_{h}s_bps"] = mo
        table[str(h)] = markout_by_bucket(mo, bucket_idx)
        counts[str(h)] = count_by_bucket(mo, bucket_idx)
        spreads[str(h)] = markout_spread(mo, bucket_idx)

    return table, bounds, trades, counts, spreads
