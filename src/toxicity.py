"""Flow toxicity measures: trade-flow imbalance, VPIN, and a size proxy.

Real OFI needs L1 quote updates (order-book imbalance of bid/ask size); with
trade prints only, the trade-flow imbalance is the standard substitute and is
labelled as such here. VPIN follows Easley-López de Prado-O'Hara: slice volume
into equal buckets, take |buy - sell| / total in each, average.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def flow_imbalance(side: np.ndarray, notional: np.ndarray) -> float:
    """(buy - sell) / total notional over the sample. Range [-1, 1]."""
    s = np.asarray(side, dtype=float)
    n = np.asarray(notional, dtype=float)
    total = float(n.sum())
    if total <= 0:
        return 0.0
    signed = float(np.sum(s * n))
    return signed / total


def vpin_series(
    side: np.ndarray,
    qty: np.ndarray,
    n_buckets: int = 50,
) -> tuple[float, np.ndarray]:
    """VPIN from trade prints, plus per-bucket imbalance series.

    Each trade is assigned to the bucket its cumulative volume lands in
    (trades are not split across boundaries). Returns (mean_vpin, imbalances),
    each imbalance in [0, 1].
    """
    s = np.asarray(side)
    q = np.asarray(qty, dtype=float)
    total = float(q.sum())
    if total <= 0 or len(q) == 0 or n_buckets <= 0:
        return 0.0, np.array([])

    cum = np.cumsum(q)
    # bucket index 0..n_buckets-1 by fraction of total volume
    b = np.floor((cum - q) / total * n_buckets).astype(int)
    b = np.clip(b, 0, n_buckets - 1)

    buy = np.bincount(b, weights=np.where(s > 0, q, 0.0), minlength=n_buckets)
    sell = np.bincount(b, weights=np.where(s < 0, q, 0.0), minlength=n_buckets)
    vol = buy + sell
    with np.errstate(divide="ignore", invalid="ignore"):
        imbalance = np.where(vol > 0, np.abs(buy - sell) / vol, 0.0)
    return float(imbalance.mean()), imbalance


def large_trade_notional_share(notional: np.ndarray, quantile: float = 2 / 3) -> float:
    """Share of total notional coming from trades above the given quantile.

    This is the A/B-book proxy: retail/A-book flow is small and internalised,
    B-book flow is the large prints routed out. True A/B classification needs
    venue-level data on who internalises the order, which trade prints cannot
    give.
    """
    n = np.asarray(notional, dtype=float)
    if len(n) == 0 or n.sum() <= 0:
        return 0.0
    cutoff = np.quantile(n, quantile)
    return float(n[n > cutoff].sum() / n.sum())


def summarise_flow(trades: pd.DataFrame, n_buckets: int = 50) -> dict:
    """Bundle OFI-proxy, VPIN and the large-flow share."""
    side = trades["side"].to_numpy()
    notional = trades["notional"].to_numpy()
    qty = trades["qty"].to_numpy()

    vpin_mean, series = vpin_series(side, qty, n_buckets=n_buckets)
    q1 = float(np.quantile(notional, 1 / 3))
    small_share = float(notional[notional <= q1].sum() / notional.sum())
    return {
        "trade_flow_imbalance": round(flow_imbalance(side, notional), 4),
        "vpin": round(vpin_mean, 4),
        "vpin_buckets": n_buckets,
        "vpin_max_bucket": round(float(series.max()), 4) if len(series) else 0.0,
        "small_trade_notional_share": round(small_share, 4),
        "large_trade_notional_share": round(large_trade_notional_share(notional), 4),
    }
