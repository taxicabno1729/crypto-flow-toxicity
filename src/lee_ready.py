"""Trade-side classification.

In crypto the exchange gives us the aggressor side for free (`is_buyer_maker`):
buyer-as-maker means the SELLER crossed the spread, i.e. the trade was
seller-initiated. That makes crypto a useful place to *validate* the
Lee-Ready tick rule that equities desks have to rely on.

`tick_rule_sign` is the Lee-Ready tick test using trade prices only (no quotes):
up-tick -> buyer-initiated, down-tick -> seller-initiated, zero-tick -> carry
the previous sign forward. It uses only past prices — causal by construction.
"""
from __future__ import annotations

import numpy as np


def true_side(is_buyer_maker: np.ndarray) -> np.ndarray:
    """Exchange ground truth: +1 buyer aggressor, -1 seller aggressor."""
    m = np.asarray(is_buyer_maker).astype(bool)
    return np.where(m, -1, 1).astype(int)


def tick_rule_sign(prices: np.ndarray) -> np.ndarray:
    """Lee-Ready tick test on trade prices.

    p_t > p_{t-1} -> +1 (buy)
    p_t < p_{t-1} -> -1 (sell)
    p_t == p_{t-1} -> previous sign (zero-tick rule), first value defaults to +1
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    # diff[i] = p[i] - p[i-1]; first has no prior tick -> default +1
    signs = np.empty(n, dtype=int)
    signs[0] = 1
    for i in range(1, n):
        d = p[i] - p[i - 1]
        if d > 0:
            signs[i] = 1
        elif d < 0:
            signs[i] = -1
        else:
            signs[i] = signs[i - 1]
    return signs


def classification_accuracy(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Share of trades where the tick rule matches the exchange side."""
    p = np.asarray(predicted)
    a = np.asarray(actual)
    if len(p) == 0:
        return 0.0
    return float(np.mean(p == a))
