"""Markout sign convention, horizon handling and size buckets."""
import numpy as np
import pandas as pd

from src.markout import (
    count_by_bucket,
    forward_reference_price,
    markout_by_bucket,
    markout_spread,
    signed_markout_bps,
    size_buckets,
)


TS = np.array([0, 1000, 2000, 3000], dtype=np.int64)  # ms


def test_buy_then_price_up_is_positive():
    prices = np.array([100.0, 101.0, 102.0, 103.0])
    mo = signed_markout_bps(TS, prices, np.array([1, 1, 1, 1]), horizon_s=1)
    assert mo[0] > 0  # buyer aggressed, price rose -> correct direction


def test_sell_then_price_down_is_positive():
    prices = np.array([100.0, 99.0, 98.0, 97.0])
    mo = signed_markout_bps(TS, prices, np.array([-1, -1, -1, -1]), horizon_s=1)
    assert mo[0] > 0


def test_buy_then_price_down_is_negative():
    prices = np.array([100.0, 99.0, 98.0, 97.0])
    mo = signed_markout_bps(TS, prices, np.array([1, 1, 1, 1]), horizon_s=1)
    assert mo[0] < 0


def test_markout_is_scale_invariant_in_bps():
    """A 1% move is +100 bps regardless of price level."""
    prices = np.array([100.0, 101.0, 200.0, 202.0])
    mo = signed_markout_bps(TS, prices, np.array([1, 1, 1, 1]), horizon_s=1)
    assert mo[0] == np.float64(100.0) or abs(mo[0] - 100.0) < 1e-9


def test_horizon_beyond_sample_end_is_nan_everywhere():
    """Sample spans 3s; a 10s horizon must not fall back to the last trade."""
    prices = np.array([100.0, 101.0, 102.0, 103.0])
    mo = signed_markout_bps(TS, prices, np.array([1, 1, 1, 1]), horizon_s=10)
    assert np.all(np.isnan(mo))


def test_horizon_is_only_computed_while_sample_covers_it():
    """With a 2.5s sample and a 2s horizon, only trades with t+2s <= 2.5s qualify."""
    ts = np.array([0, 500, 1000, 1500, 2000, 2500], dtype=np.int64)
    prices = np.arange(6, dtype=float) + 100.0
    ref = forward_reference_price(ts, prices, horizon_s=2)
    assert ref[0] == 104.0   # t+2s lands on ts=2000 -> index 4 -> price 104
    assert np.isnan(ref[-1])


def test_reference_is_last_trade_at_or_before_horizon():
    """
    Prices: [100, 101, 102, 103] at 0,1,2,3s. At t+1s the reference for trade 0
    must be trade at index 1 (ts=1000), not anything later.
    """
    prices = np.array([100.0, 101.0, 102.0, 103.0])
    ref = forward_reference_price(TS, prices, horizon_s=1)
    assert ref[0] == 101.0
    assert ref[1] == 102.0


def test_perturbing_prices_beyond_the_horizon_does_not_change_markout():
    prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
    ts = np.array([0, 1000, 2000, 3000, 10_000], dtype=np.int64)
    side = np.ones(5, dtype=int)
    good = signed_markout_bps(ts, prices, side, horizon_s=1)

    shocked = prices.copy()
    shocked[3:] *= 50.0  # everything beyond t+1s for trade 0/1
    after = signed_markout_bps(ts, shocked, side, horizon_s=1)

    assert good[0] == after[0]
    assert good[1] == after[1]


def test_bucket_boundaries_are_terciles():
    notional = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    idx, bounds = size_buckets(notional)
    assert bounds[0] == np.quantile(notional, 1 / 3)
    assert bounds[1] == np.quantile(notional, 2 / 3)
    assert list(idx) == [0, 0, 1, 1, 2, 2]


def test_markout_by_bucket_returns_none_for_empty_bucket():
    mo = np.array([1.0, np.nan, np.nan])
    idx = np.array([0, 1, 2])
    out = markout_by_bucket(mo, idx)
    assert out["small"] == 1.0
    assert out["medium"] is None
    assert out["large"] is None


def test_count_by_bucket_ignores_nan():
    mo = np.array([1.0, np.nan, 2.0])
    idx = np.array([0, 1, 1])
    assert count_by_bucket(mo, idx) == {"small": 1, "medium": 1, "large": 0}


def test_markout_spread_is_large_minus_small():
    mo = np.array([1.0, 1.2, 0.8, 3.0, 3.4, 2.6])
    idx = np.array([0, 0, 0, 2, 2, 2])
    out = markout_spread(mo, idx)
    assert out["large_minus_small_bps"] == 2.0
    assert out["se_bps"] is not None and out["se_bps"] > 0
    assert out["t_stat"] is not None and out["t_stat"] > 0
