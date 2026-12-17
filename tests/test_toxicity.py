"""Flow toxicity: imbalance bounds, VPIN bounds, notional share."""
import numpy as np
import pandas as pd

from src.toxicity import (
    flow_imbalance,
    large_trade_notional_share,
    summarise_flow,
    vpin_series,
)


def test_flow_imbalance_bounds():
    side = np.array([1, 1, -1])
    notional = np.array([10.0, 10.0, 10.0])
    assert flow_imbalance(side, notional) == 1 / 3
    assert flow_imbalance(np.array([1, 1]), np.array([1.0, 1.0])) == 1.0
    assert flow_imbalance(np.array([-1, -1]), np.array([1.0, 1.0])) == -1.0


def test_flow_imbalance_zero_when_balanced():
    assert flow_imbalance(np.array([1, -1]), np.array([5.0, 5.0])) == 0.0


def test_vpin_is_one_when_all_trades_same_side():
    side = np.array([1] * 20)
    qty = np.ones(20)
    vpin, series = vpin_series(side, qty, n_buckets=5)
    assert vpin == 1.0
    assert np.allclose(series, 1.0)


def test_vpin_is_zero_when_buckets_are_balanced():
    side = np.array([1, -1] * 5)   # alternating, qty 1 each
    qty = np.ones(10)
    vpin, series = vpin_series(side, qty, n_buckets=5)
    assert vpin == 0.0
    assert np.allclose(series, 0.0)


def test_vpin_bounded_zero_to_one():
    rng = np.random.default_rng(0)
    side = rng.choice([-1, 1], size=200)
    qty = rng.uniform(0.1, 5.0, size=200)
    vpin, series = vpin_series(side, qty, n_buckets=20)
    assert 0.0 <= vpin <= 1.0
    assert np.all(series >= 0.0) and np.all(series <= 1.0)


def test_large_trade_notional_share():
    notional = np.array([1.0, 1.0, 1.0, 7.0])
    # top third by value = the 7.0 trade -> 70% of notional
    assert abs(large_trade_notional_share(notional, quantile=2 / 3) - 0.7) < 1e-9


def test_summarise_flow_returns_expected_keys():
    df = pd.DataFrame(
        {
            "side": [1, -1, 1, -1, 1],
            "notional": [10.0, 20.0, 30.0, 40.0, 50.0],
            "qty": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    out = summarise_flow(df, n_buckets=2)
    assert set(out) >= {
        "trade_flow_imbalance",
        "vpin",
        "vpin_buckets",
        "large_trade_notional_share",
    }
    assert -1.0 <= out["trade_flow_imbalance"] <= 1.0
    assert 0.0 <= out["vpin"] <= 1.0
