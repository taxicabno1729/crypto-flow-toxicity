"""End-to-end checks against the committed results and data."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_committed_results_match_a_fresh_run(monkeypatch):
    monkeypatch.chdir(ROOT)
    before = json.loads((ROOT / "results.json").read_text())

    from src.run_analysis import main

    main()
    after = json.loads((ROOT / "results.json").read_text())

    assert after == before


def test_results_reference_real_trade_count(monkeypatch):
    monkeypatch.chdir(ROOT)
    import pandas as pd

    n = len(pd.read_csv(ROOT / "data" / "sol_agg_trades.csv"))
    res = json.loads((ROOT / "results.json").read_text())
    assert res["data"]["n_trades"] == n


def test_lee_ready_accuracy_is_reported_and_plausible(monkeypatch):
    monkeypatch.chdir(ROOT)
    res = json.loads((ROOT / "results.json").read_text())
    acc = res["lee_ready"]["tick_rule_accuracy_vs_exchange"]
    # tick rule should beat a coin flip on liquid crypto trade prints
    assert 0.5 <= acc <= 1.0


def test_markout_table_covers_all_horizons(monkeypatch):
    monkeypatch.chdir(ROOT)
    res = json.loads((ROOT / "results.json").read_text())
    for h in ("1", "5", "30", "300"):
        assert h in res["markout_bps"]
        assert "all" in res["markout_bps"][h]
        assert h in res["markout_counts"]


def test_fresh_run_is_self_consistent(monkeypatch):
    """Data counts and bucket bounds are internally consistent."""
    monkeypatch.chdir(ROOT)
    res = json.loads((ROOT / "results.json").read_text())
    counts = res["markout_counts"]["1"]
    assert sum(counts.values()) <= res["data"]["n_trades"]
    lo, hi = res["size_bucket_bounds_usd"]
    assert lo < hi


def test_load_orders_same_millisecond_trades_by_agg_trade_id(tmp_path):
    """Ties in timestamp_ms must be broken deterministically (pandas-version safe)."""
    from src.run_analysis import load

    import pandas as pd

    rows = [
        {"agg_trade_id": 3, "price": 11.0, "qty": 1.0, "timestamp_ms": 2000,
         "is_buyer_maker": True},
        {"agg_trade_id": 2, "price": 10.0, "qty": 1.0, "timestamp_ms": 1000,
         "is_buyer_maker": False},
        {"agg_trade_id": 1, "price": 10.0, "qty": 1.0, "timestamp_ms": 1000,
         "is_buyer_maker": False},
    ]
    path = tmp_path / "trades.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    out = load(path)
    assert list(out["agg_trade_id"]) == [1, 2, 3]
