# crypto-flow-toxicity

Signed markouts, trade-flow imbalance and VPIN on a snapshot of **real** SOLUSDT trade prints — with the Lee-Ready tick rule measured against the exchange's own aggressor flag.

Turned a public `aggTrades` snapshot into the flow-toxicity metrics a quant desk looks at: *are the big trades informed?*

## Data

`data/sol_agg_trades.csv` — 1,000 real Binance `aggTrades` for SOLUSDT (2026-12-17 15:28 UTC, 471 s span, 48.5% buyer-maker), fetched by `scripts/fetch_trades.py`. Committed so CI runs offline.

## Method

| Step | What it does |
|---|---|
| **Side** | Exchange aggressor from `is_buyer_maker` (buyer-as-maker ⇒ seller crossed the spread). |
| **Lee-Ready** | Tick rule on trade prices only: up-tick ⇒ buy, down-tick ⇒ sell, zero-tick ⇒ carry previous sign. It is *causal* (past prices only) and measured against the exchange side, so we can see how good the tick rule is on crypto prints. |
| **Markout** | `side × (p_ref(t+h) − p) / p × 10_000` bps, with `p_ref` the last trade price at or before `t+h`. Horizons 1s / 5s / 30s / 300s. A trade only gets a markout if the sample actually extends to `t+h` — otherwise it is `NaN`, not a shorter-horizon fallback. |
| **Size buckets** | Terciles of trade notional (count-balanced). |
| **Flow** | `trade_flow_imbalance = Σ(side × notional) / Σnotional` (an OFI proxy — true OFI needs L1 quotes). |
| **VPIN** | Equal-volume buckets; `mean(|buy − sell| / total)` across 50 buckets. Trades are assigned whole to the bucket their cumulative volume lands in (not split). |
| **A/B proxy** | Large-trade notional share = share of notional from trades above the top tercile. True A/B classification needs venue-level internalisation data; trade prints only proxy it. |

## Results (from `results.json`)

**Data:** 1,000 trades · 471.3 s · median notional $88.02 · buckets `≤ $30.87` / `≤ $265.49` / `> $265.49`.

**Lee-Ready tick-rule accuracy vs exchange side: 82.9%** (1,000 trades).

Mean **signed markout** (bps) by size bucket, with sample counts:

| Horizon | small | medium | large | all |
|---|---|---|---|---|
| 1s | +0.44 (280) | −0.19 (274) | +0.67 (292) | +0.32 |
| 5s | −0.09 (329) | −0.12 (326) | **+1.58** (328) | +0.46 |
| 30s | −1.53 (219) | +0.46 (261) | +0.58 (205) | −0.14 |
| 300s | −5.11 (64) | −2.60 (101) | −1.98 (60) | −3.15 |

**Large-minus-small spread:**

| Horizon | spread (bps) | SE | t |
|---|---|---|---|
| 1s | +0.23 | 0.26 | +0.90 |
| 5s | **+1.67** | 0.57 | **+2.92** |
| 30s | **+2.11** | 0.77 | **+2.75** |
| 300s | +3.13 | 2.30 | +1.36 |

**Flow:** trade-flow imbalance **−0.12**, VPIN **0.598** (0.51–0.60 across 10–100 buckets), large-trade notional share **96.1%** (bottom tercile 0.45%).

**Read:** at 5s and 30s, large trades have significantly higher signed markouts than small trades (t ≈ 2.8–2.9) — the direction is right for large flow being more informed. At 1s the gap is noise; at 300s the sample is thin (n ≈ 60–100 per bucket) and the spread is not significant. The 300s numbers are all negative, i.e. the window's drift swamps any size effect by then.

## Assumptions & limitations

- **One symbol, one 8-minute snapshot.** No claim of generalisation; this is a method demonstration.
- **No quotes.** `p_ref` is a trade price, not a true mid; markouts are therefore noisier than a L1-based study.
- **Overlapping markouts.** Windows overlap heavily, so the naive i.i.d. t-stat is indicative, not exact.
- **Size terciles by count**, not notional — the top tercile holds 96% of notional because trade sizes are heavy-tailed.
- **VPIN from trade prints only**, with whole-trade bucket assignment; its level is sensitive to bucket count (quoted range above).
- **Lee-Ready accuracy is 82.9%**, so the tick rule is a usable but imperfect substitute where the aggressor flag is absent.
- **Deterministic ordering:** trades are sorted by `(timestamp_ms, agg_trade_id)`. Same-millisecond ties are common, and an unstable sort shifted tick-rule accuracy by 1.2 points between pandas versions — fixed and covered by a test.

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/fetch_trades.py            # optional: refresh snapshot (network)
python3 -m src.run_analysis                # writes results.json
python3 -m pytest -q                       # 30 tests
```

## Tests (`pytest -q` → 30 passed)

- markout sign convention (buy/up ⇒ +, sell/down ⇒ +, buy/down ⇒ −), bps scale, horizon → `NaN` beyond sample end, perturbation beyond `t+h` does not change the markout;
- Lee-Ready tick-rule signs, zero-tick carry, no-lookahead under future perturbation, accuracy;
- tercile bucket boundaries, empty-bucket handling, large-minus-small spread;
- flow-imbalance and VPIN bounds, VPIN = 1 for one-sided flow, 0 for balanced buckets;
- `results.json` reproduces exactly from a fresh run.

## Layout

```
data/sol_agg_trades.csv    real Binance aggTrades snapshot (committed)
scripts/fetch_trades.py    Binance aggTrades fetcher
src/lee_ready.py           tick rule + accuracy vs exchange side
src/markout.py             forward reference, signed markouts, buckets, spread
src/toxicity.py            flow imbalance, VPIN, A/B proxy share
src/run_analysis.py        main entry -> results.json
tests/                     30 tests
results.json               committed metrics (directional, counts, spread, flow)
```
