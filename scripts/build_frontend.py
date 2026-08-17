r"""Regenerate ``docs/data.js`` from ``results/statarb_results.json``.

    python scripts/build_frontend.py

``docs/index.html`` is never hand-edited with numbers pasted in. Every number on
the page traces back through this file to ``scripts/make_results.py`` and from
there to ``src/``.

What gets shipped, and why that split
-------------------------------------
The page ships **inputs** wherever the answer is cheap, and answers only where
it is not.

*Live in the browser.* The pair backtest itself. It is a single pass over 3,900
days of arithmetic - under a millisecond - so the entry, exit, stop, cost and
execution-lag controls rerun the real engine rather than interpolating a stored
grid. That is the whole reason the daily paths (``beta``, ``z``, ``spread``, the
breakdown flags) are shipped instead of finished equity curves: those four are
the only things a threshold does *not* touch, so they are exactly the boundary
between what Python must compute and what JavaScript can. The multiple-testing
corrections, the OU fit and the first-passage band optimiser are ported too -
all three are tens of lines and all three are things the user should be able to
push until they break.

*Precomputed.* Everything that needs an Engle-Granger regression: the 528-pair
screen, the null experiment on random walks, the decay study's two half-sample
screens. An ADF with lag selection is a matrix solve per candidate lag, and the
null experiment alone is 13,200 of them. Those ship as results, labelled as
results.

Floats are rounded on the way out. The rounding is the only lossy step and it is
applied here, once, rather than scattered through ``make_results.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import AppConfig  # noqa: E402

SOURCE = ROOT / "results" / "statarb_results.json"

# Per-key precision overrides. Log prices carry the whole backtest, so they get
# more digits than anything else: at 6 dp a log price is exact to a millionth of
# a percent, which is four orders of magnitude below the 10 bp cost that decides
# every trade. z-scores are read off a chart and compared to thresholds quoted
# to one decimal; 4 dp is already more than the signal deserves.
PRECISION = {"logPrices": 6, "spread": 6, "beta": 5, "z": 4, "ret_net": 8,
             "ret_gross": 8, "cost": 8, "pval": 3, "grid_value": 8}

# Screen columns worth shipping. The full row has 30 fields, most of them
# intermediate diagnostics that no panel reads; sending them all would triple
# the screen payload for nothing.
SCREEN_COLS = [
    "eg_pvalue", "eg_pvalue_optimistic", "eg_stat", "eg_direction_gap",
    "joh_trace", "beta_eg", "beta_joh", "half_life", "hurst", "var_ratio",
    "spread_sd", "crossings_per_year",
]
SCREEN_FLAGS = ["joh_rejects95", "same_group", "tradeable", "pass_significance",
                "pass_half_life", "pass_beta", "pass_crossings"]


def round_floats(obj: Any, nd: int) -> Any:
    """Recursively round every float, honouring the per-key overrides above."""
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, list):
        return [round_floats(v, nd) for v in obj]
    if isinstance(obj, dict):
        return {k: round_floats(v, PRECISION.get(k, nd)) for k, v in obj.items()}
    return obj


def columnar(rows: List[Dict]) -> Dict[str, List]:
    """Turn 528 row objects into a dict of columns.

    Same information, roughly a third of the bytes, because each key name is
    written once instead of 528 times. The page's screen table and heatmap both
    index by row number anyway.
    """
    out: Dict[str, List] = {"a": [r["a"] for r in rows], "b": [r["b"] for r in rows]}
    for c in SCREEN_COLS:
        out[c] = [r.get(c) for r in rows]
    for c in SCREEN_FLAGS:
        # Bit strings: a boolean column is 528 characters instead of 528 * 5.
        out[c] = "".join("1" if r.get(c) else "0" for r in rows)
    return out


def main() -> int:
    cfg = AppConfig.load()
    if not SOURCE.exists():
        print(f"missing {SOURCE.relative_to(ROOT)} - run scripts/make_results.py first",
              file=sys.stderr)
        return 1

    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    nd = cfg.frontend.round_decimals
    meta = raw["meta"]
    bt, ou, mt, co = cfg.backtest, cfg.ou, cfg.multiple_testing, cfg.cointegration

    detail = raw["backtests"]["detail"]
    # The page has to render something interesting on first load. Ranking by
    # p-value would open on a pair whose causal z-score never reaches the entry
    # band, so the default is the pair that actually trades most at the config
    # defaults, with net Sharpe as the tie-break.
    default_pair = cfg.frontend.default_pair
    if default_pair not in detail:
        default_pair = max(detail,
                           key=lambda k: (detail[k]["summary"]["n_trades"],
                                          detail[k]["summary"]["sharpe_net"]))

    payload = {
        "meta": meta,
        "dates": raw["dates"],
        "logPrices": raw["logPrices"],
        "screen": columnar(raw["screen"]),
        "corrections": raw["corrections"],
        "null": raw["null"],
        "detail": detail,
        "summaries": raw["backtests"]["summaries"],
        "portfolio": raw["backtests"]["portfolio"],
        "decay": raw["decay"],
        "validation": raw["validation"],
        "headline": raw["headline"],
        # Every control's starting value, read from config.yaml rather than
        # retyped into the HTML, so the page and the library cannot drift.
        "defaults": {
            "pair": default_pair,
            "entryZ": bt.entry_z, "exitZ": bt.exit_z, "stopZ": bt.stop_z,
            "commissionBps": bt.commission_bps, "slippageBps": bt.slippage_bps,
            "borrowBps": bt.borrow_bps_annual,
            "grossLeverage": bt.gross_leverage,
            "executionLag": bt.execution_lag_days,
            "maxHoldingDays": bt.max_holding_days,
            "trainDays": bt.train_days,
            "breakdownTest": bt.breakdown_test,
            "tradingDays": cfg.universe.trading_days,
            "alpha": mt.alpha, "primary": mt.primary, "methods": list(mt.methods),
            "gridEntry": list(bt.grid_entry_z), "gridExit": list(bt.grid_exit_z),
            "bandGrid": [ou.band_grid_lo, ou.band_grid_hi, ou.band_grid_n],
            "dtDays": ou.dt_days,
            "halfLifeBounds": [co.min_half_life_days, co.max_half_life_days],
            "betaBounds": [co.min_abs_beta, co.max_abs_beta],
            "minCrossings": co.min_crossings_per_year,
            "rollWindow": bt.rolling_beta_days,
        },
    }

    payload = round_floats(payload, nd)
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    out = ROOT / cfg.frontend.data_file
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "// Generated by scripts/build_frontend.py from results/statarb_results.json.\n"
        "// Do not edit by hand: rerun scripts/make_results.py, then this script.\n"
        f"// Universe: {len(meta['tickers'])} tickers, {meta['n_pairs']} pairs,"
        f" {meta['start']} to {meta['end']} ({meta['n_days']} daily observations).\n"
        f"// Price data as of {meta['as_of']} (source: {meta['source']}).\n"
        f"// Floats rounded to {nd} decimals; see PRECISION in the builder.\n"
    )
    out.write_text(header + "window.STATARB = " + body + ";\n", encoding="utf-8")

    size = out.stat().st_size / 1e6
    print(f"wrote {out.relative_to(ROOT)}  ({size:.2f} MB)")
    print(f"  screen: {len(payload['screen']['a'])} pairs")
    print(f"  detail pairs with daily paths: {len(detail)} "
          f"(default {default_pair})")
    print(f"  null trials: {payload['null']['n_trials']}, "
          f"portfolio days: {len(payload['portfolio']['dates'])}")

    docs_bytes = sum(p.stat().st_size for p in (ROOT / "docs").rglob("*") if p.is_file())
    print(f"  docs/ total: {docs_bytes / 1e6:.2f} MB (budget 8 MB)")
    if docs_bytes > 8e6:
        print("  WARNING: docs/ is over the 8 MB budget", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
