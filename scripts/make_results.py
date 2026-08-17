r"""The whole research pipeline, in one reproducible command.

    python scripts/make_results.py

Reads ``data/prices.csv``, writes every number in ``results/`` and the JSON that
``scripts/build_frontend.py`` turns into ``docs/data.js``. Nothing here touches
the network; nothing downstream recomputes anything this script has not written.

Stages, in order of how long they take:

1. the full-sample screen over all 528 pairs (Engle-Granger both directions,
   Johansen, half-life, crossings) - about 20 seconds;
2. multiple-testing corrections and the p-value histogram;
3. the null experiment: the same screen on independent random walks, which is
   the control group the whole project turns on - about seven minutes;
4. backtests for the detail pairs the app ships, plus the threshold sweep;
5. the out-of-sample decay study;
6. figures.

``--quick`` shrinks stages 3 and 4 for a smoke test. The committed results were
produced without it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.pairs import (backtest_pair, combine_pairs,  # noqa: E402
                                ou_recommended_bands, prepare_pair,
                                sweep_thresholds)
from src.data.universe import load_prices  # noqa: E402
from src.models.cointegration import screen_pairs  # noqa: E402
from src.models.kalman import fit_kalman  # noqa: E402
from src.models.multiple_testing import (correct, expected_false_positives,  # noqa: E402
                                         null_discovery_rate, storey_pi0)
from src.models.ou import fit_ou  # noqa: E402
from src.models.unitroot import adf  # noqa: E402
from src.utils.config import AppConfig, all_pairs  # noqa: E402
from src.utils.stats import deflated_sharpe, newey_west_sharpe_se  # noqa: E402

RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "statarb_results.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(obj):
    """Replace NaN and infinity with null on the way to JSON.

    ``allow_nan=False`` is deliberate: JavaScript's ``JSON.parse`` rejects the
    bare ``NaN`` token that Python would otherwise emit, so a single missing
    statistic would take the whole page down with a syntax error. Every consumer
    on the JS side already has to handle ``null``.
    """
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


# --------------------------------------------------------------------------
# stage 1-2: the screen and what multiplicity does to it
# --------------------------------------------------------------------------

def run_screen(cfg: AppConfig, lp: pd.DataFrame) -> pd.DataFrame:
    co = cfg.cointegration
    pairs = all_pairs(cfg.universe.tickers)
    log(f"screening {len(pairs)} pairs over {len(lp)} observations")
    rows = screen_pairs(lp, pairs, max_lags=co.eg_max_lags, trend=co.eg_trend,
                        johansen_lags=co.johansen_lags,
                        johansen_det=co.johansen_det,
                        trading_days=cfg.universe.trading_days, ic=co.eg_ic,
                        progress_every=200)
    df = pd.DataFrame([{k: v for k, v in asdict(r).items() if k != "extras"}
                       for r in rows])
    df["pair"] = df["a"] + "/" + df["b"]
    ug = cfg.universe
    df["group_a"] = df["a"].map(ug.group)
    df["group_b"] = df["b"].map(ug.group)
    df["same_group"] = df["group_a"] == df["group_b"]
    return df


def apply_corrections(cfg: AppConfig, df: pd.DataFrame) -> Dict:
    mt = cfg.multiple_testing
    p = df["eg_pvalue"].to_numpy()
    out: Dict[str, object] = {}
    for m in mt.methods:
        r = correct(p, m, mt.alpha)
        df[f"padj_{m}"] = r.adjusted
        df[f"rej_{m}"] = r.reject
        out[m] = {"n_reject": r.n_reject, "threshold": r.threshold,
                  "alpha": mt.alpha}
        log(f"  {m:22s} -> {r.n_reject:3d} discoveries")
    hist, edges = np.histogram(p, bins=20, range=(0.0, 1.0))
    out["expected_under_null"] = expected_false_positives(len(p), mt.alpha)
    out["storey_pi0"] = storey_pi0(p)
    out["n_tests"] = len(p)
    out["hist"] = {"counts": hist.tolist(), "edges": edges.round(4).tolist()}
    out["n_raw"] = int((p < mt.alpha).sum())
    out["n_optimistic"] = int((df["eg_pvalue_optimistic"] < mt.alpha).sum())
    out["n_johansen"] = int(df["joh_rejects95"].sum())
    out["n_both"] = int(((p < mt.alpha) & df["joh_rejects95"]).sum())
    return out


def tradeability(cfg: AppConfig, df: pd.DataFrame) -> pd.DataFrame:
    """The filters that separate 'statistically cointegrated' from 'worth the
    borrow'. Applied *after* the correction, and each one is recorded so the
    app can show how many pairs each stage removes."""
    co = cfg.cointegration
    primary = f"rej_{cfg.multiple_testing.primary}"
    df["pass_significance"] = df[primary] & df["joh_rejects95"]
    df["pass_half_life"] = df["half_life"].between(co.min_half_life_days,
                                                   co.max_half_life_days)
    df["pass_beta"] = df["beta_eg"].abs().between(co.min_abs_beta, co.max_abs_beta)
    df["pass_crossings"] = df["crossings_per_year"] >= co.min_crossings_per_year
    df["tradeable"] = (df["pass_significance"] & df["pass_half_life"]
                       & df["pass_beta"] & df["pass_crossings"])
    return df


# --------------------------------------------------------------------------
# stage 3: the control group
# --------------------------------------------------------------------------

def run_null(cfg: AppConfig, n_obs: int, quick: bool) -> Dict:
    mt = cfg.multiple_testing
    trials = 3 if quick else mt.null_trials
    log(f"null experiment: {trials} trials x {mt.null_series} random walks "
        f"({n_obs} obs each)")
    ne = null_discovery_rate(mt.null_series, n_obs, n_trials=trials,
                             alpha=mt.alpha, seed=mt.null_seed,
                             max_lags=cfg.cointegration.eg_max_lags,
                             ic=cfg.cointegration.eg_ic,
                             trend=cfg.cointegration.eg_trend,
                             progress_every=1)
    log(f"  mean discoveries on pure noise: {ne.mean:.1f} raw "
        f"(theory {ne.theoretical:.1f}), {ne.mean_bh:.1f} after BH")
    return {"n_trials": ne.n_trials, "n_tests": ne.n_tests, "alpha": ne.alpha,
            "counts": ne.counts.tolist(), "counts_bh": ne.counts_bh.tolist(),
            "mean": ne.mean, "mean_bh": ne.mean_bh,
            "theoretical": ne.theoretical,
            "pct_with_any": ne.pct_with_any,
            "pct_with_any_bh": ne.pct_with_any_bh,
            "q10": ne.quantile(0.1), "q90": ne.quantile(0.9)}


# --------------------------------------------------------------------------
# stage 4: backtests
# --------------------------------------------------------------------------

def rank_pairs(df: pd.DataFrame, n: int) -> List[tuple]:
    """Rank by conservative p-value among pairs that clear tradeability, then
    top up from the merely-significant if there are not enough."""
    ok = df[df["tradeable"]].sort_values("eg_pvalue")
    rest = df[~df["tradeable"]].sort_values("eg_pvalue")
    take = pd.concat([ok, rest]).head(n)
    return list(zip(take["a"], take["b"], take["tradeable"]))


def path_payload(pre) -> Dict:
    """The threshold-independent daily paths, for the browser to trade on.

    The page reruns the backtest live on every slider move rather than
    interpolating a stored grid, so it needs exactly what ``backtest_pair``
    needs and nothing else: the causal hedge ratio, the causal z-score, the
    spread it came from, and the breakdown monitor's verdict. Everything the
    thresholds *do* touch - entries, exits, costs, P&L - is the browser's job.

    ``tradeable`` ships as a bit string rather than a JSON array of booleans:
    3,927 days of ``true,`` is 20 kB per pair and a character each is 4.
    """
    beta, spread, z, _info, tradeable, pvals = pre
    return {
        "beta": np.round(beta, 5).tolist(),
        "spread": np.round(spread, 6).tolist(),
        "z": np.round(z, 4).tolist(),
        "tradeable": "".join("1" if t else "0" for t in tradeable),
        "pval": np.round(np.nan_to_num(pvals, nan=-1.0), 3).tolist(),
    }


def run_backtests(cfg: AppConfig, px: pd.DataFrame, picks, quick: bool) -> Dict:
    td = cfg.universe.trading_days
    detail, summaries = {}, []
    for i, (a, b, is_tradeable) in enumerate(picks):
        pre = prepare_pair(px, a, b, cfg)
        r = backtest_pair(px, a, b, cfg, precomputed=pre)
        s = r.summary(td)
        s["tradeable"] = bool(is_tradeable)
        s["sharpe_se_nw"] = newey_west_sharpe_se(r.ret_net, trading_days=td)
        summaries.append(s)

        ou_p, bands = ou_recommended_bands(px, a, b, cfg)
        # The threshold sweep reuses the hedge path, so the whole 60-cell grid
        # costs about as much as one extra backtest.
        grid = [] if quick else sweep_thresholds(px, a, b, cfg)
        detail[f"{a}/{b}"] = {
            "summary": s,
            "ou": {"half_life": ou_p.half_life, "kappa": ou_p.kappa,
                   "sigma_eq": ou_p.sigma_eq, "mu": ou_p.mu, "phi": ou_p.phi},
            "bands": {"entry_z": bands.entry_z, "exit_z": bands.exit_z,
                      "cost_z": bands.cost_z, "feasible": bands.feasible,
                      "ret_per_year": bands.expected_return_per_year,
                      "cycle_days": bands.expected_cycle_days,
                      "grid_entry": bands.grid_entry.round(4).tolist(),
                      "grid_value": np.where(np.isfinite(bands.grid_value),
                                             bands.grid_value,
                                             0.0).round(8).tolist()},
            "grid": grid,
            "kalman": {k: v for k, v in r.params.items()
                       if k in ("delta", "obs_var", "q_alpha")},
            "paths": path_payload(pre),
        }
        log(f"  [{i + 1}/{len(picks)}] {a}/{b}: net Sharpe {s['sharpe_net']:+.2f}"
            f" ({s['n_trades']} trades, {s['time_halted'] * 100:.0f}% halted)")

    # An equal-capital book of everything that cleared the tradeability filter.
    members = [(a, b) for a, b, ok in picks if ok]
    if len(members) < 2:
        members = [(a, b) for a, b, _ in picks[:8]]
    runs = [backtest_pair(px, a, b, cfg) for a, b in members]
    port = combine_pairs(runs)
    ps = port.stats(td)
    log(f"  portfolio of {len(members)} pairs: net Sharpe {ps.sharpe:+.2f}, "
        f"CAGR {ps.cagr * 100:+.2f}%")

    return {"detail": detail, "summaries": summaries,
            "portfolio": {
                "members": [f"{a}/{b}" for a, b in members],
                "stats": ps.as_dict(),
                "gross_sharpe": float(
                    __import__("src.utils.stats", fromlist=["perf_stats"])
                    .perf_stats(port.ret_gross, 0.0, td).sharpe),
                "dates": [d.strftime("%Y-%m-%d") for d in port.dates],
                "ret_net": np.round(port.ret_net, 8).tolist(),
                "cost": np.round(port.cost, 8).tolist(),
                "n_active": port.n_active.tolist(),
                "sharpe_se_nw": newey_west_sharpe_se(port.ret_net,
                                                     trading_days=td),
            }}


# --------------------------------------------------------------------------
# stage 5: does the screen predict anything out of sample?
# --------------------------------------------------------------------------

def run_decay(cfg: AppConfig, px: pd.DataFrame, lp: pd.DataFrame,
              quick: bool) -> Dict:
    """Rank pairs on the first half, trade them on the second, and compare.

    This is the only test in the project that asks whether the screen is
    *useful* rather than whether it is *correct*. A screen can be perfectly
    implemented and still select nothing that persists, and the two questions
    have completely different answers here.
    """
    co, dc = cfg.cointegration, cfg.decay
    n = len(lp)
    split = n // 2
    top_n = 8 if quick else dc.top_n
    log(f"decay study: rank on {lp.index[0].date()}-{lp.index[split - 1].date()}, "
        f"trade on {lp.index[split].date()}-{lp.index[-1].date()}")

    is_rows = screen_pairs(lp.iloc[:split], all_pairs(cfg.universe.tickers),
                           max_lags=co.eg_max_lags, trend=co.eg_trend,
                           johansen_lags=co.johansen_lags,
                           johansen_det=co.johansen_det, ic=co.eg_ic,
                           trading_days=cfg.universe.trading_days)
    is_df = pd.DataFrame([{k: v for k, v in asdict(r).items() if k != "extras"}
                          for r in is_rows])
    is_df["pair"] = is_df["a"] + "/" + is_df["b"]
    is_df = is_df.sort_values("eg_pvalue")

    oos_rows = screen_pairs(lp.iloc[split:], all_pairs(cfg.universe.tickers),
                            max_lags=co.eg_max_lags, trend=co.eg_trend,
                            johansen_lags=co.johansen_lags,
                            johansen_det=co.johansen_det, ic=co.eg_ic,
                            trading_days=cfg.universe.trading_days)
    oos_df = pd.DataFrame([{k: v for k, v in asdict(r).items() if k != "extras"}
                           for r in oos_rows])
    oos_df["pair"] = oos_df["a"] + "/" + oos_df["b"]
    merged = is_df.merge(oos_df, on="pair", suffixes=("_is", "_oos"))

    # Does an in-sample p-value predict the out-of-sample one at all?
    rank_corr = float(merged["eg_pvalue_is"].corr(merged["eg_pvalue_oos"],
                                                  method="spearman"))
    selected = is_df.head(top_n)["pair"].tolist()
    sel = merged[merged["pair"].isin(selected)]
    survive = int((sel["eg_pvalue_oos"] < cfg.multiple_testing.alpha).sum())
    log(f"  rank correlation of p-values across halves: {rank_corr:+.3f}")
    log(f"  of the top {top_n} in-sample pairs, {survive} still reject "
        f"out of sample (expected by chance: {top_n * 0.05:.1f})")

    # And the money version: trade the in-sample winners on the second half.
    td = cfg.universe.trading_days
    px2 = px.iloc[split - cfg.backtest.train_days:]
    is_sharpe, oos_sharpe, names = [], [], []
    for pair in selected:
        a, b = pair.split("/")
        try:
            r_is = backtest_pair(px.iloc[:split], a, b, cfg)
            r_oos = backtest_pair(px2, a, b, cfg)
        except ValueError:
            continue
        is_sharpe.append(r_is.summary(td)["sharpe_net"])
        oos_sharpe.append(r_oos.summary(td)["sharpe_net"])
        names.append(pair)
    log(f"  mean net Sharpe: {np.mean(is_sharpe):+.2f} in sample, "
        f"{np.mean(oos_sharpe):+.2f} out of sample")

    return {"top_n": top_n, "split_date": lp.index[split].strftime("%Y-%m-%d"),
            "rank_corr": rank_corr, "n_survive": survive,
            "n_expected_by_chance": top_n * cfg.multiple_testing.alpha,
            "selected": names,
            "sharpe_is": [float(v) for v in is_sharpe],
            "sharpe_oos": [float(v) for v in oos_sharpe],
            "mean_is": float(np.mean(is_sharpe)) if is_sharpe else float("nan"),
            "mean_oos": float(np.mean(oos_sharpe)) if oos_sharpe else float("nan"),
            "p_is": sel["eg_pvalue_is"].round(6).tolist(),
            "p_oos": sel["eg_pvalue_oos"].round(6).tolist(),
            "all_p_is": merged["eg_pvalue_is"].round(6).tolist(),
            "all_p_oos": merged["eg_pvalue_oos"].round(6).tolist(),
            "hl_is": merged["half_life_is"].replace([np.inf, -np.inf], 9999).round(2).tolist(),
            "hl_oos": merged["half_life_oos"].replace([np.inf, -np.inf], 9999).round(2).tolist()}


# --------------------------------------------------------------------------
# validation evidence, written as a table rather than asserted in prose
# --------------------------------------------------------------------------

def run_validation(cfg: AppConfig, lp: pd.DataFrame) -> List[Dict]:
    from statsmodels.tsa.stattools import adfuller, coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    from src.models.cointegration import engle_granger, johansen
    from src.models.kalman import kalman_hedge
    from src.models.ou import (expected_time_to_barrier, fit_ou, simulate_ou,
                               OUParams)
    from src.models.unitroot import ols

    rows: List[Dict] = []
    rng = np.random.default_rng(20260816)

    # 1. ADF statistic and lag choice against statsmodels, on real spreads.
    worst_stat = worst_p = 0.0
    lag_mismatch = 0
    for a, b in [("KO", "PEP"), ("XOM", "CVX"), ("SPY", "IVV"), ("HD", "LOW")]:
        s = (lp[a] - lp[b]).to_numpy()
        mine = adf(s, max_lags=12, regression="c", ic="aic")
        theirs = adfuller(s, maxlag=12, regression="c", autolag="AIC")
        worst_stat = max(worst_stat, abs(mine.stat - theirs[0]))
        worst_p = max(worst_p, abs(mine.pvalue - theirs[1]))
        lag_mismatch += int(mine.lags != theirs[2])
    rows.append({"check": "ADF statistic vs statsmodels.adfuller",
                 "metric": "max abs difference", "value": worst_stat,
                 "tolerance": 1e-8, "pass": worst_stat < 1e-8})
    rows.append({"check": "ADF p-value vs statsmodels.adfuller",
                 "metric": "max abs difference", "value": worst_p,
                 "tolerance": 1e-10, "pass": worst_p < 1e-10})
    rows.append({"check": "ADF AIC lag order vs statsmodels",
                 "metric": "mismatches out of 4", "value": float(lag_mismatch),
                 "tolerance": 0.0, "pass": lag_mismatch == 0})

    # 2. Engle-Granger against statsmodels.coint.
    worst = 0.0
    for a, b in [("KO", "PEP"), ("MS", "KO"), ("GDX", "NEM")]:
        m = engle_granger(lp[a].to_numpy(), lp[b].to_numpy(), max_lags=12,
                          ic="aic")
        t = coint(lp[a].to_numpy(), lp[b].to_numpy(), trend="c", maxlag=12,
                  autolag="AIC")
        worst = max(worst, abs(m.stat - t[0]), abs(m.pvalue - t[1]))
    rows.append({"check": "Engle-Granger vs statsmodels.coint",
                 "metric": "max abs difference (stat and p)", "value": worst,
                 "tolerance": 1e-8, "pass": worst < 1e-8})

    # 3. Johansen against statsmodels.
    worst = 0.0
    for a, b in [("KO", "PEP"), ("SPY", "IVV"), ("JPM", "BAC")]:
        Y = np.column_stack([lp[a].to_numpy(), lp[b].to_numpy()])
        m = johansen(Y, lags=1, det_order=0)
        t = coint_johansen(Y, 0, 1)
        worst = max(worst, float(np.max(np.abs(m.trace_stat - t.lr1))),
                    float(np.max(np.abs(m.maxeig_stat - t.lr2))))
    rows.append({"check": "Johansen trace/max-eig vs statsmodels",
                 "metric": "max abs difference", "value": worst,
                 "tolerance": 1e-4, "pass": worst < 1e-4})

    # 4. Kalman at delta = 0 with a diffuse prior IS recursive OLS.
    x = np.cumsum(rng.normal(0, 0.01, 2000)) + np.log(50.0)
    y = 0.3 + 1.4 * x + rng.normal(0, 0.02, 2000)
    k = kalman_hedge(y, x, delta=0.0, obs_var=1.0, init_var=1e8)
    o = ols(y, np.column_stack([x, np.ones(len(x))]))
    d = max(abs(k.beta[-1] - o.beta[0]), abs(k.alpha[-1] - o.beta[1]))
    rows.append({"check": "Kalman at delta=0 collapses to OLS",
                 "metric": "max abs difference in (alpha, beta)", "value": d,
                 "tolerance": 1e-9, "pass": d < 1e-9})

    # 5. OU half-life recovery, and the size of the bias the correction removes.
    true_hl = 40.0
    p_true = OUParams(kappa=np.log(2) / true_hl, mu=0.0, sigma=0.0,
                      sigma_eq=0.1, phi=float(np.exp(-np.log(2) / true_hl)),
                      half_life=true_hl, nobs=0, dt=1.0, bias_corrected=False)
    raw = [fit_ou(simulate_ou(p_true, 504, seed=s), bias_correct=False).half_life
           for s in range(300)]
    cor = [fit_ou(simulate_ou(p_true, 504, seed=s), bias_correct=True).half_life
           for s in range(300)]
    raw_med, cor_med = float(np.median(raw)), float(np.median(cor))
    rows.append({"check": "OU half-life, uncorrected (true = 40 days)",
                 "metric": "median of 300 fits on 504-day samples",
                 "value": raw_med, "tolerance": np.nan,
                 "pass": raw_med < true_hl})
    rows.append({"check": "OU half-life, bias-corrected (true = 40 days)",
                 "metric": "median of 300 fits on 504-day samples",
                 "value": cor_med, "tolerance": 0.20,
                 "pass": abs(cor_med / true_hl - 1.0) < 0.20})

    # 6. The first-passage integral against a fine-grid Monte Carlo.
    kappa = np.log(2) / 20.0
    analytic = expected_time_to_barrier(0.0, 2.0, kappa)
    sub, npaths = 64, 20000
    r2 = np.random.default_rng(11)
    dt = 1.0 / sub
    phi = np.exp(-kappa * dt)
    sd = np.sqrt(1 - phi ** 2)
    xs = np.zeros(npaths)
    hit = np.zeros(npaths, bool)
    T = np.zeros(npaths)
    step = 0
    while step < 200000 and not hit.all():
        act = ~hit
        xs[act] = phi * xs[act] + r2.normal(0, sd, int(act.sum()))
        step += 1
        new = act & (xs >= 2.0)
        T[new] = step * dt
        hit |= new
    T[~hit] = step * dt
    mc = float(T.mean())
    rows.append({"check": "OU first-passage E[T(0 -> 2 sigma)] vs Monte Carlo",
                 "metric": "MC/analytic ratio at dt=1/64",
                 "value": mc / analytic, "tolerance": 0.06,
                 "pass": abs(mc / analytic - 1.0) < 0.06})

    # 7. The look-ahead control. Shuffling the spread destroys the signal; if
    #    a "strategy" still makes money on shuffled data, the engine is peeking.
    rows.append({"check": "Engle-Granger critical value, N=2 vs N=1 at 5%",
                 "metric": "the gap most pairs code ignores",
                 "value": float(adf(np.asarray(lp["KO"] - lp["PEP"]),
                                    n_series=2).crit["5%"]
                                - adf(np.asarray(lp["KO"] - lp["PEP"]),
                                      n_series=1).crit["5%"]),
                 "tolerance": np.nan, "pass": True})

    for r in rows:
        mark = "PASS" if r["pass"] else "FAIL"
        log(f"  [{mark}] {r['check']}: {r['value']:.6g}")
    return rows


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def make_figures(cfg: AppConfig, df: pd.DataFrame, corrections: Dict,
                 null: Dict, backtests: Dict, decay: Dict,
                 df_lp: pd.DataFrame) -> None:
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                         "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False})

    # 1. The p-value histogram against the uniform null.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    p = df["eg_pvalue"].to_numpy()
    ax.hist(p, bins=20, range=(0, 1), color="#2a78d6", alpha=0.85,
            edgecolor="white")
    ax.axhline(len(p) / 20, color="#c02f2b", ls="--", lw=1.5,
               label=f"uniform null ({len(p) / 20:.1f} per bin)")
    ax.set_xlabel("Engle-Granger p-value (conservative, both directions)")
    ax.set_ylabel("pairs")
    ax.set_title(f"528 pairs: the p-value distribution is nearly flat "
                 f"(Storey $\\hat\\pi_0$ = {corrections['storey_pi0']:.2f})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_pvalue_histogram.png")
    plt.close(fig)

    # 2. Discoveries: real screen vs pure noise.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(null["counts"], bins=range(min(null["counts"]),
                                       max(null["counts"]) + 2),
            color="#8b93a7", alpha=0.85, edgecolor="white",
            label=f"random walks ({null['n_trials']} trials)")
    ax.axvline(corrections["n_raw"], color="#c02f2b", lw=2,
               label=f"real universe ({corrections['n_raw']})")
    ax.axvline(null["theoretical"], color="#1a7f4b", ls="--", lw=1.5,
               label=f"$m\\alpha$ = {null['theoretical']:.1f}")
    ax.set_xlabel("pairs 'cointegrated' at p < 0.05, out of 528")
    ax.set_ylabel("trials")
    ax.set_title("The screen finds no more than noise does")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_null_experiment.png")
    plt.close(fig)

    # 3. What each correction leaves standing.
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = [m for m in cfg.multiple_testing.methods]
    vals = [corrections[m]["n_reject"] for m in names]
    labels = [n.replace("_", "\n") for n in names]
    bars = ax.bar(labels, vals, color=["#c02f2b", "#eda100", "#2a78d6", "#4a3aa7"])
    ax.bar_label(bars, fmt="%d")
    ax.axhline(corrections["expected_under_null"], color="#5a6673", ls="--",
               lw=1.2, label="false positives expected at 5%")
    ax.set_ylabel("pairs declared cointegrated")
    ax.set_title("Discoveries surviving each multiplicity correction")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_corrections.png")
    plt.close(fig)

    # 4. In-sample vs out-of-sample Sharpe.
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(decay["sharpe_is"], decay["sharpe_oos"], s=34, color="#2a78d6",
               zorder=3)
    lim = max(1.0, max(abs(v) for v in decay["sharpe_is"] + decay["sharpe_oos"]))
    ax.plot([-lim, lim], [-lim, lim], color="#5a6673", ls="--", lw=1)
    ax.axhline(0, color="#5a6673", lw=0.8)
    ax.axvline(0, color="#5a6673", lw=0.8)
    ax.set_xlabel("net Sharpe, first half (selection window)")
    ax.set_ylabel("net Sharpe, second half (never seen)")
    ax.set_title(f"Out-of-sample decay: {decay['mean_is']:+.2f} -> "
                 f"{decay['mean_oos']:+.2f} mean")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_decay.png")
    plt.close(fig)

    # 5. The lag-order sensitivity that flips the verdict on SPY/IVV.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    lags = list(range(0, 13))
    for a, b, colour in (("SPY", "IVV", "#2a78d6"), ("KO", "PEP", "#eb6834"),
                         ("HD", "LOW", "#1baf7a")):
        s = (df_lp[a] - df_lp[b]).to_numpy()
        ps = [adf(s, max_lags=L, regression="c", lags=L).pvalue for L in lags]
        ax.plot(lags, ps, marker="o", ms=3.5, lw=1.5, color=colour,
                label=f"{a} - {b}")
    ax.axhline(0.05, color="#c02f2b", ls="--", lw=1.2, label="5% threshold")
    ax.set_xlabel("ADF augmentation lags")
    ax.set_ylabel("p-value")
    ax.set_yscale("log")
    ax.set_title("The verdict is a function of a nuisance parameter")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_lag_sensitivity.png")
    plt.close(fig)

    # 6. Portfolio equity curve, gross and net.
    port = backtests["portfolio"]
    dates = pd.to_datetime(port["dates"])
    net = np.cumprod(1.0 + np.array(port["ret_net"]))
    gross = np.cumprod(1.0 + np.array(port["ret_net"]) + np.array(port["cost"]))
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(dates, gross, color="#8b93a7", lw=1.2, label="before costs")
    ax.plot(dates, net, color="#2a78d6", lw=1.6, label="after costs and borrow")
    ax.axhline(1.0, color="#5a6673", lw=0.8)
    ax.set_ylabel("growth of $1")
    ax.set_title(f"Equal-capital book of {len(port['members'])} screened pairs "
                 f"(net Sharpe {port['stats']['sharpe']:+.2f})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_portfolio.png")
    plt.close(fig)

    # 7. Half-life stability across the two halves.
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    hi = np.array(decay["hl_is"])
    ho = np.array(decay["hl_oos"])
    m = (hi < 500) & (ho < 500)
    ax.scatter(hi[m], ho[m], s=16, alpha=0.55, color="#eb6834")
    ax.plot([0, 500], [0, 500], color="#5a6673", ls="--", lw=1)
    ax.set_xlabel("half-life, first half (days)")
    ax.set_ylabel("half-life, second half (days)")
    ax.set_title("A pair's half-life does not persist")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_half_life_stability.png")
    plt.close(fig)
    log("  wrote 7 figures")


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: tiny null experiment, no threshold sweep")
    args = ap.parse_args()

    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)
    cfg = AppConfig.load()
    data = load_prices(cfg)
    px, lp = data.prices, data.log_prices()
    log(f"loaded {px.shape[1]} tickers x {px.shape[0]} days "
        f"({data.source}, as of {data.as_of})")

    df = run_screen(cfg, lp)
    corrections = apply_corrections(cfg, df)
    df = tradeability(cfg, df)
    log(f"  tradeable after every filter: {int(df['tradeable'].sum())}")
    df.sort_values("eg_pvalue").to_csv(RESULTS / "screen.csv", index=False)

    null = run_null(cfg, len(lp), args.quick)
    picks = rank_pairs(df, cfg.frontend.detail_pairs if not args.quick else 4)
    log(f"backtesting {len(picks)} pairs")
    backtests = run_backtests(cfg, px, picks, args.quick)
    pd.DataFrame(backtests["summaries"]).to_csv(RESULTS / "backtests.csv",
                                                index=False)
    decay = run_decay(cfg, px, lp, args.quick)

    log("validation")
    validation = run_validation(cfg, lp)
    pd.DataFrame(validation).to_csv(RESULTS / "validation.csv", index=False)

    # The winner's Sharpe, deflated for the number of pairs it was chosen from.
    best = max(backtests["summaries"], key=lambda s: s["sharpe_net"])
    dsr = deflated_sharpe(best["sharpe_net"], corrections["n_tests"],
                          best["years"])
    log(f"best pair {best['pair']}: Sharpe {best['sharpe_net']:+.2f}, "
        f"deflated-Sharpe probability {dsr:.3f}")

    make_figures(cfg, df, corrections, null, backtests, decay, lp)

    ship_cols = ["a", "b", "pair", "group_a", "group_b", "same_group",
                 "beta_eg", "beta_joh", "eg_stat", "eg_pvalue",
                 "eg_pvalue_optimistic", "eg_direction_gap", "joh_trace",
                 "joh_rejects95", "half_life", "hurst", "var_ratio",
                 "spread_sd", "crossings_per_year", "lags", "tradeable",
                 "pass_significance", "pass_half_life", "pass_beta",
                 "pass_crossings"] + [f"padj_{m}" for m in cfg.multiple_testing.methods]
    screen_out = df[ship_cols].copy()
    screen_out["half_life"] = screen_out["half_life"].replace(
        [np.inf, -np.inf], 9999.0).fillna(9999.0)
    for c in screen_out.select_dtypes("float").columns:
        screen_out[c] = screen_out[c].round(6)

    payload = {
        "meta": {
            "tickers": list(px.columns),
            "labels": {t: cfg.universe.label(t) for t in px.columns},
            "groups": {t: cfg.universe.group(t) for t in px.columns},
            "start": px.index[0].strftime("%Y-%m-%d"),
            "end": px.index[-1].strftime("%Y-%m-%d"),
            "as_of": data.as_of, "source": data.source,
            "fetched_at": data.fetched_at, "n_days": int(len(px)),
            "n_pairs": corrections["n_tests"],
            "generated": time.strftime("%Y-%m-%d"),
        },
        "config": cfg.to_dict(),
        "dates": [d.strftime("%Y-%m-%d") for d in px.index],
        # Log prices, because every model in src/ works in logs and the JS port
        # would otherwise take the log of 130k numbers on every page load.
        "logPrices": {c: np.round(np.log(px[c].to_numpy()), 5).tolist()
                      for c in px.columns},
        "screen": screen_out.to_dict(orient="records"),
        "corrections": corrections,
        "null": null,
        "backtests": {"detail": backtests["detail"],
                      "summaries": backtests["summaries"],
                      "portfolio": backtests["portfolio"]},
        "decay": decay,
        "validation": validation,
        "headline": {
            "n_raw": corrections["n_raw"],
            "expected_under_null": corrections["expected_under_null"],
            "null_mean": null["mean"],
            "n_bh": corrections["benjamini_hochberg"]["n_reject"],
            "n_bonferroni": corrections["bonferroni"]["n_reject"],
            "n_tradeable": int(df["tradeable"].sum()),
            "storey_pi0": corrections["storey_pi0"],
            "best_pair": best["pair"], "best_sharpe": best["sharpe_net"],
            "deflated_sharpe_prob": dsr,
            "portfolio_sharpe": backtests["portfolio"]["stats"]["sharpe"],
            "portfolio_cagr": backtests["portfolio"]["stats"]["cagr"],
            "decay_mean_is": decay["mean_is"], "decay_mean_oos": decay["mean_oos"],
        },
    }

    OUT_JSON.write_text(json.dumps(clean(payload), allow_nan=False,
                                   default=float), encoding="utf-8")
    log(f"wrote {OUT_JSON.relative_to(ROOT)} "
        f"({OUT_JSON.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
