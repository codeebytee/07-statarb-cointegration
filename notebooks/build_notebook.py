"""Generate ``statarb_story.ipynb`` from the cells defined here.

    python notebooks/build_notebook.py

The prose lives in this file and the analysis is calls into ``src/``, so the
notebook is the join of the two rather than a place where logic hides. Outputs
are **not** written into the ``.ipynb``: committing base64 PNGs into a JSON file
makes every rerun a large binary diff, and the same figures are already in
``results/`` where ``DEEP_DIVE.md`` references them. Run the notebook top to
bottom and it fills itself in.

Every number the notebook prints is computed when you run it. Nothing is pasted.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "statarb_story.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# Is there anything to trade in 528 pairs?

**The question:** take 33 liquid US tickers chosen because they *should* contain
real cointegrating relationships — two share-class-alike S&P trackers, two gold
miners, five oil majors, six banks — screen every one of the 528 pairs for
cointegration, and ask what is left after you correct for having run 528 tests
at once.

The answer this notebook arrives at is uncomfortable and, I think, correct:
**after an honest multiplicity correction, nothing in this universe qualifies**,
and the pairs that come closest earn a Sharpe that is statistically
indistinguishable from zero once trading is charged for. That is not a failure
of the implementation. It is the result, and the machinery below exists to
establish that it is the result rather than a bug.

Three things are worth your time here:

1. **The p-value arithmetic.** 528 tests at 5% produce about 26 "significant"
   pairs under the global null. Any screen that reports twenty-odd discoveries
   and starts telling stories about them has reported the null.
2. **The control group.** Rather than trusting that arithmetic, the same screen
   is run on independent random walks. Whatever it finds there is the floor.
3. **The decay.** Rank pairs on the first half of the sample, trade them on the
   second, and measure how much of the in-sample edge survives.

Everything below imports from `src/`. The notebook computes; it does not
implement."""),

    ("code", """import sys, json
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.config import AppConfig, all_pairs
from src.data.universe import load_prices

cfg = AppConfig.load(ROOT / "config.yaml")
pd_ = load_prices(cfg)              # cache first; never touches the network here
px, lp = pd_.prices, pd_.log_prices()
pairs = all_pairs(cfg.universe.tickers)

print(f"{px.shape[1]} tickers x {px.shape[0]} days, "
      f"{px.index[0].date()} to {px.index[-1].date()}")
print(f"source: {pd_.source}, as of {pd_.as_of}")
print(f"{len(pairs)} pairs = {px.shape[1]} choose 2")"""),

    ("md", """## 1. One pair, done properly

Start with the pair a human would pick: two S&P 500 trackers. If cointegration
testing cannot find *this*, the method is broken; if it finds it and nothing
else, that is informative too.

The Engle–Granger test regresses one log price on the other and asks whether the
residual has a unit root. Two details that most implementations get wrong are
handled in `src/models/cointegration.py`:

* the regression direction matters, so both are run and the **worse** p-value is
  kept — an optimistic screen that takes the better of two tests has quietly
  doubled its own false-positive rate;
* the critical values are **not** the standard ADF ones. The residual is a
  fitted object, so the distribution of the test statistic depends on how many
  regressors were estimated (MacKinnon's `n=2` surface, not `n=1`)."""),

    ("code", """from src.models.cointegration import engle_granger_pair, johansen

for a_, b_ in [("IVV", "VOO"), ("KO", "MS")]:
    eg = engle_granger_pair(lp[a_].to_numpy(), lp[b_].to_numpy(),
                            a_name=a_, b_name=b_,
                            max_lags=cfg.cointegration.eg_max_lags,
                            ic=cfg.cointegration.eg_ic)
    print(f"{a_}/{b_:4s}  beta {eg.best.beta:8.4f}   ADF {eg.best.stat:8.3f}   "
          f"p(conservative) {eg.pvalue:.5f}   p(optimistic) {eg.pvalue_optimistic:.5f}"
          f"   direction gap {eg.direction_gap:.4f}")

Y = np.column_stack([lp["IVV"].to_numpy(), lp["VOO"].to_numpy()])
jo = johansen(Y, lags=cfg.cointegration.johansen_lags,
              det_order=cfg.cointegration.johansen_det)
print(f"Johansen trace {jo.trace_stat[0]:.2f} vs 95% critical "
      f"{jo.trace_crit[0, 1]:.2f}  -> rank {jo.rank(1)}   beta {jo.beta:.4f}")"""),

    ("md", """## 2. The screen, and the trap

Now run it on all 528 pairs. The key line is not the count of significant pairs
— it is the comparison of that count to `m * alpha`."""),

    ("code", """from src.models.cointegration import screen_pairs
from src.models.multiple_testing import (correct, expected_false_positives,
                                         storey_pi0)

from dataclasses import asdict

rows = screen_pairs(lp, pairs, max_lags=cfg.cointegration.eg_max_lags,
                    trend=cfg.cointegration.eg_trend,
                    johansen_lags=cfg.cointegration.johansen_lags,
                    johansen_det=cfg.cointegration.johansen_det,
                    ic=cfg.cointegration.eg_ic,
                    trading_days=cfg.universe.trading_days,
                    progress_every=200)
scr = pd.DataFrame([{k: v for k, v in asdict(r).items() if k != "extras"}
                    for r in rows])
scr["pair"] = scr["a"] + "/" + scr["b"]
p = scr["eg_pvalue"].to_numpy()

alpha = cfg.multiple_testing.alpha
print(f"raw discoveries at alpha={alpha}:      {(p < alpha).sum()}")
print(f"expected under the global null:        "
      f"{expected_false_positives(len(p), alpha):.1f}")
print(f"Storey pi0 (estimated null fraction):  {storey_pi0(p):.3f}")
for m in cfg.multiple_testing.methods:
    print(f"  {m:22s} -> {correct(p, m, alpha).n_reject:3d}")"""),

    ("md", """A Storey $\\pi_0$ at or above 1 says the p-value histogram is flat: the whole
distribution looks like noise, which is a more damning read than any single
rejection count. Plot it against the uniform density and the eye can check the
same thing."""),

    ("code", """fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(p, bins=20, range=(0, 1), color="#3987e5", edgecolor="none")
ax[0].axhline(len(p) / 20, color="#d95926", ls="--", label="uniform null")
ax[0].set_xlabel("Engle-Granger p-value"); ax[0].set_ylabel("pairs")
ax[0].legend(); ax[0].set_title("real data")

adj = correct(p, "benjamini_hochberg", alpha).adjusted
order = np.argsort(p)
ax[1].plot(np.arange(1, len(p) + 1), np.sort(p), label="sorted raw p")
ax[1].plot(np.arange(1, len(p) + 1), alpha * np.arange(1, len(p) + 1) / len(p),
           label="BH line: alpha k / m", ls="--")
ax[1].set_yscale("log"); ax[1].set_xlabel("rank k"); ax[1].legend()
ax[1].set_title("no crossing = no discoveries")
plt.tight_layout()"""),

    ("md", """## 3. The control group

The arithmetic above assumes p-values are uniform under the null. Rather than
assume it, run the identical screen on 33 independent driftless random walks of
the same length. Every rejection there is false by construction.

This is slow — 528 Engle–Granger tests per trial — so the notebook runs a few
trials and the committed figure in `results/fig_null_experiment.png` uses the
full count from `scripts/make_results.py`."""),

    ("code", """from src.models.multiple_testing import null_discovery_rate

ne = null_discovery_rate(cfg.multiple_testing.null_series, len(lp), n_trials=3,
                         alpha=alpha, seed=cfg.multiple_testing.null_seed,
                         max_lags=cfg.cointegration.eg_max_lags,
                         ic=cfg.cointegration.eg_ic, progress_every=1)
print(f"discoveries on pure noise: mean {ne.mean:.1f} raw, {ne.mean_bh:.1f} after BH")
print(f"theoretical m*alpha:       {ne.theoretical:.1f}")
print(f"real data:                 {(p < alpha).sum()} raw")"""),

    ("md", """The empirical mean comes in **below** $m\\alpha$. That is not a bug either: the
screen keeps the worse of the two regression directions, which makes it
conservative relative to its nominal size. The honest comparison is therefore
the empirical one, and it is the one the app shows.

## 4. Hedge ratios that move

A static OLS beta assumes the relationship between two names is fixed for
fifteen years. It is not. The Kalman filter treats the hedge ratio as a random
walk and updates it with each observation; the z-score the strategy trades is
the filter's own standardised forecast error, so both the level and the scale
are causal."""),

    ("code", """from src.models.kalman import kalman_hedge, profile_obs_var, rolling_ols_beta

a, b = "IBM", "GLD"
la, lb = lp[a].to_numpy(), lp[b].to_numpy()
# Ve is profiled on the training window only - and profiled at the delta the
# filter will actually run at, which is what makes sd(z) come out near 1.
train = cfg.backtest.train_days
ve, _ = profile_obs_var(la[:train], lb[:train], cfg.kalman.delta,
                        init_var=cfg.kalman.init_var, q_alpha=cfg.kalman.q_alpha,
                        burn_in=cfg.kalman.burn_in_days)
print(f"profiled observation variance Ve = {ve:.3e} "
      f"(config default was {cfg.kalman.obs_var:.3e})")
res = kalman_hedge(la, lb, delta=cfg.kalman.delta, obs_var=ve,
                   init_var=cfg.kalman.init_var, burn_in=cfg.kalman.burn_in_days)
roll = rolling_ols_beta(la, lb, cfg.backtest.rolling_beta_days)

fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
ax[0].plot(px.index, res.beta, label="Kalman beta", color="#3987e5")
ax[0].plot(px.index, roll, label=f"rolling OLS ({cfg.backtest.rolling_beta_days}d)",
           color="#c98500", lw=1)
ax[0].legend(); ax[0].set_ylabel("hedge ratio")
ax[1].plot(px.index, res.z, color="#199e70", lw=0.8)
for lvl in (-cfg.backtest.entry_z, cfg.backtest.entry_z):
    ax[1].axhline(lvl, color="#d95926", ls="--", lw=1)
ax[1].set_ylabel("z (standardised innovation)"); ax[1].set_ylim(-6, 6)
plt.tight_layout()
zb = res.z[cfg.kalman.burn_in_days:]
print(f"sd(z) on the training window: {np.nanstd(zb[:train]):.3f}   "
      f"(1.0 if the filter's own variance estimate is honest)")
print(f"sd(z) after it:               {np.nanstd(res.z[train:]):.3f}   "
      f"(Ve was fitted on a different period; a fixed entry band means "
      f"something different here)")"""),

    ("md", """## 5. Where should the band be?

Model the spread as Ornstein–Uhlenbeck and the entry threshold stops being a
choice. A trade cycle is *wait for the spread to reach $\\pm a$*, then *hold
until it returns to $\\pm e$*; both expected times follow from the OU
first-passage integrals, and each cycle earns $(a-e)\\sigma_{eq}$ minus the
round trip cost. Maximise return per unit time.

Two results fall out that matter more than the optimum itself: with zero costs
the optimal band is near **one** sigma rather than the two everyone hardcodes,
and as costs rise the achievable return collapses faster than linearly."""),

    ("code", """from src.models.ou import fit_ou, optimal_bands, cost_in_sigma

spread = res.spread[cfg.kalman.burn_in_days:cfg.backtest.train_days]
ou = fit_ou(spread[np.isfinite(spread)], dt=cfg.ou.dt_days)
print(f"half-life {ou.half_life:6.1f} days   kappa {ou.kappa:.5f}   "
      f"sigma_eq {ou.sigma_eq:.4f}   phi {ou.phi:.5f}")

fig, ax = plt.subplots(figsize=(7.5, 4))
for rt in (0.0, cfg.backtest.round_trip_bps, 4 * cfg.backtest.round_trip_bps):
    cz = cost_in_sigma(rt, ou.sigma_eq)
    bands = optimal_bands(ou, cost_z=cz, exit_z=cfg.backtest.exit_z,
                          grid_lo=cfg.ou.band_grid_lo, grid_hi=cfg.ou.band_grid_hi,
                          grid_n=cfg.ou.band_grid_n,
                          trading_days=cfg.ou.trading_days)
    v = np.where(np.isfinite(bands.grid_value), bands.grid_value, np.nan)
    ax.plot(bands.grid_entry, v * cfg.ou.trading_days,
            label=f"{rt:.0f} bp round trip -> entry {bands.entry_z:.2f}"
                  if bands.feasible else f"{rt:.0f} bp -> infeasible")
ax.set_xlabel("entry threshold, sigma"); ax.set_ylabel("expected return / year")
ax.legend(); plt.tight_layout()"""),

    ("md", """## 6. The backtest, with the parts that usually get skipped

`src/backtest/pairs.py` charges commission and slippage on both legs at entry and
exit, accrues stock borrow on the short leg over *calendar* days, reads the
signal from the previous close and fills at the current one, and halts the pair
when a rolling Engle–Granger test says it has stopped being a pair.

The single most important line is `execution_lag_days`. A strategy that decides
at the close and trades at that same close has traded on a price it did not
have; that one assumption is worth more Sharpe than any modelling choice in this
notebook."""),

    ("code", """from src.backtest.pairs import backtest_pair, prepare_pair

pre = prepare_pair(px, a, b, cfg)
rows = []
for lag in (0, 1, 2):
    from dataclasses import replace
    c2 = replace(cfg, backtest=type(cfg.backtest)(
        **{**cfg.backtest.__dict__, "execution_lag_days": lag}))
    r = backtest_pair(px, a, b, c2, precomputed=pre)
    s = r.summary(cfg.universe.trading_days)
    rows.append({"lag (days)": lag, "net Sharpe": s["sharpe_net"],
                 "gross Sharpe": s["sharpe_gross"], "trades": s["n_trades"],
                 "cost drag (bp/yr)": 1e4 * s["cost_drag_annual"]})
pd.DataFrame(rows).round(3)"""),

    ("md", """## 7. Does the screen predict anything out of sample?

The only question that asks whether the screen is *useful* rather than
*correct*. Rank every pair on the first half of the sample, then look at the
same pairs in the second half, with no information crossing between."""),

    ("code", """split = len(lp) // 2
is_rows = screen_pairs(lp.iloc[:split], pairs, max_lags=cfg.cointegration.eg_max_lags,
                       ic=cfg.cointegration.eg_ic,
                       trading_days=cfg.universe.trading_days)
oos_rows = screen_pairs(lp.iloc[split:], pairs, max_lags=cfg.cointegration.eg_max_lags,
                        ic=cfg.cointegration.eg_ic,
                        trading_days=cfg.universe.trading_days)
isd = pd.DataFrame([{"pair": f"{r.a}/{r.b}", "p_is": r.eg_pvalue,
                     "hl_is": r.half_life} for r in is_rows])
oosd = pd.DataFrame([{"pair": f"{r.a}/{r.b}", "p_oos": r.eg_pvalue,
                      "hl_oos": r.half_life} for r in oos_rows])
m = isd.merge(oosd, on="pair")
print(f"split at {lp.index[split].date()}")
print(f"rank correlation of p-values across halves: "
      f"{m['p_is'].corr(m['p_oos'], method='spearman'):+.3f}")
top = m.nsmallest(cfg.decay.top_n, "p_is")
print(f"of the top {cfg.decay.top_n} in-sample pairs, "
      f"{(top['p_oos'] < alpha).sum()} still reject out of sample "
      f"({alpha * cfg.decay.top_n:.1f} expected by chance)")"""),

    ("md", """## 8. What this all adds up to

Read `results/statarb_results.json` — the same file the interactive page is
built from — and print the headline numbers rather than retyping them."""),

    ("code", """h = json.loads((ROOT / "results" / "statarb_results.json").read_text())["headline"]
for k, v in h.items():
    print(f"{k:24s} {v:.4f}" if isinstance(v, float) else f"{k:24s} {v}")"""),

    ("md", """**The conclusion.** The universe was chosen to contain cointegration and it
does — the two S&P trackers are the real thing. Everything else that clears a
raw 5% threshold is inside the range the same procedure produces on random
walks, and no pair survives Benjamini–Hochberg. The pairs the app ships are
traded anyway, honestly labelled, so a reader can see what a near-miss pays: a
Sharpe inside one standard error of zero, with the cost drag doing most of the
work.

A screen can be perfectly implemented and still select nothing that persists.
Establishing which of those two situations you are in is the entire job, and it
is the part that pairs-trading write-ups usually skip.

Read `DEEP_DIVE.md` next for the mathematics and the validation evidence, or
open `docs/index.html` and move the sliders."""),
]


def main() -> None:
    cells = []
    for kind, src in CELLS:
        lines = src.strip("\n").splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "source": lines,
                          "execution_count": None, "outputs": []})
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.14.4"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}  ({len(cells)} cells, no stored outputs)")


if __name__ == "__main__":
    main()
