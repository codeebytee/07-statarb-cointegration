# Statistical Arbitrage: Cointegration, Kalman Hedge Ratios & OU Timing

**528 simultaneous cointegration tests over 33 US tickers, corrected for multiplicity, hedged with a Kalman filter, timed with an Ornstein–Uhlenbeck band optimiser, and backtested with commission, slippage and stock borrow charged explicitly.**

![Python](https://img.shields.io/badge/python-3.14-blue)
![NumPy](https://img.shields.io/badge/numpy-2.4-013243)
![SciPy](https://img.shields.io/badge/scipy-1.18-8CAAE6)
![pandas](https://img.shields.io/badge/pandas-3.0-150458)
![tests](https://img.shields.io/badge/tests-102%20passing-1a7f4b)
![licence](https://img.shields.io/badge/licence-MIT-lightgrey)

![The interface](results/interface.gif)

**Live demo:** https://codeebytee.github.io/07-statarb-cointegration/ *(enable Pages: Settings → Pages → main /docs)*

**Run the interface locally:** clone the repo and double-click `docs/index.html`. No install, no server, no internet connection. `requirements.txt` is only needed to re-run the research.

---

## What this does

- **Screens all 528 pairs and then takes the multiple-comparisons problem seriously.** Engle–Granger in both directions (keeping the worse p-value) with the correct MacKinnon critical values for a *fitted* residual, plus Johansen as a symmetric cross-check — then Bonferroni, Benjamini–Hochberg and Benjamini–Yekutieli, with the identical screen run on independent random walks as a control group.
- **Trades the spread causally.** The hedge ratio is a Kalman state, and the signal is the filter's own standardised forecast error — so both the level and the scale of the z-score are knowable on the morning of the trade. The backtest charges commission and slippage on both legs both ways, accrues stock borrow over calendar days, and halts a pair when a rolling cointegration test says it has stopped being a pair.
- **Derives the entry band instead of picking it.** Fit an OU process, solve the first-passage integrals, and maximise expected profit per unit time against the actual round-trip cost. At zero cost the optimum sits near 1σ, not the 2σ everyone hardcodes.

---

## Headline result

**Nothing survives.** Thirty-one pairs clear a raw 5% threshold; **26.4 are expected if nothing in this universe is cointegrated at all**. After Benjamini–Hochberg — or Bonferroni, or Benjamini–Yekutieli — **zero pairs remain**, and zero clear the economic filters on half-life, hedge ratio and crossing frequency. Storey's π̂₀ is 1.28: the whole p-value distribution looks like noise.

| Evidence | Number |
|---|---|
| Pairs significant at raw α = 0.05 | 31 |
| Expected under the global null (528 × 0.05) | 26.4 |
| Same screen on 25 sets of independent random walks | 9.3 mean discoveries (3–19) |
| Surviving BH / Bonferroni / BY | **0 / 0 / 0** |
| Switching to the optimistic (better-direction) p-value | 31 → **51** |
| Rank correlation of p-values, first half vs second half | **−0.005** |
| Top 20 in-sample pairs still significant out of sample | **0** (1.0 expected by chance) |
| Mean Sharpe of selected pairs: in sample → out of sample | **+0.13 → −0.03** |

The 24 closest pairs are backtested anyway and labelled as near-misses. An equal-capital book of the best eight earns a **net Sharpe of 0.27 with a Newey–West standard error of 0.26** over 15.6 years — indistinguishable from zero at one standard error. The single best pair, CL/LOW at 0.49, gets that number from **one trade held for four days**; its deflated Sharpe probability, given that it was the best of 528 tries, is **0.13**.

And the cheapest way to fix all of this: filling at the signal's own close instead of the next one adds **+0.28 Sharpe**. That is not a modelling choice, it is trading on a price you did not have. The "Break it" tab measures it live.

---

## Install and run

```bash
pip install -r requirements.txt
python scripts/make_results.py       # the full pipeline: ~27 min, writes results/
python scripts/build_frontend.py     # regenerates docs/data.js from those results
```

`pytest` runs the 102-test suite; `python scripts/check_page.py` re-verifies that the JavaScript in the page agrees with `src/` to 1e-14 and that `docs/` opens from `file://`.

---

## Repo map

```
├── docs/                    the interface — open index.html, no server needed
│   ├── index.html           one file: layout, charts, and a JS port of src/
│   ├── data.js              generated; never hand-edited
│   └── vendor/              plotly, vendored so the page works offline
├── src/
│   ├── models/
│   │   ├── unitroot.py      OLS + ADF longhand, with the right critical values
│   │   ├── cointegration.py Engle–Granger (both directions), Johansen, diagnostics
│   │   ├── multiple_testing.py  Bonferroni / BH / BY, Storey, the null experiment
│   │   ├── kalman.py        time-varying hedge ratio, profiled observation variance
│   │   └── ou.py            OU fit with bias correction, first-passage band optimiser
│   ├── backtest/pairs.py    the engine: costs, borrow, execution lag, breakdown stop
│   ├── data/universe.py     cached prices → yfinance → labelled synthetic fallback
│   └── utils/               config dataclasses, performance statistics
├── scripts/
│   ├── make_results.py      the whole pipeline in one command
│   ├── build_frontend.py    results/*.json → docs/data.js
│   ├── check_page.py        static checks + Python↔JS parity harness
│   ├── make_gif.py          records results/interface.gif from headless Chrome
│   └── refresh_data.py      the only script that touches the network
├── notebooks/               one narrative notebook, generated from build_notebook.py
├── tests/                   102 tests
├── results/                 figures, tables, validation.csv, the results JSON
└── config.yaml              every number the models use
```

**Read next:** [`PREREQUISITES.md`](PREREQUISITES.md) if you want the finance and statistics from scratch, [`DEEP_DIVE.md`](DEEP_DIVE.md) if you want the equations, the validation table and the failure modes.

---

## Design decisions

- **The backtest runs in your browser, not in a precomputed grid.** Only four daily paths per pair are shipped — the Kalman β, the spread, the causal z-score and the breakdown-monitor verdict — because those are exactly the quantities a threshold does *not* change. Every slider then reruns the real engine, which is why the entry × exit surface is 56 live backtests rather than an interpolation. The expensive half (528 Engle–Granger screens, 13,200 more on random walks, the two half-sample decay screens) is precomputed and labelled as such. `scripts/check_page.py` pins the JavaScript port to the Python library so the two cannot drift.

- **The conservative convention everywhere it costs something.** The worse of the two Engle–Granger directions, MacKinnon's N=2 critical values rather than the plain ADF table, the Marriott–Pope bias correction on the OU half-life, Newey–West standard errors rather than the iid formula, and Benjamini–Yekutieli reported next to Benjamini–Hochberg. Each of these makes the result look worse, and each one is the honest choice. Together they are the difference between finding 51 pairs and finding 31 — and then zero.

- **The near-misses are traded and labelled, not hidden.** A screen that finds nothing could end the project there. Instead the 24 top-ranked pairs are backtested with full costs and shipped with a visible "cleared every filter? no" flag, because *what a near-miss pays* is the number that makes the multiplicity argument concrete: a Sharpe inside one standard error of zero, a best pair whose entire track record is one four-day trade, and an out-of-sample decay that takes +0.13 to −0.03.

---

## Data

Adjusted daily closes for 33 US tickers from 2011-01-03 to 2026-08-14 (3,927 observations), pulled once from Yahoo via `yfinance` and committed as `data/prices.csv` so every number in the repo reproduces offline. `scripts/refresh_data.py` re-pulls it; nothing else touches the network. If the cache is missing and the network is unavailable, `src/data/universe.py` falls back to a synthetic common-trends panel with planted cointegration, clearly labelled as synthetic on the page.

## Licence

MIT — see [LICENSE](LICENSE).
