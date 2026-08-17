# Statistical arbitrage: cointegration screening, Kalman hedge ratios and OU timing

*How many of the 528 pairs in a 33-name universe are cointegrated, and what does
the answer survive?*

---

## 1. Problem statement

A relative-value desk running equity statistical arbitrage faces three questions
in order, and the industry literature is lopsided about which one it answers.

1. **Selection.** Out of a universe of *n* names there are *n(n−1)/2* candidate
   pairs. Which of them share a genuine long-run equilibrium rather than a
   fifteen-year coincidence?
2. **Hedging.** Given a pair, how many units of B offset one unit of A, and how
   does that ratio evolve as the two businesses diverge?
3. **Timing.** Given a hedged spread, at what dislocation is it worth paying the
   round trip to put the trade on, and when do you admit the relationship has
   broken?

Almost every published pairs-trading study answers (2) and (3) carefully and
treats (1) as a filtering step. That ordering is backwards. Questions (2) and (3)
are estimation problems on a fixed pair with well-understood answers; question
(1) is a **multiple-comparisons problem with 528 simultaneous tests**, and the
number of pairs that pass a 5% screen when nothing is cointegrated is not zero,
it is 26.4. A pipeline that reports twenty-odd cointegrated pairs and proceeds to
backtest them has reported the null hypothesis and then traded it.

This project builds all three stages properly and then makes stage (1) the
exhibit: the interface lets you switch the multiplicity correction on and off and
watch the discoveries appear and vanish, and the same screen is run on
independent random walks as a control.

The universe is deliberately loaded in favour of finding something: 33 liquid US
tickers containing three S&P 500 trackers (SPY/IVV/VOO), two gold miners
(NEM/AEM), five energy majors, six banks, four staples, six technology names and
three pairs of direct competitors (HD/LOW, T/VZ). If cointegration is findable
anywhere, it is findable here.

---

## 2. Mathematical formulation

### 2.1 Cointegration

Two log price series $y_t$ and $x_t$, each integrated of order one, are
cointegrated if there exists $\beta$ such that

$$ s_t = y_t - \alpha - \beta x_t \sim I(0). $$

Neither price reverts to any level; the combination does. Engle–Granger's two
step procedure estimates $\beta$ by OLS and then tests the residual for a unit
root with the augmented Dickey–Fuller regression

$$ \Delta \hat s_t = \gamma \hat s_{t-1} + \sum_{i=1}^{p} \phi_i \Delta \hat s_{t-i} + c + \varepsilon_t, $$

against $H_0: \gamma = 0$ (no cointegration) using $\tau = \hat\gamma / \mathrm{se}(\hat\gamma)$.

**The critical values are not the ADF critical values.** $\hat s_t$ is a fitted
residual, and OLS chose $\hat\beta$ precisely to make it look as stationary as
possible. The null distribution of $\tau$ therefore shifts left, and the correct
comparison is MacKinnon's cointegration surface indexed by the number of series
in the cointegrating regression. At the 5% level for two series the cutoff is
about **−3.34** rather than −2.86. Using the wrong table roughly triples the
false-positive rate — before you have even started worrying about multiplicity.

Engle–Granger is also **asymmetric**: regressing A on B and B on A gives
different test statistics. This repo runs both and keeps the *worse* p-value:

$$ p_{\text{pair}} = \max(p_{A|B},\; p_{B|A}). $$

Taking the better one is a hidden $n=2$ multiple comparison inside every single
pair, on top of the 528 across pairs. The page lets you switch to the optimistic
convention and see what it buys you.

The Johansen trace test is run alongside as a symmetric cross-check. For
$\Delta Y_t = \Pi Y_{t-1} + \sum \Gamma_i \Delta Y_{t-i} + \mu + e_t$, the rank
of $\Pi$ is the number of cointegrating relations, and the trace statistic
$-T\sum_{i=r+1}^{n}\log(1-\hat\lambda_i)$ tests $H_0: \mathrm{rank} \le r$.

**Where the assumptions fail in real markets.** Both tests assume a *fixed*
cointegrating vector over the whole sample. Corporate reality does not oblige:
mergers, capital structure changes and business-mix drift all move $\beta$.
Both also assume linear, time-invariant dynamics and no structural breaks — and
a fifteen-year window on US equities contains 2020, which is a structural break
whatever else it is.

### 2.2 Multiplicity

With $m$ tests at level $\alpha$ and all nulls true, the expected number of
rejections is $m\alpha$: here $528 \times 0.05 = 26.4$. Three corrections are
computed, all reported as *adjusted* p-values so that `adjusted ≤ α` is the
decision rule in every case:

| Procedure | Controls | Adjusted p-value |
|---|---|---|
| Bonferroni | FWER, any dependence | $\min(1, m p_i)$ |
| Benjamini–Hochberg | FDR, positive dependence | $\min_{k \ge i} \{ m p_{(k)} / k \}$ |
| Benjamini–Yekutieli | FDR, arbitrary dependence | BH $\times \sum_{j=1}^m 1/j$ |

BY is the honest choice here and BH is the one everyone uses. Pair p-values are
heavily dependent — every pair containing SPY shares a series with 32 others —
so the positive-regression-dependence condition BH needs is not obviously
satisfied. Both are reported.

Storey's $\hat\pi_0 = \#\{p_i > \lambda\} / (m(1-\lambda))$ at $\lambda = 0.5$
estimates the fraction of true nulls. A value at or above 1 says the p-value
histogram is flat, which is a more damning read of a screen than any rejection
count because it says the *whole distribution* looks like noise.

### 2.3 The Kalman hedge ratio

A static $\hat\beta$ fitted on the full sample contaminates every backtest: the
beta used on day 200 was chosen partly by prices from day 3000. The fix is a
state-space model in which the hedge ratio is a state rather than a parameter:

$$
\begin{aligned}
\text{observation:}\quad & y_t = \alpha_t + \beta_t x_t + v_t, \quad v_t \sim N(0, V_e) \\
\text{state:}\quad & \begin{pmatrix}\alpha_t \\ \beta_t\end{pmatrix} =
\begin{pmatrix}\alpha_{t-1} \\ \beta_{t-1}\end{pmatrix} + w_t, \quad w_t \sim N(0, Q).
\end{aligned}
$$

The one-step-ahead forecast error and its conditional variance,

$$ e_t = y_t - H_t \hat\theta_{t|t-1}, \qquad Q_t = H_t P_{t|t-1} H_t' + V_e, \qquad z_t = e_t/\sqrt{Q_t}, $$

give a spread and a z-score that are both **causal by construction**. This is the
point most implementations miss: they run the filter to obtain a smooth $\beta$
path and then rebuild the spread as $y_t - \beta_t x_t$ over the whole history,
normalising by the full-sample standard deviation — which puts the look-ahead
straight back in through the *scale*.

Two parameterisation choices matter:

* $Q = \frac{\delta}{1-\delta} V_e \,\mathrm{diag}(q_\alpha, 1)$ writes the state
  noise *relative* to the observation noise, so $\delta \in [0,1)$ is a pure
  signal-to-noise ratio and means the same thing on every pair regardless of
  spread scale. It also makes the concentrated likelihood exact: the Kalman gain
  depends only on $\delta$, so $V_e$ factors out and is profiled in closed form.
* $q_\alpha = 0$: **only $\beta$ drifts**. A free intercept absorbs any
  dislocation in the level of the spread — that is what a random-walk state is
  *for* — and the forecast error then comes out white by construction, i.e. there
  is nothing left to trade.

### 2.4 OU timing

Model the spread as Ornstein–Uhlenbeck,

$$ dX_t = \kappa(\mu - X_t)\,dt + \sigma\,dW_t, $$

whose exact discrete transition is the AR(1)

$$ X_t = \mu(1-\phi) + \phi X_{t-1} + \epsilon_t, \quad \phi = e^{-\kappa \Delta t}, \quad \mathrm{Var}(\epsilon) = \frac{\sigma^2 (1-\phi^2)}{2\kappa}, $$

with stationary standard deviation $\sigma_{eq} = \sigma/\sqrt{2\kappa}$ and
half-life $\ln 2 / \kappa$. Because this is the transition density and not an
Euler approximation, fitting the AR(1) by least squares *is* conditional maximum
likelihood for the continuous-time model.

The OLS estimator of $\phi$ is biased **downward** by approximately
$(1+3\phi)/T$ (Marriott–Pope/Kendall). Downward bias in $\phi$ means upward bias
in $\kappa$, which means the reported half-life is too *short* — in the direction
that makes the strategy look better than it is. The correction is applied, and
only to estimates already inside the stationary region.

**Where to trade.** For a symmetric rule entering at $\pm a$ and exiting at
$\pm e$ (both in units of $\sigma_{eq}$), a full cycle is: wait flat until the
spread reaches $\pm a$, then hold until it returns to $\pm e$. Solving the
appropriate ODEs with the OU scale density $s(x) = e^{x^2/2\sigma_{eq}^2}$ and
speed measure gives two one-dimensional integrals in standardised units:

$$ \mathbb{E}[T_{a \to e}] = \frac{\sqrt{2\pi}}{\kappa}\int_{e}^{a} e^{u^2/2}\,\Phi(u)\,du, \qquad
\mathbb{E}[T_{\text{wait}}] = \frac{\sqrt{2\pi}}{\kappa}\int_{e}^{a} e^{u^2/2}\left(\Phi(u) - \tfrac12\right) du. $$

Both are independent of $\sigma$ once distances are measured in $\sigma_{eq}$:
only $\kappa$ sets the clock. The objective is expected profit per unit time,

$$ g(a) = \frac{\left[(a-e) - c_z\right]\sigma_{eq}}{\mathbb{E}[T_{\text{cycle}}(a)]}, \qquad c_z = \frac{\text{round-trip bps}/10^4}{\sigma_{eq}}, $$

and $a^\star = \arg\max_a g(a)$. Two consequences matter more than the optimum
itself. With zero costs the maximiser sits near **one** $\sigma$, not the two
everyone hardcodes, because waiting for a rare 2σ dislocation wastes more time
than the extra half-sigma of profit is worth. And as $c_z$ rises the optimum
moves outward while the achievable return collapses **faster than linearly**,
because a fixed cost eats a larger fraction of a tighter band *and* forces you
into slower, rarer trades. A project that hardcodes "enter at 2σ" has quietly
assumed trading is free.

---

## 3. Method, and why this method

| Decision | Chosen | Alternatives | Trade-off taken |
|---|---|---|---|
| Cointegration test | Engle–Granger both directions, conservative p, plus Johansen | Correlation/distance method; Johansen only | EG gives a p-value per pair, which is what a multiplicity correction needs. Distance methods give a ranking with no null distribution, so the central question of this project cannot even be posed. |
| Critical values | MacKinnon cointegration surface, $n=2$ | Plain ADF table | Correctness. The plain table roughly triples false positives. |
| Multiplicity | BH primary, Bonferroni and BY reported | None; or Bonferroni only | BH is the right target for a book that can tolerate a known fraction of noise. BY is reported because the dependence structure is real. |
| Hedge ratio | Kalman filter, $\delta$ fixed, $V_e$ profiled | Static OLS; rolling OLS | Causal by construction and no window-length choice. Cost: $\delta$ is a prior, not a fit — see §4.2. |
| Signal | Filter's standardised innovation | Rebuilt residual z-scored on the full sample | The rebuilt version leaks the future through its scale. Cost: sd(z) is not exactly 1 out of sample, so a fixed entry band means different things on different pairs. This is visible on the page. |
| Timing | OU first-passage optimisation | Fixed ±2σ | Bands derived from mean-reversion speed and the actual cost. Cost: assumes the OU fit is stable, which §7 shows it is not. |
| Position sizing | Fixed share counts at entry, gross normalised to 1 | Daily re-mark to the drifting β | A desk fixes the hedge at entry. Re-marking daily manufactures turnover no pairs backtest in the literature charges for. |
| Risk stop | Rolling Engle–Granger, halt on repeated failure | Fixed stop-loss only | A z-score stop cannot tell "temporarily wide" from "no longer a pair". Without the cointegration stop, the backtest's worst trades are all the same trade. |

---

## 4. Implementation walkthrough

### 4.1 The lag-order choice inside the ADF regression

```python
best = None
for p in range(0, max_lags + 1):
    res = _adf_regression(s, p, regression)
    ic = res.bic if ic_name == "bic" else res.aic
    if best is None or ic < best[0]:
        best = (ic, p, res)
```

The number of augmenting lags is selected by BIC over `0..12`. This matters more
than it looks: too few lags leaves serial correlation in $\varepsilon_t$ and
inflates $|\tau|$, manufacturing rejections; too many burns degrees of freedom
and destroys power. BIC rather than AIC because AIC is not consistent for lag
order and, in a screen where the *count* of rejections is the output, a selector
that systematically over-fits shifts the whole p-value distribution.

### 4.2 Profiling the Kalman observation variance

`fit_kalman` does not maximise the likelihood over $(\delta, V_e)$ jointly.
Because $Q$ is written as $\frac{\delta}{1-\delta}V_e \cdot \mathrm{diag}(\cdot)$,
the Kalman gain depends only on $\delta$ and $V_e$ scales out of the recursion,
so the concentrated MLE is available in closed form:

$$ \hat V_e(\delta) = \frac{1}{T - b}\sum_{t=b}^{T} \frac{e_t^2}{\tilde Q_t(\delta)} $$

where $\tilde Q$ is the variance computed at $V_e = 1$. The likelihood is then a
one-dimensional function of $\delta$, evaluated on a small grid. Two properties
this buys: the profile is exact rather than approximate, and $\hat V_e$ is
estimated *at the $\delta$ the filter will actually run at*, which is what keeps
$\mathrm{sd}(z) \approx 1$ on the training window.

The default is `fit_by_mle: false` — $\delta$ is treated as a **prior**, not an
estimate. Maximising the likelihood over $\delta$ on a pair that is not
cointegrated drives $\delta$ up until the filter tracks the price rather than the
relationship, which produces a beautifully white innovation and no signal. A
fixed, small $\delta$ states the modelling assumption ("the hedge ratio moves
slowly") rather than letting the data talk you out of the trade you are testing.

### 4.3 The engine's three look-ahead defences

```python
zs = z[t - lag]                                   # (1) signal from the lagged close
ok = tradeable[t - lag] and np.isfinite(zs)       # (2) monitor verdict, also lagged
...
n_a = side * wa / pa[t]                           # (3) filled at today's price
```

Everything estimated on day *t* uses data strictly before *t*: the training and
trading windows never overlap, the filter is causal, and the signal is read from
the previous close and filled at the current one. The third is the one that
silently doubles Sharpe ratios — a strategy that decides at the close and trades
at that same close has traded on a price it did not have. The "Break it" tab in
the interface measures exactly what removing it is worth.

### 4.4 Costs, including the one everybody forgets

```python
day_gap = np.diff(dates.to_numpy().astype("datetime64[D]")).astype(int)
borrow  = short_notional * (borrow_bps / 1e4 / 360.0) * day_gap[t]
```

Commission and slippage are charged on both legs at entry and at exit — four
one-way charges per round trip, so a "5 bp" assumption is 20 bp per cycle. Stock
borrow accrues on the short leg over **calendar** days on an act/360 basis: a
position held over a Friday pays three days of stock loan, not one. Against a
spread whose $\sigma_{eq}$ is a few hundred basis points, 20 bp is not a rounding
error, and the OU band optimiser is where you can see it repricing the strategy.

### 4.5 The breakdown monitor

```python
for t in range(w + 1, n):
    if (t - w - 1) % every == 0:
        last_p = engle_granger_pair(la[lo:t-1], lb[lo:t-1], ...).pvalue
        fails = fails + 1 if last_p > cfg.breakdown_pvalue else 0
    tradeable[t] = fails * every < cfg.breakdown_confirm_days
```

Cointegration is a property of a sample, not a promise. A trailing-window
Engle–Granger test runs every 5 days, and a pair that fails repeatedly goes flat
until it passes again. Running it daily costs five times as much for a verdict
that cannot move meaningfully in one observation. Without this stop, the worst
trades in any pairs backtest are all the same trade: a pair that stopped being a
pair, whose z-score therefore kept getting *more* attractive all the way down.

### 4.6 The Python/JavaScript split

Engle–Granger tests are matrix solves per candidate lag, and the null experiment
alone is 13,200 of them — those are precomputed. A single pair backtest is one
pass over 3,927 days of arithmetic, so the entry, exit, stop, cost and
execution-lag controls in the interface **rerun the real engine** rather than
interpolating a stored grid. The shipped payload is therefore the four
threshold-independent daily paths ($\beta$, spread, $z$, breakdown flags) and
nothing precomputed downstream of them. `scripts/check_page.py` extracts the
JavaScript port, runs it under Node against those same arrays and compares every
output to the Python library — because a second implementation is a liability
unless it is pinned to the first.

---

## 5. Validation

Ten checks run inside `scripts/make_results.py` and are written to
`results/validation.csv` on every build. Each one pins a hand-written
implementation to something external.

| Check | Metric | Value | Tolerance |
|---|---|---|---|
| ADF statistic vs `statsmodels.adfuller` | max abs difference | 1.2e-13 | 1e-8 |
| ADF p-value vs `statsmodels.adfuller` | max abs difference | 5.8e-14 | 1e-10 |
| ADF lag order vs `statsmodels` (AIC) | mismatches out of 4 | 0 | 0 |
| Engle–Granger vs `statsmodels.coint` | max abs difference, stat and p | 2.8e-13 | 1e-8 |
| Johansen trace / max-eig vs `statsmodels` | max abs difference | 1.2e-5 | 1e-3 |
| Kalman at δ = 0 collapses to OLS | max abs difference in (α, β) | 4.3e-10 | 1e-6 |
| OU half-life, **uncorrected**, true = 40 days | median of 300 fits on 504-day samples | **28.7** | — |
| OU half-life, **bias-corrected**, true = 40 days | median of 300 fits on 504-day samples | **42.8** | 30–55 |
| OU first-passage E[T(0 → 2σ)] vs Monte Carlo | MC / analytic ratio at dt = 1/64 | 1.031 | 0.9–1.1 |
| Engle–Granger critical value, N=2 vs N=1 at 5% | the gap most pairs code ignores | **−0.475** | < −0.3 |

Three of these are worth reading twice.

**The half-life bias check is a measurement, not a pass/fail.** Simulate 300 OU
paths with a true half-life of 40 days, fit each on a 504-day window, and the raw
OLS estimator returns a median of **28.7 days** — a 28% overstatement of how fast
the pair reverts, always in the direction that flatters the strategy. The
Marriott–Pope correction moves the median to **42.8 days**, slightly long and
approximately unbiased. Any pairs study quoting a half-life from raw OLS is
quoting a number that is too small.

**The critical-value check quantifies the most common quiet error in the
literature.** At the 5% level the Engle–Granger N=2 cutoff is 0.475 more negative
than the plain ADF one. Pairs code that calls `adfuller` on a fitted residual is
using a threshold that is far too easy to clear.

**The first-passage check validates the derivation, not the code.** The analytic
integral for E[T(0 → 2σ)] is compared to a Monte Carlo of the exactly-simulated
OU transition; agreement to 3% at dt = 1/64 is the discretisation error of the
Monte Carlo, not of the integral.

Beyond these, the test suite (102 tests, `pytest`) covers the properties that
cannot be checked against a reference implementation because they are properties
of the design: that the Kalman z-score has unit variance in sample, that a
shuffled spread destroys the strategy's edge, that costs are monotone and
`net = gross − cost` exactly, that the corrections are monotone in α, and that
BY ≥ BH ≥ raw for every input.

Finally, `scripts/check_page.py` runs the JavaScript port under Node against the
arrays the page ships and compares 42 outputs to the Python library: the backtest
summary over four scenarios and three pairs (agreement to 1e-14), the OU fit, the
band optimiser, all four corrections, the Newey–West standard error and the
deflated Sharpe ratio. The port is not allowed to drift.

---

## 6. Results and interpretation

Universe: 33 US tickers, 3,927 daily observations, 2011-01-03 to 2026-08-14
(yfinance snapshot committed to `data/`). 528 pairs.

### 6.1 The screen finds nothing that survives

| Quantity | Value |
|---|---|
| Pairs significant at raw α = 0.05 | **31** |
| Expected under the global null (528 × 0.05) | **26.4** |
| Mean discoveries on 25 sets of independent random walks | **9.3** (range 3–19) |
| After Bonferroni | **0** |
| After Benjamini–Hochberg | **0** |
| After Benjamini–Yekutieli | **0** |
| Storey π̂₀ | **1.28** |
| Pairs clearing significance *and* the economic filters | **0** |

Thirty-one discoveries against 26.4 expected under the null is not a signal; it
is the null with a rounding error. The Storey estimate of 1.28 says the same
thing from the other direction: the p-value histogram is not merely
uninformative, it is *tilted away* from zero relative to uniform — which is what
a conservative test produces, not a universe full of hidden structure.

The optimistic convention (taking the better of the two regression directions)
turns 31 into **51**. Switching that one convention manufactures twenty
discoveries out of nothing, and it is the default in a lot of published code.

**The random-walk control is where the arithmetic gets interesting.** The
theoretical expectation is 26.4, but the same screen on pure noise finds only
**9.3**. The screen is *conservative* relative to its nominal size, because
keeping the worse of two directions is a min-max over correlated tests. The
honest benchmark is therefore the empirical 9.3, not the textbook 26.4 — and
against that benchmark, 31 discoveries out of 528 does look like *something*. It
simply is not enough of something to survive a correction: BH found 0 on the real
data, and on the noise it found more than zero in 1 of 25 trials.

### 6.2 The pairs that come closest do not pay

The 24 top-ranked pairs are backtested anyway — labelled as near-misses — so the
question "what would trading them have paid?" gets a number rather than a shrug.
Costs: 5 bp one way per leg (20 bp per round trip), 50 bp annual borrow on the
short leg, one-day execution lag, entry at 2σ, exit at 0.5σ, stop at 4σ.

| Pair | Net Sharpe | ± NW SE | Trades | Cost drag | Halted |
|---|---|---|---|---|---|
| CL/LOW | **0.49** | 0.23 | **1** | 1 bp/yr | 30% |
| KO/VOO | 0.19 | 0.24 | 9 | 7 bp/yr | 56% |
| KO/IVV | 0.17 | 0.25 | 9 | 7 bp/yr | 56% |
| KO/SPY | 0.14 | 0.25 | 10 | 8 bp/yr | 56% |
| PG/MSFT | 0.10 | 0.21 | 2 | 2 bp/yr | 45% |
| IBM/GLD | 0.09 | 0.24 | 19 | 15 bp/yr | 46% |
| PEP/LOW | 0.00 | — | 0 | 0 | 42% |
| **Equal-capital book of 8** | **0.27** | **0.26** | — | — | — |

Read the first row as the cautionary tale it is. CL/LOW has the highest Sharpe in
the universe and it comes from **one trade held for four days**: 0.1% of the
sample spent in the market, a maximum drawdown of 5 basis points, and a Calmar
ratio of 16.7 that means nothing whatsoever. Its deflated Sharpe probability —
the chance its true edge is positive, given that it was the best of 528 — is
**0.13**. A ratio computed from a single trade is not an estimate of anything.

The equal-capital book of the eight best pairs earns a net Sharpe of **0.27 with
a Newey–West standard error of 0.26**, a CAGR of **0.31%**, and a maximum
drawdown of 4.3%. The honest summary of that line: *indistinguishable from zero,
at roughly one standard error, after fifteen years*. Its return skew is +5.5 and
its kurtosis is 152, which is what a strategy that sits flat 90% of the time and
occasionally captures a convergence looks like — a distribution a Sharpe ratio
does not describe well in the first place.

### 6.3 The selection does not persist

Rank every pair on 2011-01-03 → 2018-10-18, then look at 2018-10-19 → 2026-08-14:

* Spearman rank correlation of the two halves' p-values: **−0.005**. Not weak —
  *absent*. Knowing a pair's cointegration p-value in the first half tells you
  nothing about the second.
* Of the top 20 in-sample pairs, **0** still reject at 5% out of sample, against
  1.0 expected by chance alone.
* Mean in-sample Sharpe of the selected pairs: **+0.13**. Mean out-of-sample
  Sharpe of the same pairs: **−0.03**.

That last line is the pairs-trading literature in miniature. The in-sample number
is not even large, and it still does not survive.

### 6.4 What the honesty switches are worth

On IBM/GLD, the pair with the most trades (19 over 15.6 years):

| Configuration | Net Sharpe |
|---|---|
| Honest | **0.09** |
| Fill at the signal's own close (no execution lag) | **0.37** |
| No cointegration-breakdown stop | 0.37 |
| Zero transaction costs | 0.11 |
| All three | 0.37 |

Removing the one-day execution lag adds **0.28 Sharpe** — more than any modelling
choice in this repo, and it is not a modelling choice at all. It is trading on a
price you did not have. Note also that removing the breakdown stop *raises* the
Sharpe here, which is exactly why it has to be justified as risk management
rather than as performance: it keeps the book out of the pair during the periods
when the relationship has stopped existing, and this sample happens not to punish
having been there.

---

## 7. Limitations and failure modes

1. **The universe is small and hand-picked.** 33 names is 528 tests; a 500-name
   universe is 124,750, and the multiplicity problem grows quadratically while
   the number of true relationships grows at most linearly. The conclusion here —
   nothing survives — should be read as "this test, at this multiplicity, on this
   universe, finds nothing", not as "cointegration does not exist".
2. **Daily closes.** Real statistical arbitrage runs intraday, where mean
   reversion is faster, half-lives are hours, and the cost structure is entirely
   different. Nothing here transfers to that frequency unexamined.
3. **The Kalman z-score is not unit-variance out of sample.** V_e is profiled on
   the training window, so a pair whose innovations shrink afterwards produces a
   z-score with a standard deviation near 0.55, and a fixed 2σ entry band is then
   never reached — several shipped pairs trade zero times at the defaults. This
   is visible and labelled on the page, but it means a *fixed* entry band is not
   comparable across pairs. A production system would rescale the band by the
   trailing realised standard deviation of z, at the cost of reintroducing a
   window-length choice.
4. **No borrow-availability model.** Borrow is charged at a flat 50 bp; in
   reality the names you most want to short are the hardest to borrow, and the
   fee is a function of exactly the dislocation being traded.
5. **Survivorship.** The ticker list is today's list. Names that delisted or were
   acquired over the sample are absent, which biases the universe toward
   survivors — pairs that ended in a merger (the best possible pairs outcome) and
   pairs that ended in a bankruptcy (the worst) are both missing.
6. **One split for the decay study.** A single in/out-of-sample boundary at the
   midpoint is one draw. Walk-forward with many splits would give a distribution
   rather than a point, and `config.yaml` already carries `decay.n_splits` for
   that extension.
7. **Structural breaks are detected, not modelled.** The breakdown monitor flags a
   pair after the fact. A regime-switching or time-varying-parameter cointegration
   model would say something about *why*, and the flat 50% p-value threshold with
   a 20-day confirmation is a defensible but arbitrary pair of numbers.

**How you would know in production.** Three monitors: the realised standard
deviation of the traded z-score against 1 (the filter's variance estimate going
stale), the rolling half-life against the value the position was sized on (mean
reversion decaying), and realised versus expected trade count (the band no longer
where the spread lives). All three are on the page, for that reason.

---

## 8. Extensions

* **Multi-asset cointegration.** Johansen finds rank > 1 in a basket; the natural
  next step is baskets of 3–5 names rather than pairs, where the cointegrating
  vector is estimated jointly and the multiplicity is over *baskets*.
* **Walk-forward decay with many splits**, producing a distribution of the
  in-sample-to-out-of-sample Sharpe decay rather than one number.
* **Intraday data**, where half-lives are short enough that the cost per unit of
  expected reversion is a genuinely different calculation.
* **A hierarchical prior across pairs** instead of independent tests. The
  economically motivated pairs (two S&P trackers) and the arbitrary ones
  (JPM/CSCO) should not enter the screen with the same prior; a Bayesian
  hierarchical model shrinks the noisy ones toward the group and sidesteps the
  frequentist multiplicity problem rather than correcting for it.
* **Regime-conditional trading**, using the breakdown monitor's p-value path as a
  state variable rather than a binary switch.

---

## 9. References

1. Engle, R.F. and Granger, C.W.J. (1987). "Co-integration and Error Correction:
   Representation, Estimation, and Testing." *Econometrica* 55(2), 251–276.
2. Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration
   Vectors in Gaussian Vector Autoregressive Models." *Econometrica* 59(6),
   1551–1580.
3. MacKinnon, J.G. (2010). "Critical Values for Cointegration Tests." Queen's
   Economics Department Working Paper No. 1227.
4. Benjamini, Y. and Hochberg, Y. (1995). "Controlling the False Discovery Rate:
   a Practical and Powerful Approach to Multiple Testing." *JRSS-B* 57(1),
   289–300.
5. Benjamini, Y. and Yekutieli, D. (2001). "The Control of the False Discovery
   Rate in Multiple Testing under Dependency." *Annals of Statistics* 29(4),
   1165–1188.
6. Storey, J.D. (2002). "A Direct Approach to False Discovery Rates." *JRSS-B*
   64(3), 479–498.
7. Marriott, F.H.C. and Pope, J.A. (1954). "Bias in the Estimation of
   Autocorrelations." *Biometrika* 41(3/4), 390–402.
8. Bertram, W.K. (2010). "Analytic Solutions for Optimal Statistical Arbitrage
   Trading." *Physica A* 389(11), 2234–2243.
9. Bailey, D.H. and López de Prado, M. (2014). "The Deflated Sharpe Ratio."
   *Journal of Portfolio Management* 40(5), 94–107.
10. Lo, A.W. (2002). "The Statistics of Sharpe Ratios." *Financial Analysts
    Journal* 58(4), 36–52.
11. Gatev, E., Goetzmann, W.N. and Rouwenhorst, K.G. (2006). "Pairs Trading:
    Performance of a Relative-Value Arbitrage Rule." *Review of Financial
    Studies* 19(3), 797–827.
12. Chan, E.P. (2013). *Algorithmic Trading: Winning Strategies and Their
    Rationale*, Ch. 3. (The Kalman hedge-ratio parameterisation, modified here.)
13. Newey, W.K. and West, K.D. (1987). "A Simple, Positive Semi-Definite,
    Heteroskedasticity and Autocorrelation Consistent Covariance Matrix."
    *Econometrica* 55(3), 703–708.
