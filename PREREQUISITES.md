# Prerequisites — what you need to know to read this repo

Written for a smart reader with no finance background. If you can read a
scatterplot and remember what a standard deviation is, you have enough to start.

---

## 1. The idea, in one paragraph

Some pairs of companies are economically tied together — two S&P 500 index
funds, two gold miners, two oil majors. Their share prices wander up and down
unpredictably, but the *gap* between them should not wander forever: if one
tracker drifts 5% above the other, something is wrong, and it will probably
close. A pairs trade bets on exactly that: when the gap is unusually wide, buy
the cheap side, sell the expensive side, and wait for it to narrow. The hard
part is not the trade. The hard part is deciding **which pairs actually have
that property**, because if you test hundreds of candidate pairs at once, some
of them will look like they have it purely by luck. This project builds the
whole pipeline — the statistical test, the hedge ratio, the timing rule, the
backtest with real costs — and then spends most of its effort on the question of
whether anything it found is real.

---

## 2. The analogy

Imagine a room of 528 people each flipping a coin 20 times. You announce in
advance: "anyone who gets 17 or more heads has a magic coin." That outcome has
about a 0.1% probability for a fair coin — so with 528 people you expect roughly
half a person to hit it by chance. If two people do, you have a story to tell,
but you do not have a magic coin.

Now make the threshold looser: "anyone who gets 14 or more heads." That is a 5%
event, so you expect **26 people** to clear it with completely ordinary coins.
If you then announce 27 winners and write a fund pitch about them, you have
discovered nothing except the number 528 × 5%.

That is exactly what a pairs-trading screen over 33 tickers does. 33 tickers
make 528 possible pairs; each pair gets a statistical test; each test has a 5%
false-positive rate by design. This repo's central exhibit is the comparison
between how many pairs the screen finds and how many it *should* find if nothing
were there at all.

---

## 3. Concepts you need, in dependency order

### 3.1 A random walk (and why prices are one)

A random walk is a series where tomorrow equals today plus an unpredictable
shock: `P(t+1) = P(t) + noise`. It has no tendency to return anywhere. Its
variance grows without bound, and any two independent random walks will
occasionally look strongly related over a finite sample purely by accident —
this is called **spurious regression**, and it is the reason you cannot just
regress one stock price on another and read off an R².

*Why it matters here:* share prices behave close enough to random walks that
every statistical tool in this repo is designed around that assumption.

### 3.2 Stationarity

A series is stationary if its statistical properties don't drift: it has a level
it returns to, and a variance that doesn't grow. A random walk is *not*
stationary. The difference between "wanders forever" and "returns to a level" is
the single distinction the whole project turns on.

*Why it matters:* a tradeable spread is a stationary series. A non-tradeable one
is a random walk in disguise.

### 3.3 Cointegration

Two random walks are **cointegrated** if some fixed combination of them is
stationary. Neither price returns to any level, but `price_A − β × price_B`
does. That β is the *hedge ratio*: how many shares of B you need per share of A
for the combination to be the stable thing.

*Why it matters:* this is the formal statement of "these two move together", and
it is what the screen tests for.

### 3.4 Unit root tests and the Engle–Granger procedure

To test cointegration you fit `A = α + β·B + residual` and then ask whether the
residual is stationary. The test for stationarity is an **augmented
Dickey–Fuller (ADF)** test, which fits `Δresidual = γ·residual(t−1) + ...` and
asks whether γ is convincingly negative — meaning the residual is pulled back
toward zero.

The subtlety, and it is a big one: because β was *estimated* rather than known,
the usual ADF critical values are wrong and far too generous. The correct
distribution depends on how many variables were in the first-stage regression.
This repo uses MacKinnon's cointegration critical values, not the plain ADF ones.

*Why it matters:* using the wrong table is the most common quiet error in pairs
trading write-ups, and it inflates the number of "cointegrated" pairs found.

### 3.5 p-values and multiple comparisons

A **p-value** answers: "if there were no effect at all, how likely is a result
at least this extreme?" A p-value below 0.05 is conventionally "significant" —
which means, by construction, that 5% of tests on pure noise will be significant.

Run one test and that is a reasonable risk. Run 528 and you should expect ~26
false discoveries. Fixes:

* **Bonferroni** — test each hypothesis at 0.05/528 instead. Controls the chance
  of even *one* false discovery; extremely conservative.
* **Benjamini–Hochberg (BH)** — controls the expected *fraction* of your
  discoveries that are false. Much more powerful, and the right target if you
  are building a book of twenty pairs and can tolerate three being noise.
* **Benjamini–Yekutieli (BY)** — BH with an extra penalty that stays valid when
  the tests are dependent (they are here: every pair containing SPY shares a
  price series with 32 other pairs).

*Why it matters:* this is the differentiator of the project. The interface lets
you switch the correction on and off and watch discoveries appear and vanish.

### 3.6 The Kalman filter

An algorithm that tracks a quantity you cannot observe directly (here: today's
hedge ratio β) by combining a prediction with each new observation, weighting
them by how uncertain each is. Instead of assuming β is fixed for fifteen years,
it lets β drift and updates it daily.

Crucially it is **causal**: its estimate at time *t* uses only data up to *t*.
That property is what makes it safe to use in a backtest.

*Why it matters:* the relationship between two companies is not constant, and a
fixed hedge ratio estimated on the whole sample uses information from the future.

### 3.7 The Ornstein–Uhlenbeck process

The continuous-time model of a series that gets pulled back to a mean:

    change in X = κ × (μ − X) × dt + σ × noise

κ is the pull strength. Its most useful transformation is the **half-life**,
`ln 2 / κ`: how long a dislocation takes to decay halfway back. A half-life of
10 days is a strategy; a half-life of 3 years is a random walk with a good story.

*Why it matters:* fitting this model to a spread turns "when should I trade?"
from an opinion into a calculation.

### 3.8 z-score

How many standard deviations a value sits from its mean. The strategy trades
when the spread's z-score exceeds a threshold, so "enter at 2" means "enter when
the gap is twice as wide as normal".

### 3.9 Transaction costs, slippage and borrow

* **Commission** — what the broker charges.
* **Slippage** — the difference between the price you saw and the price you got.
* **Stock borrow** — to sell a share you don't own, you must borrow it, and the
  lender charges a fee per day. Weekends count.

All three are charged in this backtest. A pairs trade touches two legs and pays
on the way in and the way out, so a "5 basis point" assumption is really 20 bp
per round trip, and a basis point is 0.01%.

*Why it matters:* the difference between a strategy and a chart is usually the
cost column.

### 3.10 Look-ahead bias

Using information in a backtest that you would not have had at the time. The
worst version here is subtle: deciding to trade based on today's closing price
*and assuming you traded at that same closing price*. You did not have that
price when you decided. Shifting the fill by one day is worth more Sharpe than
any modelling choice in this repo, and the "Break it" tab measures exactly how
much.

### 3.11 Sharpe ratio (and its standard error)

Average return divided by volatility, annualised. Higher is better; above 2 for
a daily equity strategy is extraordinary and usually wrong.

The part that gets left out: a Sharpe ratio computed from T years of data has a
standard error of roughly `sqrt((1 + SR²/2)/T)`. Over 15 years that is about
0.26. **Two strategies whose Sharpes differ by less than that are the same
strategy.** Every Sharpe in this repo is quoted with its standard error.

### 3.12 The deflated Sharpe ratio

If you try 528 strategies and report the best one, its Sharpe is not an estimate
of its edge — it is the maximum of 528 noisy draws, and the maximum of noise is
positive. The deflated Sharpe ratio computes the probability that the winner's
true edge is above zero *given* how many things were tried.

---

## 4. Glossary

| Term | Meaning |
|---|---|
| α (alpha) | In the regression, the intercept. In testing, the significance threshold (0.05). |
| β (beta) | The hedge ratio: units of B held per unit of A. |
| κ (kappa) | Mean-reversion speed in the OU model. |
| μ (mu) | The long-run level the spread reverts to. |
| σ (sigma) | Volatility. σ_eq is the spread's long-run standard deviation. |
| φ (phi) | The AR(1) coefficient, `exp(−κ dt)`. Between 0 and 1 means mean-reverting. |
| π₀ (pi-zero) | Storey's estimate of the fraction of tested hypotheses that are truly null. |
| ADF | Augmented Dickey–Fuller test for a unit root. |
| AR(1) | A series where today = φ × yesterday + noise. |
| bp (basis point) | 0.01%. 20 bp = 0.2%. |
| CAGR | Compound annual growth rate. |
| Engle–Granger | Two-step cointegration test: regress, then test the residual. |
| FDR | False discovery rate: the expected fraction of discoveries that are false. |
| FWER | Family-wise error rate: the probability of *any* false discovery. |
| Half-life | `ln 2 / κ`; time for a dislocation to decay halfway. |
| Hurst exponent | Below 0.5 suggests mean reversion, 0.5 is a random walk, above suggests trending. |
| Johansen test | A cointegration test that treats both series symmetrically and can find more than one relationship. |
| Look-ahead bias | Using information the strategy would not have had at the time. |
| MacKinnon critical values | The correct thresholds for a unit-root test on an *estimated* residual. |
| Max drawdown | The worst peak-to-trough loss along the equity curve. |
| Newey–West | A standard-error formula that allows for autocorrelated returns. |
| Sharpe ratio | Annualised return divided by annualised volatility. |
| Spread | `log P_A − β log P_B`; the thing that is supposed to mean-revert. |
| Variance ratio | Compares variance at two horizons; below 1 indicates mean reversion. |
| z-score | Distance from the mean, in standard deviations. |

---

## 5. Prerequisite maths, honestly labelled

**Essential:**

* Mean, standard deviation, correlation.
* What a linear regression estimates and what a residual is.
* The idea of a p-value — not the derivation, just the definition in §3.5.
* Logarithms: prices are used in logs throughout, because a log difference is a
  percentage return and that makes a $40 stock comparable to a $400 one.

**Useful but skippable on a first pass:**

* Matrix algebra, for the Johansen test and the Kalman filter's update equations.
* Stochastic differential equations, for the OU process. You can read the
  half-life interpretation and skip the calculus entirely.
* First-passage-time theory. `DEEP_DIVE.md` derives the two integrals used to
  place the trading bands; the *result* (wider bands mean rarer, slower trades)
  is the intuition, and the derivation is optional.

**Not needed at all:** measure theory, Itô calculus beyond notation, and any
option pricing.

---

## 6. Learn more — specific, free, chapter-level

1. **Hamilton, *Time Series Analysis*, Ch. 17–19** — the canonical treatment of
   unit roots and cointegration. Dense, but §17.4 on Dickey–Fuller distributions
   is the source for why the critical values differ.
2. **Engle & Granger (1987), "Co-integration and Error Correction"** —
   *Econometrica* 55(2). The original paper; readable, and short.
3. **Benjamini & Hochberg (1995), "Controlling the False Discovery Rate"** —
   *JRSS-B* 57(1). Twelve pages, and the procedure is three lines of code.
4. **Bailey & López de Prado (2014), "The Deflated Sharpe Ratio"** — *Journal of
   Portfolio Management* 40(5). The best short explanation of why backtest
   selection inflates performance.
5. **Bertram (2010), "Analytic Solutions for Optimal Statistical Arbitrage
   Trading"** — *Physica A* 389. Where the band optimisation comes from.
6. **Roger Labbe, *Kalman and Bayesian Filters in Python*** (free on GitHub) —
   Ch. 4 and 8 build the exact filter used here, in code, with pictures.

---

## 7. How to read the rest of this repo

1. **This file**, which you have just finished.
2. **`docs/index.html`** — double-click it. Start on "The screen" and switch the
   correction from Benjamini–Hochberg to "None"; that one control is the whole
   argument. Then go to "Break it" and press the three red buttons.
3. **`README.md`** — the headline numbers and the design decisions.
4. **`DEEP_DIVE.md`** — the mathematics, the implementation choices, and the
   validation evidence. Written for someone who already knows the finance.
5. **`notebooks/statarb_story.ipynb`** — the same argument as a runnable
   narrative, top to bottom.
6. **`src/`** — the library. Start with `models/cointegration.py`, then
   `models/multiple_testing.py`, then `backtest/pairs.py`. Every module's
   docstring explains why it exists, not what it does.
