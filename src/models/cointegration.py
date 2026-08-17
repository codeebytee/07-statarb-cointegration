"""Engle-Granger and Johansen, both written out rather than wrapped.

Two tests that answer nearly the same question by very different routes, and
the disagreements between them are informative:

* **Engle-Granger** regresses one log price on the other, then asks whether the
  residual has a unit root. It is a two-step estimator, so the first step's
  error contaminates the second, and - the part that matters for a *pair* - the
  answer depends on which series you put on the left. Regressing A on B and B
  on A gives two different residuals and two different p-values. Running only
  one direction, as most pairs code does, is a silent coin flip.

* **Johansen** is a maximum-likelihood reduced-rank regression on the VAR. It
  treats the two series symmetrically, tests the *rank* of the long-run matrix
  rather than the stationarity of one constructed residual, and gives the
  cointegrating vector as an eigenvector. It is the better test and the harder
  one to explain, which is roughly why the literature runs Engle-Granger.

The screen requires both to agree. That is deliberately conservative: it cuts
the candidate set hard, and cutting the candidate set is the entire point when
the multiple-testing panel is about to show what 528 simultaneous tests do to a
5% threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .unitroot import ADFResult, adf, hurst_exponent, ols, variance_ratio


# --------------------------------------------------------------------------
# Engle-Granger
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class EGResult:
    """One direction of the two-step procedure: ``y = alpha + beta x + resid``."""

    y_name: str
    x_name: str
    alpha: float
    beta: float
    resid: np.ndarray
    adf: ADFResult
    nobs: int

    @property
    def stat(self) -> float:
        return self.adf.stat

    @property
    def pvalue(self) -> float:
        return self.adf.pvalue

    @property
    def half_life(self) -> float:
        return self.adf.half_life


def engle_granger(y: np.ndarray, x: np.ndarray, *, y_name: str = "y",
                  x_name: str = "x", max_lags: int = 12, trend: str = "c",
                  ic: str = "bic") -> EGResult:
    """One-direction Engle-Granger on log prices.

    The ADF on the residual is run with ``n_series=2``, which is the whole
    reason this function exists instead of two lines of calling code. See the
    module docstring of ``unitroot``.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if len(y) != len(x):
        raise ValueError("series must be the same length")

    if trend == "c":
        X = np.column_stack([x, np.ones(len(x))])
    elif trend == "ct":
        X = np.column_stack([x, np.ones(len(x)), np.arange(1.0, len(x) + 1.0)])
    elif trend in ("n", "nc"):
        X = x[:, None]
    else:
        raise ValueError(f"unknown trend {trend!r}")

    res = ols(y, X)
    beta = float(res.beta[0])
    alpha = float(res.beta[1]) if trend in ("c", "ct") else 0.0
    # The residual is tested with no further deterministic terms: the
    # cointegrating regression already removed the mean, so re-fitting a
    # constant in the ADF would be estimating a parameter known to be zero and
    # would cost a degree of freedom for nothing.
    a = adf(res.resid, max_lags=max_lags, regression="n", n_series=2,
            pvalue_regression=trend, ic=ic)
    return EGResult(y_name=y_name, x_name=x_name, alpha=alpha, beta=beta,
                    resid=res.resid, adf=a, nobs=res.nobs)


@dataclass(frozen=True)
class EGPair:
    """Both directions, plus the rule for choosing between them."""

    forward: EGResult          # a on b
    reverse: EGResult          # b on a
    chosen: str                # "forward" | "reverse"

    @property
    def best(self) -> EGResult:
        return self.forward if self.chosen == "forward" else self.reverse

    @property
    def pvalue(self) -> float:
        """The *conservative* p-value: the larger of the two directions.

        Taking the smaller one is choosing the more favourable of two tests and
        then reporting it as though it were the only test run. That is a
        multiple comparison with n=2 hiding inside every single pair, on top of
        the 528 across pairs.
        """
        return max(self.forward.pvalue, self.reverse.pvalue)

    @property
    def pvalue_optimistic(self) -> float:
        return min(self.forward.pvalue, self.reverse.pvalue)

    @property
    def direction_gap(self) -> float:
        """How much the answer depends on which way round the regression ran."""
        return abs(self.forward.pvalue - self.reverse.pvalue)


def engle_granger_pair(a: np.ndarray, b: np.ndarray, *, a_name: str = "a",
                       b_name: str = "b", max_lags: int = 12, trend: str = "c",
                       ic: str = "bic") -> EGPair:
    """Run both directions and pick the one whose residual is *less* variable.

    The tie-break is deliberately not "whichever has the lower p-value". It is
    the direction with the smaller residual variance relative to the dependent
    variable's variance - i.e. the better-specified regression - which is a
    choice made without looking at the test outcome.
    """
    fwd = engle_granger(a, b, y_name=a_name, x_name=b_name,
                        max_lags=max_lags, trend=trend, ic=ic)
    rev = engle_granger(b, a, y_name=b_name, x_name=a_name,
                        max_lags=max_lags, trend=trend, ic=ic)
    fwd_ratio = float(np.var(fwd.resid) / max(np.var(a), 1e-300))
    rev_ratio = float(np.var(rev.resid) / max(np.var(b), 1e-300))
    chosen = "forward" if fwd_ratio <= rev_ratio else "reverse"
    return EGPair(forward=fwd, reverse=rev, chosen=chosen)


# --------------------------------------------------------------------------
# Johansen
# --------------------------------------------------------------------------

# Asymptotic critical values for the trace and maximum-eigenvalue statistics,
# case "constant in the cointegrating relation" (det_order = 0), indexed by
# n - r. Only n - r in {1, 2} is needed for a bivariate system. Source:
# Osterwald-Lenum (1992), reproduced in MacKinnon-Haug-Michelis (1999);
# tests/test_cointegration.py pins these against statsmodels' own tables.
_TRACE_CV: Dict[int, Tuple[float, float, float]] = {   # 90%, 95%, 99%
    1: (2.7055, 3.8415, 6.6349),
    2: (13.4294, 15.4943, 19.9349),
}
_MAXEIG_CV: Dict[int, Tuple[float, float, float]] = {
    1: (2.7055, 3.8415, 6.6349),
    2: (12.2971, 14.2639, 18.5200),
}


@dataclass(frozen=True)
class JohansenResult:
    eigenvalues: np.ndarray        # descending
    eigenvectors: np.ndarray       # columns match eigenvalues, S11-normalised
    trace_stat: np.ndarray         # index r = 0, 1, ...  H0: rank <= r
    maxeig_stat: np.ndarray
    trace_crit: np.ndarray         # shape (n, 3) at 90/95/99
    maxeig_crit: np.ndarray
    nobs: int
    lags: int
    det_order: int

    def rank(self, level: int = 1) -> int:
        """Sequential trace test: the first ``r`` that fails to reject.

        ``level`` indexes the critical-value column, 0/1/2 = 90/95/99%.
        """
        n = len(self.trace_stat)
        for r in range(n):
            if self.trace_stat[r] < self.trace_crit[r, level]:
                return r
        return n

    @property
    def vector(self) -> np.ndarray:
        """The leading cointegrating vector, normalised so the first entry is 1.

        In a pair this makes the second entry ``-beta``, directly comparable to
        the Engle-Granger slope.
        """
        v = self.eigenvectors[:, 0]
        return v / v[0] if abs(v[0]) > 1e-12 else v

    @property
    def beta(self) -> float:
        v = self.vector
        return float(-v[1]) if len(v) > 1 else float("nan")


def johansen(Y: np.ndarray, lags: int = 1, det_order: int = 0) -> JohansenResult:
    """Maximum-likelihood cointegration rank test (Johansen 1988, 1991).

    ``Y`` is (T, n) in levels. ``lags`` is the number of lagged *differences* in

        dY_t = Pi Y_{t-1} + sum_{i=1..p} Gamma_i dY_{t-i} + mu + e_t

    ``det_order`` follows the statsmodels convention: -1 none, 0 constant. The
    linear-trend case is rejected rather than approximated: it needs its own
    critical-value table, and a test that reports numbers against the wrong
    table is worse than one that refuses. Two log prices that need a
    deterministic trend to cointegrate are not a pair trade anyway - the trend
    is a drift you would be short of forever.

    The mechanics, because this is where the implementation is non-obvious.
    Concentrate the short-run dynamics out by regressing both ``dY_t`` and
    ``Y_{t-1}`` on the lagged differences (and the deterministic terms), keeping
    the residuals ``R0`` and ``R1``. The concentrated likelihood then depends on
    ``Pi`` only through the canonical correlations between ``R0`` and ``R1``,
    and maximising it is the generalised eigenproblem

        |lambda S11 - S10 S00^-1 S01| = 0.

    Rather than solve that unsymmetric problem directly, factor ``S11 = L L'``
    by Cholesky and solve the *symmetric* problem in ``L^-1 S10 S00^-1 S01
    L^-T``. Same eigenvalues, but ``eigh`` on a symmetric matrix cannot return
    complex eigenvalues from rounding noise, which the unsymmetric solver can
    and does when the two series are nearly collinear - and two share classes of
    the same index are exactly that case.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2:
        raise ValueError("Y must be (T, n)")
    if det_order not in (-1, 0):
        raise ValueError("det_order must be -1 or 0; see the docstring")
    T_all, n = Y.shape
    p = int(lags)
    if T_all - p - 1 <= n + 2:
        raise ValueError("not enough observations for this lag order")

    dY = np.diff(Y, axis=0)                 # length T_all - 1
    Z0 = dY[p:]                              # dY_t
    Z1 = Y[p:-1]                             # Y_{t-1}
    T = len(Z0)

    z2_cols = []
    for i in range(1, p + 1):
        z2_cols.append(dY[p - i:len(dY) - i])
    if det_order >= 0:
        z2_cols.append(np.ones((T, 1)))
    if det_order >= 1:
        z2_cols.append(np.arange(1.0, T + 1.0).reshape(-1, 1))

    if z2_cols:
        Z2 = np.hstack(z2_cols)
        # Residualise by least squares; lstsq handles a rank-deficient Z2
        # (which happens when p=0 and det_order=-1 leaves it empty).
        c0 = np.linalg.lstsq(Z2, Z0, rcond=None)[0]
        c1 = np.linalg.lstsq(Z2, Z1, rcond=None)[0]
        R0, R1 = Z0 - Z2 @ c0, Z1 - Z2 @ c1
    else:
        R0, R1 = Z0, Z1

    S00 = R0.T @ R0 / T
    S01 = R0.T @ R1 / T
    S11 = R1.T @ R1 / T

    # Symmetrised generalised eigenproblem, per the docstring.
    jitter = 1e-12 * float(np.trace(S11)) / n
    L = np.linalg.cholesky(S11 + jitter * np.eye(n))
    Linv = np.linalg.solve(L, np.eye(n))
    M = Linv @ S01.T @ np.linalg.solve(S00, S01) @ Linv.T
    M = 0.5 * (M + M.T)
    lam, W = np.linalg.eigh(M)
    order = np.argsort(lam)[::-1]
    lam = np.clip(lam[order], 0.0, 1.0 - 1e-15)
    vecs = Linv.T @ W[:, order]

    trace = np.array([-T * np.sum(np.log1p(-lam[r:])) for r in range(n)])
    maxeig = np.array([-T * np.log1p(-lam[r]) for r in range(n)])

    tcv = np.array([_TRACE_CV.get(n - r, (np.nan,) * 3) for r in range(n)])
    mcv = np.array([_MAXEIG_CV.get(n - r, (np.nan,) * 3) for r in range(n)])
    return JohansenResult(eigenvalues=lam, eigenvectors=vecs, trace_stat=trace,
                          maxeig_stat=maxeig, trace_crit=tcv, maxeig_crit=mcv,
                          nobs=T, lags=p, det_order=det_order)


# --------------------------------------------------------------------------
# the per-pair summary the screen and the app both consume
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PairDiagnostics:
    a: str
    b: str
    beta_eg: float                 # hedge ratio from the chosen EG direction
    alpha_eg: float
    beta_joh: float
    eg_stat: float
    eg_pvalue: float               # conservative (max of the two directions)
    eg_pvalue_optimistic: float
    eg_direction: str
    eg_direction_gap: float
    joh_trace: float               # H0: rank = 0
    joh_trace_crit95: float
    joh_rejects95: bool
    joh_maxeig: float
    half_life: float
    hurst: float
    var_ratio: float
    var_ratio_z: float
    spread_sd: float               # in log units
    crossings_per_year: int
    nobs: int
    lags: int
    extras: Dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.a}/{self.b}"


def all_pairs_of(n: int) -> list:
    """Index pairs for an ``n``-series panel, same ordering as
    ``utils.config.all_pairs``. Used by the null experiment, which has no
    tickers to name."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def zero_crossings(x: np.ndarray, level: Optional[float] = None) -> int:
    """How many times the series crosses its mean.

    A spread with a beautiful ADF p-value and four crossings in fifteen years
    is not a trading opportunity, it is a slow drift that happened to end where
    it started. This is the cheapest guard against that and it is applied as a
    hard filter, not a tiebreak.
    """
    x = np.asarray(x, dtype=float).ravel()
    c = np.mean(x) if level is None else level
    s = np.sign(x - c)
    s = s[s != 0]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] != s[:-1]))


def diagnose_pair(la: np.ndarray, lb: np.ndarray, a: str, b: str, *,
                  max_lags: int = 12, trend: str = "c", johansen_lags: int = 1,
                  johansen_det: int = 0, trading_days: int = 252,
                  ic: str = "bic") -> PairDiagnostics:
    """Everything the screen needs about one pair, from log prices."""
    la = np.asarray(la, dtype=float).ravel()
    lb = np.asarray(lb, dtype=float).ravel()
    eg = engle_granger_pair(la, lb, a_name=a, b_name=b, max_lags=max_lags,
                            trend=trend, ic=ic)
    best = eg.best
    # The hedge ratio always comes from the a-on-b regression, whichever
    # direction won the p-value tie-break. Inverting the reverse regression's
    # slope would be tempting and wrong: OLS attenuates toward zero, so 1/beta
    # from the b-on-a fit is biased *up* relative to the a-on-b fit, and the
    # true value sits between them. On the synthetic pair in the test suite the
    # gap is 1.50 against 1.65. Since the backtest trades ``a - beta * b``, the
    # reported beta has to be the one that spread is built from.
    beta_eg, alpha_eg = eg.forward.beta, eg.forward.alpha
    spread = la - beta_eg * lb - alpha_eg

    try:
        jo = johansen(np.column_stack([la, lb]), lags=johansen_lags,
                      det_order=johansen_det)
        joh_trace = float(jo.trace_stat[0])
        joh_maxeig = float(jo.maxeig_stat[0])
        joh_crit = float(jo.trace_crit[0, 1])
        beta_joh = jo.beta
    except (np.linalg.LinAlgError, ValueError):
        joh_trace = joh_maxeig = beta_joh = float("nan")
        joh_crit = float(_TRACE_CV[2][1])

    vr, vrz = variance_ratio(spread, q=10)
    years = max(len(spread) / trading_days, 1e-9)
    return PairDiagnostics(
        a=a, b=b, beta_eg=float(beta_eg), alpha_eg=float(alpha_eg),
        beta_joh=float(beta_joh),
        eg_stat=float(best.stat), eg_pvalue=float(eg.pvalue),
        eg_pvalue_optimistic=float(eg.pvalue_optimistic),
        eg_direction=eg.chosen, eg_direction_gap=float(eg.direction_gap),
        joh_trace=joh_trace, joh_trace_crit95=joh_crit,
        joh_rejects95=bool(joh_trace > joh_crit),
        joh_maxeig=joh_maxeig,
        half_life=float(best.half_life), hurst=hurst_exponent(spread),
        var_ratio=vr, var_ratio_z=vrz,
        spread_sd=float(np.std(spread, ddof=1)),
        crossings_per_year=int(round(zero_crossings(spread) / years)),
        nobs=int(len(la)), lags=int(best.adf.lags))


def screen_pairs(log_prices, pairs: Sequence[Tuple[str, str]], *,
                 max_lags: int = 12, trend: str = "c", johansen_lags: int = 1,
                 johansen_det: int = 0, trading_days: int = 252,
                 ic: str = "bic", progress_every: int = 0):
    """Run ``diagnose_pair`` over every candidate. Returns a list, not a frame,
    so the caller decides how to tabulate it."""
    out = []
    cols = {c: np.asarray(log_prices[c], dtype=float) for c in log_prices}
    for i, (a, b) in enumerate(pairs):
        out.append(diagnose_pair(cols[a], cols[b], a, b, max_lags=max_lags,
                                 trend=trend, johansen_lags=johansen_lags,
                                 johansen_det=johansen_det,
                                 trading_days=trading_days, ic=ic))
        if progress_every and (i + 1) % progress_every == 0:
            print(f"    screened {i + 1}/{len(pairs)} pairs")
    return out


__all__ = ["EGResult", "EGPair", "engle_granger", "engle_granger_pair",
           "JohansenResult", "johansen", "PairDiagnostics", "diagnose_pair",
           "screen_pairs", "zero_crossings"]
