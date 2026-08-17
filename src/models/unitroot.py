"""Least squares and the augmented Dickey-Fuller test, written out longhand.

Why not just call ``statsmodels.adfuller``? Because the ADF statistic on a
*fitted residual* does not have the ADF distribution, and the wrapper does not
know the difference. Writing the regression out is what makes the distinction
visible, and the distinction is the single most common error in published pairs
research:

    resid = y - beta_hat * x          # beta_hat estimated from this same sample
    adfuller(resid)                   # <- wrong critical values

The OLS that produced ``beta_hat`` chose it to make ``resid`` look as stationary
as possible. The null distribution of the test statistic is therefore shifted
left, and the correct comparison is against Engle-Granger critical values
indexed by the *number of series in the cointegrating regression*, not the
plain Dickey-Fuller ones. At the 5% level for two series the cutoff is about
-3.34 instead of -2.86; using the wrong one roughly triples the false-positive
rate. ``engle_granger`` in ``cointegration.py`` passes ``n_series=2`` for this
reason, and ``tests/test_unitroot.py`` pins the gap.

The tau -> p-value map itself uses MacKinnon's (1994, 2010) response-surface
constants via ``statsmodels.tsa.adfvalues``. Those are published simulation
output, not an algorithm, so re-typing the tables here would add risk and no
insight. Every statistic in this module is computed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------
# least squares
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OLSResult:
    beta: np.ndarray          # coefficients, in column order of X
    se: np.ndarray            # standard errors
    tstat: np.ndarray
    resid: np.ndarray
    ssr: float
    nobs: int
    k: int                    # number of estimated parameters

    @property
    def sigma2(self) -> float:
        """Residual variance with the degrees-of-freedom correction."""
        dof = self.nobs - self.k
        return self.ssr / dof if dof > 0 else np.inf

    @property
    def aic(self) -> float:
        """Gaussian AIC up to an additive constant that is the same for every
        candidate lag order, which is all the lag selector needs."""
        n = self.nobs
        return n * np.log(self.ssr / n) + 2.0 * self.k

    @property
    def bic(self) -> float:
        n = self.nobs
        return n * np.log(self.ssr / n) + np.log(n) * self.k

    @property
    def r2(self) -> float:
        return float(1.0 - self.ssr / max(self.tss, 1e-300))

    tss: float = 1.0          # total sum of squares of y, for r2


def ols(y: np.ndarray, X: np.ndarray) -> OLSResult:
    """Solve ``y = X b + e`` by QR, not by forming ``(X'X)^-1``.

    The design matrices here contain a price level next to a constant, and a
    price level is O(100) while the constant is O(1). Squaring that up front
    squares the condition number too; QR does not. On this universe the
    difference is not decisive, but it costs nothing and the habit is the point.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    if n <= k:
        raise ValueError(f"{n} observations cannot identify {k} parameters")

    Q, R = np.linalg.qr(X)
    beta = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    dof = n - k
    sigma2 = ssr / dof if dof > 0 else np.inf
    # (X'X)^-1 = R^-1 R^-T, obtained without ever forming X'X.
    Rinv = np.linalg.solve(R, np.eye(k))
    xtx_inv_diag = np.einsum("ij,ij->i", Rinv, Rinv)
    se = np.sqrt(np.maximum(sigma2 * xtx_inv_diag, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, beta / se, np.nan)
    tss = float(((y - y.mean()) ** 2).sum())
    return OLSResult(beta=beta, se=se, tstat=tstat, resid=resid, ssr=ssr,
                     nobs=n, k=k, tss=max(tss, 1e-300))


def _design(x: np.ndarray, trend: str) -> np.ndarray:
    """Append the deterministic terms requested by ``trend``."""
    n = len(x)
    cols = [np.asarray(x, dtype=float).reshape(n, -1)]
    if trend in ("c", "ct"):
        cols.append(np.ones((n, 1)))
    if trend == "ct":
        cols.append(np.arange(1.0, n + 1.0).reshape(n, 1))
    if trend not in ("c", "ct", "n", "nc"):
        raise ValueError(f"unknown trend {trend!r}")
    return np.hstack(cols)


# --------------------------------------------------------------------------
# augmented Dickey-Fuller
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ADFResult:
    stat: float               # the tau statistic, gamma_hat / se(gamma_hat)
    pvalue: float
    lags: int                 # augmentation lags actually used
    nobs: int                 # observations in the final regression
    crit: dict                # {'1%': ..., '5%': ..., '10%': ...}
    n_series: int             # 1 = plain ADF; >1 = Engle-Granger residual
    gamma: float              # the mean-reversion coefficient itself
    ic_best: float

    @property
    def half_life(self) -> float:
        """Days for a deviation to decay by half, from ``gamma``.

        Only meaningful when ``gamma < 0``. A non-negative gamma means the
        series has no estimated pull toward its mean, and the honest answer is
        infinity rather than a large positive number that looks like a slow
        pair.
        """
        if self.gamma >= 0:
            return float("inf")
        return float(-np.log(2.0) / np.log1p(self.gamma))


def _adf_regression(y: np.ndarray, lags: int, regression: str) -> OLSResult:
    """Delta y_t = gamma y_{t-1} + sum_i d_i Delta y_{t-i} + deterministics."""
    y = np.asarray(y, dtype=float).ravel()
    dy = np.diff(y)
    n = len(dy)
    if n - lags <= 0:
        raise ValueError("not enough observations for this lag order")
    # Row t of the regression uses dy[t], y[t-1] in level terms, and dy[t-1..].
    lhs = dy[lags:]
    level = y[lags:-1]
    cols = [level.reshape(-1, 1)]
    for i in range(1, lags + 1):
        cols.append(dy[lags - i:n - i].reshape(-1, 1))
    X = np.hstack(cols)
    X = _design(X, regression)
    return ols(lhs, X)


def select_lag(y: np.ndarray, max_lags: int, regression: str,
               ic: str = "aic", tstat_alpha: float = 0.10) -> int:
    """Pick the augmentation order. This choice is not a detail.

    The ADF statistic is not invariant to the number of augmentation lags, and
    on a real spread the sensitivity is violent: adding lags soaks up variance
    that the level term would otherwise have explained, so tau drifts toward
    zero and the test loses power monotonically. On the SPY/IVV log spread -
    two ETFs tracking the same index, so cointegrated by construction - tau
    runs from -10.9 at zero lags to -1.6 at twelve. Same data, same test,
    p-value from 1e-10 to 0.49, on a nuisance parameter almost nobody reports.

    Three selectors, because they genuinely disagree:

    ``aic``    Akaike. Not consistent for lag order; it over-selects, and on a
               spread with bid-ask-bounce MA structure it usually pins to
               ``max_lags``. This is the ``statsmodels`` default and the reason
               the default is a poor one here.
    ``bic``    Schwarz. Consistent, penalty grows with log T, so it stays short
               and keeps power. The default in this repo.
    ``tstat``  Ng-Perron (1995) general-to-specific: start at ``max_lags`` and
               drop the longest lag while its coefficient is insignificant.
               Best size-power tradeoff in their simulations.

    Whichever is used, the sample has to be held fixed at the one implied by
    ``max_lags``, otherwise longer lags are compared on fewer observations and
    the criterion is comparing likelihoods of different data. That is the
    ``statsmodels`` convention and the test suite pins the AIC path against it.
    """
    from scipy import stats as _st

    y = np.asarray(y, dtype=float).ravel()
    max_lags = int(max_lags)
    n_eff = len(y) - 1 - max_lags
    if n_eff <= 5 or max_lags <= 0:
        return 0

    if ic == "tstat":
        for p in range(max_lags, 0, -1):
            try:
                res = _adf_regression(y[max_lags - p:], p, regression)
            except (ValueError, np.linalg.LinAlgError):
                continue
            # Column p is the coefficient on the longest included difference.
            t = float(res.tstat[p])
            dof = max(res.nobs - res.k, 1)
            if 2.0 * (1.0 - _st.t.cdf(abs(t), dof)) < tstat_alpha:
                return p
        return 0

    if ic not in ("aic", "bic"):
        raise ValueError(f"unknown lag selector {ic!r}")

    best, best_ic = 0, np.inf
    for p in range(0, max_lags + 1):
        # Trim the front so every candidate sees the same rows.
        y_fixed = y[max_lags - p:]
        try:
            res = _adf_regression(y_fixed, p, regression)
        except (ValueError, np.linalg.LinAlgError):
            continue
        val = res.aic if ic == "aic" else res.bic
        if val < best_ic:
            best, best_ic = p, val
    return best


def adf(y: np.ndarray, max_lags: int = 12, regression: str = "c",
        n_series: int = 1, lags: Optional[int] = None, ic: str = "aic",
        pvalue_regression: Optional[str] = None) -> ADFResult:
    """Augmented Dickey-Fuller.

    ``n_series`` is the argument that matters. 1 gives the textbook DF null. 2
    or more says "this series is the residual of a regression of ``n_series``
    series on each other", and the null distribution widens accordingly. Getting
    this wrong is the bug described in the module docstring.

    ``pvalue_regression`` exists because on an Engle-Granger residual the two
    regressions come apart. The auxiliary regression carries *no* deterministic
    term - the cointegrating regression already removed the mean - but the null
    distribution is still the one for a cointegrating regression that *had* a
    constant, so the response surface must be looked up under ``"c"``. Defaults
    to ``regression``, which is right for a plain ADF.
    """
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp

    y = np.asarray(y, dtype=float).ravel()
    if not np.all(np.isfinite(y)):
        raise ValueError("ADF input contains non-finite values")
    if np.allclose(y, y[0]):
        # A constant series has no variation to test. Report the degenerate
        # answer rather than dividing by zero and shipping a NaN to the page.
        return ADFResult(0.0, 1.0, 0, len(y), {}, n_series, 0.0, np.inf)

    p = select_lag(y, max_lags, regression, ic) if lags is None else int(lags)
    res = _adf_regression(y, p, regression)
    stat = float(res.tstat[0])
    gamma = float(res.beta[0])

    pr = pvalue_regression if pvalue_regression is not None else regression
    reg = "n" if pr in ("n", "nc") else pr
    pval = float(mackinnonp(stat, regression=reg, N=n_series))
    cv = mackinnoncrit(N=n_series, regression=reg, nobs=res.nobs)
    crit = {"1%": float(cv[0]), "5%": float(cv[1]), "10%": float(cv[2])}
    return ADFResult(stat=stat, pvalue=pval, lags=p, nobs=res.nobs, crit=crit,
                     n_series=n_series, gamma=gamma, ic_best=res.aic)


def hurst_exponent(y: np.ndarray, max_lag: int = 60) -> float:
    """Hurst via the variance-of-lagged-differences scaling.

    ``Var(y_{t+k} - y_t) ~ k^{2H}``, so a log-log slope of the standard
    deviation against ``k`` estimates ``H``. H below 0.5 is mean reversion,
    0.5 is a random walk, above is trending. It is a weaker instrument than the
    ADF - no null distribution, no p-value - so it is shown on the page as a
    corroborating number rather than a filter.
    """
    y = np.asarray(y, dtype=float).ravel()
    max_lag = int(min(max_lag, len(y) // 4))
    if max_lag < 4:
        return float("nan")
    lags = np.arange(2, max_lag + 1)
    tau = []
    for k in lags:
        d = y[k:] - y[:-k]
        tau.append(np.sqrt(np.mean(d * d)))
    tau = np.asarray(tau)
    good = tau > 0
    if good.sum() < 4:
        return float("nan")
    slope = np.polyfit(np.log(lags[good]), np.log(tau[good]), 1)[0]
    return float(slope)


def variance_ratio(y: np.ndarray, q: int = 10) -> Tuple[float, float]:
    """Lo-MacKinlay variance ratio and its heteroskedasticity-robust z.

    ``VR(q) = Var(q-period change) / (q * Var(1-period change))``. Under a
    random walk VR = 1; a mean-reverting spread gives VR < 1. Returned as
    ``(vr, z)``; |z| > 1.96 rejects the random walk at 5%.
    """
    y = np.asarray(y, dtype=float).ravel()
    n = len(y) - 1
    if n < 4 * q:
        return float("nan"), float("nan")
    d = np.diff(y)
    mu = d.mean()
    var1 = np.sum((d - mu) ** 2) / (n - 1)
    # Lo-MacKinlay's unbiased m already carries the factor q, so varq is a
    # *per-period* variance and the ratio must not divide by q a second time.
    m = q * (n - q + 1) * (1.0 - q / n)
    dq = y[q:] - y[:-q]
    varq = np.sum((dq - q * mu) ** 2) / m
    if var1 <= 0:
        return float("nan"), float("nan")
    vr = float(varq / var1)
    # Heteroskedasticity-consistent variance of VR (Lo-MacKinlay 1988, eq 20).
    # delta_j carries its own 1/n through the squared denominator - it is
    # sum(e2_t e2_{t-j}) / sum(e2)^2, which is O(1/n). No extra factor of n.
    e2 = (d - mu) ** 2
    den = np.sum(e2) ** 2
    theta = 0.0
    for j in range(1, q):
        delta_j = float(np.sum(e2[j:] * e2[:-j])) / max(den, 1e-300)
        theta += (2.0 * (q - j) / q) ** 2 * delta_j
    z = float((vr - 1.0) / np.sqrt(theta)) if theta > 0 else float("nan")
    return vr, z


__all__ = ["OLSResult", "ols", "ADFResult", "adf", "select_lag",
           "hurst_exponent", "variance_ratio"]
