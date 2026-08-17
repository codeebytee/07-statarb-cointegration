"""Performance statistics, with the standard errors attached.

A Sharpe ratio printed without its standard error invites a comparison it
cannot support. On ``T`` annual observations the estimator's standard error is
roughly ``sqrt((1 + SR^2/2) / T)``, so a 15-year daily backtest can resolve
about 0.26 in Sharpe. Two strategies inside that band are the same strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PerfStats:
    n_days: int
    years: float
    total_return: float
    cagr: float
    vol: float
    sharpe: float
    sharpe_se: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    skew: float
    kurtosis: float
    best_day: float
    worst_day: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def drawdown_curve(returns: Sequence[float]) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    return wealth / peak - 1.0


def max_drawdown(returns: Sequence[float]) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    return float(drawdown_curve(r).min())


def perf_stats(returns: Sequence[float], risk_free: float = 0.0,
               trading_days: int = 252) -> PerfStats:
    """``returns`` are simple daily returns, ``risk_free`` is annual."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return PerfStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                         0.0, 0.0, 0.0, 0.0)
    years = n / trading_days
    wealth = float(np.prod(1.0 + r))
    total = wealth - 1.0
    cagr = wealth ** (1.0 / years) - 1.0 if years > 0 and wealth > 0 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(trading_days)) if n > 1 else 0.0

    rf_daily = risk_free / trading_days
    ex = r - rf_daily
    sd = float(ex.std(ddof=1)) if n > 1 else 0.0
    sharpe = float(ex.mean() / sd * np.sqrt(trading_days)) if sd > 0 else 0.0
    # Lo (2002), iid case. Understates the error when returns autocorrelate,
    # which a mean-reverting strategy's do - so treat it as a lower bound.
    sharpe_se = float(np.sqrt((1.0 + 0.5 * sharpe ** 2) / years)) if years > 0 else 0.0

    down = ex[ex < 0]
    dsd = float(down.std(ddof=1)) if len(down) > 1 else 0.0
    sortino = float(ex.mean() / dsd * np.sqrt(trading_days)) if dsd > 0 else 0.0

    mdd = max_drawdown(r)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    nz = r[r != 0]
    hit = float((nz > 0).mean()) if len(nz) else 0.0
    mu, sd_r = r.mean(), r.std()
    skew = float(np.mean((r - mu) ** 3) / sd_r ** 3) if sd_r > 0 else 0.0
    kurt = float(np.mean((r - mu) ** 4) / sd_r ** 4 - 3.0) if sd_r > 0 else 0.0

    return PerfStats(n_days=n, years=float(years), total_return=float(total),
                     cagr=float(cagr), vol=vol, sharpe=sharpe,
                     sharpe_se=sharpe_se, sortino=sortino,
                     max_drawdown=float(mdd), calmar=calmar, hit_rate=hit,
                     skew=skew, kurtosis=kurt, best_day=float(r.max()),
                     worst_day=float(r.min()))


def deflated_sharpe(sharpe: float, n_trials: int, years: float,
                    skew: float = 0.0, kurtosis: float = 0.0) -> float:
    """Probability the observed Sharpe survives the number of trials that
    produced it (Bailey-Lopez de Prado, 2014).

    The expected maximum Sharpe from ``n_trials`` *independent and worthless*
    strategies is not zero, it is roughly
    ``sqrt(2 ln n_trials) / sqrt(T)``. A screen over 528 pairs that then reports
    the best one is exactly this situation, so the raw Sharpe of the winner has
    to clear that bar before it means anything. Returns a probability in [0, 1];
    below about 0.95 the result is not distinguishable from selection luck.
    """
    from scipy import stats

    if n_trials < 1 or years <= 0:
        return float("nan")
    T = years  # in annual units, matching the Sharpe
    gamma = 0.5772156649015329
    n = float(n_trials)
    if n > 1:
        e_max = ((1.0 - gamma) * stats.norm.ppf(1.0 - 1.0 / n)
                 + gamma * stats.norm.ppf(1.0 - 1.0 / (n * np.e)))
    else:
        e_max = 0.0
    sr0 = e_max / np.sqrt(T)
    denom = np.sqrt(max(1.0 - skew * sharpe + 0.25 * kurtosis * sharpe ** 2, 1e-12))
    z = (sharpe - sr0) * np.sqrt(T) / denom
    return float(stats.norm.cdf(z))


def newey_west_sharpe_se(returns: Sequence[float], lags: Optional[int] = None,
                         trading_days: int = 252) -> float:
    """Sharpe standard error that allows for autocorrelated returns.

    A pairs strategy holds a position for weeks, so its daily returns are far
    from independent and the iid formula understates the error. Uses a
    Newey-West long-run variance with a Bartlett kernel; the default bandwidth
    is the Andrews rule of thumb ``4 (T/100)^{2/9}``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 20:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    mu, sd = r.mean(), r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    sr_daily = mu / sd
    # Influence function of the daily Sharpe, then its long-run variance.
    g = (r - mu) / sd - 0.5 * sr_daily * (((r - mu) / sd) ** 2 - 1.0)
    gamma0 = float(np.mean(g * g))
    lrv = gamma0
    for k in range(1, lags + 1):
        cov = float(np.mean(g[k:] * g[:-k]))
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * cov
    lrv = max(lrv, 1e-16)
    return float(np.sqrt(lrv / T) * np.sqrt(trading_days))


__all__ = ["PerfStats", "perf_stats", "drawdown_curve", "max_drawdown",
           "deflated_sharpe", "newey_west_sharpe_se"]
