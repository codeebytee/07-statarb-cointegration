"""OLS and ADF, pinned against statsmodels and against known answers."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller

from src.models.unitroot import (adf, hurst_exponent, ols, select_lag,
                                 variance_ratio)


# --------------------------------------------------------------------------
# OLS
# --------------------------------------------------------------------------

def test_ols_recovers_exact_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=200), np.ones(200)])
    b = np.array([2.5, -1.25])
    r = ols(X @ b, X)
    assert np.allclose(r.beta, b, atol=1e-12)
    assert r.ssr < 1e-20
    assert r.r2 > 1 - 1e-12


def test_ols_standard_errors_match_normal_equations():
    rng = np.random.default_rng(1)
    n = 300
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n), np.ones(n)])
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.3, n)
    r = ols(y, X)
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv) * r.ssr / (n - 3))
    assert np.allclose(r.se, se, rtol=1e-10)
    assert np.allclose(r.tstat, r.beta / se, rtol=1e-10)


def test_ols_rejects_underdetermined_system():
    with pytest.raises(ValueError):
        ols(np.zeros(2), np.eye(2, 3))


# --------------------------------------------------------------------------
# ADF against statsmodels
# --------------------------------------------------------------------------

@pytest.mark.parametrize("regression", ["c", "ct", "n"])
def test_adf_matches_statsmodels_on_many_series(regression):
    """The statistic, the p-value and the AIC-selected lag order, all exact.

    Twenty series covering both sides of the null. Any drift in the regression
    construction, the sample alignment or the lag selector shows up here.
    """
    rng = np.random.default_rng(7)
    for trial in range(20):
        if trial % 2:
            y = np.cumsum(rng.normal(0, 1, 400))
        else:
            y = np.zeros(400)
            for t in range(1, 400):
                y[t] = 0.88 * y[t - 1] + rng.normal()
        mine = adf(y, max_lags=10, regression=regression, ic="aic")
        theirs = adfuller(y, maxlag=10, regression=regression, autolag="AIC")
        assert mine.lags == theirs[2], f"lag order differs on trial {trial}"
        assert mine.stat == pytest.approx(theirs[0], abs=1e-9)
        assert mine.pvalue == pytest.approx(theirs[1], abs=1e-11)


def test_adf_critical_values_widen_with_n_series():
    """The bug this whole module exists to prevent.

    An Engle-Granger residual must be tested against N=2 critical values. They
    are materially further from zero than the N=1 ones, and using N=1 is what
    turns a screen into a false-positive generator.
    """
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=800))
    one = adf(y, n_series=1)
    two = adf(y, n_series=2)
    assert two.crit["5%"] < one.crit["5%"] - 0.4
    assert two.crit["1%"] < one.crit["1%"]
    # Same statistic, strictly less significant under the wider null.
    assert two.stat == pytest.approx(one.stat, abs=1e-12)
    assert two.pvalue > one.pvalue


def test_adf_rejects_stationary_and_not_a_random_walk():
    rng = np.random.default_rng(11)
    n = 2000
    stat = np.zeros(n)
    for t in range(1, n):
        stat[t] = 0.9 * stat[t - 1] + rng.normal()
    assert adf(stat, max_lags=6).pvalue < 0.01
    assert adf(np.cumsum(rng.normal(size=n)), max_lags=6).pvalue > 0.10


def test_adf_handles_degenerate_input():
    """A constant series must produce a readable answer, not a divide-by-zero.
    The app can send one: pick a pair with itself."""
    r = adf(np.full(200, 4.2))
    assert r.pvalue == 1.0
    assert r.stat == 0.0
    assert not np.isfinite(r.half_life)

    with pytest.raises(ValueError):
        adf(np.array([1.0, np.nan, 3.0] * 50))


def test_half_life_is_infinite_without_mean_reversion():
    rng = np.random.default_rng(5)
    r = adf(np.cumsum(rng.normal(size=1500)), max_lags=4)
    # gamma at or above zero means no estimated pull; infinity, not a big number.
    if r.gamma >= 0:
        assert not np.isfinite(r.half_life)
    else:
        assert r.half_life > 100


# --------------------------------------------------------------------------
# lag selection - the parameter that flips verdicts
# --------------------------------------------------------------------------

def test_lag_selectors_disagree_and_bic_stays_shorter_than_aic():
    """On a spread with MA structure, AIC over-selects. That is the documented
    pathology and the reason BIC is the default."""
    rng = np.random.default_rng(21)
    n = 3000
    base = np.zeros(n)
    for t in range(1, n):
        base[t] = 0.99 * base[t - 1] + rng.normal(0, 0.01)
    # Add a strongly negatively autocorrelated component: bid-ask bounce.
    bounce = rng.normal(0, 0.004, n)
    y = base + bounce - 0.7 * np.roll(bounce, 1)

    a = select_lag(y, 12, "c", ic="aic")
    b = select_lag(y, 12, "c", ic="bic")
    assert a >= b, "AIC should never be more parsimonious than BIC here"
    assert b >= 1, "the MA structure must demand at least one augmentation lag"


def test_more_lags_monotonically_weakens_the_statistic():
    """Not a law of nature, but it is what happens on a real, persistent spread,
    and it is the mechanism behind the app's lag-order control."""
    rng = np.random.default_rng(31)
    n = 3000
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.985 * y[t - 1] + rng.normal(0, 0.01)
    noise = rng.normal(0, 0.006, n)
    y = y + noise - 0.6 * np.roll(noise, 1)
    stats = [adf(y, max_lags=L, regression="c", lags=L).stat for L in (0, 4, 12)]
    assert stats[0] < stats[1] < stats[2], f"expected weakening, got {stats}"


def test_tstat_selector_returns_a_valid_order():
    rng = np.random.default_rng(41)
    y = np.cumsum(rng.normal(size=800))
    p = select_lag(y, 12, "c", ic="tstat")
    assert 0 <= p <= 12
    with pytest.raises(ValueError):
        select_lag(y, 12, "c", ic="nonsense")


# --------------------------------------------------------------------------
# corroborating statistics
# --------------------------------------------------------------------------

def test_hurst_separates_walk_from_mean_reverting():
    rng = np.random.default_rng(13)
    walk = np.cumsum(rng.normal(size=4000))
    mr = np.zeros(4000)
    for t in range(1, 4000):
        mr[t] = 0.85 * mr[t - 1] + rng.normal()
    assert hurst_exponent(walk) == pytest.approx(0.5, abs=0.08)
    assert hurst_exponent(mr) < 0.35


def test_variance_ratio_is_one_for_a_random_walk():
    rng = np.random.default_rng(17)
    vr, z = variance_ratio(np.cumsum(rng.normal(size=5000)), q=10)
    assert vr == pytest.approx(1.0, abs=0.12)
    assert abs(z) < 2.6

    mr = np.zeros(5000)
    for t in range(1, 5000):
        mr[t] = 0.9 * mr[t - 1] + rng.normal()
    vr_mr, z_mr = variance_ratio(mr, q=10)
    assert vr_mr < 0.75, "a mean-reverting series must have VR below one"
    assert z_mr < -3.0, "and it must reject the random walk decisively"
