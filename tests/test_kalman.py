"""The Kalman hedge ratio, checked against the limits where the answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.kalman import (fit_kalman, kalman_hedge, profile_obs_var,
                               rolling_ols_beta, rts_smooth)
from src.models.ou import fit_ou
from src.models.unitroot import ols


def test_delta_zero_with_a_diffuse_prior_is_ols(coint_pair):
    """The single most useful check on a filter: turn the process noise off and
    it has to collapse to the estimator everyone already trusts."""
    y, x = coint_pair["y"], coint_pair["x"]
    k = kalman_hedge(y, x, delta=0.0, obs_var=1.0, init_var=1e10)
    o = ols(y, np.column_stack([x, np.ones(len(x))]))
    assert k.beta[-1] == pytest.approx(o.beta[0], abs=1e-9)
    assert k.alpha[-1] == pytest.approx(o.beta[1], abs=1e-9)


def test_filter_is_causal(coint_pair):
    """Truncating the future must not change the past. If it does, something
    is looking ahead."""
    y, x = coint_pair["y"], coint_pair["x"]
    full = kalman_hedge(y, x, delta=1e-5, obs_var=1e-3)
    half = kalman_hedge(y[:700], x[:700], delta=1e-5, obs_var=1e-3)
    assert np.allclose(full.beta[:700], half.beta, atol=1e-12)
    assert np.allclose(full.spread[:700], half.spread, atol=1e-12)
    assert np.allclose(full.z[:700], half.z, atol=1e-12)


def test_smoother_is_not_causal_and_differs_from_the_filter(coint_pair):
    """The smoother is shipped for the app's hindsight panel. This test is what
    stops anyone wiring it into the backtest by mistake."""
    y, x = coint_pair["y"], coint_pair["x"]
    _, sb_full = rts_smooth(y, x, delta=1e-4, obs_var=1e-3)
    _, sb_half = rts_smooth(y[:700], x[:700], delta=1e-4, obs_var=1e-3)
    assert not np.allclose(sb_full[:700], sb_half, atol=1e-6)
    filt = kalman_hedge(y, x, delta=1e-4, obs_var=1e-3)
    assert np.max(np.abs(sb_full - filt.beta)) > 1e-6


def test_beta_path_is_invariant_to_the_observation_scale(coint_pair):
    """``delta`` is a signal-to-noise ratio in this parameterisation, so the
    filtered path must not move when ``Ve`` does. This is exactly the property
    that makes the profile likelihood in ``profile_obs_var`` exact."""
    y, x = coint_pair["y"], coint_pair["x"]
    a = kalman_hedge(y, x, delta=1e-4, obs_var=1.0)
    b = kalman_hedge(y, x, delta=1e-4, obs_var=7.3)
    assert np.allclose(a.beta, b.beta, atol=1e-12)
    assert np.allclose(a.alpha, b.alpha, atol=1e-12)
    assert np.allclose(a.spread, b.spread, atol=1e-12)
    # The variances do scale, and by exactly the ratio.
    assert np.allclose(b.spread_var / a.spread_var, 7.3, rtol=1e-12)


def test_profile_obs_var_standardises_the_z_score(coint_pair):
    """At the profile-likelihood ``Ve``, ``mean(z^2) = 1`` by construction. If
    this breaks, every entry threshold in the backtest silently changes
    meaning."""
    y, x = coint_pair["y"], coint_pair["x"]
    ve, res = profile_obs_var(y, x, 1e-5, burn_in=60)
    z = res.z[60:]
    assert np.mean(z ** 2) == pytest.approx(1.0, abs=1e-9)
    assert ve > 0


def test_pinning_the_intercept_preserves_mean_reversion(coint_pair):
    """A drifting intercept absorbs the dislocation; a pinned one leaves it to
    be traded.

    ``q_alpha`` has to be of order ``x^2`` to be comparable to the beta channel,
    because the observation row is ``[1, x_t]`` with ``x_t`` a log price near
    4.4. At ``q_alpha = 1`` the effect is about 1% and this test would be
    measuring nothing; at 100 it removes roughly 40% of the half-life.
    """
    y, x = coint_pair["y"], coint_pair["x"]
    _, pinned = profile_obs_var(y, x, 1e-5, q_alpha=0.0, burn_in=60)
    _, tiny = profile_obs_var(y, x, 1e-5, q_alpha=1.0, burn_in=60)
    _, drifting = profile_obs_var(y, x, 1e-5, q_alpha=100.0, burn_in=60)
    hl_pinned = fit_ou(pinned.z[60:]).half_life
    hl_tiny = fit_ou(tiny.z[60:]).half_life
    hl_drift = fit_ou(drifting.z[60:]).half_life
    assert hl_tiny == pytest.approx(hl_pinned, rel=0.05), (
        "q_alpha=1 is negligible next to the x^2-scaled beta channel")
    assert hl_pinned > 1.5 * hl_drift, (
        f"pinned half-life {hl_pinned:.1f} vs drifting {hl_drift:.1f}")


def test_faster_filters_destroy_persistence(coint_pair):
    """The delta -> persistence relationship the app's slider exposes. It has to
    be monotone or the control teaches the wrong lesson."""
    y, x = coint_pair["y"], coint_pair["x"]
    hls = []
    for d in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        _, r = profile_obs_var(y, x, d, burn_in=60)
        hls.append(fit_ou(r.z[60:]).half_life)
    assert all(hls[i] > hls[i + 1] for i in range(len(hls) - 1)), hls


def test_mle_prefers_the_fastest_filter_on_the_grid(coint_pair):
    """The finding that justifies treating delta as a prior rather than a fit.
    Maximum likelihood maximises one-step forecast accuracy, which is the
    opposite of what a trading signal wants."""
    y, x = coint_pair["y"], coint_pair["x"]
    grid = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    delta, ve, res = fit_kalman(y, x, delta_grid=grid, burn_in=60)
    assert delta == grid[-1], f"MLE chose {delta}, expected the grid maximum"
    assert ve > 0
    assert fit_ou(res.z[60:]).half_life < 10, (
        "the MLE filter should leave almost no persistence to trade")


def test_kalman_validates_its_arguments():
    y = np.arange(50.0)
    with pytest.raises(ValueError):
        kalman_hedge(y, y[:10])
    with pytest.raises(ValueError):
        kalman_hedge(y, y, delta=1.0)
    with pytest.raises(ValueError):
        kalman_hedge(y, y, obs_var=0.0)


def test_rolling_beta_is_causal_and_masks_the_warm_up(coint_pair):
    y, x = coint_pair["y"], coint_pair["x"]
    w = 252
    b = rolling_ols_beta(y, x, w)
    assert np.all(np.isnan(b[:w - 1])), "no beta before the window is full"
    assert np.isfinite(b[w - 1])
    # Spot-check against a direct regression on the same window.
    t = 900
    direct = ols(y[t - w + 1:t + 1],
                 np.column_stack([x[t - w + 1:t + 1], np.ones(w)]))
    assert b[t] == pytest.approx(direct.beta[0], rel=1e-10)
    # And truncating the future changes nothing.
    assert np.allclose(rolling_ols_beta(y[:1000], x[:1000], w)[w - 1:],
                       b[w - 1:1000], equal_nan=True)


def test_rolling_beta_handles_a_window_longer_than_the_data():
    out = rolling_ols_beta(np.arange(10.0), np.arange(10.0), 50)
    assert len(out) == 10 and np.all(np.isnan(out))
