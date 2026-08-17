"""OU estimation and the derived trading bands."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.ou import (OUParams, cost_in_sigma, expected_time_to_barrier,
                           expected_time_to_either, fit_ou, half_life,
                           optimal_bands, simulate_ou)


def _truth(hl: float, sigma_eq: float = 0.1, mu: float = 0.0) -> OUParams:
    phi = float(np.exp(-np.log(2.0) / hl))
    return OUParams(kappa=np.log(2.0) / hl, mu=mu, sigma=0.0,
                    sigma_eq=sigma_eq, phi=phi, half_life=hl, nobs=0, dt=1.0,
                    bias_corrected=False)


# --------------------------------------------------------------------------
# estimation
# --------------------------------------------------------------------------

def test_fit_recovers_the_generating_parameters_on_a_long_sample():
    p = _truth(30.0, sigma_eq=0.08, mu=0.05)
    x = simulate_ou(p, 20000, seed=1)
    f = fit_ou(x)
    assert f.half_life == pytest.approx(30.0, rel=0.08)
    assert f.mu == pytest.approx(0.05, abs=0.01)
    assert f.sigma_eq == pytest.approx(0.08, rel=0.06)
    assert f.phi == pytest.approx(p.phi, abs=0.002)
    assert f.is_mean_reverting


def test_the_ar1_bias_is_real_and_the_correction_removes_it():
    """The headline claim in the module docstring, measured rather than asserted.

    On a 504-day window - the backtest's training length - uncorrected OLS
    understates the half-life by a third, in the direction that makes a pair
    look faster-reverting and therefore more tradeable than it is.
    """
    true_hl = 40.0
    p = _truth(true_hl)
    raw = np.array([fit_ou(simulate_ou(p, 504, seed=s), bias_correct=False).half_life
                    for s in range(250)])
    cor = np.array([fit_ou(simulate_ou(p, 504, seed=s), bias_correct=True).half_life
                    for s in range(250)])
    assert np.median(raw) < 0.80 * true_hl, "expected a clear downward bias"
    assert np.median(cor) == pytest.approx(true_hl, rel=0.15)
    assert np.median(cor) > np.median(raw)


def test_a_random_walk_fits_as_an_absurdly_slow_ou_process():
    """The failure mode to be honest about. OLS on a random walk returns
    ``phi`` slightly *below* one - that is the downward bias again - so every
    formula in the module evaluates cleanly and returns a decade-long half-life
    rather than an error. Nothing here is wrong; the guard has to be economic
    (the tradeability filter and ``max_cycle_days``), not numerical."""
    rng = np.random.default_rng(3)
    f = fit_ou(np.cumsum(rng.normal(size=3000)))
    assert f.phi > 0.999
    assert f.half_life > 1000, "a walk must not look like a tradeable pair"
    assert np.isfinite(f.half_life)


def test_explosive_input_reports_infinity():
    """phi >= 1 is the case where there genuinely is no stationary
    distribution, and it must be reported as infinite rather than clamped."""
    x = np.cumprod(np.full(300, 1.02))
    f = fit_ou(x)
    assert not f.is_mean_reverting
    assert not np.isfinite(f.half_life)


def test_short_input_returns_nan_rather_than_guessing():
    f = fit_ou(np.arange(5.0))
    assert np.isnan(f.half_life)
    assert not f.is_mean_reverting


def test_z_uses_the_model_sd_not_the_sample_sd():
    p = _truth(60.0, sigma_eq=0.1)
    x = simulate_ou(p, 300, seed=9)
    f = fit_ou(x)
    z = f.z(x)
    # Standardising by the *sample* sd of a persistent series inflates z,
    # because the sample sd of an AR(1) is biased down on a short window.
    z_naive = (x - x.mean()) / x.std(ddof=1)
    assert np.std(z) != pytest.approx(np.std(z_naive), rel=1e-6)
    assert np.all(np.isfinite(z))


def test_half_life_shorthand_agrees_with_fit_ou():
    p = _truth(15.0)
    x = simulate_ou(p, 5000, seed=4)
    assert half_life(x) == pytest.approx(fit_ou(x).half_life, rel=1e-12)


# --------------------------------------------------------------------------
# first-passage times
# --------------------------------------------------------------------------

def test_first_passage_is_symmetric_and_monotone():
    k = np.log(2.0) / 20.0
    assert expected_time_to_barrier(0.0, 2.0, k) == pytest.approx(
        expected_time_to_barrier(0.0, -2.0, k), rel=1e-9)
    times = [expected_time_to_barrier(0.0, a, k) for a in (0.5, 1.0, 2.0, 3.0)]
    assert all(times[i] < times[i + 1] for i in range(len(times) - 1))
    assert expected_time_to_barrier(1.0, 1.0, k) == 0.0
    # A faster process reaches the same barrier sooner.
    assert expected_time_to_barrier(0.0, 2.0, 2 * k) < times[2]


def test_two_sided_exit_is_faster_than_one_sided():
    """Leaving a band through either side must take less time than waiting for
    one specific side."""
    k = np.log(2.0) / 20.0
    for a in (0.5, 1.0, 2.0, 3.0):
        assert expected_time_to_either(0.0, a, k) < expected_time_to_barrier(0.0, a, k)
    assert expected_time_to_either(2.0, 1.5, k) == 0.0


def test_first_passage_matches_a_fine_grid_monte_carlo():
    """The analytic integral against simulation. The Monte Carlo is run at
    dt = 1/32 because discrete monitoring biases hitting times *upward* - a path
    that would have crossed between two grid points is not recorded until the
    next one - so the two only agree as the step shrinks.
    """
    k = np.log(2.0) / 20.0
    analytic = expected_time_to_barrier(0.0, 2.0, k)
    sub, n = 32, 15000
    rng = np.random.default_rng(21)
    dt = 1.0 / sub
    phi = np.exp(-k * dt)
    sd = np.sqrt(1 - phi ** 2)
    x = np.zeros(n)
    hit = np.zeros(n, bool)
    T = np.zeros(n)
    step = 0
    while step < 300000 and not hit.all():
        act = ~hit
        x[act] = phi * x[act] + rng.normal(0, sd, int(act.sum()))
        step += 1
        new = act & (x >= 2.0)
        T[new] = step * dt
        hit |= new
    T[~hit] = step * dt
    assert T.mean() / analytic == pytest.approx(1.0, abs=0.08)


def test_first_passage_of_a_dead_process_is_infinite():
    assert not np.isfinite(expected_time_to_barrier(0.0, 2.0, 0.0))
    assert not np.isfinite(expected_time_to_either(0.0, 2.0, -1.0))


# --------------------------------------------------------------------------
# optimal bands
# --------------------------------------------------------------------------

def test_optimal_entry_widens_as_costs_rise():
    """The result the app's cost slider exists to show. Free trading wants a
    tight band; expensive trading wants a wide one and earns much less."""
    p = fit_ou(simulate_ou(_truth(25.0, sigma_eq=0.08), 8000, seed=7))
    entries, rets = [], []
    for c in (0.0, 0.05, 0.10, 0.20, 0.40):
        b = optimal_bands(p, cost_z=c)
        entries.append(b.entry_z)
        rets.append(b.expected_return_per_year)
    assert all(entries[i] <= entries[i + 1] for i in range(len(entries) - 1)), entries
    assert all(rets[i] > rets[i + 1] for i in range(len(rets) - 1)), rets
    assert entries[0] < 1.0, "with no costs the optimum is tighter than 1 sigma"


def test_zero_cost_optimum_is_tighter_than_the_folklore_two_sigma():
    p = fit_ou(simulate_ou(_truth(20.0), 8000, seed=5))
    assert optimal_bands(p, cost_z=0.0).entry_z < 2.0


def test_bands_report_infeasible_when_costs_swamp_the_spread():
    p = fit_ou(simulate_ou(_truth(20.0, sigma_eq=0.02), 4000, seed=6))
    b = optimal_bands(p, cost_z=10.0)
    assert not b.feasible
    assert b.expected_return_per_year in (0.0, pytest.approx(0.0))


def test_bands_on_a_random_walk_are_rejected_by_the_cycle_cap():
    """Without ``max_cycle_days`` this returns a positive expected return per
    unit time on an expected round trip of seven hundred thousand days."""
    rng = np.random.default_rng(2)
    p = fit_ou(np.cumsum(rng.normal(size=2000)))
    assert not optimal_bands(p, cost_z=0.05).feasible
    loose = optimal_bands(p, cost_z=0.05, max_cycle_days=1e9)
    assert loose.feasible and loose.expected_cycle_days > 1e4


def test_bands_on_an_explosive_spread_are_infeasible():
    p = fit_ou(np.cumprod(np.full(300, 1.02)))
    b = optimal_bands(p, cost_z=0.05)
    assert not b.feasible
    assert np.isnan(b.entry_z)


def test_cycle_time_and_trade_count_are_consistent():
    p = fit_ou(simulate_ou(_truth(30.0, sigma_eq=0.09), 8000, seed=8))
    b = optimal_bands(p, cost_z=0.05, trading_days=252)
    assert b.trades_per_year == pytest.approx(252.0 / b.expected_cycle_days,
                                              rel=1e-9)
    assert b.expected_return_per_year == pytest.approx(
        b.profit_per_trade * b.trades_per_year, rel=1e-6)


def test_cost_in_sigma_conversion():
    assert cost_in_sigma(20.0, 0.05) == pytest.approx(0.04)
    assert not np.isfinite(cost_in_sigma(20.0, 0.0))


def test_simulate_ou_reproduces_its_own_parameters():
    p = _truth(45.0, sigma_eq=0.12, mu=-0.03)
    x = simulate_ou(p, 40000, seed=2)
    assert x.mean() == pytest.approx(-0.03, abs=0.01)
    assert x.std(ddof=1) == pytest.approx(0.12, rel=0.05)
    assert np.array_equal(simulate_ou(p, 100, seed=2), x[:100])
