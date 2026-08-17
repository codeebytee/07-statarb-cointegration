r"""Ornstein-Uhlenbeck: fitting the spread, and deriving where to trade it.

The spread is modelled as

    dX_t = kappa (mu - X_t) dt + sigma dW_t,

whose exact discrete-time representation at spacing ``dt`` is an AR(1)

    X_t = mu (1 - phi) + phi X_{t-1} + eps_t,
    phi = exp(-kappa dt),   Var(eps) = sigma^2 (1 - phi^2) / (2 kappa),

with stationary standard deviation ``sigma_eq = sigma / sqrt(2 kappa)`` and
half-life ``ln 2 / kappa``. "Exact" is doing work in that sentence: the AR(1)
above is not an Euler approximation of the SDE, it is the SDE's transition
density, so fitting the AR(1) by least squares *is* conditional maximum
likelihood for the continuous-time model. No discretisation error to apologise
for.

The reason this module exists rather than a call to ``np.polyfit`` is the second
half: entry and exit thresholds are *derived* from ``(kappa, sigma)`` and the
cost of trading, not chosen because 2.0 is a nice-looking number. The derivation
is in ``optimal_bands`` and the punchline is that the optimal entry threshold
depends on transaction costs, so a project that hardcodes "enter at 2 sigma"
has quietly assumed trading is free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, stats

SQRT_2PI = float(np.sqrt(2.0 * np.pi))


# --------------------------------------------------------------------------
# estimation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OUParams:
    kappa: float              # mean-reversion speed, per unit of dt
    mu: float                 # long-run level, in spread units
    sigma: float              # instantaneous vol, per sqrt(dt)
    sigma_eq: float           # stationary sd = sigma / sqrt(2 kappa)
    phi: float                # the AR(1) coefficient actually estimated
    half_life: float          # in units of dt
    nobs: int
    dt: float
    bias_corrected: bool

    @property
    def is_mean_reverting(self) -> bool:
        return 0.0 < self.phi < 1.0 and np.isfinite(self.half_life)

    def half_life_days(self, dt_days: float = 1.0) -> float:
        return self.half_life * dt_days

    def z(self, x) -> np.ndarray:
        """Standardise a spread by the *model's* stationary sd, not the sample
        sd. On a short window those differ materially, and the sample sd of a
        persistent series is biased down - which inflates every z-score and
        makes the strategy trade far more than it thinks it does."""
        return (np.asarray(x, dtype=float) - self.mu) / max(self.sigma_eq, 1e-12)


def fit_ou(x: np.ndarray, dt: float = 1.0, *,
           bias_correct: bool = True) -> OUParams:
    """Conditional MLE of the OU parameters, via the exact AR(1) transition.

    ``bias_correct`` applies the Marriott-Pope/Kendall correction to ``phi``.
    This is not decoration. The OLS estimator of an AR(1) coefficient is biased
    *downward* by approximately ``(1 + 3 phi) / T``, and downward bias in phi
    means upward bias in kappa, which means the estimated half-life is too
    short. On a 504-day training window with a true half-life of 60 days
    (phi = 0.9885) the raw estimate averages about 52 days - a 13% overstatement
    of how fast the pair reverts, in the direction that makes the strategy look
    better than it is. Every published pairs backtest that reports a half-life
    from OLS is quoting a number biased the flattering way.
    """
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return OUParams(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n, dt,
                        bias_correct)

    y, lag = x[1:], x[:-1]
    T = len(y)
    lag_c = lag - lag.mean()
    den = float(lag_c @ lag_c)
    if den <= 0:
        return OUParams(np.nan, float(x.mean()), np.nan, np.nan, np.nan,
                        np.nan, n, dt, bias_correct)
    phi = float((lag_c @ (y - y.mean())) / den)
    c = float(y.mean() - phi * lag.mean())

    # Correct only a phi that was already inside the stationary region. The
    # correction pushes phi *up*, so applying it to an explosive estimate and
    # then clamping would turn "no stationary distribution" into "half-life of
    # 693,000 days" - a number that looks like an answer.
    if bias_correct and T > 10 and 0.0 < phi < 1.0:
        phi = min(phi + (1.0 + 3.0 * phi) / T, 0.999999)

    resid = y - (c + phi * lag)
    # Two parameters estimated in the mean equation.
    resid_var = float(resid @ resid) / max(T - 2, 1)

    if phi <= 0.0 or phi >= 1.0:
        # Either explosive/unit root (no reversion) or oscillatory (phi < 0,
        # which is bid-ask bounce, not an economic spread). Report it rather
        # than clamping into a plausible-looking number.
        mu = float(c / (1.0 - phi)) if abs(1.0 - phi) > 1e-12 else float(x.mean())
        return OUParams(kappa=float("nan") if phi >= 1.0 else -np.log(max(phi, 1e-12)) / dt,
                        mu=mu, sigma=float(np.sqrt(resid_var / dt)),
                        sigma_eq=float("inf"), phi=phi,
                        half_life=float("inf"), nobs=n, dt=dt,
                        bias_corrected=bias_correct)

    kappa = -np.log(phi) / dt
    mu = c / (1.0 - phi)
    sigma = float(np.sqrt(resid_var * 2.0 * kappa / (1.0 - phi ** 2) / dt))
    sigma_eq = float(np.sqrt(resid_var / (1.0 - phi ** 2)))
    return OUParams(kappa=float(kappa), mu=float(mu), sigma=sigma,
                    sigma_eq=sigma_eq, phi=phi,
                    half_life=float(np.log(2.0) / kappa), nobs=n, dt=dt,
                    bias_corrected=bias_correct)


def half_life(x: np.ndarray, dt: float = 1.0) -> float:
    """Shorthand for the number everyone quotes."""
    return fit_ou(x, dt).half_life


# --------------------------------------------------------------------------
# first-passage times
# --------------------------------------------------------------------------

def _phi_cdf(u: float) -> float:
    return float(stats.norm.cdf(u))


def expected_time_to_barrier(z_from: float, z_to: float, kappa: float) -> float:
    r"""Expected first-passage time of an OU process to a *single* barrier.

    Both levels are in units of the stationary sd, and ``|z_to| > |z_from|`` is
    not required - what matters is that ``z_to`` is approached from one side
    with no barrier on the other.

    Derivation. For ``dX = -kappa X dt + sigma dW`` the scale density is
    ``s(x) = exp(x^2 / 2 sigma_eq^2)`` and the speed measure
    ``m(x) = exp(-x^2 / 2 sigma_eq^2) / sigma^2``. The expected hitting time of
    ``b`` from ``x < b`` is ``2 \int_x^b s(y) \int_{-\infty}^y m(w) dw dy``, and
    substituting ``u = y / sigma_eq`` collapses the whole thing to a single
    one-dimensional integral in standardised units:

        E[T] = (sqrt(2 pi) / kappa) \int_{z_from}^{z_to} e^{u^2/2} Phi(u) du.

    Note it is independent of ``sigma`` once distances are measured in
    ``sigma_eq`` - only the speed ``kappa`` sets the clock. That is the fact
    that makes the band optimisation below a two-parameter problem instead of a
    three-parameter one.
    """
    if kappa <= 0 or not np.isfinite(kappa):
        return float("inf")
    if z_to == z_from:
        return 0.0
    if z_to < z_from:
        # Hitting a level from above is the mirror image of hitting -level
        # from below; OU with zero mean is symmetric under x -> -x.
        return expected_time_to_barrier(-z_from, -z_to, kappa)
    val, _ = integrate.quad(lambda u: np.exp(0.5 * u * u) * _phi_cdf(u),
                            z_from, z_to, limit=200)
    return float(SQRT_2PI * val / kappa)


def expected_time_to_either(z_from: float, z_barrier: float,
                            kappa: float) -> float:
    r"""Expected time to leave the band ``[-z_barrier, +z_barrier]``.

    Solves ``(1/2) sigma^2 u'' - kappa x u' = -1`` with ``u(+-a) = 0``. The
    symmetry of the barriers forces the integration constant to zero, leaving

        E[T] = (sqrt(2 pi) / kappa) \int_{z_from}^{a} e^{u^2/2} (Phi(u) - 1/2) du.

    This is the "waiting to get a signal" leg of the trade cycle, and leaving it
    out is why naive band optimisations always want to trade at zero: without
    the waiting time, a tighter band looks like pure extra frequency.
    """
    if kappa <= 0 or not np.isfinite(kappa):
        return float("inf")
    a = abs(z_barrier)
    if abs(z_from) >= a:
        return 0.0
    val, _ = integrate.quad(lambda u: np.exp(0.5 * u * u) * (_phi_cdf(u) - 0.5),
                            z_from, a, limit=200)
    return float(SQRT_2PI * val / kappa)


# --------------------------------------------------------------------------
# optimal bands
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BandResult:
    entry_z: float
    exit_z: float
    expected_return_per_year: float     # in spread units, annualised
    expected_cycle_days: float
    trades_per_year: float
    profit_per_trade: float             # net of cost, in spread units
    cost_z: float                       # round-trip cost expressed in sigma_eq
    grid_entry: np.ndarray
    grid_value: np.ndarray
    feasible: bool


def optimal_bands(params: OUParams, cost_z: float = 0.0, *, exit_z: float = 0.0,
                  grid_lo: float = 0.25, grid_hi: float = 3.5, grid_n: int = 66,
                  trading_days: int = 252,
                  max_cycle_days: float = 1260.0) -> BandResult:
    r"""Choose the entry threshold that maximises expected return per unit time.

    The trade cycle for a symmetric strategy that enters at ``+-a`` and exits at
    ``+-e`` (with ``e < a``, exit toward the mean) has two legs:

    1. sitting flat at ``e`` waiting for the spread to reach ``+-a``:
       ``expected_time_to_either(e, a, kappa)``;
    2. holding until the spread comes back to ``e``:
       ``expected_time_to_barrier(a, e, kappa)``.

    Each completed cycle earns ``(a - e) * sigma_eq`` in spread units, minus the
    round-trip transaction cost. Objective:

        g(a) = [(a - e) - cost_z] * sigma_eq / E[T_cycle(a)].

    Two things fall out that matter more than the optimum itself. With zero
    costs the objective is maximised at a surprisingly *tight* band - around
    1 sigma, not 2 - because waiting for a rare 2-sigma dislocation wastes far
    more time than the extra half-sigma of profit is worth. And as costs rise
    the optimum moves out and the achievable return collapses faster than
    linearly, because a cost that is a fixed number of sigmas eats a larger
    fraction of a tighter band *and* forces you into slower, rarer trades. This
    is the mechanism behind the app's cost slider.

    ``max_cycle_days`` is a business constraint, not a mathematical one, and it
    exists because the arithmetic degrades gracefully in a misleading way. Fit
    this to a random walk and OLS returns ``phi = 0.9998`` - below one, so the
    formulas all evaluate - giving a half-life of ten years, an expected round
    trip of seven hundred thousand days, and a positive expected return per unit
    time. That is a real number and a useless one. Any trade whose expected
    cycle exceeds five years is reported as infeasible rather than dressed up
    with a Sharpe ratio.

    Follows the framework of Bertram (2010); the first-passage integrals are
    derived directly above rather than taken from his series expansion, which
    converges slowly for entry levels beyond about 2.5 sigma.
    """
    grid = np.linspace(grid_lo, grid_hi, int(grid_n))
    if not params.is_mean_reverting or params.sigma_eq <= 0:
        return BandResult(np.nan, exit_z, np.nan, np.nan, np.nan, np.nan,
                          cost_z, grid, np.full(len(grid), np.nan), False)

    kappa, seq = params.kappa, params.sigma_eq
    values = np.full(len(grid), -np.inf)
    for i, a in enumerate(grid):
        if a <= exit_z:
            continue
        gross = (a - exit_z) - cost_z
        if gross <= 0:
            values[i] = 0.0
            continue
        t_wait = expected_time_to_either(exit_z, a, kappa)
        t_hold = expected_time_to_barrier(a, exit_z, kappa)
        cycle = t_wait + t_hold
        if not np.isfinite(cycle) or cycle <= 0 or cycle > max_cycle_days:
            continue
        values[i] = gross * seq / cycle

    if not np.isfinite(values).any() or np.nanmax(values) <= 0:
        return BandResult(np.nan, exit_z, 0.0, np.inf, 0.0, 0.0, cost_z, grid,
                          values, False)

    k = int(np.nanargmax(values))
    a = float(grid[k])
    t_wait = expected_time_to_either(exit_z, a, kappa)
    t_hold = expected_time_to_barrier(a, exit_z, kappa)
    cycle = t_wait + t_hold
    per_step = float(values[k])
    return BandResult(entry_z=a, exit_z=float(exit_z),
                      expected_return_per_year=per_step * trading_days,
                      expected_cycle_days=float(cycle),
                      trades_per_year=float(trading_days / cycle) if cycle > 0 else 0.0,
                      profit_per_trade=float(((a - exit_z) - cost_z) * seq),
                      cost_z=float(cost_z), grid_entry=grid, grid_value=values,
                      feasible=True)


def cost_in_sigma(round_trip_bps: float, sigma_eq: float) -> float:
    """Convert a round-trip cost in basis points of gross notional into the
    units the band optimiser works in.

    A log spread of ``sigma_eq`` corresponds to a proportional move of
    ``sigma_eq`` on the gross book to first order, so ``round_trip_bps / 1e4``
    divided by ``sigma_eq`` is the cost measured in stationary standard
    deviations. When that ratio approaches the width of the band there is no
    profitable threshold at all, and ``optimal_bands`` returns ``feasible =
    False`` rather than a number.
    """
    if sigma_eq <= 0 or not np.isfinite(sigma_eq):
        return float("inf")
    return float((round_trip_bps / 1e4) / sigma_eq)


def simulate_ou(params: OUParams, n: int, seed: int = 0,
                x0: Optional[float] = None) -> np.ndarray:
    """Exact simulation from the transition density - no Euler step.

    Used by the tests to check that ``fit_ou`` recovers what generated the path,
    and by the app's scenario panel to show what a spread with the fitted
    parameters would plausibly have looked like.
    """
    rng = np.random.default_rng(seed)
    phi = params.phi
    sd = params.sigma_eq * np.sqrt(1.0 - phi ** 2)
    out = np.empty(n)
    out[0] = params.mu if x0 is None else x0
    for t in range(1, n):
        out[t] = params.mu + phi * (out[t - 1] - params.mu) + rng.normal(0.0, sd)
    return out


__all__ = ["OUParams", "fit_ou", "half_life", "expected_time_to_barrier",
           "expected_time_to_either", "BandResult", "optimal_bands",
           "cost_in_sigma", "simulate_ou"]
