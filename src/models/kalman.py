"""A time-varying hedge ratio, estimated causally.

The static Engle-Granger beta is fitted on the whole sample, which means every
spread built from it is contaminated: the beta on day 200 was chosen partly by
prices from day 3000. Backtesting on that spread is look-ahead bias of the most
respectable-looking kind, because nothing in the code looks like it peeks.

The fix is a state-space model where the hedge ratio is a state, not a
parameter:

    observation:  log P_a,t = alpha_t + beta_t log P_b,t + v_t,   v ~ N(0, Ve)
    state:        [alpha_t, beta_t]' = [alpha_{t-1}, beta_{t-1}]' + w_t,
                                                      w ~ N(0, Q)

The filter's estimate at time ``t`` uses observations through ``t`` only, so the
one-step-ahead forecast error ``e_t = y_t - H_t x_{t|t-1}`` is by construction a
number you could have computed on the morning of day ``t``. That forecast error
*is* the tradeable spread. This is the point most implementations miss: they run
the filter to get a nice smooth beta path and then rebuild the spread by
applying today's beta to the whole history, which puts the look-ahead straight
back in.

Parameterisation follows Chan (2013) with two changes, both of which are the
difference between this working and not working.

**One: the state noise is written relative to the observation noise**,
``Q = delta / (1 - delta) * Ve * diag(q_alpha, 1)``, so ``delta`` in [0, 1) is a
pure signal-to-noise ratio rather than a variance in log-price units. That makes
``delta`` comparable across pairs whose spreads differ in scale by an order of
magnitude, so one slider position means the same thing on every pair in the app;
and it makes the concentrated likelihood in ``fit_kalman`` exact rather than
approximate, because the Kalman gain then depends only on ``delta`` and ``Ve``
factors out.

**Two: by default only beta drifts. ``q_alpha`` is zero.** Any state that is
free to wander will absorb a dislocation in the level of the spread rather than
leave it there to be traded - that is what a random walk state is *for* - and
the forecast error then comes out white by construction. Pinning the intercept
means the filter tracks the *hedge ratio* while the equilibrium level stays put,
which is the economic claim a pair trade actually rests on.

Worth being precise about how much this matters, because it is easy to overstate.
The observation row is ``H = [1, x_t]`` with ``x_t`` a log price around 4.4, so
the beta channel enters the forecast variance scaled by ``x_t^2`` - roughly
twenty times the intercept channel. ``delta`` is therefore the dominant control
by a wide margin: on the test suite's synthetic pair the spread's half-life runs
20.7 -> 10.2 -> 4.1 -> 1.4 days as ``delta`` goes 1e-5 -> 1e-2, while switching
``q_alpha`` from 0 to 1 at fixed ``delta`` moves it by about 1%. To make the
intercept channel bite you have to set ``q_alpha`` of order ``x^2``; at
``q_alpha = 100`` the half-life drops by roughly 40%. Both knobs are exposed to
the app's stress panel, and the honest summary is that a drifting intercept is a
real leak and a fast ``delta`` is a much larger one.

delta -> 0 is a constant beta (OLS); delta -> 1 is a beta that refits to every
tick and a spread that is always zero, so there is never a signal. Both
endpoints are reachable from the app's slider and both break the strategy in
opposite, visible ways.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class KalmanResult:
    alpha: np.ndarray         # filtered intercept, alpha_{t|t}
    beta: np.ndarray          # filtered hedge ratio, beta_{t|t}
    spread: np.ndarray        # e_t, the one-step-ahead forecast error
    spread_var: np.ndarray    # its conditional variance, Q_t
    z: np.ndarray             # e_t / sqrt(Q_t) - a *causal* z-score
    loglik: float
    delta: float
    obs_var: float
    q_alpha: float = 0.0

    @property
    def std_spread(self) -> np.ndarray:
        return np.sqrt(self.spread_var)


def kalman_hedge(y: np.ndarray, x: np.ndarray, *, delta: float = 1e-4,
                 obs_var: float = 1e-3, init_var: float = 1.0,
                 q_alpha: float = 0.0,
                 init_state: Optional[Sequence[float]] = None,
                 burn_in: int = 0) -> KalmanResult:
    """Filter the hedge ratio. ``y`` and ``x`` are log prices.

    Returns the *filtered* path, never the smoothed one. The RTS smoother would
    give a visibly prettier beta, and every point on it would depend on the
    future. ``rts_smooth`` below exists for the app's "here is what hindsight
    would have told you" panel and is documented as untradeable.

    The z-score is ``e_t / sqrt(Q_t)`` where ``Q_t = H_t P_{t|t-1} H_t' + Ve``
    is the model's own forecast variance. That is a better normaliser than a
    rolling standard deviation of the spread: it widens automatically when the
    filter is uncertain about beta (right after a regime change) and narrows
    when it has settled, so the strategy demands a bigger dislocation exactly
    when its hedge ratio is least trustworthy.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(y)
    if len(x) != n:
        raise ValueError("series must be the same length")
    if not 0.0 <= delta < 1.0:
        raise ValueError("delta must be in [0, 1)")
    if obs_var <= 0:
        raise ValueError("obs_var must be positive")

    # Q and P0 are both in units of Ve, per the module docstring. q_alpha = 0
    # pins the equilibrium level; see the docstring for why that is the whole
    # ballgame.
    q = (delta / (1.0 - delta)) * obs_var if delta > 0 else 0.0
    Q = q * np.diag([float(q_alpha), 1.0])
    xhat = np.array(init_state, dtype=float) if init_state is not None \
        else np.array([0.0, 1.0])
    P = init_var * obs_var * np.eye(2)

    alpha = np.empty(n)
    beta = np.empty(n)
    e = np.empty(n)
    Qt = np.empty(n)
    ll = 0.0

    for t in range(n):
        # Predict. The state transition is the identity, so the only thing
        # that happens is the covariance inflating by Q.
        P = P + Q
        H = np.array([1.0, x[t]])

        # One-step-ahead forecast and its variance.
        yhat = H @ xhat
        S = float(H @ P @ H) + obs_var
        err = y[t] - yhat
        e[t] = err
        Qt[t] = S

        # Update.
        K = (P @ H) / S
        xhat = xhat + K * err
        P = P - np.outer(K, H @ P)
        alpha[t], beta[t] = xhat[0], xhat[1]

        if t >= burn_in:
            ll += -0.5 * (np.log(2.0 * np.pi) + np.log(S) + err * err / S)

    with np.errstate(invalid="ignore", divide="ignore"):
        z = e / np.sqrt(Qt)
    return KalmanResult(alpha=alpha, beta=beta, spread=e, spread_var=Qt, z=z,
                        loglik=float(ll), delta=float(delta),
                        obs_var=float(obs_var), q_alpha=float(q_alpha))


def profile_obs_var(y: np.ndarray, x: np.ndarray, delta: float, *,
                    init_var: float = 1.0, burn_in: int = 60,
                    q_alpha: float = 0.0) -> Tuple[float, KalmanResult]:
    """Maximum-likelihood ``Ve`` at a *given* ``delta``, in closed form.

    Because ``Q`` and ``P0`` are written in units of ``Ve``, scaling ``Ve``
    scales every ``S_t`` by the same factor and leaves the Kalman gain - and so
    the whole filtered path - untouched. The concentrated likelihood is then
    maximised at

        Ve_hat = mean(e_t^2 / s_t),   s_t = S_t evaluated at Ve = 1,

    i.e. run the filter once at ``Ve = 1`` and rescale. One useful side effect:
    at ``Ve_hat`` the standardised innovations satisfy ``mean(z^2) = 1`` by
    construction, so the z-score the strategy trades on is genuinely a z-score
    rather than something with a standard deviation of nine. Fitting ``Ve`` at
    one ``delta`` and then filtering at another - the obvious refactor - breaks
    exactly that property.

    This is called once per pair per training window, so the closed form is
    worth having over a numerical optimisation.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    burn_in = int(min(burn_in, max(len(y) // 4, 1)))
    r1 = kalman_hedge(y, x, delta=delta, obs_var=1.0, init_var=init_var,
                      q_alpha=q_alpha, burn_in=burn_in)
    s = r1.spread_var[burn_in:]
    e = r1.spread[burn_in:]
    if len(s) == 0 or np.any(s <= 0):
        ve = 1e-4
    else:
        ve = float(np.mean(e * e / s))
        if not np.isfinite(ve) or ve <= 0:
            ve = 1e-4
    return ve, kalman_hedge(y, x, delta=delta, obs_var=ve, init_var=init_var,
                            q_alpha=q_alpha, burn_in=burn_in)


def fit_kalman(y: np.ndarray, x: np.ndarray, *,
               delta_grid: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
               init_var: float = 1.0, burn_in: int = 60, q_alpha: float = 0.0
               ) -> Tuple[float, float, KalmanResult]:
    """Choose ``delta`` and ``obs_var`` by maximum likelihood on the training
    window.

    **This is not what the backtest uses, and the reason is worth the paragraph.**
    Maximum likelihood here means maximising *one-step-ahead forecast accuracy*,
    and a filter that forecasts the spread perfectly leaves no deviation to
    trade. Run on any pair in this universe the grid search pins ``delta`` to
    its upper bound: a hedge ratio free to move that fast simply re-explains
    every dislocation as a change in beta, the innovations come out white, and
    the fitted OU half-life of the "spread" collapses to two or three days -
    which is bid-ask bounce, not cointegration. On PEP/LOW the half-life runs
    from 85 days at ``delta = 0`` to 5 days at ``delta = 1e-3``, and the
    likelihood prefers the 5-day end.

    So the backtest fixes ``delta`` a priori (see ``config.yaml``) as a
    statement about how fast a hedge ratio between two businesses can honestly
    move, and profiles only ``Ve`` at that value via ``profile_obs_var``.
    Choosing ``delta`` to maximise backtest Sharpe instead would be fitting the
    signal to the answer. This function is kept because the failure is worth
    being able to reproduce, and the app's stress panel does.

    ``obs_var`` has a closed-form profile solution, which is worth exploiting.
    Because ``Q`` and ``P0`` are written in units of ``Ve``, scaling ``Ve``
    scales every ``S_t`` by the same factor and leaves the Kalman gain - and
    therefore the whole filtered path and the standardised errors - untouched.
    The concentrated likelihood is then maximised at

        Ve_hat = mean(e_t^2 / s_t)   where s_t = S_t evaluated at Ve = 1,

    i.e. run the filter once at ``Ve = 1``, then rescale. That turns a
    two-dimensional optimisation into a one-dimensional grid search over
    ``delta``, which matters because this is called once per pair per
    re-estimation window in the backtest.

    The log-likelihood is accumulated only after ``burn_in`` observations. The
    first few dozen are dominated by the diffuse prior on the initial state and
    would otherwise pull ``delta`` toward whatever value best explains the
    filter's own start-up transient.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(y)
    burn_in = int(min(burn_in, max(n // 4, 1)))

    best = (np.nan, np.nan, None)
    best_ll = -np.inf
    for d in delta_grid:
        r1 = kalman_hedge(y, x, delta=d, obs_var=1.0, init_var=init_var,
                          q_alpha=q_alpha, burn_in=burn_in)
        s = r1.spread_var[burn_in:]
        e = r1.spread[burn_in:]
        if len(s) == 0 or np.any(s <= 0):
            continue
        ve = float(np.mean(e * e / s))
        if not np.isfinite(ve) or ve <= 0:
            continue
        m = len(s)
        ll = -0.5 * (m * np.log(2.0 * np.pi) + np.sum(np.log(s * ve)) + m)
        if ll > best_ll:
            best_ll, best = ll, (float(d), ve, None)

    if best[2] is None and np.isnan(best[0]):
        # Every candidate failed - fall back to the middle of the grid rather
        # than raising, because the backtest must produce a number for a window.
        d = float(delta_grid[len(delta_grid) // 2])
        res = kalman_hedge(y, x, delta=d, obs_var=1e-3, init_var=init_var,
                           q_alpha=q_alpha, burn_in=burn_in)
        return d, 1e-3, res

    d, ve = best[0], best[1]
    res = kalman_hedge(y, x, delta=d, obs_var=ve, init_var=init_var,
                       q_alpha=q_alpha, burn_in=burn_in)
    return d, ve, res


def rts_smooth(y: np.ndarray, x: np.ndarray, *, delta: float = 1e-4,
               obs_var: float = 1e-3, init_var: float = 1.0,
               q_alpha: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother: ``E[state_t | all data]``.

    **Not tradeable.** Every point uses the whole sample. It is here so the app
    can draw the smoothed beta next to the filtered one and make the size of the
    look-ahead visible - the gap between the two lines is exactly the amount of
    hindsight a backtest steals if it fits beta on the full history.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(y)
    q = (delta / (1.0 - delta)) * obs_var if delta > 0 else 0.0
    Q = q * np.diag([float(q_alpha), 1.0])

    xf = np.zeros((n, 2))
    Pf = np.zeros((n, 2, 2))
    xp = np.zeros((n, 2))
    Pp = np.zeros((n, 2, 2))
    xhat = np.array([0.0, 1.0])
    P = init_var * obs_var * np.eye(2)

    for t in range(n):
        P = P + Q
        xp[t], Pp[t] = xhat, P
        H = np.array([1.0, x[t]])
        S = float(H @ P @ H) + obs_var
        K = (P @ H) / S
        xhat = xhat + K * (y[t] - H @ xhat)
        P = P - np.outer(K, H @ P)
        xf[t], Pf[t] = xhat, P

    xs = xf.copy()
    Ps = Pf.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] @ np.linalg.pinv(Pp[t + 1])
        xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
    return xs[:, 0], xs[:, 1]


def rolling_ols_beta(y: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling-window OLS slope, the obvious alternative to the filter.

    Uses closed-form running sums rather than a loop of regressions, so a full
    15-year path costs one pass. Values before the window is full are NaN -
    filling them with the first available beta would be a small but real
    look-ahead and the backtest would silently trade on it.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(y)
    w = int(window)
    out = np.full(n, np.nan)
    if w < 2 or n < w:
        return out
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cy = np.concatenate([[0.0], np.cumsum(y)])
    cxx = np.concatenate([[0.0], np.cumsum(x * x)])
    cxy = np.concatenate([[0.0], np.cumsum(x * y)])
    for t in range(w - 1, n):
        lo = t - w + 1
        sx = cx[t + 1] - cx[lo]
        sy = cy[t + 1] - cy[lo]
        sxx = cxx[t + 1] - cxx[lo]
        sxy = cxy[t + 1] - cxy[lo]
        den = w * sxx - sx * sx
        if abs(den) > 1e-300:
            out[t] = (w * sxy - sx * sy) / den
    return out


__all__ = ["KalmanResult", "kalman_hedge", "profile_obs_var", "fit_kalman",
           "rts_smooth", "rolling_ols_beta"]
