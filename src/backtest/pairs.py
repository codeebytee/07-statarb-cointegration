"""Walk-forward pair backtest, with the parts that usually get skipped.

The design decisions that matter, stated up front so they can be argued with.

**Look-ahead.** Every parameter used on day ``t`` was estimated from data
strictly before day ``t``. The sample is cut into a training window and a
trading window that never overlap; the hedge ratio comes from a Kalman filter
whose state at ``t`` conditions on observations through ``t`` only; and the
signal is read from the *previous* close and filled at the current one
(``execution_lag_days``). Three separate places where the obvious
implementation leaks the future, and the third is the one that silently doubles
Sharpe ratios: a strategy that decides at the close and trades at that same
close has traded on a price it did not have.

**The spread is the filter's forecast error, not a rebuilt residual.** The
temptation is to take the final beta path and recompute ``a - beta_t * b`` over
the whole history. That looks identical and is not: it uses ``beta_t`` at ``t``,
which is fine, but the *normalisation* then comes from the full-sample spread
distribution. Here the z-score is the filter's own standardised innovation, so
both the level and the scale are causal.

**The hedge is held in shares, not weights.** At entry the position is fixed in
share counts implied by the hedge ratio at that moment, and it is not touched
again until exit. This is what a desk actually does, and it matters for the cost
accounting: a strategy that re-marks to a drifting Kalman beta every day would
generate daily turnover that no pairs backtest in the literature charges for.

**Costs.** Commission and slippage on both legs at entry and exit, plus stock
borrow accrued daily on the short leg over *calendar* days, act/360. The
round-trip on a $1 gross book at the default settings is 20 bp, which sounds
small until you notice that the median spread this universe offers is under
1 sigma_eq wide and sigma_eq is a few hundred basis points.

**The breakdown stop.** Cointegration is a property of a sample, not a promise.
The engine re-runs Engle-Granger on a trailing window while the trade is on, and
if the pair fails to reject for ``breakdown_confirm_days`` consecutive tests it
goes flat and stays flat until it passes again. Without this, the backtest's
worst trades are all the same trade: a pair that stopped being a pair and whose
z-score therefore kept getting more attractive all the way down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..models.cointegration import engle_granger_pair
from ..models.kalman import (fit_kalman, kalman_hedge, profile_obs_var,
                             rolling_ols_beta)
from ..models.ou import OUParams, cost_in_sigma, fit_ou, optimal_bands
from ..models.unitroot import ols
from ..utils.config import AppConfig, BacktestConfig
from ..utils.stats import PerfStats, perf_stats

FLAT, LONG, SHORT = 0, 1, -1


@dataclass
class Trade:
    entry_i: int
    exit_i: Optional[int]
    side: int                  # +1 long spread (long a, short b), -1 the reverse
    entry_z: float
    exit_z: Optional[float]
    beta: float
    pnl: float = 0.0           # net of every cost, in units of starting capital
    cost: float = 0.0
    reason: str = ""           # "target" | "stop" | "time" | "breakdown" | "eod"

    @property
    def holding_days(self) -> int:
        return (self.exit_i - self.entry_i) if self.exit_i is not None else 0


@dataclass
class PairBacktest:
    a: str
    b: str
    dates: pd.DatetimeIndex
    ret_gross: np.ndarray      # daily return before costs
    ret_net: np.ndarray        # daily return after costs
    cost: np.ndarray           # daily cost drag, positive numbers
    position: np.ndarray       # -1 / 0 / +1, the position held that day
    z: np.ndarray              # the signal actually traded on
    beta: np.ndarray           # hedge ratio path
    spread: np.ndarray
    tradeable: np.ndarray      # False where the breakdown stop is engaged
    trades: List[Trade]
    params: Dict[str, object] = field(default_factory=dict)

    def stats(self, trading_days: int = 252) -> PerfStats:
        return perf_stats(self.ret_net, 0.0, trading_days)

    def gross_stats(self, trading_days: int = 252) -> PerfStats:
        return perf_stats(self.ret_gross, 0.0, trading_days)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    def summary(self, trading_days: int = 252) -> Dict[str, float]:
        s = self.stats(trading_days)
        g = self.gross_stats(trading_days)
        closed = [t for t in self.trades if t.exit_i is not None]
        wins = [t for t in closed if t.pnl > 0]
        hold = [t.holding_days for t in closed]
        years = max(len(self.ret_net) / trading_days, 1e-9)
        reasons: Dict[str, int] = {}
        for t in closed:
            reasons[t.reason] = reasons.get(t.reason, 0) + 1
        return {
            "pair": f"{self.a}/{self.b}",
            "sharpe_net": s.sharpe, "sharpe_gross": g.sharpe,
            "sharpe_se": s.sharpe_se,
            "cagr_net": s.cagr, "cagr_gross": g.cagr,
            "vol": s.vol, "max_dd": s.max_drawdown, "calmar": s.calmar,
            "hit_rate_days": s.hit_rate,
            "win_rate_trades": (len(wins) / len(closed)) if closed else 0.0,
            "n_trades": len(closed), "trades_per_year": len(closed) / years,
            "avg_holding_days": float(np.mean(hold)) if hold else 0.0,
            "median_holding_days": float(np.median(hold)) if hold else 0.0,
            "cost_drag_annual": float(self.cost.sum() / years),
            "time_in_market": float((self.position != 0).mean()),
            "time_halted": float((~self.tradeable).mean()),
            "exit_target": reasons.get("target", 0),
            "exit_stop": reasons.get("stop", 0),
            "exit_time": reasons.get("time", 0),
            "exit_breakdown": reasons.get("breakdown", 0),
            "years": float(years),
        }


# --------------------------------------------------------------------------
# hedge-ratio paths
# --------------------------------------------------------------------------

def _hedge_path(la: np.ndarray, lb: np.ndarray, cfg: BacktestConfig,
                kcfg, train_end: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Return ``(beta, spread, z, info)``, all causal.

    ``train_end`` is the index one past the last training observation. Anything
    fitted (the Kalman hyperparameters, the static OLS beta) uses ``[:train_end]``
    only; the *paths* run the whole length because the filter itself is causal.
    """
    n = len(la)
    if cfg.hedge == "kalman":
        # delta is a prior, not a fit - see fit_kalman's docstring. Only the
        # scale parameter Ve is estimated, and it is estimated at the delta the
        # filter will actually run at, which is what keeps sd(z) equal to 1.
        if kcfg.fit_by_mle:
            delta, ve, _ = fit_kalman(la[:train_end], lb[:train_end],
                                      delta_grid=kcfg.delta_grid,
                                      init_var=kcfg.init_var,
                                      q_alpha=kcfg.q_alpha,
                                      burn_in=kcfg.burn_in_days)
        else:
            delta = kcfg.delta
            ve, _ = profile_obs_var(la[:train_end], lb[:train_end], delta,
                                    init_var=kcfg.init_var,
                                    q_alpha=kcfg.q_alpha,
                                    burn_in=kcfg.burn_in_days)
        res = kalman_hedge(la, lb, delta=delta, obs_var=ve,
                           init_var=kcfg.init_var, q_alpha=kcfg.q_alpha,
                           burn_in=kcfg.burn_in_days)
        return res.beta, res.spread, res.z, {"delta": delta, "obs_var": ve,
                                             "q_alpha": kcfg.q_alpha}

    if cfg.hedge == "static":
        # Beta frozen at the training-window OLS estimate. The spread is then
        # a - alpha - beta b, and the z-score uses the *training* mean and sd
        # so that nothing about the trading window feeds back into the signal.
        r = ols(la[:train_end], np.column_stack([lb[:train_end],
                                                 np.ones(train_end)]))
        beta, alpha = float(r.beta[0]), float(r.beta[1])
        spread = la - alpha - beta * lb
        mu, sd = spread[:train_end].mean(), spread[:train_end].std(ddof=1)
        z = (spread - mu) / max(sd, 1e-12)
        return np.full(n, beta), spread, z, {"beta": beta, "alpha": alpha}

    if cfg.hedge == "rolling":
        beta = rolling_ols_beta(la, lb, cfg.rolling_beta_days)
        # Before the window fills there is no beta; carry the training OLS
        # value backward rather than leaving NaN, and never trade there anyway.
        r = ols(la[:train_end], np.column_stack([lb[:train_end],
                                                 np.ones(train_end)]))
        beta = np.where(np.isnan(beta), float(r.beta[0]), beta)
        spread = la - beta * lb
        # Rolling z on the same window, shifted one day so today's spread is
        # not part of its own normalisation.
        w = cfg.rolling_beta_days
        s = pd.Series(spread)
        mu = s.shift(1).rolling(w, min_periods=w // 2).mean().to_numpy()
        sd = s.shift(1).rolling(w, min_periods=w // 2).std(ddof=1).to_numpy()
        z = (spread - mu) / np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return beta, spread, z, {}

    raise ValueError(f"unknown hedge mode {cfg.hedge!r}")


# --------------------------------------------------------------------------
# the breakdown monitor
# --------------------------------------------------------------------------

def breakdown_flags(la: np.ndarray, lb: np.ndarray, cfg: BacktestConfig, *,
                    ic: str = "bic", max_lags: int = 12,
                    every: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling cointegration health check.

    Returns ``(tradeable, pvalue_path)``. The test is re-run every ``every``
    days on a trailing window and its verdict is carried forward until the next
    run; running it daily costs five times as much for a signal that cannot
    move meaningfully in one observation.

    The test result at index ``t`` uses the window ending at ``t - 1``, so like
    everything else here it is knowable at the open of day ``t``.
    """
    n = len(la)
    w = cfg.breakdown_window
    every = int(cfg.breakdown_every if every is None else every)
    pvals = np.full(n, np.nan)
    if not cfg.breakdown_test or n <= w:
        return np.ones(n, dtype=bool), pvals

    fails = 0
    tradeable = np.ones(n, dtype=bool)
    last_p = 0.0
    for t in range(w + 1, n):
        if (t - w - 1) % every == 0:
            lo = t - 1 - w
            try:
                last_p = engle_granger_pair(la[lo:t - 1], lb[lo:t - 1],
                                            max_lags=max_lags, ic=ic).pvalue
            except (ValueError, np.linalg.LinAlgError):
                last_p = 1.0
            fails = fails + 1 if last_p > cfg.breakdown_pvalue else 0
        pvals[t] = last_p
        # ``fails`` counts consecutive failed *tests*; convert to days.
        tradeable[t] = fails * every < cfg.breakdown_confirm_days
    return tradeable, pvals


# --------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------

def backtest_pair(prices: pd.DataFrame, a: str, b: str, cfg: AppConfig, *,
                  entry_z: Optional[float] = None, exit_z: Optional[float] = None,
                  stop_z: Optional[float] = None, hedge: Optional[str] = None,
                  start_index: Optional[int] = None,
                  breakdown: Optional[bool] = None,
                  precomputed: Optional[Tuple] = None) -> PairBacktest:
    """Run one pair end to end.

    ``precomputed`` lets a caller sweeping thresholds reuse the expensive parts
    - the hedge path and the breakdown flags - across the whole grid, since
    neither depends on the entry/exit levels. It is the difference between a
    240-cell sweep taking four minutes and taking four seconds.
    """
    bt = cfg.backtest
    entry_z = bt.entry_z if entry_z is None else float(entry_z)
    exit_z = bt.exit_z if exit_z is None else float(exit_z)
    stop_z = bt.stop_z if stop_z is None else float(stop_z)
    use_breakdown = bt.breakdown_test if breakdown is None else bool(breakdown)
    if hedge is not None:
        bt = BacktestConfig(**{**bt.__dict__, "hedge": hedge})

    pa = prices[a].to_numpy(dtype=float)
    pb = prices[b].to_numpy(dtype=float)
    la, lb = np.log(pa), np.log(pb)
    dates = prices.index
    n = len(pa)
    train_end = bt.train_days if start_index is None else int(start_index)
    if n <= train_end + 20:
        raise ValueError(f"{a}/{b}: {n} rows is too short for a "
                         f"{train_end}-day training window")

    if precomputed is not None:
        beta, spread, z, info, tradeable, pvals = precomputed
    else:
        beta, spread, z, info = _hedge_path(la, lb, bt, cfg.kalman, train_end)
        tradeable, pvals = breakdown_flags(
            la, lb, bt, ic=cfg.cointegration.eg_ic,
            max_lags=cfg.cointegration.eg_max_lags)
    if not use_breakdown:
        tradeable = np.ones(n, dtype=bool)

    # Calendar-day gaps, for the borrow accrual. Weekends are why a pair held
    # over a Friday costs three days of stock loan, not one.
    day_gap = np.diff(dates.to_numpy().astype("datetime64[D]")).astype(int)
    day_gap = np.concatenate([[1], np.maximum(day_gap, 0)]).astype(float)

    one_way = (bt.commission_bps + bt.slippage_bps) / 1e4
    borrow_daily_rate = bt.borrow_bps_annual / 1e4 / 360.0
    L = bt.gross_leverage
    lag = max(int(bt.execution_lag_days), 0)

    ret_gross = np.zeros(n)
    cost_arr = np.zeros(n)
    pos_arr = np.zeros(n, dtype=int)
    trades: List[Trade] = []

    pos = FLAT
    n_a = n_b = 0.0        # share counts per $1 of capital
    entry_i = 0
    entry_zv = 0.0
    open_trade: Optional[Trade] = None

    start = max(train_end, lag + 1)
    for t in range(start, n):
        # --- mark the existing position to today's prices -----------------
        if pos != FLAT:
            pnl = n_a * (pa[t] - pa[t - 1]) + n_b * (pb[t] - pb[t - 1])
            ret_gross[t] = pnl
            short_notional = (abs(n_b) * pb[t - 1] if n_b < 0
                              else abs(n_a) * pa[t - 1])
            borrow = short_notional * borrow_daily_rate * day_gap[t]
            cost_arr[t] += borrow
            if open_trade is not None:
                open_trade.pnl += pnl - borrow
                open_trade.cost += borrow

        # --- read the signal from the lagged close ------------------------
        zs = z[t - lag]
        ok = tradeable[t - lag] and np.isfinite(zs)
        pos_arr[t] = pos

        exit_now, reason = False, ""
        if pos != FLAT:
            held = t - entry_i
            if not ok:
                exit_now, reason = True, "breakdown"
            elif abs(zs) >= stop_z:
                exit_now, reason = True, "stop"
            elif held >= bt.max_holding_days:
                exit_now, reason = True, "time"
            elif (pos == LONG and zs >= -exit_z) or (pos == SHORT and zs <= exit_z):
                exit_now, reason = True, "target"

        if exit_now:
            trade_cost = (abs(n_a) * pa[t] + abs(n_b) * pb[t]) * one_way
            cost_arr[t] += trade_cost
            if open_trade is not None:
                open_trade.pnl -= trade_cost
                open_trade.cost += trade_cost
                open_trade.exit_i, open_trade.exit_z = t, float(zs)
                open_trade.reason = reason
                trades.append(open_trade)
                open_trade = None
            pos, n_a, n_b = FLAT, 0.0, 0.0
            pos_arr[t] = FLAT

        # --- entry --------------------------------------------------------
        if pos == FLAT and ok and stop_z > abs(zs) >= entry_z:
            side = SHORT if zs > 0 else LONG      # fade the dislocation
            bt_beta = beta[t - lag]
            if not np.isfinite(bt_beta) or abs(bt_beta) < 1e-6:
                continue
            # Gross exposure normalised to L: $L/(1+|beta|) on the a leg and
            # |beta| times that on the b leg, so |w_a| + |w_b| = L exactly.
            wa = L / (1.0 + abs(bt_beta))
            wb = -bt_beta * wa
            n_a = side * wa / pa[t]
            n_b = side * wb / pb[t]
            trade_cost = (abs(n_a) * pa[t] + abs(n_b) * pb[t]) * one_way
            cost_arr[t] += trade_cost
            pos, entry_i, entry_zv = side, t, float(zs)
            pos_arr[t] = side
            open_trade = Trade(entry_i=t, exit_i=None, side=side,
                               entry_z=float(zs), exit_z=None,
                               beta=float(bt_beta), pnl=-trade_cost,
                               cost=trade_cost)

    if open_trade is not None:
        open_trade.exit_i, open_trade.reason = n - 1, "eod"
        open_trade.exit_z = float(z[-1])
        trades.append(open_trade)

    ret_net = ret_gross - cost_arr
    return PairBacktest(a=a, b=b, dates=dates, ret_gross=ret_gross,
                        ret_net=ret_net, cost=cost_arr, position=pos_arr, z=z,
                        beta=beta, spread=spread, tradeable=tradeable,
                        trades=trades,
                        params={**info, "entry_z": entry_z, "exit_z": exit_z,
                                "stop_z": stop_z, "hedge": bt.hedge,
                                "train_end": train_end,
                                "breakdown_pvalue": pvals})


def prepare_pair(prices: pd.DataFrame, a: str, b: str, cfg: AppConfig, *,
                 hedge: Optional[str] = None,
                 start_index: Optional[int] = None) -> Tuple:
    """Compute the reusable, threshold-independent half of a backtest."""
    bt = cfg.backtest
    if hedge is not None:
        bt = BacktestConfig(**{**bt.__dict__, "hedge": hedge})
    la = np.log(prices[a].to_numpy(dtype=float))
    lb = np.log(prices[b].to_numpy(dtype=float))
    train_end = bt.train_days if start_index is None else int(start_index)
    beta, spread, z, info = _hedge_path(la, lb, bt, cfg.kalman, train_end)
    tradeable, pvals = breakdown_flags(la, lb, bt, ic=cfg.cointegration.eg_ic,
                                       max_lags=cfg.cointegration.eg_max_lags)
    return beta, spread, z, info, tradeable, pvals


def sweep_thresholds(prices: pd.DataFrame, a: str, b: str, cfg: AppConfig, *,
                     entries: Optional[Sequence[float]] = None,
                     exits: Optional[Sequence[float]] = None,
                     stop_z: Optional[float] = None) -> List[Dict[str, float]]:
    """The (entry, exit) Sharpe/turnover surface for one pair.

    Read this surface for a *plateau*, not a peak. Since the same 15 years of
    data produce every cell, the best cell is the maximum of 60 correlated
    noisy draws and is biased upward by construction - which is the same
    multiple-comparisons problem as the pair screen, one level down.
    """
    bt = cfg.backtest
    entries = list(entries if entries is not None else bt.grid_entry_z)
    exits = list(exits if exits is not None else bt.grid_exit_z)
    pre = prepare_pair(prices, a, b, cfg)
    out = []
    for ez in entries:
        for xz in exits:
            if xz >= ez:
                continue
            r = backtest_pair(prices, a, b, cfg, entry_z=ez, exit_z=xz,
                              stop_z=stop_z, precomputed=pre)
            s = r.summary(cfg.universe.trading_days)
            s.update({"entry_z": ez, "exit_z": xz})
            out.append(s)
    return out


def ou_recommended_bands(prices: pd.DataFrame, a: str, b: str, cfg: AppConfig,
                         *, train_end: Optional[int] = None):
    """The OU-optimal entry band for a pair, using training data only.

    This is the bridge between ``models/ou.py`` and the backtest: the band is
    derived from the fitted mean-reversion speed and the actual round-trip cost
    rather than picked, and the app shows it next to whatever the user's sliders
    are set to.
    """
    bt = cfg.backtest
    train_end = bt.train_days if train_end is None else int(train_end)
    pre = prepare_pair(prices, a, b, cfg)
    # Fit on the spread in log units, not on the z-path. The optimiser needs
    # sigma_eq in the same units as the transaction cost, and a z-path is
    # standardised by construction - its sigma_eq is ~1 and carries no
    # information about how many basis points a one-sigma move is worth.
    spread = pre[1][cfg.kalman.burn_in_days:train_end]
    spread = spread[np.isfinite(spread)]
    params = fit_ou(spread, dt=cfg.ou.dt_days)
    cz = cost_in_sigma(bt.round_trip_bps, max(params.sigma_eq, 1e-12))
    return params, optimal_bands(params, cost_z=cz, exit_z=bt.exit_z,
                                 grid_lo=cfg.ou.band_grid_lo,
                                 grid_hi=cfg.ou.band_grid_hi,
                                 grid_n=cfg.ou.band_grid_n,
                                 trading_days=cfg.ou.trading_days)


# --------------------------------------------------------------------------
# portfolio of pairs
# --------------------------------------------------------------------------

@dataclass
class PortfolioResult:
    dates: pd.DatetimeIndex
    ret_net: np.ndarray
    ret_gross: np.ndarray
    cost: np.ndarray
    n_active: np.ndarray
    members: List[str]

    def stats(self, trading_days: int = 252) -> PerfStats:
        return perf_stats(self.ret_net, 0.0, trading_days)


def combine_pairs(results: Sequence[PairBacktest], *,
                  equal_capital: bool = True) -> PortfolioResult:
    """Equal capital across pairs, not equal risk.

    Equal-risk weighting would need a covariance estimate across pair returns,
    which on a handful of sparsely-traded sleeves is estimated from almost no
    overlapping observations. Equal capital is the honest default: it is what
    the number of pairs alone buys you, and any improvement a risk-weighted
    version showed would mostly be that estimation error.

    Capital is divided by the *fixed* member count rather than by however many
    pairs happen to hold a position, so idle capital earns zero and the drag of
    a strategy that is flat 70% of the time is visible instead of hidden.
    """
    if not results:
        raise ValueError("no pairs to combine")
    dates = results[0].dates
    n = len(dates)
    for r in results:
        if len(r.dates) != n:
            raise ValueError("pairs must share a date index")
    k = len(results)
    w = 1.0 / k if equal_capital else 1.0
    g = np.sum([r.ret_gross for r in results], axis=0) * w
    c = np.sum([r.cost for r in results], axis=0) * w
    active = np.sum([(r.position != 0).astype(int) for r in results], axis=0)
    return PortfolioResult(dates=dates, ret_net=g - c, ret_gross=g, cost=c,
                           n_active=active,
                           members=[f"{r.a}/{r.b}" for r in results])


__all__ = ["Trade", "PairBacktest", "backtest_pair", "prepare_pair",
           "sweep_thresholds", "breakdown_flags", "ou_recommended_bands",
           "PortfolioResult", "combine_pairs"]
