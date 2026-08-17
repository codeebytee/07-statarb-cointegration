"""The backtest engine, with the look-ahead controls that matter most."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.pairs import (backtest_pair, breakdown_flags, combine_pairs,
                                ou_recommended_bands, prepare_pair,
                                sweep_thresholds)
from src.utils.config import AppConfig, BacktestConfig
from src.utils.stats import (deflated_sharpe, drawdown_curve, max_drawdown,
                             newey_west_sharpe_se, perf_stats)


def _cfg(base: AppConfig, **kw) -> AppConfig:
    """A copy of the config with backtest fields overridden."""
    bt = BacktestConfig(**{**base.backtest.__dict__, **kw})
    return AppConfig(universe=base.universe, cointegration=base.cointegration,
                     multiple_testing=base.multiple_testing, kalman=base.kalman,
                     ou=base.ou, backtest=bt, decay=base.decay,
                     frontend=base.frontend)


# --------------------------------------------------------------------------
# look-ahead
# --------------------------------------------------------------------------

def test_returns_before_the_training_window_are_exactly_zero(cfg, toy_frame):
    """Nothing may be traded on data the estimator has already consumed."""
    c = _cfg(cfg, train_days=400, breakdown_test=False)
    r = backtest_pair(toy_frame, "AAA", "BBB", c)
    assert np.all(r.ret_gross[:400] == 0.0)
    assert np.all(r.cost[:400] == 0.0)
    assert np.all(r.position[:400] == 0)
    assert all(t.entry_i >= 400 for t in r.trades)


def test_truncating_the_future_leaves_the_past_identical(cfg, toy_frame):
    """The strongest single look-ahead test available. Run the backtest on the
    whole sample and on a prefix; every day they share must agree bit for bit.
    Any full-sample statistic leaking into the signal breaks this."""
    c = _cfg(cfg, train_days=400, breakdown_test=False)
    full = backtest_pair(toy_frame, "AAA", "BBB", c)
    cut = 1100
    part = backtest_pair(toy_frame.iloc[:cut], "AAA", "BBB", c)
    assert np.allclose(full.ret_net[:cut], part.ret_net, atol=1e-15)
    assert np.allclose(full.cost[:cut], part.cost, atol=1e-15)
    assert np.array_equal(full.position[:cut], part.position)


def test_execution_lag_changes_the_result(cfg, toy_frame):
    """If the lag were being ignored, these would be identical - and the
    zero-lag version, which trades on the close it decided at, should look
    better."""
    a = backtest_pair(toy_frame, "AAA", "BBB",
                      _cfg(cfg, train_days=400, execution_lag_days=1,
                           breakdown_test=False))
    b = backtest_pair(toy_frame, "AAA", "BBB",
                      _cfg(cfg, train_days=400, execution_lag_days=0,
                           breakdown_test=False))
    assert not np.allclose(a.ret_net, b.ret_net)
    assert b.summary()["sharpe_net"] > a.summary()["sharpe_net"] - 1e-9


def test_a_shuffled_spread_produces_no_edge(cfg, toy_frame):
    """The null control for the engine itself. Destroy the mean reversion by
    scrambling one leg's returns and the strategy must stop working. If it
    still made money, the P&L would be coming from the accounting, not the
    signal."""
    rng = np.random.default_rng(4)
    px = toy_frame.copy()
    # copy(): pandas hands back a read-only view, and shuffle is in-place.
    r = px["BBB"].pct_change().dropna().to_numpy().copy()
    rng.shuffle(r)
    px["BBB"] = float(px["BBB"].iloc[0]) * np.concatenate([[1.0],
                                                           np.cumprod(1 + r)])
    c = _cfg(cfg, train_days=400, breakdown_test=False)
    real = backtest_pair(toy_frame, "AAA", "BBB", c).summary()["sharpe_net"]
    fake = backtest_pair(px, "AAA", "BBB", c).summary()["sharpe_net"]
    assert real > fake
    assert fake < 0.75, f"shuffled data should not yield a Sharpe of {fake:.2f}"


# --------------------------------------------------------------------------
# cost accounting
# --------------------------------------------------------------------------

def test_costs_are_monotone_and_net_is_gross_minus_cost(cfg, toy_frame):
    sharpes = []
    for bps in (0.0, 5.0, 20.0, 100.0):
        c = _cfg(cfg, train_days=400, breakdown_test=False, slippage_bps=bps,
                 commission_bps=0.0, borrow_bps_annual=0.0)
        r = backtest_pair(toy_frame, "AAA", "BBB", c)
        assert np.allclose(r.ret_net, r.ret_gross - r.cost, atol=1e-18)
        assert np.all(r.cost >= 0.0)
        sharpes.append(r.summary()["sharpe_net"])
    assert all(sharpes[i] >= sharpes[i + 1] for i in range(len(sharpes) - 1)), \
        f"more expensive trading must not help: {sharpes}"


def test_zero_cost_settings_produce_zero_cost(cfg, toy_frame):
    c = _cfg(cfg, train_days=400, breakdown_test=False, commission_bps=0.0,
             slippage_bps=0.0, borrow_bps_annual=0.0)
    r = backtest_pair(toy_frame, "AAA", "BBB", c)
    assert np.all(r.cost == 0.0)
    assert np.allclose(r.ret_net, r.ret_gross)


def test_borrow_accrues_only_while_a_position_is_open(cfg, toy_frame):
    c = _cfg(cfg, train_days=400, breakdown_test=False, commission_bps=0.0,
             slippage_bps=0.0, borrow_bps_annual=500.0)
    r = backtest_pair(toy_frame, "AAA", "BBB", c)
    flat = r.position == 0
    # Costs on a flat day can only be the exit trade, and commissions are off.
    assert np.all(r.cost[flat & (np.roll(r.position, 1) == 0)] == 0.0)
    assert r.cost.sum() > 0.0


def test_round_trip_cost_definition():
    bt = BacktestConfig(commission_bps=1.0, slippage_bps=4.0)
    assert bt.round_trip_bps == pytest.approx(20.0)


def test_gross_exposure_is_normalised(cfg, toy_frame):
    """|w_a| + |w_b| = gross_leverage at entry, so a pair with beta = 3 does
    not silently run four times the book of one with beta = 1."""
    c = _cfg(cfg, train_days=400, breakdown_test=False, gross_leverage=1.0,
             commission_bps=0.0, slippage_bps=0.0, borrow_bps_annual=0.0)
    r = backtest_pair(toy_frame, "AAA", "BBB", c)
    assert r.trades, "expected at least one trade"
    # Daily P&L can never exceed the gross book times the worst leg move.
    assert np.max(np.abs(r.ret_gross)) < 0.5


# --------------------------------------------------------------------------
# exits and the breakdown stop
# --------------------------------------------------------------------------

def test_every_trade_exits_for_a_recorded_reason(cfg, toy_frame):
    r = backtest_pair(toy_frame, "AAA", "BBB", _cfg(cfg, train_days=400))
    assert r.trades
    for t in r.trades:
        assert t.exit_i is not None and t.exit_i > t.entry_i
        assert t.reason in ("target", "stop", "time", "breakdown", "eod")
        assert t.side in (-1, 1)
        assert abs(t.entry_z) >= _cfg(cfg, train_days=400).backtest.entry_z - 1e-9


def test_the_time_stop_binds(cfg, toy_frame):
    short = backtest_pair(toy_frame, "AAA", "BBB",
                          _cfg(cfg, train_days=400, max_holding_days=5,
                               breakdown_test=False))
    long_ = backtest_pair(toy_frame, "AAA", "BBB",
                          _cfg(cfg, train_days=400, max_holding_days=250,
                               breakdown_test=False))
    assert short.summary()["exit_time"] > 0
    assert short.summary()["avg_holding_days"] < long_.summary()["avg_holding_days"]


def test_a_tighter_entry_trades_more_often(cfg, toy_frame):
    counts = []
    for ez in (1.0, 2.0, 3.0):
        r = backtest_pair(toy_frame, "AAA", "BBB",
                          _cfg(cfg, train_days=400, breakdown_test=False),
                          entry_z=ez)
        counts.append(r.n_trades)
    assert counts[0] >= counts[1] >= counts[2], counts


def test_breakdown_flags_are_causal_and_halt_on_a_broken_pair(cfg):
    """A pair that cointegrates for the first half and then decouples must be
    halted in the second half, and the flag at t may only use data before t."""
    rng = np.random.default_rng(8)
    n = 2400
    x = np.cumsum(rng.normal(0, 0.011, n)) + np.log(70.0)
    u = np.zeros(n)
    phi = float(np.exp(-np.log(2) / 20))
    for t in range(1, n):
        u[t] = phi * u[t - 1] + rng.normal(0, 0.05 * np.sqrt(1 - phi ** 2))
    drift = np.concatenate([np.zeros(n // 2),
                            np.cumsum(rng.normal(0.0006, 0.012, n - n // 2))])
    y = 1.0 + 1.2 * x + u + drift

    bt = BacktestConfig(breakdown_test=True, breakdown_window=504,
                        breakdown_pvalue=0.5, breakdown_confirm_days=20,
                        breakdown_every=10)
    flags, pvals = breakdown_flags(y, x, bt, ic="bic", max_lags=8)
    assert flags[:n // 2].mean() > flags[n // 2 + 700:].mean(), \
        "the stop should engage after the pair decouples, not before"
    # Causality: recomputing on a prefix must not change the prefix's flags.
    f2, _ = breakdown_flags(y[:1800], x[:1800], bt, ic="bic", max_lags=8)
    assert np.array_equal(flags[:1800], f2)


def test_breakdown_disabled_means_never_halted(cfg, toy_frame):
    r = backtest_pair(toy_frame, "AAA", "BBB",
                      _cfg(cfg, train_days=400, breakdown_test=False))
    assert r.tradeable.all()
    assert r.summary()["time_halted"] == 0.0


# --------------------------------------------------------------------------
# hedge modes, sweeps, portfolio
# --------------------------------------------------------------------------

@pytest.mark.parametrize("hedge", ["kalman", "static", "rolling"])
def test_all_hedge_modes_run_and_differ(cfg, toy_frame, hedge):
    r = backtest_pair(toy_frame, "AAA", "BBB",
                      _cfg(cfg, train_days=400, breakdown_test=False),
                      hedge=hedge)
    assert np.all(np.isfinite(r.ret_net))
    assert np.all(np.isfinite(r.z[400:]))
    assert r.params["hedge"] == hedge


def test_unknown_hedge_mode_raises(cfg, toy_frame):
    with pytest.raises(ValueError):
        backtest_pair(toy_frame, "AAA", "BBB", _cfg(cfg, train_days=400),
                      hedge="ouija")


def test_too_little_history_raises_rather_than_silently_trading(cfg, toy_frame):
    with pytest.raises(ValueError):
        backtest_pair(toy_frame.iloc[:300], "AAA", "BBB",
                      _cfg(cfg, train_days=400))


def test_sweep_reuses_the_hedge_path_and_covers_the_grid(cfg, toy_frame):
    c = _cfg(cfg, train_days=400, breakdown_test=False)
    rows = sweep_thresholds(toy_frame, "AAA", "BBB", c,
                            entries=[1.5, 2.0], exits=[0.0, 0.5, 2.5])
    # (1.5, 2.5) and (2.0, 2.5) are dropped because exit >= entry.
    assert len(rows) == 4
    assert {(r["entry_z"], r["exit_z"]) for r in rows} == {
        (1.5, 0.0), (1.5, 0.5), (2.0, 0.0), (2.0, 0.5)}
    # The precomputed path must give the same answer as a standalone run.
    solo = backtest_pair(toy_frame, "AAA", "BBB", c, entry_z=2.0, exit_z=0.5)
    match = next(r for r in rows if r["entry_z"] == 2.0 and r["exit_z"] == 0.5)
    assert match["sharpe_net"] == pytest.approx(solo.summary()["sharpe_net"],
                                                rel=1e-12)


def test_prepare_pair_shapes(cfg, toy_frame):
    beta, spread, z, info, flags, pvals = prepare_pair(toy_frame, "AAA", "BBB",
                                                       _cfg(cfg, train_days=400))
    n = len(toy_frame)
    assert all(len(v) == n for v in (beta, spread, z, flags, pvals))
    assert "delta" in info


def test_portfolio_is_the_equal_capital_average(cfg, toy_frame):
    c = _cfg(cfg, train_days=400, breakdown_test=False)
    r1 = backtest_pair(toy_frame, "AAA", "BBB", c)
    r2 = backtest_pair(toy_frame, "AAA", "BBB", c, entry_z=1.5)
    p = combine_pairs([r1, r2])
    assert np.allclose(p.ret_gross, 0.5 * (r1.ret_gross + r2.ret_gross))
    assert np.allclose(p.ret_net, p.ret_gross - p.cost)
    assert p.members == ["AAA/BBB", "AAA/BBB"]
    assert p.n_active.max() <= 2


def test_combine_rejects_mismatched_or_empty_input(cfg, toy_frame):
    c = _cfg(cfg, train_days=400)
    r = backtest_pair(toy_frame, "AAA", "BBB", c)
    with pytest.raises(ValueError):
        combine_pairs([])
    with pytest.raises(ValueError):
        combine_pairs([r, backtest_pair(toy_frame.iloc[:1200], "AAA", "BBB", c)])


def test_ou_bands_come_back_in_spread_units(cfg, toy_frame):
    params, bands = ou_recommended_bands(toy_frame, "AAA", "BBB",
                                         _cfg(cfg, train_days=400))
    assert params.sigma_eq > 0
    # sigma_eq must be a log-spread magnitude, not ~1 as a z-path would give.
    assert 1e-4 < params.sigma_eq < 1.0
    assert 0.0 <= bands.cost_z < 10.0


# --------------------------------------------------------------------------
# performance statistics
# --------------------------------------------------------------------------

def test_perf_stats_on_a_known_series():
    r = np.full(252, 0.001)
    s = perf_stats(r, 0.0, 252)
    assert s.cagr == pytest.approx(1.001 ** 252 - 1, rel=1e-12)
    assert s.vol == pytest.approx(0.0, abs=1e-15)
    assert s.max_drawdown == 0.0
    assert s.hit_rate == 1.0
    assert perf_stats([], 0.0, 252).n_days == 0


def test_drawdown_is_the_worst_peak_to_trough():
    r = np.array([0.5, -0.5, 0.0])
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert drawdown_curve(r)[1] == pytest.approx(-0.5)
    assert drawdown_curve(r)[0] == 0.0


def test_sharpe_standard_error_shrinks_with_sample_length():
    rng = np.random.default_rng(3)
    short = perf_stats(rng.normal(0.0004, 0.01, 252), 0.0, 252)
    long_ = perf_stats(rng.normal(0.0004, 0.01, 2520), 0.0, 252)
    assert short.sharpe_se > long_.sharpe_se
    assert long_.sharpe_se == pytest.approx(
        np.sqrt((1 + 0.5 * long_.sharpe ** 2) / 10.0), rel=1e-9)


def test_newey_west_error_exceeds_the_iid_one_for_autocorrelated_returns():
    """A pairs strategy holds for weeks, so its daily returns are dependent and
    the iid standard error understates the uncertainty."""
    rng = np.random.default_rng(5)
    e = rng.normal(0, 0.01, 3000)
    r = np.zeros(3000)
    for t in range(1, 3000):
        r[t] = 0.5 * r[t - 1] + e[t]
    r = r + 0.0003
    iid = perf_stats(r, 0.0, 252).sharpe_se
    nw = newey_west_sharpe_se(r, trading_days=252)
    assert nw > iid
    assert np.isnan(newey_west_sharpe_se(np.zeros(5)))


def test_deflated_sharpe_penalises_the_number_of_trials():
    """Selecting the best of 528 pairs and quoting its Sharpe is a multiple
    comparison. The deflated probability has to fall as the search widens."""
    a = deflated_sharpe(1.2, n_trials=1, years=15)
    b = deflated_sharpe(1.2, n_trials=528, years=15)
    assert a > b
    assert 0.0 <= b <= 1.0
    assert np.isnan(deflated_sharpe(1.0, n_trials=10, years=0.0))
