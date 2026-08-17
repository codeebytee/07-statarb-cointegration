"""Engle-Granger and Johansen: pinned against statsmodels, and against truth."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from src.models.cointegration import (_MAXEIG_CV, _TRACE_CV, all_pairs_of,
                                      diagnose_pair, engle_granger,
                                      engle_granger_pair, johansen,
                                      screen_pairs, zero_crossings)


# --------------------------------------------------------------------------
# Engle-Granger
# --------------------------------------------------------------------------

def test_engle_granger_matches_statsmodels_coint(coint_pair):
    mine = engle_granger(coint_pair["y"], coint_pair["x"], max_lags=12, ic="aic")
    theirs = coint(coint_pair["y"], coint_pair["x"], trend="c", maxlag=12,
                   autolag="AIC")
    assert mine.stat == pytest.approx(theirs[0], abs=1e-9)
    assert mine.pvalue == pytest.approx(theirs[1], abs=1e-11)


def test_engle_granger_recovers_the_planted_hedge_ratio(coint_pair):
    r = engle_granger(coint_pair["y"], coint_pair["x"])
    assert r.beta == pytest.approx(coint_pair["beta"], rel=0.03)
    assert r.alpha == pytest.approx(coint_pair["alpha"], abs=0.25)
    assert r.pvalue < 0.01
    assert r.half_life == pytest.approx(coint_pair["half_life"], rel=0.55)


def test_engle_granger_does_not_find_cointegration_in_noise(independent_walks):
    a, b = independent_walks
    assert engle_granger_pair(a, b).pvalue > 0.10


def test_direction_matters_and_the_conservative_rule_is_conservative(coint_pair):
    """Running one direction is a coin flip. The pair wrapper must report the
    less flattering of the two, not the better one."""
    p = engle_granger_pair(coint_pair["y"], coint_pair["x"])
    assert p.pvalue == max(p.forward.pvalue, p.reverse.pvalue)
    assert p.pvalue_optimistic == min(p.forward.pvalue, p.reverse.pvalue)
    assert p.pvalue >= p.pvalue_optimistic
    assert p.direction_gap == pytest.approx(
        abs(p.forward.pvalue - p.reverse.pvalue))
    assert p.chosen in ("forward", "reverse")
    assert p.best in (p.forward, p.reverse)


def test_direction_gap_is_material_somewhere_in_a_real_universe(log_prices):
    """Not a synthetic curiosity: on real data the two directions routinely
    straddle the 5% line."""
    gaps = []
    cols = list(log_prices.columns)[:12]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            p = engle_granger_pair(log_prices[cols[i]].to_numpy(),
                                   log_prices[cols[j]].to_numpy())
            gaps.append(p.direction_gap)
    assert max(gaps) > 0.05, "expected at least one pair where direction matters"


def test_engle_granger_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        engle_granger(np.zeros(10), np.zeros(11))
    with pytest.raises(ValueError):
        engle_granger(np.zeros(50), np.zeros(50), trend="quadratic")


# --------------------------------------------------------------------------
# Johansen
# --------------------------------------------------------------------------

@pytest.mark.parametrize("det_order", [-1, 0])
def test_johansen_matches_statsmodels(coint_pair, det_order):
    Y = np.column_stack([coint_pair["y"], coint_pair["x"]])
    mine = johansen(Y, lags=1, det_order=det_order)
    theirs = coint_johansen(Y, det_order, 1)
    assert np.allclose(mine.trace_stat, theirs.lr1, atol=1e-5)
    assert np.allclose(mine.maxeig_stat, theirs.lr2, atol=1e-5)
    assert np.allclose(mine.eigenvalues, theirs.eig, atol=1e-8)


def test_johansen_critical_value_tables_match_statsmodels(coint_pair):
    """The tables are hand-entered constants; this is the check that they were
    entered correctly."""
    Y = np.column_stack([coint_pair["y"], coint_pair["x"]])
    theirs = coint_johansen(Y, 0, 1)
    mine = johansen(Y, lags=1, det_order=0)
    assert np.allclose(mine.trace_crit, theirs.cvt, atol=1e-6)
    assert np.allclose(mine.maxeig_crit, theirs.cvm, atol=1e-6)
    assert _TRACE_CV[2][1] == pytest.approx(15.4943)
    assert _MAXEIG_CV[1][1] == pytest.approx(3.8415)


def test_johansen_finds_rank_one_when_there_is_one(coint_pair):
    Y = np.column_stack([coint_pair["y"], coint_pair["x"]])
    r = johansen(Y, lags=1, det_order=0)
    assert r.rank(level=1) == 1
    assert r.beta == pytest.approx(coint_pair["beta"], rel=0.06)
    # Eigenvalues come back sorted and inside [0, 1).
    assert np.all(np.diff(r.eigenvalues) <= 0)
    assert np.all((r.eigenvalues >= 0) & (r.eigenvalues < 1))


def test_johansen_rejects_rank_zero_at_about_the_nominal_rate():
    """A single draw of two independent walks is not a test of anything - the
    seed used elsewhere in this suite happens to produce a trace statistic of
    22 and a spurious rank of 2, which statsmodels reproduces exactly. What has
    to hold is the *rate*: over many draws, rank 0 should survive roughly 95%
    of the time. This is the same point the multiple-testing module makes, in
    miniature."""
    rng = np.random.default_rng(2026)
    n_trials, spurious = 120, 0
    for _ in range(n_trials):
        Y = np.cumsum(rng.normal(0, 0.012, size=(1200, 2)), axis=0)
        if johansen(Y, lags=1, det_order=0).rank(level=1) > 0:
            spurious += 1
    rate = spurious / n_trials
    assert 0.01 <= rate <= 0.14, f"spurious rank rate {rate:.3f} is off nominal"


def test_johansen_refuses_the_trend_case_rather_than_guessing(coint_pair):
    """No tabulated critical values for det_order = 1, so it raises instead of
    reporting a statistic against the wrong null."""
    Y = np.column_stack([coint_pair["y"], coint_pair["x"]])
    with pytest.raises(ValueError):
        johansen(Y, lags=1, det_order=1)


def test_johansen_survives_near_collinear_series():
    """Two share classes of the same index are nearly collinear. The symmetric
    eigen-solve must still return real, sorted eigenvalues."""
    rng = np.random.default_rng(5)
    f = np.cumsum(rng.normal(0, 0.01, 2000)) + np.log(400.0)
    Y = np.column_stack([f + rng.normal(0, 2e-4, 2000),
                         f + rng.normal(0, 2e-4, 2000)])
    r = johansen(Y, lags=1, det_order=0)
    assert np.all(np.isreal(r.eigenvalues))
    assert np.all(np.isfinite(r.trace_stat))
    assert r.rank(level=1) >= 1


# --------------------------------------------------------------------------
# the per-pair summary
# --------------------------------------------------------------------------

def test_diagnose_pair_orientation_is_always_a_on_b(coint_pair):
    """Whichever direction wins the tie-break, the reported beta must be the
    one that makes ``a - beta b`` the spread. Otherwise the app would show a
    hedge ratio the backtest does not use."""
    d = diagnose_pair(coint_pair["y"], coint_pair["x"], "AAA", "BBB")
    assert d.beta_eg == pytest.approx(coint_pair["beta"], rel=0.05)
    spread = coint_pair["y"] - d.beta_eg * coint_pair["x"] - d.alpha_eg
    assert abs(spread.mean()) < 0.02
    assert d.spread_sd == pytest.approx(coint_pair["sigma_eq"], rel=0.5)
    assert d.key == "AAA/BBB"


def test_reverse_regression_slope_is_not_the_reciprocal(coint_pair):
    """OLS attenuates toward zero, so ``1 / beta(b on a)`` sits above
    ``beta(a on b)``: the two are different estimators of the same quantity,
    not algebraic inverses. This is why ``diagnose_pair`` always reports the
    a-on-b slope - the one the traded spread is actually built from - rather
    than inverting whichever direction happened to fit better."""
    fwd = diagnose_pair(coint_pair["y"], coint_pair["x"], "AAA", "BBB").beta_eg
    rev = diagnose_pair(coint_pair["x"], coint_pair["y"], "BBB", "AAA").beta_eg
    inverted = 1.0 / rev
    assert inverted > fwd, "reverse-regression bias should push the slope up"
    assert (inverted - fwd) > 0.05, "the gap should be economically material"
    assert fwd == pytest.approx(coint_pair["beta"], rel=0.10)


def test_diagnose_pair_agrees_with_johansen_on_a_real_pair(coint_pair):
    d = diagnose_pair(coint_pair["y"], coint_pair["x"], "AAA", "BBB")
    assert d.eg_pvalue < 0.05
    assert d.joh_rejects95
    assert d.beta_joh == pytest.approx(d.beta_eg, rel=0.10)
    assert d.hurst < 0.5
    assert d.var_ratio < 1.0


def test_zero_crossings_counts_round_trips():
    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    assert zero_crossings(x, level=0.0) == 4
    assert zero_crossings(np.ones(50), level=0.0) == 0
    # A slow drift from one side to the other crosses exactly once, which is
    # what the tradeability filter is meant to catch.
    assert zero_crossings(np.linspace(-1, 1, 200), level=0.0) == 1


def test_screen_pairs_covers_every_pair(log_prices):
    cols = list(log_prices.columns)[:6]
    pairs = [(cols[i], cols[j]) for i in range(6) for j in range(i + 1, 6)]
    rows = screen_pairs(log_prices[cols], pairs)
    assert len(rows) == len(pairs) == 15
    assert {r.key for r in rows} == {f"{a}/{b}" for a, b in pairs}
    assert all(0.0 <= r.eg_pvalue <= 1.0 for r in rows)


def test_all_pairs_of_matches_the_combinatorial_count():
    assert len(all_pairs_of(33)) == 33 * 32 // 2 == 528
    assert all_pairs_of(3) == [(0, 1), (0, 2), (1, 2)]
