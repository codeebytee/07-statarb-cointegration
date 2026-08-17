"""Multiplicity corrections: pinned against statsmodels and against theory."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.multiple_testing import (correct, expected_false_positives,
                                         null_discovery_rate, storey_pi0,
                                         summarise)


def test_bonferroni_is_exactly_p_times_m():
    p = np.array([0.001, 0.01, 0.04, 0.5])
    r = correct(p, "bonferroni", 0.05)
    assert np.allclose(r.adjusted, np.minimum(p * 4, 1.0))
    # 0.001*4 = 0.004 and 0.01*4 = 0.04 clear 0.05; 0.04*4 = 0.16 does not.
    assert r.n_reject == 2
    assert list(r.reject) == [True, True, False, False]
    assert r.threshold == pytest.approx(0.01)


@pytest.mark.parametrize("method", ["benjamini_hochberg", "benjamini_yekutieli"])
def test_step_up_matches_statsmodels(method):
    sm = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(4)
    p = np.concatenate([rng.uniform(0, 0.02, 30), rng.uniform(0, 1, 300)])
    mine = correct(p, method, 0.05)
    code = "fdr_bh" if method == "benjamini_hochberg" else "fdr_by"
    rej, adj, _, _ = sm.multipletests(p, alpha=0.05, method=code)
    assert np.allclose(mine.adjusted, adj, atol=1e-12)
    assert np.array_equal(mine.reject, rej)


def test_corrections_are_ordered_by_conservatism():
    rng = np.random.default_rng(8)
    p = np.concatenate([rng.uniform(0, 0.01, 20), rng.uniform(0, 1, 500)])
    res = summarise(p, ["none", "benjamini_hochberg", "benjamini_yekutieli",
                        "bonferroni"], 0.05)
    n = [res[m].n_reject for m in ("none", "benjamini_hochberg",
                                   "benjamini_yekutieli", "bonferroni")]
    assert n[0] >= n[1] >= n[2] >= n[3], f"non-monotone conservatism: {n}"


def test_adjusted_pvalues_are_monotone_in_the_raw_ones():
    """A step-up procedure that is not enforced monotone can rank a larger raw
    p-value as more significant. That would silently reorder the app's table."""
    rng = np.random.default_rng(12)
    p = rng.uniform(0, 1, 400)
    adj = correct(p, "benjamini_hochberg").adjusted
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-15)
    assert np.all((adj >= 0) & (adj <= 1))


def test_uncorrected_false_positive_rate_is_alpha():
    """The one-line arithmetic that the whole project turns on."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 528)
    assert expected_false_positives(528, 0.05) == pytest.approx(26.4)
    assert (p < 0.05).sum() == pytest.approx(26.4, abs=15)
    # And BH, on pure noise, should almost always find nothing.
    assert correct(p, "benjamini_hochberg", 0.05).n_reject <= 2


def test_storey_pi0_is_near_one_under_the_global_null():
    rng = np.random.default_rng(6)
    assert storey_pi0(rng.uniform(0, 1, 5000)) == pytest.approx(1.0, abs=0.06)
    # Half the tests genuinely non-null -> pi0 drops toward 0.5.
    mixed = np.concatenate([rng.uniform(0, 1, 2500),
                            rng.uniform(0, 0.001, 2500)])
    assert storey_pi0(mixed) < 0.65


def test_correct_validates_its_input():
    with pytest.raises(ValueError):
        correct([0.5, 1.4])
    with pytest.raises(ValueError):
        correct([0.5, np.nan])
    with pytest.raises(ValueError):
        correct([0.5], "holm-bonferroni")
    empty = correct([], "benjamini_hochberg")
    assert empty.n_reject == 0 and empty.n_tests == 0


@pytest.mark.slow
def test_null_experiment_finds_nothing_it_should_not():
    """The control group, in miniature: 6 independent walks give 15 pairs, and
    the same screen the real universe gets. BH should reject essentially never.

    Note the raw count comes in *below* ``m * alpha``. That is not a bug - the
    conservative two-direction p-value (the max of two dependent tests) is not
    uniform, so the textbook arithmetic overstates the false-positive rate for
    this particular procedure. It is the reason the project reports an
    empirical null alongside the formula.
    """
    ne = null_discovery_rate(6, 900, n_trials=12, alpha=0.05, seed=1)
    assert ne.n_tests == 15
    assert ne.mean <= ne.theoretical + 1.0
    assert ne.mean_bh <= 0.5
    assert ne.theoretical == pytest.approx(0.75)
    assert 0.0 <= ne.pct_with_any <= 1.0
