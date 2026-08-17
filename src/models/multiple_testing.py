"""What 528 simultaneous hypothesis tests do to a 5% threshold.

This is the module the project exists to write. A pairs screen over a universe
of ``n`` names runs ``n(n-1)/2`` tests. At ``n = 33`` that is 528. If none of
the pairs is cointegrated, the p-values are uniform on [0, 1] by construction,
so roughly ``0.05 x 528 = 26`` of them come back "significant at 5%" anyway.

The full-sample screen in this repo returns 27. The expected count under the
global null is 26.4. That is the headline number, and no amount of narrative
about why Morgan Stanley and Coca-Cola should trade together survives it.

Three corrections, in increasing order of how much they hurt:

* **Bonferroni** controls the family-wise error rate - the probability of even
  one false discovery - by testing each hypothesis at ``alpha/m``. Exact under
  any dependence, and brutally conservative: at m = 528 the per-test threshold
  is 9.5e-5.
* **Benjamini-Hochberg** controls the false discovery rate, the expected
  *fraction* of discoveries that are false. Far more powerful, and the right
  target here: a book of twenty pairs where three are noise is a business; a
  procedure that guarantees zero noise finds nothing.
* **Benjamini-Yekutieli** is BH with a ``sum(1/i)`` penalty, valid under
  arbitrary dependence. Pair p-values are *heavily* dependent - every pair
  containing SPY shares a series with 32 others - so BY is the honest choice
  and BH is the one everyone uses. Both are reported.

None of this is a substitute for the null experiment in ``null_discovery_rate``,
which just runs the same screen on independent random walks and counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class CorrectionResult:
    method: str
    alpha: float
    pvalues: np.ndarray
    adjusted: np.ndarray      # adjusted p-values, comparable to alpha directly
    reject: np.ndarray        # boolean
    threshold: float          # the largest raw p-value that was rejected, or 0
    n_tests: int

    @property
    def n_reject(self) -> int:
        return int(self.reject.sum())


def _monotone_from_largest(adj: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Enforce monotonicity of step-up adjusted p-values, walking down from the
    largest. Without this a step-up procedure can produce an adjusted p-value
    that is smaller for a larger raw p-value, which is nonsense."""
    out = adj.copy()
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1])
    return np.clip(out, 0.0, 1.0)[np.argsort(order)]


def correct(pvalues: Sequence[float], method: str = "benjamini_hochberg",
            alpha: float = 0.05) -> CorrectionResult:
    """Adjust ``pvalues`` for multiplicity.

    Returns adjusted p-values (so ``adjusted < alpha`` is the decision rule for
    every method, including the step-up ones) as well as the boolean rejections.
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    m = len(p)
    if m == 0:
        empty = np.zeros(0)
        return CorrectionResult(method, alpha, empty, empty,
                                np.zeros(0, dtype=bool), 0.0, 0)
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must be finite and in [0, 1]")

    if method == "none":
        adj = p.copy()
    elif method == "bonferroni":
        adj = np.clip(p * m, 0.0, 1.0)
    elif method in ("benjamini_hochberg", "benjamini_yekutieli"):
        # BY inflates the whole ladder by the harmonic number, which is the
        # price of dropping the positive-dependence assumption BH needs.
        c = 1.0 if method == "benjamini_hochberg" else float(np.sum(1.0 / np.arange(1, m + 1)))
        order = np.argsort(p)
        ranks = np.arange(1, m + 1)
        adj_sorted = p[order] * m * c / ranks
        adj = _monotone_from_largest(adj_sorted, order)
    else:
        raise ValueError(f"unknown correction {method!r}")

    reject = adj <= alpha
    thr = float(p[reject].max()) if reject.any() else 0.0
    return CorrectionResult(method=method, alpha=alpha, pvalues=p, adjusted=adj,
                            reject=reject, threshold=thr, n_tests=m)


def expected_false_positives(n_tests: int, alpha: float = 0.05) -> float:
    """``m * alpha``. One multiplication, and it is the number that ends most
    pairs-trading arguments before they start."""
    return float(n_tests) * float(alpha)


def storey_pi0(pvalues: Sequence[float], lam: float = 0.5) -> float:
    """Storey's estimate of the fraction of true nulls.

    Under the null p-values are uniform, so the density above ``lam`` estimates
    the null proportion: ``pi0 = #{p > lam} / (m (1 - lam))``. A ``pi0`` at or
    above 1 means the data contain no detectable signal at all - the p-value
    histogram is flat - which is a more damning read of a screen than any single
    rejection count, because it says the *whole distribution* looks like noise.
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    m = len(p)
    if m == 0:
        return float("nan")
    return float(np.sum(p > lam) / (m * (1.0 - lam)))


@dataclass(frozen=True)
class NullExperiment:
    """The empirical answer, as opposed to the formula."""

    n_trials: int
    n_tests: int
    alpha: float
    counts: np.ndarray            # discoveries per trial, raw threshold
    counts_bh: np.ndarray         # discoveries per trial, after BH
    theoretical: float

    @property
    def mean(self) -> float:
        return float(self.counts.mean())

    @property
    def mean_bh(self) -> float:
        return float(self.counts_bh.mean())

    @property
    def pct_with_any(self) -> float:
        return float((self.counts > 0).mean())

    @property
    def pct_with_any_bh(self) -> float:
        return float((self.counts_bh > 0).mean())

    def quantile(self, q: float) -> float:
        return float(np.quantile(self.counts, q))


def null_discovery_rate(n_series: int, n_obs: int, *, n_trials: int = 200,
                        alpha: float = 0.05, seed: int = 0, max_lags: int = 12,
                        ic: str = "bic", trend: str = "c",
                        progress_every: int = 0) -> NullExperiment:
    """Run the actual screen on independent random walks and count discoveries.

    This is the control group. ``n_series`` independent driftless random walks
    have no cointegrating relationship of any kind, so every rejection is a
    false one. Anything the procedure finds here is the floor that the real
    screen has to clear before its output means anything.

    Deliberately runs the *same* ``engle_granger_pair`` the real screen runs,
    including the two-direction conservative p-value and the ``n_series=2``
    critical values. A null experiment against a different procedure would
    measure nothing.
    """
    from .cointegration import all_pairs_of, engle_granger_pair

    rng = np.random.default_rng(seed)
    pairs = all_pairs_of(n_series)
    m = len(pairs)
    counts = np.zeros(n_trials, dtype=int)
    counts_bh = np.zeros(n_trials, dtype=int)

    for t in range(n_trials):
        # Log prices, so the walk is in the same units the real screen sees.
        w = np.cumsum(rng.normal(0.0, 0.012, size=(n_obs, n_series)), axis=0)
        w += np.log(100.0)
        ps = np.empty(m)
        for k, (i, j) in enumerate(pairs):
            ps[k] = engle_granger_pair(w[:, i], w[:, j], max_lags=max_lags,
                                       trend=trend, ic=ic).pvalue
        counts[t] = int((ps < alpha).sum())
        counts_bh[t] = correct(ps, "benjamini_hochberg", alpha).n_reject
        if progress_every and (t + 1) % progress_every == 0:
            print(f"    null trial {t + 1}/{n_trials}: "
                  f"{counts[t]} raw, {counts_bh[t]} after BH")

    return NullExperiment(n_trials=n_trials, n_tests=m, alpha=alpha,
                          counts=counts, counts_bh=counts_bh,
                          theoretical=expected_false_positives(m, alpha))


def summarise(pvalues: Sequence[float], methods: Sequence[str],
              alpha: float = 0.05) -> Dict[str, CorrectionResult]:
    return {mth: correct(pvalues, mth, alpha) for mth in methods}


__all__ = ["CorrectionResult", "correct", "expected_false_positives",
           "storey_pi0", "NullExperiment", "null_discovery_rate", "summarise"]
