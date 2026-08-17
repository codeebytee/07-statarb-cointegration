"""Price history for the pair universe: cache first, then network, then synthetic.

Design rule from the queue spec: the app must never break for a visitor. So
``load_prices`` has three tiers —

1. the committed CSV snapshot in ``data/`` (what the repo ships and what every
   number in ``results/`` was computed from),
2. a live ``yfinance`` pull, only when explicitly asked for via
   ``scripts/refresh_data.py``,
3. a synthetic panel with cointegrated pairs *planted in it on purpose*.

Tier 3 deserves a note. A synthetic fallback made of independent random walks
would make this particular project lie: the screen would find nothing, the app
would have no pair to display, and a reader offline would conclude the code is
broken. So the generator builds each sector cluster as a common stochastic
trend plus a stationary idiosyncratic component — which is exactly the
Stock-Watson common-trends representation that *makes* a group cointegrated —
and the page labels the data source as synthetic wherever it shows a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils.config import AppConfig, REPO_ROOT


@dataclass(frozen=True)
class PriceData:
    """Adjusted closes plus the metadata the front end has to display."""

    prices: pd.DataFrame           # index: DatetimeIndex, columns: tickers
    source: str                    # "cache" | "yfinance" | "synthetic"
    as_of: str                     # ISO date of the last observation
    fetched_at: str                # ISO timestamp the snapshot was taken

    @property
    def tickers(self) -> List[str]:
        return list(self.prices.columns)

    def log_prices(self) -> pd.DataFrame:
        """Everything downstream works in logs.

        Two reasons, and both matter. A log spread ``log P_a - beta log P_b`` is
        scale-free, so the hedge ratio is a *ratio of returns* and a $40 stock
        and a $400 stock are comparable. And a dollar spread on two assets that
        both trend up has a variance that grows with the price level, which
        violates the constant-variance assumption every one of these tests
        makes.
        """
        return np.log(self.prices)

    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change().dropna(how="any")


# --------------------------------------------------------------------------
# tier 2: live fetch
# --------------------------------------------------------------------------

def fetch_yfinance(cfg: AppConfig) -> pd.DataFrame:
    """Adjusted closes from Yahoo. Raises on any failure; the caller decides."""
    import yfinance as yf

    u = cfg.universe
    raw = yf.download(list(u.tickers), start=u.start, end=u.end,
                      auto_adjust=True, progress=False, threads=True)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no rows")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise RuntimeError("yfinance response has no Close block")
        px = raw["Close"].copy()
    else:  # single ticker
        px = raw[["Close"]].copy()
        px.columns = [u.tickers[0]]

    missing = [t for t in u.tickers if t not in px.columns]
    if missing:
        raise RuntimeError(f"yfinance did not return {missing}")
    px = px[list(u.tickers)]

    # Yahoo occasionally emits a single-day NaN on a holiday that is a trading
    # day elsewhere. Forward-fill at most 3 days, then require a complete panel:
    # dropping the row is safer than inventing a price, and a pair trade priced
    # off an invented tick is a fabricated fill.
    px = px.ffill(limit=3).dropna(how="any")
    px.index = pd.to_datetime(px.index).tz_localize(None)
    if (px <= 0).any().any():
        raise RuntimeError("non-positive price in the panel; logs would be NaN")
    if len(px) < cfg.universe.min_history_days:
        raise RuntimeError(f"only {len(px)} usable rows returned")
    return px.sort_index()


# --------------------------------------------------------------------------
# tier 3: synthetic fallback with planted cointegration
# --------------------------------------------------------------------------

def synthetic_prices(cfg: AppConfig) -> pd.DataFrame:
    """A common-trends panel: one I(1) factor per sector, plus I(0) noise.

    For a cluster with common trend ``F_t`` and loading ``b_i``,

        log P_i,t = a_i + b_i F_t + u_i,t,   u_i ~ AR(1), |phi| < 1

    any pair in the cluster is cointegrated with vector ``(1, -b_i/b_j)``,
    because that combination annihilates ``F``. Loadings are drawn near 1 so
    the hedge ratios are plausible, and the AR(1) half-lives are drawn in the
    5-40 day range so the planted pairs are inside the tradeability filter.
    Cross-cluster pairs share nothing, so they are genuinely non-cointegrated
    and act as the control group for the multiple-testing panel.
    """
    u = cfg.universe
    rng = np.random.default_rng(u.synthetic_seed)
    tickers = list(u.tickers)
    n, days = len(tickers), int(u.synthetic_years * u.trading_days)

    groups = sorted({u.group(t) for t in tickers})
    # A market-wide trend everything loads on, so cross-cluster pairs are
    # correlated but not cointegrated - the honest hard case for the screen.
    market = np.cumsum(rng.normal(0.0003, 0.010, days))
    trends: Dict[str, np.ndarray] = {}
    for g in groups:
        trends[g] = market + np.cumsum(rng.normal(0.0, 0.008, days))

    cols = {}
    for t in tickers:
        g = u.group(t)
        b = float(rng.uniform(0.75, 1.30))
        # Index trackers are the degenerate case on purpose: near-identical
        # loading and a tiny residual, i.e. cointegrated but untradeable.
        if g == "Index":
            b, res_sd = 1.0, 0.0015
            half_life = 3.0
        else:
            res_sd = float(rng.uniform(0.04, 0.10))
            half_life = float(rng.uniform(5.0, 40.0))
        phi = float(np.exp(-np.log(2.0) / half_life))
        eps = rng.normal(0.0, res_sd * np.sqrt(1.0 - phi ** 2), days)
        resid = np.empty(days)
        resid[0] = rng.normal(0.0, res_sd)
        for k in range(1, days):
            resid[k] = phi * resid[k - 1] + eps[k]
        level = float(rng.uniform(np.log(25.0), np.log(250.0)))
        cols[t] = np.exp(level + b * trends[g] + resid)

    idx = pd.bdate_range(start=pd.Timestamp(u.start), periods=days)
    return pd.DataFrame(cols, index=idx, columns=tickers)


# --------------------------------------------------------------------------
# cache i/o
# --------------------------------------------------------------------------

def _cache_path(cfg: AppConfig) -> Path:
    return REPO_ROOT / cfg.universe.cache_file


def _meta_path(cfg: AppConfig) -> Path:
    return _cache_path(cfg).with_suffix(".meta.txt")


def save_cache(cfg: AppConfig, px: pd.DataFrame, source: str) -> None:
    p = _cache_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    px.round(6).to_csv(p, index_label="Date")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _meta_path(cfg).write_text(
        f"source={source}\nfetched_at={stamp}\n"
        f"rows={len(px)}\ncols={','.join(px.columns)}\n",
        encoding="utf-8")


def _read_cache(cfg: AppConfig) -> Optional[Tuple[pd.DataFrame, str, str]]:
    p = _cache_path(cfg)
    if not p.exists():
        return None
    px = pd.read_csv(p, index_col="Date", parse_dates=["Date"])
    if len(px) < cfg.universe.min_history_days:
        return None
    source, fetched = "cache", ""
    m = _meta_path(cfg)
    if m.exists():
        for line in m.read_text(encoding="utf-8").splitlines():
            if line.startswith("source="):
                source = line.split("=", 1)[1].strip()
            elif line.startswith("fetched_at="):
                fetched = line.split("=", 1)[1].strip()
    return px.sort_index(), source, fetched


# --------------------------------------------------------------------------
# the entry point everything else uses
# --------------------------------------------------------------------------

def load_prices(cfg: AppConfig | None = None, *, allow_network: bool = False,
                force_synthetic: bool = False) -> PriceData:
    """Cache first, then (optionally) the network, then synthetic.

    ``allow_network`` defaults to False so that a test run, a notebook, or the
    front-end build never depends on Yahoo being up or on the wifi being on.
    """
    cfg = cfg or AppConfig.load()

    if force_synthetic:
        px = synthetic_prices(cfg)
        return PriceData(px, "synthetic", px.index[-1].strftime("%Y-%m-%d"), "")

    cached = _read_cache(cfg)
    if cached is not None:
        px, source, fetched = cached
        return PriceData(px, source, px.index[-1].strftime("%Y-%m-%d"), fetched)

    if allow_network:
        try:
            px = fetch_yfinance(cfg)
            save_cache(cfg, px, "yfinance")
            got = _read_cache(cfg)
            if got is not None:
                px, source, fetched = got
                return PriceData(px, source, px.index[-1].strftime("%Y-%m-%d"), fetched)
        except Exception as exc:  # noqa: BLE001 - any failure falls through
            print(f"  yfinance unavailable ({exc}); using synthetic data")

    px = synthetic_prices(cfg)
    return PriceData(px, "synthetic", px.index[-1].strftime("%Y-%m-%d"), "")


__all__ = ["PriceData", "load_prices", "fetch_yfinance", "synthetic_prices",
           "save_cache"]
