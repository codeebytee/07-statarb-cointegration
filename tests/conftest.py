"""Shared fixtures. Nothing here touches the network."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.universe import load_prices  # noqa: E402
from src.utils.config import AppConfig  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return AppConfig.load()


@pytest.fixture(scope="session")
def prices(cfg):
    """The committed snapshot if it exists, otherwise the synthetic panel.

    Deliberately never allows a network fetch: a test suite whose result depends
    on Yahoo being up is not a test suite.
    """
    return load_prices(cfg, allow_network=False)


@pytest.fixture(scope="session")
def log_prices(prices):
    return prices.log_prices()


@pytest.fixture(scope="session")
def synthetic(cfg):
    return load_prices(cfg, force_synthetic=True)


@pytest.fixture(scope="session")
def coint_pair():
    """Two series cointegrated by construction, plus the truth.

    ``y = 2 + 1.5 x + u`` with ``x`` a random walk and ``u`` a stationary AR(1)
    of known half-life. Any test that claims to detect cointegration has to
    detect this one.
    """
    rng = np.random.default_rng(20260816)
    n = 1500
    x = np.cumsum(rng.normal(0.0002, 0.011, n)) + np.log(80.0)
    half_life = 25.0
    phi = float(np.exp(-np.log(2.0) / half_life))
    sd_eq = 0.06
    u = np.empty(n)
    u[0] = rng.normal(0.0, sd_eq)
    eps = rng.normal(0.0, sd_eq * np.sqrt(1 - phi ** 2), n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + eps[t]
    y = 2.0 + 1.5 * x + u
    return {"x": x, "y": y, "beta": 1.5, "alpha": 2.0,
            "half_life": half_life, "sigma_eq": sd_eq, "phi": phi, "u": u}


@pytest.fixture(scope="session")
def independent_walks():
    """Two independent random walks: cointegrated by nobody."""
    rng = np.random.default_rng(99)
    n = 1500
    return (np.cumsum(rng.normal(0, 0.012, n)) + np.log(100.0),
            np.cumsum(rng.normal(0, 0.012, n)) + np.log(60.0))


@pytest.fixture(scope="session")
def toy_frame(coint_pair):
    """A price frame the backtest engine can run on."""
    n = len(coint_pair["x"])
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"AAA": np.exp(coint_pair["y"]),
                         "BBB": np.exp(coint_pair["x"])}, index=idx)
