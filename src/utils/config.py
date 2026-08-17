"""Typed configuration loaded from ``config.yaml``.

The rule for this repo: a number a model needs is either an argument the caller
passes, or it comes from here. Nothing in ``src/`` invents a constant.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class UniverseConfig:
    tickers: Tuple[str, ...] = ("XOM", "CVX", "COP", "EOG", "SLB",
                                "JPM", "BAC", "WFC", "C", "GS", "MS",
                                "KO", "PEP", "PG", "CL", "KMB",
                                "MSFT", "ORCL", "IBM", "CSCO", "INTC", "TXN",
                                "GLD", "GDX", "NEM", "AEM",
                                "SPY", "IVV", "VOO", "HD", "LOW", "T", "VZ")
    groups: Dict[str, str] = field(default_factory=dict)
    labels: Dict[str, str] = field(default_factory=dict)
    start: str = "2011-01-03"
    end: Optional[str] = None
    cache_file: str = "data/prices.csv"
    trading_days: int = 252
    min_history_days: int = 756
    synthetic_seed: int = 20260816
    synthetic_years: int = 15

    def label(self, ticker: str) -> str:
        return self.labels.get(ticker, ticker)

    def group(self, ticker: str) -> str:
        return self.groups.get(ticker, "Other")


@dataclass(frozen=True)
class CointegrationConfig:
    eg_max_lags: int = 12
    eg_trend: str = "c"
    adf_regression: str = "c"
    eg_ic: str = "bic"
    johansen_lags: int = 1
    johansen_det: int = 0
    min_half_life_days: float = 2.0
    max_half_life_days: float = 120.0
    min_abs_beta: float = 0.05
    max_abs_beta: float = 20.0
    min_crossings_per_year: float = 4.0


@dataclass(frozen=True)
class MultipleTestingConfig:
    alpha: float = 0.05
    methods: Tuple[str, ...] = ("none", "bonferroni", "benjamini_hochberg",
                                "benjamini_yekutieli")
    primary: str = "benjamini_hochberg"
    null_trials: int = 25
    null_series: int = 33
    null_seed: int = 20260816


@dataclass(frozen=True)
class KalmanConfig:
    delta: float = 1e-5
    obs_var: float = 1e-3
    q_alpha: float = 0.0
    fit_by_mle: bool = False
    delta_grid: Tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    init_var: float = 1.0
    burn_in_days: int = 60


@dataclass(frozen=True)
class OUConfig:
    dt_days: float = 1.0
    trading_days: int = 252
    band_grid_lo: float = 0.25
    band_grid_hi: float = 3.5
    band_grid_n: int = 66
    transaction_cost_sigma: float = 0.0


@dataclass(frozen=True)
class BacktestConfig:
    train_days: int = 504
    trade_days: int = 126
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_holding_days: int = 60
    hedge: str = "kalman"
    rolling_beta_days: int = 252
    breakdown_test: bool = True
    breakdown_window: int = 504
    breakdown_pvalue: float = 0.50
    breakdown_confirm_days: int = 20
    breakdown_every: int = 5
    commission_bps: float = 1.0
    slippage_bps: float = 4.0
    borrow_bps_annual: float = 50.0
    short_rebate_bps_annual: float = 0.0
    gross_leverage: float = 1.0
    execution_lag_days: int = 1
    vol_target: Optional[float] = None
    grid_entry_z: Tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5,
                                       2.75, 3.0, 3.5)
    grid_exit_z: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
    grid_stop_z: Tuple[float, ...] = (3.0, 4.0, 5.0, 99.0)

    @property
    def round_trip_bps(self) -> float:
        """Cost of opening *and* closing a two-leg position, in bp of gross.

        Two legs, two sides, commission plus slippage on each. This is the
        number the OU band optimiser has to beat before a trade is worth
        putting on, and it is why the optimal entry band is never at 1 sigma.
        """
        return 4.0 * (self.commission_bps + self.slippage_bps)


@dataclass(frozen=True)
class DecayConfig:
    n_splits: int = 4
    top_n: int = 20
    min_pairs: int = 5


@dataclass(frozen=True)
class FrontendConfig:
    round_decimals: int = 6
    price_decimals: int = 4
    data_file: str = "docs/data.js"
    detail_pairs: int = 24
    default_pair: Optional[str] = None


@dataclass(frozen=True)
class AppConfig:
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    cointegration: CointegrationConfig = field(default_factory=CointegrationConfig)
    multiple_testing: MultipleTestingConfig = field(default_factory=MultipleTestingConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    ou: OUConfig = field(default_factory=OUConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    decay: DecayConfig = field(default_factory=DecayConfig)
    frontend: FrontendConfig = field(default_factory=FrontendConfig)

    @staticmethod
    def load(path: Path | str | None = None) -> "AppConfig":
        """Read ``config.yaml``. A missing file is not an error: the dataclass
        defaults above are the same numbers, so the library still runs from an
        arbitrary working directory (a notebook, a test, the build script)."""
        p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        raw: Dict[str, Any] = {}
        if p.exists():
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        def sub(cls, key):
            d = raw.get(key, {}) or {}
            known = set(cls.__dataclass_fields__)
            clean = {}
            for k, v in d.items():
                if k not in known:
                    continue
                if isinstance(v, list):
                    v = tuple(v)
                clean[k] = v
            return cls(**clean)

        return AppConfig(
            universe=sub(UniverseConfig, "universe"),
            cointegration=sub(CointegrationConfig, "cointegration"),
            multiple_testing=sub(MultipleTestingConfig, "multiple_testing"),
            kalman=sub(KalmanConfig, "kalman"),
            ou=sub(OUConfig, "ou"),
            backtest=sub(BacktestConfig, "backtest"),
            decay=sub(DecayConfig, "decay"),
            frontend=sub(FrontendConfig, "frontend"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def pair_key(a: str, b: str) -> str:
    return f"{a}/{b}"


def all_pairs(tickers) -> List[Tuple[str, str]]:
    """Every unordered pair, in a deterministic order.

    The count matters more than the order: ``n(n-1)/2`` is the multiplicity the
    p-values have to be corrected for, and it grows quadratically. 33 names is
    528 tests.
    """
    ts = list(tickers)
    return [(ts[i], ts[j]) for i in range(len(ts)) for j in range(i + 1, len(ts))]


__all__ = ["AppConfig", "UniverseConfig", "CointegrationConfig",
           "MultipleTestingConfig", "KalmanConfig", "OUConfig", "BacktestConfig",
           "DecayConfig", "FrontendConfig", "REPO_ROOT", "DEFAULT_CONFIG_PATH",
           "pair_key", "all_pairs"]
