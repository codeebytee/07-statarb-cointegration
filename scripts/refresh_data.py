r"""Re-pull the price panel from Yahoo and overwrite the committed snapshot.

    python scripts/refresh_data.py

This is the *only* script that touches the network. Everything else - the test
suite, the results pipeline, the frontend build - reads data/prices.csv, so a
clone with no internet reproduces every number in the repo exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.universe import fetch_yfinance, save_cache  # noqa: E402
from src.utils.config import AppConfig  # noqa: E402


def main() -> int:
    cfg = AppConfig.load()
    print(f"fetching {len(cfg.universe.tickers)} tickers from {cfg.universe.start} ...")
    try:
        px = fetch_yfinance(cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"fetch failed: {exc}", file=sys.stderr)
        print("the committed snapshot in data/ is unchanged", file=sys.stderr)
        return 1
    save_cache(cfg, px, "yfinance")
    print(f"wrote data/prices.csv: {len(px)} rows, "
          f"{px.index[0].date()} to {px.index[-1].date()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
