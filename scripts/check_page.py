r"""Verify ``docs/`` is shippable, and that the JS port agrees with ``src/``.

    python scripts/check_page.py

Two jobs.

**Static checks.** The page must open from ``file://`` with the network off:
required files present, no ``fetch()`` of a local path, no absolute-URL script
tag without a vendored fallback, total size under the 8 MB budget.

**Parity.** ``docs/index.html`` contains a JavaScript port of the backtest
engine, the OU fit, the first-passage band optimiser and the multiplicity
corrections, so the page can rerun the real thing on every slider move. A port
is a second implementation, and a second implementation is a liability unless it
is pinned to the first. This script extracts the port, runs it under Node
against the arrays the page actually ships, and compares every output to what
the Python library returns from those same arrays.

Feeding both sides the *shipped* (rounded) inputs is what makes the comparison
sharp. Rounding a log price to six decimals moves it by a millionth of a
percent; if the two engines were fed unrounded and rounded inputs respectively,
that difference would swamp the thing being tested.

Needs ``node`` on PATH for the parity half. Without it the static checks still
run and the parity section reports as skipped.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.pairs import backtest_pair  # noqa: E402
from src.models.multiple_testing import correct, storey_pi0  # noqa: E402
from src.models.ou import (cost_in_sigma, fit_ou, optimal_bands,  # noqa: E402
                           expected_time_to_barrier, expected_time_to_either)
from src.utils.config import AppConfig  # noqa: E402
from src.utils.stats import (deflated_sharpe, newey_west_sharpe_se,  # noqa: E402
                             perf_stats)

DOCS = ROOT / "docs"
INDEX = DOCS / "index.html"
DATA = DOCS / "data.js"

# The port lives between these two markers in index.html.
PORT_START = "const V = {"
PORT_END = "/* ==========================================================================\n   Application"

# Tolerances. Both sides run the same arithmetic in double precision, so the
# only differences should be summation order and the quadrature rule.
TOL = {"backtest": 1e-10, "stat": 1e-9, "band": 1e-7, "quad": 1e-9, "padj": 1e-12}

# The scenarios the parity check runs. Deliberately includes the degenerate
# corners the page lets a user reach: zero costs, no lag, no breakdown stop, and
# a stop inside the entry band.
SCENARIOS = [
    dict(entry_z=2.0, exit_z=0.5, stop_z=4.0, lag=1, one_way=5.0, borrow=50.0,
         breakdown=True, hold=60),
    dict(entry_z=1.0, exit_z=0.0, stop_z=8.0, lag=0, one_way=0.0, borrow=0.0,
         breakdown=False, hold=250),
    dict(entry_z=3.0, exit_z=1.5, stop_z=3.5, lag=2, one_way=25.0, borrow=500.0,
         breakdown=True, hold=20),
    dict(entry_z=2.5, exit_z=0.5, stop_z=2.0, lag=1, one_way=5.0, borrow=50.0,
         breakdown=True, hold=60),
]


class Report:
    def __init__(self) -> None:
        self.failed = 0
        self.skipped = 0

    def ok(self, name: str, detail: str = "") -> None:
        print(f"  PASS  {name}{('  ' + detail) if detail else ''}")

    def bad(self, name: str, detail: str) -> None:
        self.failed += 1
        print(f"  FAIL  {name}  {detail}")

    def skip(self, name: str, detail: str) -> None:
        self.skipped += 1
        print(f"  SKIP  {name}  {detail}")

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        self.ok(name, detail) if cond else self.bad(name, detail)

    def close(self, name: str, a, b, tol: float) -> None:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if a.shape != b.shape:
            self.bad(name, f"shape {a.shape} vs {b.shape}")
            return
        both_nan = ~np.isfinite(a) & ~np.isfinite(b)
        d = np.where(both_nan, 0.0, np.abs(a - b))
        worst = float(np.nanmax(d)) if d.size else 0.0
        self.check(name, worst <= tol, f"max |diff| = {worst:.3e} (tol {tol:g})")


# --------------------------------------------------------------------------
# static checks
# --------------------------------------------------------------------------

def static_checks(rep: Report) -> None:
    print("\nstatic checks")
    for p in (INDEX, DATA, DOCS / "vendor" / "plotly-cartesian.min.js",
              DOCS / "README_LOCAL.txt"):
        rep.check(f"{p.relative_to(ROOT)} exists", p.exists())
    if not INDEX.exists() or not DATA.exists():
        return

    html = INDEX.read_text(encoding="utf-8")
    # A fetch() of a local path is the classic file:// failure: it works behind
    # a dev server and returns a CORS error when the page is double-clicked.
    rep.check("no fetch() anywhere in the page", "fetch(" not in html)
    rep.check("no XMLHttpRequest", "XMLHttpRequest" not in html)
    rep.check("data.js loaded by <script src>", '<script src="data.js"></script>' in html)
    rep.check("plotly vendored locally",
              '<script src="vendor/plotly-cartesian.min.js"></script>' in html)
    cdn = re.findall(r'src="(https?://[^"]+)"', html)
    rep.check("CDN referenced only as a fallback", all("cdn.plot.ly" in u for u in cdn),
              f"{len(cdn)} absolute script URL(s)")
    rep.check("data.js assigns window.STATARB",
              DATA.read_text(encoding="utf-8", errors="ignore")[:400].find("window.STATARB") > 0
              or "window.STATARB" in DATA.read_text(encoding="utf-8", errors="ignore")[:800])

    total = sum(p.stat().st_size for p in DOCS.rglob("*") if p.is_file())
    rep.check("docs/ under 8 MB", total < 8e6, f"{total / 1e6:.2f} MB")


# --------------------------------------------------------------------------
# parity
# --------------------------------------------------------------------------

def extract_port() -> str:
    html = INDEX.read_text(encoding="utf-8")
    i = html.index(PORT_START)
    j = html.index(PORT_END)
    return html[i:j].rstrip().rstrip(";")


def node_available() -> bool:
    return shutil.which("node") is not None


NODE_DRIVER = r"""
const fs = require('fs');
global.window = {};
eval(fs.readFileSync(process.argv[2], 'utf8'));
const D = global.window.STATARB;
%PORT%;

const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const nDays = D.dates.length;
const dayGap = (function(){
  const g = new Float64Array(nDays); g[0] = 1;
  for (let i = 1; i < nDays; i++){
    const d0 = Date.parse(D.dates[i-1] + 'T00:00:00Z');
    const d1 = Date.parse(D.dates[i] + 'T00:00:00Z');
    g[i] = Math.max(Math.round((d1 - d0) / 86400000), 0);
  }
  return g;
})();
function prices(t){
  const lp = D.logPrices[t], out = new Float64Array(lp.length);
  for (let i = 0; i < lp.length; i++) out[i] = Math.exp(lp[i]);
  return out;
}
function flags(k){
  const s = D.detail[k].paths.tradeable, a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i) === 49 ? 1 : 0;
  return a;
}

const out = {backtests: [], ou: [], bands: [], quad: [], corrections: {},
             stats: [], misc: {}};

spec.backtests.forEach(function(c){
  const legs = c.pair.split('/');
  const p = D.detail[c.pair].paths;
  const r = V.backtestPair({
    pa: prices(legs[0]), pb: prices(legs[1]), z: p.z, beta: p.beta,
    tradeable: flags(c.pair), dayGap: dayGap, entryZ: c.entry_z, exitZ: c.exit_z,
    stopZ: c.stop_z, maxHold: c.hold, trainEnd: D.defaults.trainDays, lag: c.lag,
    oneWayBps: c.one_way, borrowBpsAnnual: c.borrow,
    leverage: D.defaults.grossLeverage, useBreakdown: c.breakdown});
  const s = V.summarise(r, D.defaults.tradingDays,
                        c.breakdown ? flags(c.pair) : null);
  let gross = 0, cost = 0;
  for (let i = 0; i < r.retNet.length; i++){ gross += r.retGross[i]; cost += r.cost[i]; }
  out.backtests.push({summary: s, sum_gross: gross, sum_cost: cost,
                      n_trades_open: r.trades.length,
                      first_trade: r.trades.length ? r.trades[0] : null,
                      nw_se: V.neweyWestSharpeSe(r.retNet, D.defaults.tradingDays)});
});

spec.ou.forEach(function(c){
  const p = D.detail[c.pair].paths;
  const seg = p.spread.slice(c.lo, c.hi);
  const f = V.fitOU(seg, c.dt);
  out.ou.push([f.kappa, f.mu, f.sigma, f.sigmaEq, f.phi, f.halfLife]);
});

spec.bands.forEach(function(c){
  const b = V.optimalBands(c.kappa, c.sigma_eq, c.cost_z, c.exit_z, c.lo, c.hi,
                           c.n, c.trading_days);
  out.bands.push({entry: b.entryZ, feasible: b.feasible, cycle: b.cycleDays,
                  tpy: b.tradesPerYear, ppt: b.profitPerTrade, rpy: b.retPerYear,
                  value: b.value.map(v => Number.isFinite(v) ? v : null)});
});

spec.quad.forEach(function(c){
  out.quad.push([V.expectedTimeToBarrier(c.from, c.to, c.kappa),
                 V.expectedTimeToEither(c.from, c.barrier, c.kappa)]);
});

const p = D.screen.eg_pvalue;
spec.methods.forEach(function(m){
  const r = V.correct(p, m, spec.alpha);
  out.corrections[m] = {adjusted: r.adjusted, n: r.nReject};
});
out.misc.pi0 = V.storeyPi0(p);
out.misc.deflated = spec.deflated.map(c =>
  V.deflatedSharpe(c.sharpe, c.n_trials, c.years, c.skew, c.kurtosis));
out.misc.ppf = spec.ppf.map(q => V.normPpf(q));
out.misc.cdf = spec.cdf.map(x => V.normCdf(x));

process.stdout.write(JSON.stringify(out));
"""


def parity(rep: Report) -> None:
    print("\nparity: JS port vs src/")
    if not node_available():
        rep.skip("node not on PATH", "install Node to run the parity half")
        return
    if not DATA.exists():
        rep.skip("docs/data.js missing", "run scripts/build_frontend.py")
        return

    cfg = AppConfig.load()
    data = json.loads(DATA.read_text(encoding="utf-8").split("window.STATARB = ", 1)[1]
                      .rsplit(";", 1)[0])
    pairs = list(data["detail"])[:3]

    # Both engines get the *shipped* arrays: prices reconstructed from the
    # rounded log prices, paths exactly as the page reads them.
    px = pd.DataFrame({t: np.exp(np.asarray(v, dtype=float))
                       for t, v in data["logPrices"].items()},
                      index=pd.to_datetime(data["dates"]))

    spec = {
        "backtests": [dict(pair=p, **s) for p in pairs for s in SCENARIOS],
        "ou": [{"pair": p, "lo": cfg.kalman.burn_in_days,
                "hi": cfg.backtest.train_days, "dt": cfg.ou.dt_days} for p in pairs],
        "bands": [{"kappa": np.log(2) / hl, "sigma_eq": se, "cost_z": cz,
                   "exit_z": 0.5, "lo": cfg.ou.band_grid_lo, "hi": cfg.ou.band_grid_hi,
                   "n": cfg.ou.band_grid_n, "trading_days": cfg.ou.trading_days}
                  for hl, se, cz in [(60.0, 0.06, 0.033), (5.0, 0.02, 0.10),
                                     (365.0, 0.15, 0.0), (30.0, 0.01, 2.0)]],
        "quad": [{"from": a, "to": b, "barrier": c, "kappa": k}
                 for a, b, c, k in [(0.0, 2.0, 2.0, 0.0116), (0.5, 3.5, 3.5, 0.05),
                                    (2.0, 0.5, 1.0, 0.001), (-1.0, 1.0, 2.5, 0.2)]],
        "methods": list(cfg.multiple_testing.methods),
        "alpha": cfg.multiple_testing.alpha,
        "deflated": [{"sharpe": s, "n_trials": n, "years": y, "skew": sk, "kurtosis": ku}
                     for s, n, y, sk, ku in [(0.19, 528, 15.6, -0.2, 4.0),
                                             (1.5, 60, 5.0, 0.0, 0.0),
                                             (-0.3, 528, 15.6, 0.5, 1.0)]],
        "ppf": [1e-6, 0.01, 0.3, 0.5, 0.7, 0.99, 1 - 1e-6, 1 - 1 / 528,
                1 - 1 / (528 * np.e)],
        "cdf": [-8.0, -3.3, -1.0, 0.0, 0.4, 2.5, 7.5, 12.0],
    }

    driver = NODE_DRIVER.replace("%PORT%", extract_port())
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "driver.js").write_text(driver, encoding="utf-8")
        (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        proc = subprocess.run(["node", str(d / "driver.js"), str(DATA), str(d / "spec.json")],
                              capture_output=True, text=True)
    if proc.returncode != 0:
        rep.bad("node driver", proc.stderr.strip().splitlines()[-1] if proc.stderr else "?")
        return
    js = json.loads(proc.stdout)

    # ---- normal distribution
    rep.close("normCdf", js["misc"]["cdf"], [_phi(x) for x in spec["cdf"]], 5e-15)
    from scipy import stats as sstats
    rep.close("normPpf", js["misc"]["ppf"], sstats.norm.ppf(spec["ppf"]), 1e-9)

    # ---- first-passage integrals
    py_quad = np.array([[expected_time_to_barrier(c["from"], c["to"], c["kappa"]),
                         expected_time_to_either(c["from"], c["barrier"], c["kappa"])]
                        for c in spec["quad"]])
    # Relative where there is something to be relative to: one of these cases is
    # a legitimate exact zero (starting outside the band), and 0/0 is not a
    # failure.
    scale = np.maximum(np.abs(py_quad), 1e-12)
    rel = np.abs(np.array(js["quad"]) - py_quad) / scale
    rep.check("first-passage integrals", float(rel.max()) < TOL["quad"],
              f"max relative diff = {rel.max():.3e}")

    # ---- OU fit
    py_ou = []
    for c in spec["ou"]:
        seg = np.asarray(data["detail"][c["pair"]]["paths"]["spread"][c["lo"]:c["hi"]],
                         dtype=float)
        f = fit_ou(seg, dt=c["dt"])
        py_ou.append([f.kappa, f.mu, f.sigma, f.sigma_eq, f.phi, f.half_life])
    rep.close("fit_ou", js["ou"], py_ou, TOL["stat"])

    # ---- band optimiser
    for i, c in enumerate(spec["bands"]):
        from src.models.ou import OUParams
        kappa, seq = c["kappa"], c["sigma_eq"]
        params = OUParams(kappa=kappa, mu=0.0, sigma=seq * np.sqrt(2 * kappa),
                          sigma_eq=seq, phi=float(np.exp(-kappa)),
                          half_life=np.log(2) / kappa, nobs=1000, dt=1.0,
                          bias_corrected=True)
        b = optimal_bands(params, cost_z=c["cost_z"], exit_z=c["exit_z"],
                          grid_lo=c["lo"], grid_hi=c["hi"], grid_n=c["n"],
                          trading_days=c["trading_days"])
        got = js["bands"][i]
        name = f"optimal_bands[{i}] (half-life {np.log(2) / kappa:.0f}d)"
        if not b.feasible:
            rep.check(name + " infeasible on both sides", not got["feasible"])
            continue
        same = (got["feasible"] and abs(got["entry"] - b.entry_z) < 1e-12
                and abs(got["cycle"] - b.expected_cycle_days) / b.expected_cycle_days < TOL["band"]
                and abs(got["rpy"] - b.expected_return_per_year)
                <= TOL["band"] * max(abs(b.expected_return_per_year), 1e-12))
        rep.check(name, same,
                  f"entry {got['entry']:.4f} vs {b.entry_z:.4f}, "
                  f"cycle {got['cycle']:.4f} vs {b.expected_cycle_days:.4f}")

    # ---- multiplicity
    p = np.asarray(data["screen"]["eg_pvalue"], dtype=float)
    for m in spec["methods"]:
        r = correct(p, m, spec["alpha"])
        rep.close(f"correct({m})", js["corrections"][m]["adjusted"], r.adjusted,
                  TOL["padj"])
        rep.check(f"correct({m}) rejections", js["corrections"][m]["n"] == r.n_reject,
                  f"{js['corrections'][m]['n']} vs {r.n_reject}")
    rep.close("storey_pi0", [js["misc"]["pi0"]], [storey_pi0(p)], 1e-12)

    # ---- deflated Sharpe
    rep.close("deflated_sharpe", js["misc"]["deflated"],
              [deflated_sharpe(c["sharpe"], c["n_trials"], c["years"], c["skew"],
                               c["kurtosis"]) for c in spec["deflated"]], 1e-9)

    # ---- the engine itself
    td_ = cfg.universe.trading_days
    for k, c in enumerate(spec["backtests"]):
        a, b = c["pair"].split("/")
        paths = data["detail"][c["pair"]]["paths"]
        pre = (np.asarray(paths["beta"], dtype=float),
               np.asarray(paths["spread"], dtype=float),
               np.asarray(paths["z"], dtype=float),
               {},
               np.array([ch == "1" for ch in paths["tradeable"]]),
               np.asarray(paths["pval"], dtype=float))
        cfg_run = AppConfig.load()
        bt = cfg_run.backtest.__dict__.copy()
        bt.update(max_holding_days=c["hold"], execution_lag_days=c["lag"],
                  commission_bps=c["one_way"], slippage_bps=0.0,
                  borrow_bps_annual=c["borrow"])
        from dataclasses import replace
        cfg_run = replace(cfg_run, backtest=type(cfg_run.backtest)(**bt))
        r = backtest_pair(px, a, b, cfg_run, entry_z=c["entry_z"], exit_z=c["exit_z"],
                          stop_z=c["stop_z"], breakdown=c["breakdown"], precomputed=pre)
        py = r.summary(td_)
        got = js["backtests"][k]["summary"]
        keys = ["sharpe_net", "sharpe_gross", "cagr_net", "vol", "max_dd",
                "n_trades", "trades_per_year", "avg_holding_days",
                "cost_drag_annual", "time_in_market", "time_halted",
                "win_rate_trades", "exit_target", "exit_stop", "exit_time",
                "exit_breakdown"]
        rep.close(f"backtest {c['pair']} scenario {k % len(SCENARIOS)}",
                  [got[key] for key in keys], [py[key] for key in keys],
                  TOL["backtest"])
        rep.close(f"  Newey-West SE {c['pair']} scenario {k % len(SCENARIOS)}",
                  [js["backtests"][k]["nw_se"]],
                  [newey_west_sharpe_se(r.ret_net, trading_days=td_)], TOL["stat"])


def _phi(x: float) -> float:
    from scipy import stats
    return float(stats.norm.cdf(x))


def main() -> int:
    rep = Report()
    static_checks(rep)
    parity(rep)
    print()
    if rep.failed:
        print(f"{rep.failed} check(s) FAILED")
        return 1
    print(f"all checks passed ({rep.skipped} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
