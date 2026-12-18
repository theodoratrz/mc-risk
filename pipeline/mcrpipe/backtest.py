"""VaR backtest on real prices: does the 99% VaR the engine forecasts each day
get breached about 1% of the time?

Each day t, from the prices of the `window` days up to t: calibrate correlated
GBM (vols and correlations of daily log returns, drift zero, the price at t as
spot), hold `notional` USD of each asset, and forecast the one-day VaR two ways:

  gbm         Monte Carlo through mcr_risk (the engine)
  historical  historical simulation: today's book under each of the window's
              daily moves, VaR the same order statistic mcr_risk uses

The next day's actual P&L, sum q_i (S_i,t+1 - S_i,t), is a breach when the loss
exceeds the VaR. The Kupiec proportion-of-failures test asks whether the breach
count fits the confidence over all days; the Basel traffic light counts
breaches over the last 250.

    python -m mcrpipe.coordinator backtest [--prices CSV] [--window 250] ...

Pure functions here; the coordinator stores the result in Postgres.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from . import report

DAYS_PER_YEAR = 252.0
BASEL_DAYS = 250


@dataclass
class Prices:
    names: list[str]
    dates: list[str]
    rows: list[list[float]]  # rows[t][i]: asset i on dates[t], USD per unit
    sha256: str


def read_prices(path: Path, per_usd: set[str]) -> Prices:
    """A price CSV as data/fx/ has it: '#' comments, a header `date,A,B,...`,
    one row per date, oldest first. Columns in `per_usd` are quoted as units per
    USD and are inverted, so every price is in USD."""
    raw = path.read_bytes()
    lines = [l for l in raw.decode().splitlines() if l.strip() and not l.startswith("#")]
    header = lines[0].split(",")
    if header[0] != "date":
        raise ValueError(f"{path}: the first column must be date")
    names = header[1:]
    unknown = per_usd - set(names)
    if unknown:
        raise ValueError(f"{path}: no column {sorted(unknown)}")
    dates, rows = [], []
    for line in lines[1:]:
        cells = line.split(",")
        if len(cells) != len(header):
            raise ValueError(f"{path}: bad row {line!r}")
        values = [float(c) for c in cells[1:]]
        if not all(v > 0 and math.isfinite(v) for v in values):
            raise ValueError(f"{path}: prices must be positive: {line!r}")
        rows.append([1.0 / v if n in per_usd else v for n, v in zip(names, values)])
        dates.append(cells[0])
    return Prices(names, dates, rows, hashlib.sha256(raw).hexdigest())


def log_returns(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(b / a) for a, b in zip(r0, r1)] for r0, r1 in zip(rows, rows[1:])]


@dataclass
class Calibration:
    spots: list[float]
    vols: list[float]  # annualised
    correlation: list[list[float]]


def calibrate(rows: list[list[float]]) -> Calibration:
    """What mcr::calibrate_gbm gives (sample covariance of the log returns,
    annualised), with drift zero: the backtest does not use the drift."""
    r = log_returns(rows)
    n, k = len(r), len(rows[0])
    if n < 2:
        raise ValueError("calibrate: need at least three prices")
    mean = [sum(x[i] for x in r) / n for i in range(k)]
    cov = [[sum((x[i] - mean[i]) * (x[j] - mean[j]) for x in r) / (n - 1) for j in range(k)]
           for i in range(k)]
    sd = [math.sqrt(cov[i][i]) for i in range(k)]
    corr = [[1.0 if i == j else cov[i][j] / (sd[i] * sd[j]) for j in range(k)] for i in range(k)]
    return Calibration(list(rows[-1]), [s * math.sqrt(DAYS_PER_YEAR) for s in sd], corr)


def tail_size(n: int, confidence: float) -> int:
    """mcr::tail_size: the ceil(n (1 - alpha)) worst values, with alpha read as
    the decimal it was written as (1 - 0.99 is not 0.01 in binary)."""
    return max(1, math.ceil(n * (1 - Fraction(repr(confidence)))))


def historical_var(cal: Calibration, positions: list[float], returns: list[list[float]],
                   confidence: float) -> float:
    pnl = sorted(sum(q * s * math.expm1(x) for q, s, x in zip(positions, cal.spots, r))
                 for r in returns)
    return -pnl[tail_size(len(pnl), confidence) - 1]


def job_text(cal: Calibration, positions: list[float], paths: int, seed: int,
             confidence: float) -> str:
    """A one-day job for mcr_risk (format: include/mcr/risk_io.hpp)."""
    lines = [f"asset {s!r} 0 {v!r}" for s, v in zip(cal.spots, cal.vols)]
    lines += ["correlation " + " ".join(repr(c) for c in row) for row in cal.correlation]
    lines += [f"horizon {1 / DAYS_PER_YEAR!r}",
              "positions " + " ".join(repr(q) for q in positions),
              "rate 0", f"paths {paths}", f"seed {seed}", f"confidences {confidence!r}"]
    return "\n".join(lines) + "\n"


def engine_var(mcr_risk: str, job: str, threads: int) -> float:
    with tempfile.NamedTemporaryFile("w", suffix=".job") as f:
        f.write(job)
        f.flush()
        out = subprocess.run([mcr_risk, "single", f.name, "--threads", str(threads)],
                             capture_output=True, text=True, check=True).stdout
    return report.parse(out).tails[0].var.value


def kupiec_p(breaches: int, days: int, p: float) -> float:
    """Kupiec's proportion-of-failures test: the p-value of the likelihood
    ratio of `breaches` in `days` at rate p, chi-squared with 1 degree of freedom."""
    x, n = breaches, days
    ll0 = (n - x) * math.log(1 - p) + x * math.log(p)
    ph = x / n
    ll1 = ((n - x) * math.log(1 - ph) if x < n else 0.0) + (x * math.log(ph) if x > 0 else 0.0)
    lr = max(0.0, -2.0 * (ll0 - ll1))
    return math.erfc(math.sqrt(lr / 2))


def basel_zone(breaches: int) -> str:
    """The Basel traffic light for 250 days at 99%: 0-4 green, 5-9 yellow, 10+ red."""
    return "green" if breaches <= 4 else "yellow" if breaches <= 9 else "red"


@dataclass
class Day:
    date: str  # the day whose P&L is tested; VaR was forecast the day before
    var: float
    pnl: float

    @property
    def breach(self) -> bool:
        return -self.pnl > self.var


@dataclass
class ModelResult:
    model: str
    days: list[Day] = field(default_factory=list)

    def breaches(self, last: int | None = None) -> int:
        days = self.days[-last:] if last else self.days
        return sum(d.breach for d in days)


@dataclass
class Backtest:
    names: list[str]
    sha256: str
    notional: float
    window: int
    confidence: float
    paths: int
    seed: int
    models: list[ModelResult]

    def summary(self, m: ModelResult) -> dict:
        n = len(m.days)
        last = m.breaches(BASEL_DAYS)
        return {"model": m.model, "days": n, "breaches": m.breaches(),
                "expected": n * (1 - self.confidence),
                "kupiec_p": kupiec_p(m.breaches(), n, 1 - self.confidence),
                "last250_breaches": last, "zone": basel_zone(last)}


def run(prices: Prices, *, window: int, confidence: float, notional: float, paths: int,
        seed: int, mcr_risk: str, jobs: int = 4, threads: int = 2,
        progress=lambda done, total: None) -> Backtest:
    rows = prices.rows
    if not window + 1 < len(rows):
        raise ValueError(f"need more than {window + 1} prices for a {window}-day window")
    returns = log_returns(rows)
    days = range(window, len(rows) - 1)  # forecast at t from rows t-window..t, test t+1

    def forecast(t: int) -> tuple[Day, Day]:
        cal = calibrate(rows[t - window:t + 1])
        positions = [notional / s for s in cal.spots]
        pnl = sum(q * (b - a) for q, a, b in zip(positions, rows[t], rows[t + 1]))
        date = prices.dates[t + 1]
        gbm = engine_var(mcr_risk, job_text(cal, positions, paths, seed, confidence), threads)
        hist = historical_var(cal, positions, returns[t - window:t], confidence)
        return Day(date, gbm, pnl), Day(date, hist, pnl)

    out: list[tuple[Day, Day]] = []
    with ThreadPoolExecutor(jobs) as ex:  # the work is in mcr_risk processes
        for i, pair in enumerate(ex.map(forecast, days)):
            out.append(pair)
            progress(i + 1, len(days))
    return Backtest(prices.names, prices.sha256, notional, window, confidence, paths, seed,
                    [ModelResult("gbm", [g for g, _ in out]),
                     ModelResult("historical", [h for _, h in out])])
