"""Figures for the README, as light and dark SVGs in docs/img, drawn from the
raw output in bench/results and nothing else.

    python3 -m pip install matplotlib numpy
    python3 docs/plots/make_plots.py            # every figure
    python3 docs/plots/make_plots.py --summary  # also print the derived numbers

Inputs (MACHINE = apple-m4 by default, --machine to change):
  Google Benchmark JSON from mcr_bench (--benchmark_repetitions=5, means):
    MACHINE-same-session-step{1,2,3}.json  single-thread speed per step
    MACHINE-step2-threads.json, MACHINE-step3-simd.json  thread scaling
    MACHINE-step4-variance-reduction.json  pricer time and standard error
  CSV from mcr_studies (one row per independent run of 20k paths):
    MACHINE-study-importance.csv, MACHINE-study-mixture.csv,
    MACHINE-study-antithetic.csv (--summary only), MACHINE-study-covariance.csv,
    MACHINE-study-convergence.csv, MACHINE-study-delta-normal.csv
  CSV from bench/run_scaling.sh: MACHINE-scaling.csv
  and, for the efficiency figures in --summary, the times in
    MACHINE-step4-risk-importance.json, MACHINE-step4-risk-shift-mixture.json
The only thing simulated here is the z-space illustration, which says so on
the figure; its loss threshold is the mixture study's 99.9% VaR.
"""

import argparse
import csv
import json
from collections import defaultdict
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean, variance

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "mc-risk"  # stable element ids: reruns give the same files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "img"
RESULTS = ROOT / "bench" / "results"
MACHINE = "apple-m4"


def gbench(name):
    """Mean aggregates of a Google Benchmark JSON file, by run name."""
    data = json.loads((RESULTS / f"{MACHINE}-{name}.json").read_text())
    return {b["run_name"]: b for b in data["benchmarks"]
            if b.get("aggregate_name") == "mean"}


def study(name):
    """Rows of a study CSV, grouped by (book, confidence, method)."""
    runs = defaultdict(list)
    with open(RESULTS / f"{MACHINE}-study-{name}.csv", newline="") as f:
        for r in csv.DictReader(f):
            runs[(r["book"], float(r["confidence"]), r["method"])].append(
                (float(r["var"]), float(r["cvar"]), int(r["components"])))
    return runs


def variance_ratio(runs, book, conf, base, method, k):
    """Variance across runs of measure k (0 VaR, 1 CVaR), base over method."""
    return (variance([r[k] for r in runs[(book, conf, base)]])
            / variance([r[k] for r in runs[(book, conf, method)]]))

# Categorical slots 1-3 (blue, orange, aqua), validated all-pairs for CVD in both
# modes; light-mode orange and aqua are under 3:1 on white, so every chart that
# uses them labels its series directly.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4",
                  region="#d9d9d9", series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d",
                 region="#3a3f47", series=["#338ced", "#e76624", "#00a888"]),
}


def style(ax, t, ylog=False):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["muted"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t["muted"], labelcolor=t["text"], labelsize=9, length=3)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    if ylog:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}x"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def figure(t, w, h, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), squeeze=False)
    fig.patch.set_facecolor(t["surface"])
    for ax in axes[0]:
        style(ax, t)
    return fig, axes[0]


def title(fig, t, text, sub):
    fig.text(0.01, 0.98, text, ha="left", va="top", fontsize=12, fontweight="bold",
             color=t["text"])
    fig.text(0.01, 0.905, sub, ha="left", va="top", fontsize=9, color=t["muted"])


def save(fig, name, mode):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{mode}.svg", facecolor=fig.get_facecolor(), dpi=200,
                metadata={"Date": None})
    plt.close(fig)


def times(v):
    """A ratio as a label: two significant figures, no exponent (265x, 4.6x)."""
    return f"{v:.0f}x" if v >= 100 else f"{v:.2g}x"


def grouped_bars(ax, t, groups, series, values, log_y=False, fmt="{:.1f}x", base=0.0):
    """values[s][g]; one colour per series in slot order, labels on the bars.
    Bars rise from `base` (1x on a log scale: a bar's length is its gain)."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for s in range(n):
        xs = x + (s - (n - 1) / 2) * width
        bars = ax.bar(xs, [v - base for v in values[s]], width, bottom=base,
                      color=t["series"][s], label=series[s], edgecolor=t["surface"],
                      linewidth=1.5)
        for b, v in zip(bars, values[s]):
            y = v
            ax.annotate(fmt(v) if callable(fmt) else fmt.format(v), (b.get_x() + b.get_width() / 2, y),
                        xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5, color=t["text"])
    ax.set_xticks(x, groups)
    style(ax, t, ylog=log_y)
    ax.tick_params(axis="x", length=0)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=n,
                    bbox_to_anchor=(0, 1.02))
    for text in leg.get_texts():
        text.set_color(t["text"])


# ----------------------------------------------------------------- speedups
# Single thread, paths per second; each step built at its own commit and run
# back to back (same-session-step1 to step3).
STEP_BENCH = {
    "GBM call": "BM_GbmCallPaths/1000000",
    "P&L, 1 asset": "BM_SimulatePnl/1",
    "P&L, 10 assets": "BM_SimulatePnl/10",
    "P&L, 50 assets": "BM_SimulatePnl/50",
}


def load_steps():
    runs = [gbench(f"same-session-step{i}") for i in (1, 2, 3)]
    return {label: tuple(r[b]["items_per_second"] / 1e6 for r in runs)
            for label, b in STEP_BENCH.items()}


def plot_speedup(mode):
    STEPS = load_steps()
    t = THEMES[mode]
    fig, (ax,) = figure(t, 7.2, 3.6)
    groups = list(STEPS)
    step2 = [v[1] / v[0] for v in STEPS.values()]
    step3 = [v[2] / v[0] for v in STEPS.values()]
    grouped_bars(ax, t, groups, ["step 2: thread pool", "step 3: batched SIMD kernels"],
                 [step2, step3])
    ax.set_ylim(0, 5.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.axhline(1.0, color=t["muted"], linewidth=0.8, linestyle=(0, (3, 3)))
    title(fig, t, "Single-thread throughput against the first version",
          "Apple M4, one thread, steps run back to back; step 1 = 1x")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.1)
    save(fig, "speedup", mode)


# ----------------------------------------------------------------- threads
# Wall-clock, M paths per second (step2-threads, step3-simd).
THREADS = [1, 2, 4, 8, 10]
THREAD_BENCH = {
    "GBM call, 10M paths": "BM_GbmCallThreads",
    "Risk report, 10 assets, 2M paths": "BM_SimulateRiskThreads",
}


def load_threads():
    runs = [gbench("step2-threads"), gbench("step3-simd")]
    return {label: tuple([r[f"{b}/{n}/real_time"]["items_per_second"] / 1e6 for n in THREADS]
                         for r in runs)
            for label, b in THREAD_BENCH.items()}


def plot_threads(mode):
    THREAD_DATA = load_threads()
    t = THEMES[mode]
    fig, axes = figure(t, 7.2, 3.4, ncols=2)
    for ax, (name, (s2, s3)) in zip(axes, THREAD_DATA.items()):
        for s, (label, ys) in enumerate([("step 2", s2), ("step 3", s3)]):
            ax.plot(THREADS, ys, color=t["series"][s], linewidth=2, marker="o",
                    markersize=5, markeredgecolor=t["surface"], markeredgewidth=1.5)
            ax.annotate(label, (THREADS[-1], ys[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9,
                        color=t["text"])
        ax.set_xticks(THREADS)
        ax.set_xlim(0.5, 12.5)
        ax.set_ylim(0, None)
        ax.set_title(name, loc="left", fontsize=10, color=t["text"])
        ax.set_xlabel("threads", fontsize=9, color=t["muted"])
        ax.axvspan(4.5, 12.5, color=t["grid"], alpha=0.5, linewidth=0)
        ax.text(11.9, ax.get_ylim()[1] * 0.04, "efficiency cores", ha="right",
                fontsize=8, color=t["muted"])
    axes[0].set_ylabel("M paths/s", fontsize=9, color=t["muted"])
    title(fig, t, "Thread scaling", "Wall-clock throughput, Apple M4 (4 performance + 6 efficiency cores)")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.14, wspace=0.25)
    save(fig, "threads", mode)


# ----------------------------------------------------------------- pricer
# Efficiency gain = (plain se^2 x time) / (method se^2 x time), from
# BM_PricerMethod/method/case in step4-variance-reduction.
PRICER_CASES = ["ATM call", "OTM call\nK = 130", "deep OTM call\nK = 160", "ITM put\nK = 120"]


def load_pricer():
    r = gbench("step4-variance-reduction")
    out = {}
    for c, label in enumerate(PRICER_CASES):
        cost = [r[f"BM_PricerMethod/{m}/{c}"]["se"] ** 2 * r[f"BM_PricerMethod/{m}/{c}"]["real_time"]
                for m in range(4)]
        out[label] = tuple(cost[0] / cost[m] for m in (1, 2, 3))
    return out


def plot_pricer(mode):
    PRICER = load_pricer()
    t = THEMES[mode]
    fig, (ax,) = figure(t, 7.2, 3.6)
    vals = list(zip(*PRICER.values()))
    grouped_bars(ax, t, list(PRICER), ["antithetic", "control variate", "both"],
                 [list(v) for v in vals], log_y=True, fmt=times, base=1.0)
    ax.set_ylim(1, 1000)
    title(fig, t, "Pricer: variance reduction efficiency",
          "Less compute for the same accuracy, against plain sampling (log scale); S0 = 100, vol 20%, T = 1")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.15)
    save(fig, "pricer-variance-reduction", mode)


# ----------------------------------------------------------------- importance sampling
# Variance ratio, plain over importance sampled, 200 runs of 20k paths each, on
# the 10-asset long/short book (study-importance).
CONF = ["95%", "99%", "99.9%", "99.99%"]
CONF_VALUES = [0.95, 0.99, 0.999, 0.9999]


def load_importance(book="10 assets"):
    runs = study("importance")
    return {m: tuple(variance_ratio(runs, book, c, "plain", "importance", k) for c in CONF_VALUES)
            for k, m in enumerate(("VaR", "CVaR"))}


def plot_importance(mode):
    IS_DATA = load_importance()
    t = THEMES[mode]
    fig, (ax,) = figure(t, 7.2, 3.6)
    style(ax, t, ylog=True)
    x = np.arange(len(CONF))
    for s, (measure, ys) in enumerate(IS_DATA.items()):
        ax.plot(x, ys, color=t["series"][s], linewidth=2, marker="o", markersize=5,
                markeredgecolor=t["surface"], markeredgewidth=1.5)
        ax.annotate(measure, (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=t["text"])
        for xi, y in zip(x, ys):
            ax.annotate(times(y), (xi, y), xytext=(0, 8 if s else -13),
                        textcoords="offset points", ha="center", fontsize=7.5,
                        color=t["muted"])
    ax.set_xticks(x, CONF)
    ax.set_xlim(-0.3, 3.6)
    ax.set_ylim(3, 30000)
    ax.set_xlabel("confidence", fontsize=9, color=t["muted"])
    title(fig, t, "Importance sampling: tail error against plain sampling",
          "Variance over 200 runs of 20k paths, plain / importance sampled (log scale); "
          "10-asset book, 10 days")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.14)
    save(fig, "importance-sampling", mode)


# ----------------------------------------------------------------- mixture
# VaR variance ratio against plain at 99.9%, 200 runs of 20k paths, one-year
# books (study-mixture).
MIXTURE_BOOKS = ["short 2", "short 4", "short 10", "short 50", "pair", "long 4"]


def load_mixture(conf=0.999, k=0):
    runs = study("mixture")
    return {b: tuple(variance_ratio(runs, b, conf, "plain", m, k) for m in ("single", "mixture"))
            for b in MIXTURE_BOOKS}


def plot_mixture(mode):
    MIXTURE = load_mixture()
    t = THEMES[mode]
    fig, (ax,) = figure(t, 7.2, 3.6)
    style(ax, t)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    books = list(MIXTURE)[::-1]
    for i, book in enumerate(books):
        single, mixed = MIXTURE[book]
        ax.plot([single, mixed], [i, i], color=t["muted"], linewidth=1.5, zorder=1)
        for s, v in enumerate((single, mixed)):
            ax.plot(v, i, marker="o", markersize=8, color=t["series"][s],
                    markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=2)
        lo, hi = sorted((single, mixed))
        ax.annotate(times(lo), (lo, i), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=t["text"])
        ax.annotate(times(hi), (hi, i), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=t["text"])
    ax.set_yticks(range(len(books)), books)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.4, 1500)
    ax.set_ylim(-0.6, len(books) - 0.1)
    for s, label in enumerate(["single shift", "mixture of shifts"]):
        ax.plot([], [], marker="o", linestyle="", markersize=8, color=t["series"][s],
                label=label)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left", ncols=2,
                    bbox_to_anchor=(0, 0.98))
    for text in leg.get_texts():
        text.set_color(t["text"])
    title(fig, t, "Single shift vs mixture of shifts, VaR at 99.9%",
          "Variance reduction against plain sampling (log scale); one-year books, vol 60% "
          "(pair: 40%, rho 0.9)")
    fig.subplots_adjust(left=0.11, right=0.98, top=0.76, bottom=0.08)
    save(fig, "shift-mixture", mode)


# ----------------------------------------------------------------- z-space picture
# Short one unit each of two uncorrelated assets (S0 100, mu 5%, vol 60%, one
# year): the loss region {P&L <= -VaR} at 99.9% (VaR: the mean of the mixture
# study's 200 runs) and where each scheme puts its paths. Simulated here with
# numpy for the picture only.
S0, MU, VOL, H = 100.0, 0.05, 0.6, 1.0
D = (MU - 0.5 * VOL * VOL) * H
S = VOL * sqrt(H)
THRESH = None  # loss beyond VaR  <=>  e^{d+s z1} + e^{d+s z2} >= THRESH; set in main


def set_threshold():
    global THRESH
    var = mean(r[0] for r in study("mixture")[("short 2", 0.999, "mixture")])
    THRESH = 2.0 + var / S0


def in_loss(z):
    return np.exp(D + S * z[:, 0]) + np.exp(D + S * z[:, 1]) >= THRESH


def mixture_points():
    axis = (log(THRESH - exp(D)) - D) / S        # one asset jumps, the other stays
    diag = (log(THRESH / 2.0) - D) / S           # both move together
    pts = [(axis, 0.0), (0.0, axis), (diag, diag)]
    mass = [exp(-0.5 * (x * x + y * y)) / max(sqrt(x * x + y * y), 1.0) for x, y in pts]
    total = sum(mass)
    probs = [0.1] + [0.9 * m / total for m in mass]
    return [(0.0, 0.0)] + pts, probs


def plot_zspace(mode):
    t = THEMES[mode]
    rng = np.random.default_rng(7)
    n = 1500
    beta = 3.090232306167813  # Phi^-1(0.999)
    single = np.full(2, beta / sqrt(2.0))
    centres, probs = mixture_points()
    pick = rng.choice(len(centres), size=n, p=probs)
    c = np.array(centres)
    p = np.array(probs)

    def weight(z, thetas, ps):  # phi(z) / sum_k p_k phi(z - theta_k)
        a = z @ thetas.T - 0.5 * (thetas ** 2).sum(axis=1)
        return 1.0 / (np.exp(a) * ps).sum(axis=1)

    plain = rng.standard_normal((n, 2))
    shifted = rng.standard_normal((n, 2)) + single
    mixed = rng.standard_normal((n, 2)) + c[pick]
    schemes = [
        ("plain", plain, np.ones(n), [(0.0, 0.0)]),
        ("single shift", shifted, weight(shifted, single[None, :], np.ones(1)),
         [tuple(single)]),
        ("mixture of shifts", mixed, weight(mixed, c, p), centres[1:]),
    ]
    fig, axes = figure(t, 7.6, 3.5, ncols=3)
    g = np.linspace(-4, 7, 400)
    gx, gy = np.meshgrid(g, g)
    region = np.exp(D + S * gx) + np.exp(D + S * gy) >= THRESH
    for ax, (name, z, w, marks) in zip(axes, schemes):
        ax.grid(False)
        ax.contourf(gx, gy, region, levels=[0.5, 1.5], colors=[t["region"]])
        ax.contour(gx, gy, region.astype(float), levels=[0.5], colors=[t["muted"]],
                   linewidths=1)
        ax.scatter(z[:, 0], z[:, 1], s=3, color=t["series"][0], alpha=0.5, linewidths=0,
                   rasterized=True)  # 4,500 dots as vectors would be ~700 KB
        for mx, my in marks:
            ax.plot(mx, my, marker="+", markersize=10, color=t["text"], markeredgewidth=1.8)
        # Effective tail paths (sum W)^2 / sum W^2 over the tail: what the
        # estimate's variance is worth, in plain-sample terms.
        tw = w[in_loss(z)]
        ess = tw.sum() ** 2 / (tw ** 2).sum() if tw.size else 0.0
        ax.set_title(f"{name}\n{tw.size} paths in the loss region,\nworth {ess:.0f} "
                     "equally weighted ones", loc="left", fontsize=8.5, color=t["text"])
        ax.set_xlim(-4, 7)
        ax.set_ylim(-4, 7)
        ax.set_aspect("equal")
        ax.set_xlabel("z1", fontsize=9, color=t["muted"])
    axes[0].set_ylabel("z2", fontsize=9, color=t["muted"])
    axes[0].text(6.6, 6.4, "loss beyond\n99.9% VaR", ha="right", va="top", fontsize=8,
                 color=t["text"])
    title(fig, t, "Where the paths go: short two uncorrelated assets for a year",
          "1,500 normals per panel, simulated for this picture; + marks each shift "
          "(mixture: design points, before refinement)")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.68, bottom=0.12, wspace=0.18)
    save(fig, "z-space", mode)


# ----------------------------------------------------------------- validation
def rows(name):
    with open(RESULTS / f"{MACHINE}-study-{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def loglog_axes(ax, t, xlabel, ylabel):
    style(ax, t)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_xlabel(xlabel, fontsize=9, color=t["muted"])
    ax.set_ylabel(ylabel, fontsize=9, color=t["muted"])


def line(ax, t, slot, xs, ys, label, dashed=False, marker=True, dy=0, at=-1):
    """A series with its name at point `at` (default the end), nudged dy points."""
    ax.plot(xs, ys, color=t["muted"] if slot is None else t["series"][slot],
            linewidth=1.2 if dashed else 2, linestyle=(0, (4, 3)) if dashed else "-",
            marker="o" if marker else None, markersize=5, markeredgecolor=t["surface"],
            markeredgewidth=1.5)
    end = at == -1  # otherwise above and right of point `at`: clear of a falling line
    ax.annotate(label, (xs[at], ys[at]), xytext=(6, dy) if end else (8, 8),
                textcoords="offset points", ha="left", va="center" if end else "bottom",
                fontsize=8.5, color=t["muted"] if slot is None else t["text"])


def load_convergence():
    """Relative RMS error against the closed form, by (case, method): (paths, rmse)."""
    sq = defaultdict(list)
    for r in rows("convergence"):
        e, x = float(r["estimate"]), float(r["exact"])
        sq[(r["case"], r["method"], int(r["paths"]))].append(((e - x) / x) ** 2)
    out = defaultdict(list)
    for (case, method, n), v in sorted(sq.items(), key=lambda kv: kv[0][2]):
        out[(case, method)].append((n, sqrt(mean(v))))
    return out


def plot_convergence(mode):
    t = THEMES[mode]
    data = load_convergence()
    fig, axes = figure(t, 7.6, 3.5, ncols=2)
    panels = [
        ("ATM call against Black-Scholes",
         [(0, ("ATM call", "plain"), "plain", 0),
          (1, ("ATM call", "antithetic+cv"), "antithetic + CV", 0)]),
        ("One asset, 99%, against the exact lognormal",
         [(0, ("VaR 99%", "plain"), "VaR, plain", 6), (0, ("CVaR 99%", "plain"), "CVaR, plain", -6),
          (1, ("VaR 99%", "importance"), "VaR, IS", 4), (1, ("CVaR 99%", "importance"), "CVaR, IS", -4)]),
    ]
    for ax, (name, series) in zip(axes, panels):
        loglog_axes(ax, t, "paths", "relative RMS error")
        for slot, key, label, dy in series:
            xs, ys = zip(*data[key])
            line(ax, t, slot, xs, ys, label, dy=dy)
        # 1/sqrt(N) through the first plain point, labelled above its middle
        x0, y0 = data[series[0][1]][0]
        xs = [x0 * 4 ** k for k in range(len(data[series[0][1]]))]
        line(ax, t, None, xs, [y0 * sqrt(x0 / x) for x in xs], "1/sqrt(N)", dashed=True,
             marker=False, at=len(xs) // 2)
        ax.set_title(name, loc="left", fontsize=9.5, color=t["text"])
        ax.set_xlim(None, xs[-1] * 30)
    title(fig, t, "Convergence to closed forms",
          "RMS of (estimate - exact) / exact over 100 independent runs per path count")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.14, wspace=0.3)
    save(fig, "convergence", mode)


def load_delta_normal():
    out = defaultdict(list)
    for r in rows("delta-normal"):
        c = float(r["confidence"])
        out[c].append((float(r["horizon_days"]), float(r["var"]) / float(r["dn_var"]) - 1.0,
                       float(r["cvar"]) / float(r["dn_cvar"]) - 1.0))
    return out


def plot_delta_normal(mode):
    t = THEMES[mode]
    data = load_delta_normal()
    fig, (ax,) = figure(t, 7.2, 3.6)
    loglog_axes(ax, t, "horizon (trading days)", "|engine / delta-normal - 1|")
    for slot, c in enumerate(sorted(data)):
        pts = sorted(data[c])
        line(ax, t, slot, [p[0] for p in pts], [abs(p[1]) for p in pts], f"VaR {c:.1%}")
    pts = sorted(data[0.99])
    xs = [pts[2][0], pts[-1][0]]
    line(ax, t, None, xs, [abs(pts[2][1]) * sqrt(x / xs[0]) for x in xs], "sqrt(h)", dashed=True,
         marker=False, dy=-4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.set_xlim(None, 150)
    title(fig, t, "Engine VaR against the delta-normal closed form",
          "10-asset long/short book, 4M paths per point; below 0.1 day the gap is Monte Carlo noise")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.8, bottom=0.14)
    save(fig, "delta-normal", mode)


def load_covariance():
    by = defaultdict(list)
    exp_ = {}
    for r in rows("covariance"):
        n = int(r["observations"])
        by[n].append((float(r["frobenius_rel"]), float(r["max_corr_abs"])))
        exp_[n] = float(r["expected_frobenius_rel"])
    ns = sorted(by)
    return ns, by, exp_


def plot_covariance(mode):
    t = THEMES[mode]
    ns, by, expected = load_covariance()
    fig, (ax,) = figure(t, 7.2, 3.6)
    loglog_axes(ax, t, "observations", "error")
    cov = [np.median([v[0] for v in by[n]]) for n in ns]
    lo = [np.percentile([v[0] for v in by[n]], 10) for n in ns]
    hi = [np.percentile([v[0] for v in by[n]], 90) for n in ns]
    ax.fill_between(ns, lo, hi, color=t["series"][0], alpha=0.15, linewidth=0)
    line(ax, t, 0, ns, cov, "covariance\n(relative Frobenius)", dy=10)
    line(ax, t, 1, ns, [np.median([v[1] for v in by[n]]) for n in ns],
         "largest correlation\nerror", dy=-10)
    line(ax, t, None, ns, [expected[n] for n in ns], "theory: sqrt(E||S - Sigma||^2) / ||Sigma||",
         dashed=True, marker=False, at=len(ns) // 2)
    ax.set_ylim(4e-4, None)
    ax.set_xlim(None, ns[-1] * 20)
    title(fig, t, "Covariance estimator recovers the true matrix",
          "Five synthetic assets with known covariance; median of 50 series per length "
          "(band: 10th-90th percentile)")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.14)
    save(fig, "covariance", mode)


# ----------------------------------------------------------------- scaling
SCALING_WORKLOADS = {"gbm-call": "GBM call, 10M paths", "risk-10": "Risk report, 10 assets, 2M paths"}


def load_scaling():
    """Median wall time per (workload, backend, threads), and the file's '#' header."""
    path = RESULTS / f"{MACHINE}-scaling.csv"
    lines = path.read_text().splitlines()
    meta = [l[2:] for l in lines if l.startswith("# ")]
    times = defaultdict(list)
    for r in csv.DictReader(l for l in lines if not l.startswith("#")):
        times[(r["workload"], r["backend"], int(r["threads"]))].append(float(r["seconds"]))
    return {k: float(np.median(v)) for k, v in times.items()}, meta


def scaling_table():
    med, meta = load_scaling()
    out = {}
    for w in SCALING_WORKLOADS:
        base = med[(w, "serial", 0)]
        for b in ("threads", "openmp"):
            pts = sorted((t, base / s) for (ww, bb, t), s in med.items() if ww == w and bb == b)
            out[(w, b)] = [(t, sp, sp / t) for t, sp in pts]
    return out, meta


def plot_scaling(mode):
    t = THEMES[mode]
    table, meta = scaling_table()
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.2), squeeze=False)
    fig.patch.set_facecolor(t["surface"])
    names = {"threads": "std::thread pool", "openmp": "OpenMP"}
    for col, (w, wname) in enumerate(SCALING_WORKLOADS.items()):
        for row, (k, label) in enumerate(((1, "speedup over serial"), (2, "parallel efficiency"))):
            ax = axs[row][col]
            style(ax, t)
            pts_all = []
            for slot, b in enumerate(("threads", "openmp")):
                pts = table.get((w, b), [])
                if not pts:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[k] for p in pts]
                pts_all += xs
                ax.plot(xs, ys, color=t["series"][slot], linewidth=2, marker="o", markersize=4.5,
                        markeredgecolor=t["surface"], markeredgewidth=1.2, label=names[b])
            n = max(pts_all)
            ideal = list(range(1, n + 1))
            ax.plot(ideal, ideal if k == 1 else [1.0] * n, color=t["muted"], linewidth=1.2,
                    linestyle=(0, (4, 3)))
            ax.annotate("ideal", (n, n if k == 1 else 1.0), xytext=(-2, 4 if k == 1 else -10),
                        textcoords="offset points", ha="right", fontsize=8, color=t["muted"])
            ax.axvspan(4.5, n + 0.5, color=t["grid"], alpha=0.5, linewidth=0)
            ax.set_xlim(0.5, n + 0.5)
            ax.set_xticks(ideal)
            ax.set_ylim(0, n + 0.5 if k == 1 else 1.15)
            if k == 2:
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
                ax.set_xlabel("threads", fontsize=9, color=t["muted"])
                ax.text(n + 0.3, 0.06, "efficiency cores", ha="right", fontsize=8, color=t["muted"])
            else:
                ax.set_title(wname, loc="left", fontsize=10, color=t["text"])
            if col == 0:
                ax.set_ylabel(label, fontsize=9, color=t["muted"])
    leg = axs[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    for text in leg.get_texts():
        text.set_color(t["text"])
    machine = next((m for m in meta if m.startswith("machine:")), "machine: ?")[9:]
    machine = ", ".join(machine.split(", ")[:2])  # CPU and cores
    compiler = next((m for m in meta if m.startswith("compiler:")), "compiler: ?")[10:]
    compiler = compiler.split(" (")[0]
    title(fig, t, "Strong scaling: std::thread pool and OpenMP",
          f"Median of 10 runs, speedup over the serial path (no pool)\n{machine}; {compiler}")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.08, wspace=0.18, hspace=0.22)
    save(fig, "scaling", mode)


def summary():
    """The derived numbers the README quotes, for copying into its tables."""
    print("Single thread, M paths/s (step 1, 2, 3):")
    for k, v in load_steps().items():
        print(f"  {k}: " + ", ".join(f"{x:.3g}" for x in v) + f"  (step 3 {v[2] / v[0]:.2g}x)")
    print("Threads, M paths/s (step 2 / step 3):", THREADS)
    for k, (a, b) in load_threads().items():
        print(f"  {k}: " + ", ".join(f"{x:.3g}/{y:.3g}" for x, y in zip(a, b)))
    print("Pricer efficiency (antithetic, control variate, both):")
    for k, v in load_pricer().items():
        print(f"  {k.replace(chr(10), ' ')}: " + ", ".join(f"{x:.2g}x" for x in v))
    print("Importance sampling, variance ratio plain / IS (95, 99, 99.9, 99.99%):")
    for book in ("1 asset", "10 assets"):
        for m, v in load_importance(book).items():
            print(f"  {book} {m}: " + ", ".join(f"{x:.3g}x" for x in v))
    t_is = gbench("step4-risk-importance")
    for book, n in (("1 asset", 1), ("10 assets", 10)):
        tr = (t_is[f"BM_RiskImportance/0/{n}"]["real_time"]
              / t_is[f"BM_RiskImportance/1/{n}"]["real_time"])
        print(f"  {book} efficiency (x time ratio {tr:.2f}): " + "; ".join(
            f"{c:.2%} VaR {v * tr:.3g}x CVaR {cv * tr:.3g}x" for c, v, cv in
            zip(CONF_VALUES, load_importance(book)["VaR"], load_importance(book)["CVaR"])))
    print("Antithetic, spread (sd) plain / antithetic over 400 runs: mean, VaR 99%, CVaR 99%")
    anti = defaultdict(list)
    for r in rows("antithetic"):
        anti[(r["book"], r["method"])].append([float(r[k]) for k in ("mean", "var", "cvar")])
    for b in sorted({k[0] for k in anti}):
        p, a = anti[(b, "plain")], anti[(b, "antithetic")]
        print(f"  {b}: " + ", ".join(
            f"{sqrt(variance([x[i] for x in p]) / variance([x[i] for x in a])):.3g}x"
            for i in range(3)))
    print("Convergence: fitted slope of log RMS error on log paths, error at the largest count,"
          " and the mean error there in standard errors of the mean:")
    est = defaultdict(list)
    for r in rows("convergence"):
        est[(r["case"], r["method"], int(r["paths"]))].append(
            (float(r["estimate"]) - float(r["exact"])) / float(r["exact"]))
    for key, pts in load_convergence().items():
        xs, ys = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
        slope = np.polyfit(xs, ys, 1)[0]
        e = est[(*key, pts[-1][0])]
        bias = mean(e) / sqrt(variance(e) / len(e))
        print(f"  {key[0]}, {key[1]}: slope {slope:.3f}, {pts[-1][1]:.2e} at {pts[-1][0]:,} paths, "
              f"mean error {bias:+.1f} SE")
    print("Delta-normal: engine / closed form - 1 (VaR, CVaR) by horizon in days:")
    for c, pts in sorted(load_delta_normal().items()):
        print(f"  {c:.1%}: " + ", ".join(f"{d:g}d {v:+.2%}/{cv:+.2%}" for d, v, cv in sorted(pts)))
    table, meta = scaling_table()
    print("Scaling (" + "; ".join(meta) + "):")
    for (w, b), pts in table.items():
        print(f"  {w} {b}: " + ", ".join(f"{n}: {sp:.2f}x {eff:.0%}" for n, sp, eff in pts))
    print("Shift mixture, variance ratio against plain, single / mixture:")
    runs = study("mixture")
    for b in MIXTURE_BOOKS:
        comps = runs[(b, 0.999, "mixture")][0][2]
        cells = [f"{load_mixture(c, k)[b][0]:.3g}x / {load_mixture(c, k)[b][1]:.3g}x"
                 for c, k in ((0.99, 0), (0.999, 0), (0.999, 1))]
        print(f"  {b} ({comps} components): 99% VaR {cells[0]}; 99.9% VaR {cells[1]}; "
              f"99.9% CVaR {cells[2]}")
    t_mix = gbench("step4-risk-shift-mixture")
    for n in (4, 10, 50):
        b = f"short {n}"
        tr = (t_mix[f"BM_RiskShiftMixture/0/{n}"]["real_time"]
              / t_mix[f"BM_RiskShiftMixture/1/{n}"]["real_time"])
        v = load_mixture(0.999, 0)[b]
        cv = load_mixture(0.999, 1)[b]
        print(f"  {b} mixture efficiency over single at 99.9% (time ratio {tr:.2f}): "
              f"VaR {v[1] / v[0] * tr:.3g}x, CVaR {cv[1] / cv[0] * tr:.3g}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--machine", default=MACHINE, help="prefix of the result files")
    ap.add_argument("--summary", action="store_true", help="print the derived numbers")
    args = ap.parse_args()
    MACHINE = args.machine
    set_threshold()
    if args.summary:
        summary()
    for m in THEMES:
        plot_speedup(m)
        plot_threads(m)
        plot_pricer(m)
        plot_importance(m)
        plot_mixture(m)
        plot_zspace(m)
        plot_convergence(m)
        plot_delta_normal(m)
        plot_covariance(m)
        plot_scaling(m)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
