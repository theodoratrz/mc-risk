"""Figures for the README, as light and dark SVGs in docs/img.

    python3 -m pip install matplotlib numpy
    python3 docs/plots/make_plots.py

The numbers are the measured ones quoted in the README; each block says where
it comes from (bench/results/apple-m4-*.txt, or the replication studies
described in the README: independent runs of 20k paths, variance of the
estimates across runs). Nothing here is simulated except the z-space
illustration, which says so on the figure.
"""

from math import exp, log, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "mc-risk"  # stable element ids: reruns give the same files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "img"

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
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, y),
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
# Single thread, paths per second (README "Speed"; apple-m4-same-session-step1 to
# step3 result files: each step built at its own commit, run back to back).
STEPS = {
    "GBM call": (32.4, 30.5, 122.2),
    "P&L, 1 asset": (29.1, 28.4, 129.9),
    "P&L, 10 assets": (5.34, 5.32, 20.5),
    "P&L, 50 assets": (0.966, 0.950, 3.20),
}


def plot_speedup(mode):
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
# Wall-clock, M paths per second (README thread table; step2-threads, step3-simd).
THREADS = [1, 2, 4, 8, 10]
THREAD_DATA = {
    "GBM call, 10M paths": ([28.5, 50.6, 81.7, 134, 126], [123, 241, 443, 640, 699]),
    "Risk report, 10 assets, 2M paths": ([4.77, 9.86, 18.0, 21.8, 24.2],
                                         [19.7, 38.9, 70.5, 96.1, 107]),
}


def plot_threads(mode):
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
# Efficiency gain = variance ratio x time ratio (README variance-reduction table,
# step4-variance-reduction).
PRICER = {
    "ATM call": (3.3, 6.6, 45),
    "OTM call\nK = 130": (1.8, 1.6, 21),
    "deep OTM call\nK = 160": (1.6, 1.1, 2.6),
    "ITM put\nK = 120": (22, 6.6, 265),
}


def plot_pricer(mode):
    t = THEMES[mode]
    fig, (ax,) = figure(t, 7.2, 3.6)
    vals = list(zip(*PRICER.values()))
    grouped_bars(ax, t, list(PRICER), ["antithetic", "control variate", "both"],
                 [list(v) for v in vals], log_y=True, fmt="{:g}x", base=1.0)
    ax.set_ylim(1, 1000)
    title(fig, t, "Pricer: variance reduction efficiency",
          "Less compute for the same accuracy, against plain sampling (log scale); S0 = 100, vol 20%, T = 1")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.15)
    save(fig, "pricer-variance-reduction", mode)


# ----------------------------------------------------------------- importance sampling
# Variance ratio, plain over importance sampled, 200 runs of 20k paths each, on
# the 10-asset long/short book (README importance-sampling table). One long
# asset gives the same curve to within the runs' ~15% uncertainty.
CONF = ["95%", "99%", "99.9%", "99.99%"]
IS_DATA = {"VaR": (10, 40, 276, 2400), "CVaR": (28, 134, 1143, 7900)}


def plot_importance(mode):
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
            ax.annotate(f"{y:g}x", (xi, y), xytext=(0, 8 if s else -13),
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
# books (README shift-mixture table, step4-risk-shift-mixture).
MIXTURE = {
    "short 2": (11, 233),
    "short 4": (4, 190),
    "short 10": (1, 140),
    "short 50": (13, 12),
    "pair": (5, 203),
    "long 4": (202, 183),
}


def plot_mixture(mode):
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
        ax.annotate(f"{lo:g}x", (lo, i), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=t["text"])
        ax.annotate(f"{hi:g}x", (hi, i), xytext=(8, 0), textcoords="offset points",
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
# year): the loss region {P&L <= -VaR} at 99.9% (VaR 567.4, measured) and where
# each scheme puts its paths. Simulated here with numpy for the picture only.
S0, MU, VOL, H, VAR = 100.0, 0.05, 0.6, 1.0, 567.4
D = (MU - 0.5 * VOL * VOL) * H
S = VOL * sqrt(H)
THRESH = 2.0 + VAR / S0  # loss beyond VaR  <=>  e^{d+s z1} + e^{d+s z2} >= THRESH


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


if __name__ == "__main__":
    for m in THEMES:
        plot_speedup(m)
        plot_threads(m)
        plot_pricer(m)
        plot_importance(m)
        plot_mixture(m)
        plot_zspace(m)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
