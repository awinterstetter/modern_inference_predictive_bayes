"""Appendix figure: martingale posterior for the variance of F_inf, same resampled paths as pf_limit.html.

Left: limits F_inf^(b) with mean +- 1 sd of the three highlighted ones. Right: Var(F_inf^(b)) over all B paths.
The simulation repeats make_pf_limit_data.py (same seeds), since only part of the limits is stored there.

    python3 make_pf_variance_figure.py   ->  pf_variance.svg
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_pf_limit_data import B, G, N_OBS, NMAX, alpha, fit, highlighted_path, observed, update

COLS = ["#00883A", "#D9822B", "#2F6DB5"]         # same three paths and colours as in pf_limit.html
GREY, FG, TEXT = "#A9A7A0", "#626468", "#2F2F2F"
RHO = 0.74                                       # as chosen in make_pf_limit_data.py


def simulate():
    Pn, _ = fit(observed(), RHO)
    limits = [highlighted_path(Pn, RHO, s)[2] for s in (31672, 39769, 51217)]
    rng = np.random.default_rng(100003)
    P = np.tile(Pn, (B - 3, 1))
    for i in range(N_OBS + 1, NMAX + 1):
        P = update(P, rng.random((B - 3, 1)), alpha(i), RHO)
    return np.vstack([limits, P])


def moments(P):
    w, mid = np.diff(P, axis=1), (G[1:] + G[:-1]) / 2
    w = w / w.sum(axis=1, keepdims=True)
    m = w @ mid
    return m, w @ mid**2 - m**2


def main():
    P = simulate()
    mean, var = moments(P)
    print("highlighted:", np.round(mean[:3], 2), np.round(var[:3], 2))
    print(f"variance: mean {var.mean():.3f}, sd {var.std(ddof=1):.3f}, max {var.max():.2f}, "
          f"P_n {moments(fit(observed(), RHO)[0][None])[1][0]:.3f}, above 1.6: {(var > 1.6).sum()}")

    plt.rcParams.update({"svg.fonttype": "path", "mathtext.fontset": "cm", "font.family": "Arial", "font.size": 17})
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.8), width_ratios=[1.15, 1])

    for p in P[3:303]:
        a.plot(G, p, color=GREY, lw=0.7, alpha=0.25)
    for k, c in enumerate(COLS):
        a.plot(G, P[k], color=c, lw=2.6)
        h, s = -0.10 - 0.085 * k, np.sqrt(var[k])
        a.errorbar(mean[k], h, xerr=s, color=c, marker="o", ms=8, lw=2.4, capsize=6, capthick=2.4)
    a.text(-1.5, -0.185, r"mean $\pm$ 1 sd", color=FG, va="center")
    a.axhline(0, color=TEXT, lw=1)
    a.set(xlim=(-1.6, 5.4), ylim=(-0.34, 1.02), yticks=[0, 0.5, 1], xticks=[0, 2, 4])
    a.set_xlabel("$y$", color=TEXT, fontsize=21)
    a.set_title(r"Spread of each limit $F_\infty^{(b)}$", loc="left", color=TEXT, fontsize=20, fontweight="bold", pad=14)

    hi = 1.6
    b.hist(var, bins=np.linspace(0, hi, 49), density=True, histtype="stepfilled", facecolor=GREY + "55",
           edgecolor=FG, lw=1.6)
    top = b.get_ylim()[1]
    for k, c in enumerate(COLS):
        b.plot([var[k]] * 2, [0, 0.05 * top], color=c, lw=2)
        b.plot(var[k], 0, "o", color=c, ms=11, clip_on=False, zorder=5)
    b.set(xlim=(0, hi), ylim=(0, top), yticks=[], xticks=[0, 0.5, 1, 1.5])
    b.set_xlabel(r"$\theta = \mathrm{Var}(F_\infty)$", color=TEXT, fontsize=21)
    b.set_title("Martingale posterior of the variance", loc="left", color=TEXT, fontsize=20, fontweight="bold", pad=14)
    b.spines["left"].set_visible(False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=FG)
    fig.tight_layout(w_pad=4)
    out = Path(__file__).with_name("pf_variance.svg")
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
