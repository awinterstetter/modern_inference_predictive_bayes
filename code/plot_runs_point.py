"""Resampled predictives P(y | x) of the martingale posterior at one x, with their medians (slides).

Writes one figure per click: 1 = TabICL's P_n, 2 = + resampled runs and medians, 3 = + posterior densities
of the median (KDE of the run medians vs. the exact Bayesian posterior).
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, norm
from simulation import basis, posterior, quantile_interval

p = argparse.ArgumentParser()
p.add_argument("--run", default="output/n25", help="folder with ppd_tabicl.npz and martingale.npz")
p.add_argument("--x", type=float, default=1.0, help="query point (nearest test point is used)")
p.add_argument("--ppd", default="output/ppd_tabicl_999_x1.npz", help="fine PPD at x, as in plot_ppd_point.py")
p.add_argument("--out", default="presentation/resources/runs_point", help="prefix of the output files")
args = p.parse_args()
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
MEDIAN = "#7A4A9E"                                             # same purple as in pf_limit.html
LEGEND = dict(frameon=False, fontsize=16, borderaxespad=0)       # legends sit right of the axes

d, r = np.load(f"{args.run}/ppd_tabicl.npz"), np.load(f"{args.run}/martingale.npz")
x_test, y = r["x_test"], r["y_grid"]
j = np.argmin(np.abs(x_test - args.x))
P0, PN = d["cdf"][:, j], r["PN"][j]                              # (K,), (K, B)
B = PN.shape[1]
medians = np.array([np.interp(0.5, PN[:, b], y) for b in range(B)])
ex_mean, ex_lo, _ = quantile_interval(x_test, *posterior(basis(d["x_train"]), d["y_train"]), 0.5)
ex_mean, ex_sd = ex_mean[j], (ex_mean[j] - ex_lo[j]) / norm.ppf(0.95)
print(f"x = {x_test[j]:.3f}: martingale mean {medians.mean():.2f}, sd {medians.std(ddof=1):.2f}; "
      f"exact mean {ex_mean:.2f}, sd {ex_sd:.2f}")
grid = np.linspace(-3.2, 2.2, 600)

for step in (1, 2, 3):
    fig, (a, b) = plt.subplots(2, 1, figsize=(14, 5), sharex=True, height_ratios=[3, 1.7])
    a.axhline(0.5, color="#999", lw=1, ls="--")
    a.plot(y, P0, color="C0", lw=3.5, zorder=5, label=rf"TabICL: $P_n(y\mid x={args.x:g})$")
    if step >= 2:
        for i in range(B):
            a.plot(y, PN[:, i], color="#9A9A9A", lw=1, alpha=0.5,
                   label=rf"{B} paths: $P_\infty(y\mid x={args.x:g})$" if i == 0 else None)
        a.scatter(medians, np.full(B, 0.5), color=MEDIAN, s=28, zorder=6, label=r"median $\theta$ of each path")
    a.set(ylim=(-0.01, 1.02), yticks=[0, 0.5, 1])
    a.tick_params(labelsize=13, labelbottom=False, bottom=False)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(loc="upper left", bbox_to_anchor=(1.03, 0.78), **LEGEND)
    if step == 3:
        dens = gaussian_kde(medians)(grid)
        b.fill_between(grid, dens, color=MEDIAN, alpha=0.22, lw=0)
        b.plot(grid, dens, color=MEDIAN, lw=2.5, label=f"Martingale posterior (sd {medians.std(ddof=1):.2f})")
        b.plot(grid, norm.pdf(grid, ex_mean, ex_sd), color="#2F2F2F", lw=2.2, ls="--",
               label=f"Exact Bayesian posterior (sd {ex_sd:.2f})")
        b.legend(loc="upper left", bbox_to_anchor=(1.03, 0.78), **LEGEND)
    b.set(ylim=(0, 1.45), yticks=[], xlim=(-3.2, 2.2))
    b.set_xlabel(rf"$y$ at $x={args.x:g}$", fontsize=18)
    b.tick_params(labelsize=13)
    b.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(left=0.035, right=0.68, top=0.99, bottom=0.12, hspace=0.08)
    fig.savefig(f"{args.out}_{step}.svg", facecolor="white")
    plt.close(fig)

# Appendix: the PPD of y next to the posteriors of its median
fig, ax = plt.subplots(figsize=(14, 4.8))
ppd = gaussian_kde(np.load(args.ppd)["quantiles"][0])(grid)
dens = gaussian_kde(medians)(grid)
ax.fill_between(grid, ppd, color="C0", alpha=0.18, lw=0)
ax.plot(grid, ppd, color="C0", lw=3, label=r"PPD of $y$ (TabICL)")
ax.fill_between(grid, dens, color=MEDIAN, alpha=0.22, lw=0)
ax.plot(grid, dens, color=MEDIAN, lw=3, label=r"Martingale posterior of $\theta$")
ax.plot(grid, norm.pdf(grid, ex_mean, ex_sd), color="#2F2F2F", lw=2.5, ls="--", label=r"Exact Bayesian posterior of $\theta$")
ax.set(xlim=(-3.2, 2.2), ylim=(0, 1.4), yticks=[])
ax.set_xlabel(r"$y$", fontsize=18)
ax.tick_params(labelsize=13)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.03, 0.78), **LEGEND)
fig.subplots_adjust(left=0.035, right=0.70, top=0.99, bottom=0.13)
fig.savefig(f"{args.out}_ppd.svg", facecolor="white")
plt.close(fig)
