"""Plot the TabICL PPD p(y | x, D) at a single query point x (density over y) for the slides."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no GUI backend: the macOS one can hang
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

p = argparse.ArgumentParser()
p.add_argument("--npz", default="output/ppd_tabicl_999_x1.npz", help="output of make_ppd.py (e.g. --n-alphas 999 --x-test 1.0)")
p.add_argument("--x", type=float, default=1.0, help="query point (nearest test point is used)")
p.add_argument("--bw", type=float, default=None, help="KDE bandwidth factor (default: Scott's rule)")
p.add_argument("--out", default="presentation/resources/ppd_point.png")
args = p.parse_args()

d = np.load(args.npz)
alphas, Q, x_test = d["alphas"], d["quantiles"], d["x_test"]
j = np.argmin(np.abs(x_test - args.x))
q = Q[j]                                                        # quantiles of the PPD at x

# The quantiles at evenly spaced levels are an evenly weighted quasi-sample of the PPD, so a KDE over
# them gives a smooth density whose tails decay gradually instead of being cut off at the extreme quantiles.
kde = gaussian_kde(q, bw_method=args.bw)
pad = 3 * kde.factor * q.std()
y_grid = np.linspace(q.min() - pad, q.max() + pad, 1000)
dens = kde(y_grid)
lo, hi = np.interp([0.05, 0.95], alphas, q)

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(y_grid, dens, color="C0", lw=2)
band = (y_grid >= lo) & (y_grid <= hi)
ax.fill_between(y_grid[band], dens[band], color="C0", alpha=0.2, lw=0, label="90% of the PPD")
ax.set_xlabel("y")
ax.set_ylabel(rf"$p(y \mid x = {round(x_test[j], 1):g}, \mathcal{{D}})$")
ax.set_xlim(y_grid[0], y_grid[-1])
ax.set_ylim(bottom=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=200, bbox_inches="tight")
print(f"saved {args.out} (x = {x_test[j]:.2f}, {len(q)} quantiles, 90% range [{lo:.2f}, {hi:.2f}])")
