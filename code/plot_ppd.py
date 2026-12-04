"""Visualise the TabICL PPD saved by make_ppd.py and compare it with the true conditional p(y | x)."""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from simulation import basis

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True)
p.add_argument("--outdir", default=os.environ.get("OUTDIR", "output"))
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)

d = np.load(args.npz)
x, y, theta = d["x_train"], d["y_train"], d["theta"]
alphas, Q, x_test = d["alphas"], d["quantiles"], d["x_test"]
order = np.argsort(x_test)
x_test, Q = x_test[order], Q[order]
f_test = basis(x_test) @ theta                 # true median; true p(y|x) = N(f(x), 1)


def ppd_quantile(level):
    """Column of Q closest to the requested quantile level."""
    return Q[:, np.argmin(np.abs(alphas - level))]


# --- Figure A: the PPD across x (fan chart) vs. the true conditional distribution ---
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.set_axisbelow(True)
ax.grid(True, color="lightgrey", lw=0.6, alpha=0.7)
ax.scatter(x, y, s=6, color="grey", alpha=0.4, label="training data")
ax.fill_between(x_test, ppd_quantile(0.05), ppd_quantile(0.95), color="C0", alpha=0.2, lw=0, label="PPD 5–95%")
ax.fill_between(x_test, ppd_quantile(0.25), ppd_quantile(0.75), color="C0", alpha=0.35, lw=0, label="PPD 25–75%")
ax.plot(x_test, ppd_quantile(0.5), color="C1", lw=1.5, label="PPD median")
ax.plot(x_test, f_test, "--", color="C0", lw=1.5, label="true median")
ax.plot(x_test, f_test + norm.ppf(0.95), ":", color="black", lw=1, label="true 5–95%")
ax.plot(x_test, f_test + norm.ppf(0.05), ":", color="black", lw=1)
ax.set_xlabel(r"$x_1$"); ax.set_ylabel("y")
ax.set_title(f"TabICL PPD across x  (n = {len(x)})", fontsize=10)
ax.legend(fontsize=7, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(args.outdir, "ppd_across_x.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
