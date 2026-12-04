"""Figure 2 of Nagler & Ruegamer (arXiv:2505.11325): coverage and width of 90% credible
intervals for the conditional median vs. n, for data from a Bayesian additive spline model.

Methods: Optimal (analytic posterior under the true DGP) and AMP with TabICL.
Each (d, J, n, rep) result is cached, so an interrupted run resumes where it stopped.
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from simulation import X_RANGE, basis, posterior
from tabicl_ppd import TabICLQuantileRegressor
from martingale import (
    DEFAULT_B_POSTSAMPLES,
    DEFAULT_T_FWDSAMPLES,
    DEFAULT_RHO,
    DEFAULT_BIAS_INFLATION,
    get_posterior,
    learning_rate,
    median_intervals_from_resamples,
)

LEVEL = 0.90
ALPHAS = np.linspace(0.01, 0.99, 99)        # quantile levels describing the PPD (as make_ppd.py)
K_GRID = 400                                # y-grid size for the CDF

p = argparse.ArgumentParser()
p.add_argument("--settings", nargs="+", default=["1,1", "20,20"], help="d,J pairs")
p.add_argument("--n", type=int, nargs="+", default=[50, 100, 200, 400, 800])
p.add_argument("--reps", type=int, default=20, help="simulated datasets per (d, J, n)")
p.add_argument("--n-test", type=int, default=100)
p.add_argument("--B", type=int, default=DEFAULT_B_POSTSAMPLES)
p.add_argument("--T", type=int, default=DEFAULT_T_FWDSAMPLES)
p.add_argument("--rho", type=float, default=DEFAULT_RHO)
p.add_argument("--bias-inflation", type=float, default=DEFAULT_BIAS_INFLATION)
p.add_argument("--outdir", default="output/figure2")
args = p.parse_args()
settings = [tuple(int(v) for v in s.split(",")) for s in args.settings]
run_dir = os.path.join(args.outdir, "runs")
os.makedirs(run_dir, exist_ok=True)


def design(x, J):
    """Additive spline design: 20 basis functions for each of the first J (active) features."""
    return np.hstack([basis(x[:, j]) for j in range(J)])


def simulate(n, n_test, d, J, rng):
    """x ~ U(X_RANGE)^d, f(x) = sum_{j<=J} B(x_j)^T theta_j, theta_j ~ N(0, 2I), y = f(x) + N(0, 1)."""
    theta = rng.normal(0, np.sqrt(2), size=20 * J)
    x = rng.uniform(*X_RANGE, size=(n, d))
    x_test = rng.uniform(*X_RANGE, size=(n_test, d))
    y = design(x, J) @ theta + rng.normal(0, 1, size=n)
    return x, y, x_test, design(x_test, J) @ theta, theta


def coverage_length(lo, hi, truth):
    return np.mean((lo <= truth) & (truth <= hi)), np.mean(hi - lo)


def one_run(d, J, n, rep):
    rng = np.random.default_rng([d, J, n, rep])                # reproducible per (d, J, n, rep)
    x, y, x_test, true_med, _ = simulate(n, args.n_test, d, J, rng)

    # Optimal: Gaussian posterior under the true prior (only the J active features enter)
    m, S = posterior(design(x, J), y)
    Bt = design(x_test, J)
    mean = Bt @ m
    sd = np.sqrt(np.einsum("ij,jk,ik->i", Bt, S, Bt))
    c = norm.ppf(0.5 + LEVEL / 2)
    opt = coverage_length(mean - c * sd, mean + c * sd, true_med)

    # AMP with TabICL: PPD -> CDF on a grid -> martingale posterior of the median
    reg = TabICLQuantileRegressor(n_estimators=2, random_state=rep).fit(x, y)
    Q = reg.predict_quantiles(x_test, ALPHAS)
    y_grid = np.linspace(Q.min() - 1, Q.max() + 1, K_GRID)
    P0_cdf = reg.quantiles_to_cdf(Q, y_grid, ALPHAS)
    res = get_posterior(
        y_grid, n, args.B, args.T, P0_cdf, args.rho, rep,
        alpha_schedule=learning_rate(d, bias_inflation=args.bias_inflation),
        alpha_dimension=d,
        alpha_bias_inflation=args.bias_inflation,
    )
    tail = 100 * (1 - LEVEL) / 2
    iv = median_intervals_from_resamples(res, y_grid, tail, 100 - tail)
    amp = coverage_length(iv[:, 0], iv[:, 1], true_med)
    return opt, amp


# --- simulate (cached) ---
results = {}   # (d, J, n) -> array (reps, 2 methods, 2 metrics)
for d, J in settings:
    for n in args.n:
        rows = []
        for rep in range(args.reps):
            f = os.path.join(run_dir, f"d{d}_J{J}_n{n}_rep{rep}_B{args.B}_T{args.T}.npy")
            if not os.path.exists(f):
                np.save(f, np.array(one_run(d, J, n, rep)))
            rows.append(np.load(f))
            print(f"d={d} J={J} n={n} rep={rep}: optimal cov/len {rows[-1][0].round(3)}, "
                  f"AMP cov/len {rows[-1][1].round(3)}", flush=True)
        results[(d, J, n)] = np.stack(rows)

# --- plot: coverage (top), width scaled by d^-1/2 (bottom); mean +- 2 se over datasets ---
methods = [("Optimal", "C0"), ("AMP (TabICL)", "C1")]
fig, axes = plt.subplots(2, len(settings), figsize=(4.2 * len(settings), 6), sharex=True, squeeze=False)
ns = np.array(args.n)
for col, (d, J) in enumerate(settings):
    for row, (metric, scale) in enumerate([("coverage", 1.0), ("width", d ** -0.5)]):
        ax = axes[row, col]
        ax.set_axisbelow(True)
        ax.grid(True, color="lightgrey", lw=0.6, alpha=0.7)
        for k, (name, color) in enumerate(methods):
            vals = np.stack([results[(d, J, n)][:, k, row] for n in ns]) * scale   # (len(ns), reps)
            mean = vals.mean(axis=1)
            se = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1]) if vals.shape[1] > 1 else 0 * mean
            ax.plot(ns, mean, "o-", color=color, lw=1.5, ms=4, label=name)
            ax.fill_between(ns, mean - 2 * se, mean + 2 * se, color=color, alpha=0.15, lw=0)
        if row == 0:
            ax.axhline(LEVEL, ls="--", color="black", lw=1)
            ax.set_title(f"d = {d}, J = {J}", fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        if row == 1:
            ax.set_xlabel("n")
        if col == 0:
            ax.set_ylabel("coverage" if row == 0 else r"width $\cdot\, d^{-1/2}$")
axes[0, 0].legend(fontsize=7, loc="lower right")
fig.suptitle(f"90% credible intervals for the median  ({args.reps} datasets, "
             f"{args.n_test} test points, B = {args.B}, N = {args.T})", fontsize=10)
fig.tight_layout()
out = os.path.join(args.outdir, "figure2.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}")
