"""Figure 2 of Nagler & Ruegamer (arXiv:2505.11325): coverage and width of 90% credible
intervals for the conditional median vs. n, for data from a Bayesian additive spline model.

The simulation follows the authors' code (run_sim_study.py / experiment_core.py):
x ~ U(0,1)^d, the first J features get a centred cubic B-spline effect (19 basis
functions each, knots fitted on the training data) plus an intercept, theta ~ N(0, tau^2 I)
with theta_0 = 0 (tau^2 = 2 as in the paper text, --tau2), y = f(x) + N(0, sigma^2). TabICL gets 999 quantile levels, the y-grid is
the training range +- 0.5 SD with 401 points, and the martingale uses T = 50, rho = 0.99.

Methods: Analytic (Gaussian posterior under the true DGP) and AMP with TabICL.
Each (d, J, n, rep) result is cached, so an interrupted run resumes where it stopped.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no GUI backend: the macOS one can hang
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.preprocessing import SplineTransformer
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
ALPHAS = np.linspace(0.001, 0.999, 999)     # quantile levels describing the PPD (authors' choice)
K_GRID = 401                                # y-grid size (authors' default)
N_BASIS, DEGREE = 20, 3
SIGMA = 1.0                                 # noise sd
SEED = 42                                   # authors' base seed

p = argparse.ArgumentParser()
p.add_argument("--settings", nargs="+", default=["1,1", "20,20"], help="J,d pairs")
p.add_argument("--n", type=int, nargs="+", default=[50, 100, 200, 400, 800])
p.add_argument("--reps", type=int, default=20, help="simulated datasets per (J, d, n)")
p.add_argument("--n-test", type=int, default=100, help="paper: 100 (authors' code: 200)")
p.add_argument("--tau2", type=float, default=2.0, help="prior variance of theta, paper: 2 (authors' code: 1)")
p.add_argument("--B", type=int, default=DEFAULT_B_POSTSAMPLES)
p.add_argument("--T", type=int, default=DEFAULT_T_FWDSAMPLES)
p.add_argument("--rho", type=float, default=DEFAULT_RHO)
p.add_argument("--bias-inflation", type=float, default=DEFAULT_BIAS_INFLATION)
p.add_argument("--outdir", default="output/figure2")
args = p.parse_args()
TAU = np.sqrt(args.tau2)
settings = [tuple(int(v) for v in s.split(",")) for s in args.settings]
run_dir = os.path.join(args.outdir, "runs")
os.makedirs(run_dir, exist_ok=True)


def build_design(X_fit, X_eval):
    """Centred cubic B-spline basis per feature (knots from X_fit) plus an intercept."""
    blocks_f, blocks_e = [], []
    for j in range(X_fit.shape[1]):
        st = SplineTransformer(degree=DEGREE, n_knots=N_BASIS - DEGREE + 1, include_bias=False)
        st.fit(X_fit[:, [j]])
        Bf, Be = st.transform(X_fit[:, [j]]), st.transform(X_eval[:, [j]])
        cm = Bf.mean(0, keepdims=True)
        blocks_f.append(Bf - cm)
        blocks_e.append(Be - cm)
    Z_f = np.c_[np.ones(len(X_fit)), np.hstack(blocks_f)]
    Z_e = np.c_[np.ones(len(X_eval)), np.hstack(blocks_e)]
    return Z_f, Z_e


def simulate(n, n_test, J, d, split):
    rng = np.random.default_rng(SEED + split * 997)
    X_train = rng.uniform(0, 1, (n * 3, d))[:n]
    X_test = rng.permutation(rng.uniform(0, 1, (n_test * 3, d)))[:n_test]
    Z_tr, Z_te = build_design(X_train[:, :J], X_test[:, :J])
    theta = TAU * rng.standard_normal(Z_tr.shape[1])
    theta[0] = 0.0
    y_train = Z_tr @ theta + SIGMA * rng.standard_normal(n)
    return X_train, y_train, X_test, Z_tr, Z_te, Z_te @ theta


def coverage_length(lo, hi, truth):
    return np.mean((lo < truth) & (truth < hi)), np.mean(hi - lo)


def one_run(J, d, n, rep):
    X_train, y_train, X_test, Z_tr, Z_te, true_med = simulate(n, args.n_test, J, d, rep)
    c = norm.ppf(0.5 + LEVEL / 2)

    # Analytic: Gaussian posterior under the true prior, ridge (sigma / tau)^2
    A = Z_tr.T @ Z_tr + (SIGMA / TAU) ** 2 * np.eye(Z_tr.shape[1])
    mu = np.linalg.solve(A, Z_tr.T @ y_train)
    Sigma = SIGMA ** 2 * np.linalg.inv(A)
    mean = Z_te @ mu
    sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Z_te, Sigma, Z_te), 0.0))
    analytic = coverage_length(mean - c * sd, mean + c * sd, true_med)

    # AMP with TabICL: PPD -> CDF on the y-grid -> martingale posterior of the median
    sd_y = y_train.std()
    y_grid = np.linspace(y_train.min() - 0.5 * sd_y, y_train.max() + 0.5 * sd_y, K_GRID)
    reg = TabICLQuantileRegressor(n_estimators=2, random_state=rep).fit(X_train, y_train)
    P0_cdf = reg.quantiles_to_cdf(reg.predict_quantiles(X_test, ALPHAS), y_grid, ALPHAS)
    res = get_posterior(
        y_grid, n, args.B, args.T, P0_cdf, args.rho, 100,
        alpha_schedule=learning_rate(d, bias_inflation=args.bias_inflation),
        alpha_dimension=d,
        alpha_bias_inflation=args.bias_inflation,
    )
    tail = 100 * (1 - LEVEL) / 2
    iv = median_intervals_from_resamples(res, y_grid, tail, 100 - tail)
    amp = coverage_length(iv[:, 0], iv[:, 1], true_med)
    return analytic, amp


# --- simulate (cached) ---
results = {}   # (J, d, n) -> array (reps, 2 methods, 2 metrics)
for J, d in settings:
    for n in args.n:
        rows = []
        for rep in range(args.reps):
            f = os.path.join(run_dir, f"J{J}_d{d}_n{n}_rep{rep}_ntest{args.n_test}"
                                      f"_B{args.B}_T{args.T}_tau2{args.tau2:g}.npy")
            if not os.path.exists(f):
                np.save(f, np.array(one_run(J, d, n, rep)))
            rows.append(np.load(f))
            print(f"J={J} d={d} n={n} rep={rep}: analytic cov/len {rows[-1][0].round(3)}, "
                  f"AMP cov/len {rows[-1][1].round(3)}", flush=True)
        results[(J, d, n)] = np.stack(rows)

# --- plot: coverage (top), width scaled by d^-1/2 (bottom); mean +- 2 se over datasets ---
methods = [("Analytic", "C0"), ("AMP (TabICL)", "C1")]
fig, axes = plt.subplots(2, len(settings), figsize=(4.2 * len(settings), 6), sharex=True, squeeze=False)
ns = np.array(args.n)
for col, (J, d) in enumerate(settings):
    for row, scale in enumerate([1.0, d ** -0.5]):
        ax = axes[row, col]
        ax.set_axisbelow(True)
        ax.grid(True, color="lightgrey", lw=0.6, alpha=0.7)
        for k, (name, color) in enumerate(methods):
            vals = np.stack([results[(J, d, n)][:, k, row] for n in ns]) * scale   # (len(ns), reps)
            mean = vals.mean(axis=1)
            se = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1]) if vals.shape[1] > 1 else 0 * mean
            ax.plot(ns, mean, "o-", color=color, lw=1.5, ms=4, label=name)
            ax.fill_between(ns, mean - 2 * se, mean + 2 * se, color=color, alpha=0.15, lw=0)
        if row == 0:
            ax.axhline(LEVEL, ls="--", color="black", lw=1)
            ax.set_ylim(0.5, 1.0)                           # as in the paper
            ax.set_title(f"{d} feature" + ("s" if d > 1 else ""), fontsize=10)
        ax.set_xticks([200, 400, 600, 800])                 # linear n-axis as in the paper
        if col == 0:
            ax.set_ylabel("coverage" if row == 0 else r"width $\cdot\, d^{-1/2}$")
lims = np.array([ax.get_ylim() for ax in axes[1]])             # same width axis for every d
for ax in axes[1]:
    ax.set_ylim(lims[:, 0].min(), lims[:, 1].max())
axes[0, 0].legend(fontsize=7, loc="lower right")
fig.suptitle(f"90% credible intervals for the median  ({args.reps} datasets, "
             f"{args.n_test} test points, " + r"$\tau^2$" + f" = {args.tau2:g}, B = {args.B}, N = {args.T})", fontsize=10)
fig.supxlabel("Context set size", fontsize=10)
fig.tight_layout()
out = os.path.join(args.outdir, "figure2.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}")
