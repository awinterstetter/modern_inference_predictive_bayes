"""Run the martingale posterior on the TabICL PPD saved by make_ppd.py."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from simulation import basis, posterior, quantile_interval, plot_panel
from martingale import (
    DEFAULT_B_POSTSAMPLES,
    DEFAULT_T_FWDSAMPLES,
    DEFAULT_RHO,
    DEFAULT_BIAS_INFLATION,
    get_posterior,
    learning_rate,
    median_intervals_from_resamples,
)

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True, help="output of make_ppd.py")
p.add_argument("--out", required=True)
p.add_argument("--fig", help="Figure-1-style plot (default: --out with .png)")
p.add_argument("--B", type=int, default=DEFAULT_B_POSTSAMPLES, help="posterior chains")
p.add_argument("--T", type=int, default=DEFAULT_T_FWDSAMPLES, help="forward samples per chain")
p.add_argument("--rho", type=float, default=DEFAULT_RHO)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--bias-inflation", type=float, default=DEFAULT_BIAS_INFLATION)
p.add_argument("--no-blowup", action="store_true")
p.add_argument("--plot-only", action="store_true", help="load the chains saved in --out and only redraw")
args = p.parse_args()

d = np.load(args.npz)
y_grid, P0_cdf, x_test = d["y_grid"], d["cdf"], d["x_test"]   # P0_cdf: (K, n_eval)
n_context = len(d["x_train"])
dim = 1                                                       # x is one-dimensional

if args.plot_only:                                            # reuse the saved chains, only redraw
    saved = np.load(args.out)
    res = [{"PN": PN_j} for PN_j in saved["PN"]]
    intervals = saved["intervals"]
    print(f"loaded {args.out} (no recomputation)")
else:
    schedule = learning_rate(dim, bias_inflation=args.bias_inflation)
    res = get_posterior(
        y_grid, n_context, args.B, args.T, P0_cdf, args.rho, args.seed,
        alpha_schedule=schedule,
        alpha_dimension=dim,
        use_blowup=not args.no_blowup,
        alpha_bias_inflation=args.bias_inflation,
    )
    intervals = median_intervals_from_resamples(res, y_grid)      # (n_eval, 2)

    np.savez(args.out, x_test=x_test, y_grid=y_grid, intervals=intervals,
             PN=np.stack([r["PN"] for r in res]))                 # PN: (n_eval, K, B)
    print(f"saved {args.out}: median 90% interval width "
          f"{np.median(intervals[:, 1] - intervals[:, 0]):.3f}")

# --- Figure 1 style: Optimal (analytic) vs. martingale posterior, evaluated on x_test ---
true_med = basis(x_test) @ d["theta"]                         # true median f(x)
m, S = posterior(basis(d["x_train"]), d["y_train"])
opt_med, opt_lo, opt_hi = quantile_interval(x_test, m, S, phi=0.5, level=0.90)
mart_med = median_intervals_from_resamples(res, y_grid, 50.0, 50.0)[:, 0]   # median of sampled medians
mart_lo, mart_hi = intervals[:, 0], intervals[:, 1]


def coverage_length(lo, hi):
    return np.mean((lo <= true_med) & (true_med <= hi)), np.mean(hi - lo)


fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
panels = [
    ("Optimal", f"n = {n_context}", opt_med, opt_lo, opt_hi),
    ("AMP", f"n = {n_context}, N = {args.T}, B = {args.B}",
     mart_med, mart_lo, mart_hi),
]
for ax, (name, sizes, med, lo, hi) in zip(axes, panels):
    cov, length = coverage_length(lo, hi)
    plot_panel(ax, x_test, true_med, med, lo, hi, name, n_context, cov, length)
    ax.set_title(f"{name}  ({sizes})   coverage = {cov:.3f}, interval length = {length:.3f}", fontsize=10)
    print(f"{name} ({sizes}): coverage {cov:.3f}, length {length:.3f}")
axes[1].set_ylabel("")
handles, labels = axes[0].get_legend_handles_labels()          # one shared legend below both panels
for ax in axes:
    ax.get_legend().remove()
fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig_path = args.fig or args.out.rsplit(".", 1)[0] + ".png"
fig.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {fig_path}")
