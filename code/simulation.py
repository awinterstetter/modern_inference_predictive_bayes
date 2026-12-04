import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.preprocessing import SplineTransformer

rng = np.random.default_rng(1)


# Fixed spline basis on [-2.5, 2.5]; x ~ Uniform on the same range (matches Figure 1's x-axis)
X_RANGE = (-2.5, 2.5)
spl = SplineTransformer(n_knots=18, degree=3).fit(np.array([[X_RANGE[0]], [X_RANGE[1]]]))

def basis(x):
    """Evaluate the 20 basis functions at x -> shape (len(x), 20)."""
    return spl.transform(np.asarray(x).reshape(-1, 1))

# Simulate data
def simulate(n, rng, theta=None):
    if theta is None:
        theta = rng.normal(0, np.sqrt(2), size=20)   # random function: θ ~ N(0, 2I)
    x = rng.uniform(*X_RANGE, size=n)                # inputs
    B = basis(x)
    y = B @ theta + rng.normal(0, 1, size=n)         # y = f(x) + N(0, 1)
    return x, y, B, theta

# Analytic posterior
def posterior(B, y):
    S = np.linalg.inv(B.T @ B + 0.5 * np.eye(B.shape[1]))   # posterior covariance
    m = S @ B.T @ y                                          # posterior mean
    return m, S

def quantile_interval(x, m, S, phi, level=0.90):
    """Posterior mean and credible interval for q_phi(x) = f(x) + z_phi."""
    b = basis(x)
    z = norm.ppf(phi)
    c = norm.ppf(0.5 + level / 2)                    # 1.645 for 90%
    mean = b @ m + z
    sd = np.sqrt(np.einsum("ij,jk,ik->i", b, S, b))  # sqrt(bᵀ S b) per point
    return mean, mean - c * sd, mean + c * sd

# Plot in the same style as ppd_across_x.png (plot_ppd.py)
def plot_panel(ax, grid, true_q, mean, lo, hi, name, n, cov, length):
    """One method: 90% credible interval (shaded), posterior median (orange), true median (dashed)."""
    ax.set_axisbelow(True)
    ax.grid(True, color="lightgrey", lw=0.6, alpha=0.7)
    ax.fill_between(grid, lo, hi, color="C1", alpha=0.12, lw=0)
    ax.plot(grid, lo, "--", color="C1", lw=1, label="90% credible interval")
    ax.plot(grid, hi, "--", color="C1", lw=1)
    ax.plot(grid, mean, color="C1", lw=1.5, label="posterior median")
    ax.plot(grid, true_q, "--", color="C0", lw=1.5, label="true median")
    ax.set_title(f"{name}  (n = {n})   coverage = {cov:.3f}, length = {length:.3f}", fontsize=10)
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel("y")
    ax.legend(fontsize=7, loc="upper right")


if __name__ == "__main__":
    outdir = os.environ.get("OUTDIR", "output")      # figures are saved here instead of shown
    # Generate dataset
    n = int(os.environ.get("N", 200))             # same n and seed as make_ppd.py -> same dataset
    seed = int(os.environ.get("SEED", 1))
    phi = 0.5
    x, y, B, theta = simulate(n, np.random.default_rng(seed))
    m, S = posterior(B, y)

    grid = np.linspace(*X_RANGE, 300)
    true_q = basis(grid) @ theta + norm.ppf(phi)
    mean, lo, hi = quantile_interval(grid, m, S, phi)

    # Coverage and length across the data points of this one dataset (as in Figure 1)
    q_true_pts = basis(x) @ theta + norm.ppf(phi)
    _, lo_pts, hi_pts = quantile_interval(x, m, S, phi)
    cov_opt = np.mean((lo_pts <= q_true_pts) & (q_true_pts <= hi_pts))
    len_opt = np.mean(hi_pts - lo_pts)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    plot_panel(ax, grid, true_q, mean, lo, hi, "Optimal", n, cov_opt, len_opt)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "figure1_optimal.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
