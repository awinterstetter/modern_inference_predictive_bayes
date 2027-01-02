"""Context points reweight the functions of the prior (appendix slide on TabICL).

Toy example, not TabICL output: functions from a smooth random prior, y = f(x) + N(0, SD^2). Every panel shows the
same SHOWN random prior functions; their colour is the likelihood weight given the context points so far. The PPD
uses all M prior functions. Run from the repository root.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
BLUE, GREY, DARK, MUTED = "#1F77B4", "#9A9A9A", "#2F2F2F", "#626468"
SD, X0, M, K, SHOWN = 0.35, 1.0, 200_000, 24, 150          # noise sd, query point, prior functions, cosine terms, curves
rng = np.random.default_rng(5)

w = rng.normal(size=(M, K)) * rng.uniform(0.3, 0.9, (M, 1))   # random wiggliness per function
b, c = rng.uniform(0, 2 * np.pi, (M, K)), rng.normal(size=(M, K)) * np.sqrt(2 / K)


def f(x, idx=slice(None)):
    """Values of the prior functions idx at the points x -> (functions, points)."""
    return np.stack([(np.cos(w[idx] * t + b[idx]) * c[idx]).sum(1) for t in np.atleast_1d(x)], axis=1)


x = np.array([-1.5, 1.6, 0.3, -2.2, 2.2, -0.6])            # context points, in the order they are added
y = 0.55 * x + 0.1 + rng.normal(0, SD, len(x))
logl = -0.5 * ((y - f(x)) / SD) ** 2
at_x0, grid, ys = f(X0)[:, 0], np.linspace(-2.5, 2.5, 200), np.linspace(-3, 3, 400)
curves = f(grid, np.arange(SHOWN))

fig = plt.figure(figsize=(15, 5))
outer = fig.add_gridspec(1, 3, left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.1)
for spec, n in zip(outer, [0, 2, 6]):
    a, d = spec.subgridspec(1, 2, width_ratios=[3.4, 1], wspace=0.04).subplots(sharey=True)
    p = np.exp(logl[:, :n].sum(1) - logl[:, :n].sum(1).max())
    p /= p.sum()
    rel = p[:SHOWN] / p[:SHOWN].max() if n else np.zeros(SHOWN)
    print(f"n = {n}: effective share of functions {1 / (p ** 2).sum() / M:.4f}, shown with weight > 10%: {(rel > 0.1).sum()}")
    for i in np.argsort(rel):                                # colour: grey (weight 0) to blue (highest weight shown)
        color = (1 - rel[i]) * np.array(to_rgb(GREY)) + rel[i] * np.array(to_rgb(BLUE))
        a.plot(grid, curves[i], color=color, lw=0.8 + 1.6 * rel[i], alpha=0.3 + 0.6 * rel[i], zorder=2 + rel[i])
    a.scatter(x[:n], y[:n], s=75, color=DARK, zorder=5)
    a.axvline(X0, color=DARK, lw=1.3, ls="--")
    a.text(X0 + 0.08, -2.9, "$x$", fontsize=18)
    a.set(xlim=(-2.5, 2.5), ylim=(-3, 3), xticks=[], yticks=[])
    a.spines[:].set_color("#C8C8C8")
    # PPD at X0: mixture of N(f(X0), SD^2) over the weighted functions
    hist, edges = np.histogram(at_x0, bins=600, range=(-6, 6), weights=p)
    mid = (edges[1:] + edges[:-1]) / 2
    dens = (hist * np.exp(-0.5 * ((ys[:, None] - mid) / SD) ** 2)).sum(1) / (SD * np.sqrt(2 * np.pi))
    color = BLUE if n else "#8A8A8A"
    d.fill_betweenx(ys, dens, color=color, alpha=0.22, lw=0)
    d.plot(dens, ys, color=color, lw=2.5)
    d.set(xlim=(0, 1.2), xticks=[])
    d.tick_params(left=False)
    d.spines[["top", "right", "bottom"]].set_visible(False)
    d.spines["left"].set_color("#C8C8C8")
    d.set_xlabel("PPD at $x$", fontsize=15)
    a.set_title(f"{n} context points" if n else "Prior: no context points", fontsize=18, fontweight="bold",
                color=DARK, loc="left", pad=10)
fig.text(0.01, 0.045, "Illustration", fontsize=13, style="italic", color=MUTED)
fig.savefig("presentation/resources/tabicl.svg", facecolor="white")
