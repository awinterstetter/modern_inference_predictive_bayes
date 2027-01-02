"""Posteriors for the coin example (appendix), after observing the flips (1, 1, 0).

Traditional Bayes: Beta(1, 1) prior -> Beta(3, 2), drawn exactly.
Other rule p_i = (1 - a_i) p_{i-1} + a_i y_i with a_i = 1/(2i): predictive resampling.
Run from the repo root: .venv/bin/python presentation/resources/make_coin_figure.py
"""
from fractions import Fraction as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 11, "mathtext.fontset": "cm", "svg.fonttype": "path"})
GREEN, INK = "#00883A", "#2F2F2F"
B, N = 200_000, 3000


def update(p, y, i):
    return p + (y - p) / (2 * i)


def prob(flips):
    p, out = F(1, 2), F(1)
    for i, y in enumerate(flips, 1):
        out *= p if y else 1 - p
        p = update(p, F(y), i)
    return out, p


print("P(1,1,0), p_3:", *prob((1, 1, 0)), " P(0,1,1):", prob((0, 1, 1))[0])
p3 = float(prob((1, 1, 0))[1])
rng = np.random.default_rng(1)
p = np.full(B, p3)
for i in range(4, N):
    p = update(p, rng.random(B) < p, i)
print("mean (should equal p_3):", p.mean(), p3, " sd:", p.std(), " range:", p.min(), p.max())

x = np.linspace(0, 1, 401)
h = 0.015
counts, edges = np.histogram(p, bins=2000, range=(0, 1), density=True)
mid = (edges[1:] + edges[:-1]) / 2
k = lambda d: np.exp(-0.5 * (d / h) ** 2) / (h * np.sqrt(2 * np.pi))
# Gaussian smoothing with reflection at 0 and 1
other = sum((k(x[:, None] - m) * counts).sum(1) / 2000 for m in (mid, -mid, 2 - mid))


def panel(name, y):
    fig, ax = plt.subplots(figsize=(4.2, 1.45))
    ax.fill_between(x, y, color=GREEN, alpha=0.18, lw=0)
    ax.plot(x, y, color=GREEN, lw=2)
    ax.set_ylim(0, 1.05 * max(other.max(), 16 / 9))
    ax.set_xlim(-0.06, 1.06)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, length=3)
    ax.text(1.085, 0, r"$\theta$", transform=ax.get_xaxis_transform(), va="center", fontsize=14, color=INK)
    fig.subplots_adjust(left=0.01, right=0.92, top=0.98, bottom=0.2)
    fig.savefig(f"presentation/resources/{name}.svg", transparent=True)


panel("coin_bayes", 12 * x**2 * (1 - x))
panel("coin_other", other)
