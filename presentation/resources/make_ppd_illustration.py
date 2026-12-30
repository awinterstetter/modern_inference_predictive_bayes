"""Illustration: the same PPD width can come from noisy data or from too little data.

Exact Gaussian-process posterior with a known noise level that is high on the left and low on
the right. Run from presentation/: ../.venv/bin/python resources/make_ppd_illustration.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
OUT = Path(__file__).parent
Z = 1.645                                   # 90% band
LENGTH, AMP = 0.85, 0.665                   # AMP makes the right band as wide as the left one


def kernel(a, b):
    return AMP**2 * np.exp(-((a[:, None] - b[None]) ** 2) / (2 * LENGTH**2))


def noise_sd(x):                            # strong noise left, weak noise right
    return 0.12 + 0.53 / (1 + np.exp((x - 0.1) / 0.22))


def f(x):
    return 0.35 * np.sin(1.1 * x + 0.4)


rng = np.random.default_rng(4)
x = np.r_[np.sort(rng.uniform(-3, 0, 130)), 0.7, 0.95, 1.25]
y = f(x) + noise_sd(x) * np.r_[rng.normal(size=130), 0.6, -0.7, 0.3]
grid = np.linspace(-3, 4, 300)

gain = np.linalg.solve(kernel(x, x) + np.diag(noise_sd(x) ** 2), kernel(x, grid)).T
mean = gain @ y
model_sd = np.sqrt(np.clip(AMP**2 - np.sum(gain * kernel(grid, x), 1), 0, None))
ppd_sd = np.sqrt(model_sd**2 + noise_sd(grid) ** 2)
for name, a, b in (("left", -2.8, -0.3), ("right", 2.8, 4)):
    i = (grid > a) & (grid < b)
    print(f"{name}: PPD width {2 * Z * ppd_sd[i].mean():.2f}, model part {2 * Z * model_sd[i].mean():.2f}")

for step in (1, 2):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(grid, mean - Z * ppd_sd, mean + Z * ppd_sd, color="C0", alpha=0.22, lw=0, label="PPD (90%)")
    if step == 2:
        ax.fill_between(grid, mean - Z * model_sd, mean + Z * model_sd, color="C1", alpha=0.55, lw=0,
                        label="model uncertainty (90% spread of the median)")
        for c, text in ((-1.5, "noisy data"), (3.1, "little data")):
            ax.text(c, 1.85, text, ha="center", fontsize=19, weight="bold", color="#2F2F2F")
    ax.scatter(x, y, s=30, color="#444", alpha=0.75, lw=0, label="data", zorder=3)
    ax.set(xlim=(-3.1, 4.1), ylim=(-1.9, 2.2), xticks=[], yticks=[])
    ax.set_xlabel("x", fontsize=16)
    ax.set_ylabel("y", fontsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=16)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.99, bottom=0.19)
    fig.savefig(OUT / f"ppd_illustration_{step}.svg", facecolor="white")
    plt.close(fig)
