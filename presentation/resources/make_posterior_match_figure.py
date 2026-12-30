"""Figure for "Posterior predictive resampling yields the traditional posterior".

KDE of the endpoints theta_bar_N of the 1000 resampled paths vs. the analytic posterior
N(theta_bar_n, 1/(n+1)), model Y | theta ~ N(theta, 1), theta ~ N(0, 1).
The paths are the same draws (same random numbers) as in martingale_posterior.html.

    python3 make_posterior_match_figure.py   ->  posterior_match.svg
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN, AXIS, TEXT = "#00883A", "#9C9DA1", "#2F2F2F"
N_OBS, K, EXTRA, THETA_N = 10, 1000, 997, 1.84
N = N_OBS + K
SD_POST = 1 / np.sqrt(N_OBS + 1)
SD_N = np.sqrt(1 / (N_OBS + 1) - 1 / (N + 1))
M32 = 0xFFFFFFFF


class Rng:
    """mulberry32 + Box-Muller, vectorised over seeds; identical to the JS version."""

    def __init__(self, seeds):
        self.a = np.asarray(seeds, dtype=np.uint64) & M32

    def random(self):
        self.a = (self.a + 0x6D2B79F5) & M32
        a = self.a
        t = ((a ^ (a >> np.uint64(15))) * (a | np.uint64(1))) & M32
        t = ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & M32)) & M32) ^ t
        return ((t ^ (t >> np.uint64(14))) & M32) / 4294967296

    def normal(self):
        u, v = self.random(), self.random()
        return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


def paths(rng):
    s = np.full(rng.a.shape, THETA_N * (N_OBS + 1))
    out = [s / (N_OBS + 1)]
    for i in range(N_OBS, N):                      # Y_{i+1} ~ N(theta_bar_i, 1 + 1/(i+1))
        s = s + out[-1] + np.sqrt(1 + 1 / (i + 1)) * rng.normal()
        out.append(s / (i + 2))
    return np.array(out)


def third_path(prev):
    """Path 3 of the demo: first draw that stays clearly apart from paths 1 and 2."""
    rng, k0 = Rng([101 + 2 * 7919]), round(N_OBS * ((N / N_OBS) ** 0.25 - 1))
    for _ in range(400):
        v = paths(rng)[:, 0]
        if abs(v[-1] - THETA_N) > 1.8 * SD_N:
            continue
        gap = min(np.abs(v[k0::5] - q[k0::5]).min() for q in prev)
        end = min(abs(v[-1] - q[-1]) for q in prev)
        if min(gap / 0.45, end / 0.9) / SD_N >= 1:
            return v
    raise RuntimeError("no separated path found")


def pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def main():
    first = paths(Rng([31542, 39769]))
    rest = paths(Rng([101 * 31 + i * 104729 for i in range(EXTRA)]))[-1]
    ends = np.concatenate([first[-1], [third_path(first.T)[-1]], rest])
    print(f"{len(ends)} draws: mean {ends.mean():.3f}, sd {ends.std(ddof=1):.3f}; "
          f"analytic: mean {THETA_N:.3f}, sd {SD_POST:.3f}")

    x = np.linspace(THETA_N - 4 * SD_POST, THETA_N + 4 * SD_POST, 600)
    h = 1.06 * ends.std(ddof=1) * len(ends) ** -0.2
    kde = pdf(x[:, None], ends[None, :], h).mean(axis=1)

    plt.rcParams.update({"svg.fonttype": "path", "mathtext.fontset": "cm", "font.family": "Arial", "font.size": 17})
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    ax.fill_between(x, kde, color=GREEN, alpha=0.16, linewidth=0)
    ax.plot(x, kde, color=GREEN, linewidth=3)
    ax.plot(x, pdf(x, THETA_N, SD_POST), color=TEXT, linewidth=2.4, linestyle=(0, (5, 3)))
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, None)
    ax.set_yticks([])
    ax.set_xticks([1, 1.5, 2, 2.5])
    ax.tick_params(colors=TEXT, length=5)
    ax.text(x[-1], -0.05, r"$\theta$", ha="right", va="top", color=TEXT, fontsize=26)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.5)
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "posterior_match.svg"
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.05)
    print("wrote", out)


if __name__ == "__main__":
    main()
