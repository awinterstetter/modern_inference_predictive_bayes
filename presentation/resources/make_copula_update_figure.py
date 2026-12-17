"""Figure for the backup slide "The copula update step".

One step of the predictive update used by AMP,

    P_i(y) = (1 - a) P_{i-1}(y) + a H_rho(P_{i-1}(y), P_{i-1}(Y_i)),
    p_i(y) = [(1 - a) + a c_rho(P_{i-1}(y), P_{i-1}(Y_i))] p_{i-1}(y),

shown as distribution functions (left) and densities (right). The old
predictive P_{i-1} is the TabICL PPD at x = 1 from the Figure 1 data, made
smooth with the same KDE over its quantiles as ppd_point.png (plot_ppd_point.py).
H_rho is the
Gaussian-copula h-function (a smoothed step at the new draw Y_i), c_rho the
Gaussian-copula density. a and rho are the values AMP uses in Figure 1:
rho = 0.99 and the first forward step after n = 200 observations (d = 1).

    python3 make_copula_update_figure.py   ->  copula_update.svg
    (needs output/ppd_tabicl_999_x1.npz from make_ppd.py --n-alphas 999 --x-test 1.0)
"""
from pathlib import Path

import numpy as np
import matplotlib
from scipy.stats import gaussian_kde, norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN = "#00883A"
ORANGE = "#D9822B"
FG = "#626468"
AXIS = "#9C9DA1"
TEXT = "#2F2F2F"

ALPHA = 0.025  # AMP learning rate at the first forward step (n = 200, d = 1, N = 200, incl. blow-up)
RHO = 0.99     # AMP copula correlation
Y_LEVEL = 0.75 # the new draw Y_i is taken at this quantile of the PPD
PPD_FILE = Path(__file__).resolve().parents[2] / "output" / "ppd_tabicl_999_x1.npz"

_q = np.load(PPD_FILE)["quantiles"][0]                    # 999 quantiles of the TabICL PPD at x = 1
_bw = gaussian_kde(_q).factor * _q.std(ddof=1)             # Scott bandwidth, as in plot_ppd_point.py


def old_predictive(y):
    """P_{i-1}: KDE over the TabICL quantiles (an equal-weight normal mixture), density and CDF."""
    z = (np.asarray(y)[:, None] - _q[None, :]) / _bw
    return norm.pdf(z).mean(1) / _bw, norm.cdf(z).mean(1)


def h_rho(u, v, rho):
    """Gaussian-copula h-function: P(U <= u | V = v)."""
    return norm.cdf((norm.ppf(u) - rho * norm.ppf(v)) / np.sqrt(1 - rho ** 2))


def c_rho(u, v, rho):
    """Gaussian-copula density."""
    a, b = norm.ppf(u), norm.ppf(v)
    return np.exp(-(rho ** 2 * (a ** 2 + b ** 2) - 2 * rho * a * b) / (2 * (1 - rho ** 2))) / np.sqrt(1 - rho ** 2)


def style(ax, xlab, ylab):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xlab, color=TEXT, labelpad=6, loc="right")
    ax.set_ylabel(ylab, color=TEXT, labelpad=6)


def main():
    y = np.linspace(_q.min() - 3 * _bw, _q.max() + 3 * _bw, 1500)
    pdf_old, cdf_old = old_predictive(y)
    Y_NEW = np.interp(Y_LEVEL, cdf_old, y)                # the new draw Y_i
    v = old_predictive(np.array([Y_NEW]))[1][0]          # P_{i-1}(Y_i)
    u = np.clip(cdf_old, 1e-12, 1 - 1e-12)
    step = h_rho(u, v, RHO)                               # smoothed step at Y_i
    cdf_new = (1 - ALPHA) * cdf_old + ALPHA * step
    step_pdf = c_rho(u, v, RHO) * pdf_old                 # density of the smoothed step
    pdf_new = (1 - ALPHA) * pdf_old + ALPHA * step_pdf

    plt.rcParams.update({"svg.fonttype": "path", "mathtext.fontset": "cm", "font.size": 20})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))

    # left: distribution functions
    ax1.plot(y, cdf_old, color=FG, lw=3, label=r"old predictive $P_{i-1}(y)$")
    ax1.plot(y, step, color=ORANGE, lw=2.5, ls="--",
             label=r"smoothed step $H_\rho(P_{i-1}(y), P_{i-1}(Y_i))$")
    ax1.plot(y, cdf_new, color=GREEN, lw=3.5,
             label=r"new predictive $P_i(y)$")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("distribution functions", color=TEXT, fontsize=16, pad=10)
    style(ax1, r"$y$", "")
    ax1.set_yticks([0, 1])
    ax1.tick_params(colors=AXIS, labelcolor=TEXT, labelsize=18)

    # right: densities
    ax2.fill_between(y, pdf_old, color=FG, alpha=0.12, lw=0)
    ax2.plot(y, pdf_old, color=FG, lw=3)
    added = ALPHA * step_pdf                              # what the step adds: alpha x step density
    ax2.plot(y, added, color=ORANGE, lw=2.5, ls="--")
    ax2.plot(y, pdf_new, color=GREEN, lw=3.5)
    top2 = pdf_new.max() * 1.12
    ax2.set_ylim(0, top2)
    span = y[-1] - y[0]
    ax2.annotate(r"added: $\alpha_i \times$ step density", xy=(Y_NEW + 0.015 * span, added.max() * 0.7),
                 xytext=(Y_NEW + 0.09 * span, top2 * 0.3), color=ORANGE, fontsize=16, va="center",
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    ax2.set_title("densities", color=TEXT, fontsize=16, pad=10)
    style(ax2, r"$y$", "")

    # the new draw Y_i, marked in both panels
    for ax, top in [(ax1, 1.05), (ax2, top2)]:
        ax.axvline(Y_NEW, color=ORANGE, lw=1.5, ls=":", zorder=0)
        ax.text(Y_NEW, -0.035 * top, r"$Y_i$", color=ORANGE, ha="center", va="top", fontsize=22)
    bump = np.interp(Y_NEW, y, pdf_new)
    ax2.annotate("mass moves\ntowards $Y_i$", xy=(Y_NEW + 0.02 * span, bump),
                 xytext=(Y_NEW + 0.12 * span, bump * 0.95), color=TEXT, fontsize=18, va="center",
                 arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.6))

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=18,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=3)
    out = Path(__file__).resolve().parent / "copula_update.svg"
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.05)
    print("wrote", out)


if __name__ == "__main__":
    main()
