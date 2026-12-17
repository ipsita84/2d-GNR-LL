"""Schematic of the six spectral configurations of the GNR (fig-transi.png), in the scheme of figstyle.py.
Energies are in units of eps_r. Each panel shows the LL energies E_{n,+} (dark bars) and E_{n,-} (light bars)
versus n, the LLL(s) as orange dots, pairs within the electron branch as solid arrows, and pairs with
hole-branch levels as dashed arrows. The spectral condition of each configuration is checked before plotting.
Run:  python plot_transi.py
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs
import matplotlib.pyplot as plt
from plot_gnr import bold_label, rotate_y
from matplotlib.patches import FancyArrowPatch

NMAX = 6
YMAX = 1.6
DOT = "#e8770c"          # LLL dots
INTRA = "#0b6e8a"        # dark cyan, pairs within the electron branch
INTER = "#d9620b"        # dark orange, pairs with hole-branch levels


def energies(rho, D):
    ec = 2.0 / rho                                   # eps_c / eps_r
    n = np.arange(NMAX + 1)
    return np.sqrt((ec * (2 * n + 1 - rho) / 2) ** 2 + D ** 2)


def lll(rho):
    if abs(rho / 2 - round(rho / 2)) < 1e-9:
        N = int(round(rho / 2)); return [N - 1, N]
    x = (rho - 1) / 2
    return [int(np.floor(x + 0.5 - 1e-12))]


def check(name, rho, D):
    E = energies(rho, D); g = lll(rho); Eg = E[g[0]]
    if len(g) == 1:
        dm = E[g[0] - 1] - Eg if g[0] >= 1 else np.inf
        dp = E[g[0] + 1] - Eg
    else:
        dm = E[g[0] - 1] - Eg if g[0] >= 1 else np.inf
        dp = E[g[1] + 1] - Eg
    ok = {"a": len(g) == 1 and 2 * Eg < min(dm, dp),
          "b": len(g) == 2 and abs(2 * Eg - min(dm, dp)) < 1e-3,      # small-gap limit: 2E_g -> Delta_+
          "c": len(g) == 1 and abs(rho - round(rho)) > 1e-9 and 2 * Eg > min(dm, dp) and dm < dp,
          "d": len(g) == 1 and abs(rho - round(rho)) > 1e-9 and 2 * Eg > min(dm, dp) and dm > dp,
          "e": len(g) == 1 and abs(rho - round(rho)) < 1e-9 and 2 * Eg > min(dm, dp) and abs(dm - dp) < 1e-12,
          "f": len(g) == 2 and 2 * Eg > min(dm, dp) and abs(dm - dp) < 1e-12}[name]
    assert ok, (name, rho, D, Eg, dm, dp)
    return E, g


# (configuration, rho, Delta/eps_r, arrows as (n_from, n_to, s_to))
PANELS = [("a", 7.3, 0.005, [(3, 2, +1), (3, 4, +1)]),
          ("b", 2.0, 1e-4, [(0, 1, +1), (1, 2, +1), (0, 1, -1), (1, 0, -1)]),
          ("c", 6.5, 0.15, [(3, 2, +1)]),
          ("d", 7.5, 0.15, [(3, 4, +1)]),
          ("e", 7.0, 0.15, [(3, 2, +1), (3, 4, +1)]),
          ("f", 8.0, 0.15, [(3, 4, +1), (3, 2, +1), (4, 5, +1)])]


def arrow(ax, x0, y0, x1, y1, intra):
    rad = -0.35 if x1 > x0 else 0.35
    if not intra:
        rad = 0.25 if x1 > x0 else -0.25
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                 connectionstyle=f"arc3,rad={rad}", color=INTRA if intra else INTER,
                                 lw=1.6, ls="-" if intra else (0, (4, 2)), shrinkA=6, shrinkB=4, zorder=4))


def main():
    fig, axs = plt.subplots(2, 3, figsize=(15.3, 8.6), sharex=True, sharey=True)
    for ax, (name, rho, D, arrows) in zip(axs.ravel(), PANELS):
        E, g = check(name, rho, D)
        for n in range(NMAX + 1):
            ax.hlines(E[n], n - 0.38, n + 0.38, color=fs.NAVY, lw=3.0, zorder=2)
            ax.hlines(-E[n], n - 0.38, n + 0.38, color=fs.SKY, lw=3.0, zorder=2)
        for n0, n1, s in arrows:
            arrow(ax, n0, E[n0], n1, s * E[n1], s > 0)
        ax.plot(g, E[g], "o", color=DOT, ms=10, mec="white", mew=1.0, zorder=5)
        ax.axhline(0, color="#bfe6f3", lw=0.8, zorder=0)
        ax.set_xlim(-0.6, NMAX + 0.6); ax.set_ylim(-YMAX, YMAX)
        ax.set_xticks(range(NMAX + 1)); ax.set_yticks([-1, 0, 1])
        dtxt = r"10^{-4}" if D < 1e-3 else f"{D:g}"
        ax.set_title(rf"$\rho={rho:g}$,  $\Delta/\varepsilon_r={dtxt}$", fontsize=fs.FS_LABEL, pad=8)
        rotate_y(ax)
    for ax in axs[1]:
        bold_label(r"$n$", ax.set_xlabel)
    for ax in axs[:, 0]:
        bold_label(r"$E_{n,s}/\varepsilon_r$", ax.set_ylabel)
    fig.tight_layout(w_pad=0.8, h_pad=1.2)
    fs.savefig_small(fig, HERE / "fig-transi.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
