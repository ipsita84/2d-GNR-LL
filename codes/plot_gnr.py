"""Figures of the manuscript, in the common scheme of figstyle.py, from the CSV files written by compute_gnr.py.
Writes into this folder: sxx-delta.png, sxx-gauss.png, sxx-yukawa.png,
                         sxy-delta.png, sxy-gauss.png, sxy-yukawa.png (these three show sigma_yx), lls.png
Each conductivity figure has one panel per gap Delta; the three curves of a panel are the three values of the
disorder parameter, with one shared legend below the panels.
Run:  python plot_gnr.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs                     # sets the rcParams of the common scheme
import condstyle as cs                    # common layout of the conductivity figures
from condstyle import GUIDE, STYLES
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from gnr_model import EB_PER_TESLA

K0 = 200.0                                # eV, as in compute_gnr.py
FS_LEGEND = fs.FS_LEG                      # legend labels as large as the tick labels
YMAX_LL = 0.5                             # E/eps_r window of lls.png, so that the gap is visible
LL_CMAP = LinearSegmentedColormap.from_list("blue_cyan_orange", [fs.NAVY, fs.SKY, "#f0a04b", "#c2560a"])

PARAM = {
    "pointlike": ("delta", lambda v: r"$n_{\rm imp}=%d\times10^{%d}$ nm$^{-2}$" % tuple(int(x) for x in f"{v:.0e}".split("e"))),
    "gaussian": ("gauss", lambda v: r"$R=%g$ nm" % v),
    "yukawa": ("yukawa", lambda v: r"$\kappa=%g$ nm$^{-1}$" % v),
}


def bold_label(text, fn, **kw):                                    # re-exported for plot_transi.py and plot_total.py
    cs.bold_label(text, fn, **kw)


rotate_y = cs.rotate_y


def tesla_axis(ax, ticks=(15, 20, 30)):
    return cs.tesla_axis(ax, K0, list(ticks))


def conductivity_figure(name, comp):
    """One row of three panels (one per gap), three curves per panel, one shared legend below; no panel titles
    (the gaps are stated in the caption)."""
    d = pd.read_csv(HERE / f"sigma_{name}.csv")
    col = "sigma_xx_over_e2" if comp == "xx" else "sigma_yx_over_e2"
    deltas, params = sorted(d.Delta_eV.unique()), sorted(d.param.unique())
    g = cs.Grid(1, 3, top=0.95, below=cs.XLAB + 0.55)
    axs = g.axs[0]
    for ax, De in zip(axs, deltas):
        for N in range(10, 26):
            ax.axvline(2 * N, color=GUIDE, lw=0.8, zorder=0)
        if comp == "yx":
            ax.axhline(0.0, color=GUIDE, lw=0.8, zorder=0)
        lo = hi = None
        for p, st in zip(params, STYLES):
            q = d[(d.Delta_eV == De) & (d.param == p)].sort_values("rho")
            r, v = q.rho.values, q[col].values
            cut = np.where(np.diff(np.floor(r / 2)) != 0)[0] + 1        # break the curve at rho = 2N
            for k, (rs, vs) in enumerate(zip(np.split(r, cut), np.split(v, cut))):
                ax.plot(rs, vs, label=PARAM[name][1](p) if k == 0 else None, **st)
            lo = v.min() if lo is None else min(lo, v.min())
            hi = v.max() if hi is None else max(hi, v.max())
        if comp == "yx":
            hi = max(abs(lo), abs(hi)); lo = -hi
        ax.set_xlim(20, 50)
        ax.set_xticks([20, 30, 40, 50])
        ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo))
        cs.clean_yticks(ax)
        bold_label(r"$\rho$", ax.set_xlabel)
        if ax is axs[0]:                                           # y label on the first panel only
            bold_label(r"$\sigma_{xx}/e^2$" if comp == "xx" else r"$\sigma_{yx}^{\rm I}/e^2$", ax.set_ylabel)
        rotate_y(ax)
        tesla_axis(ax)
    h, l = axs[0].get_legend_handles_labels()
    g.legend(0, h, l)
    return g


def ll_figure(mstar=2e4, Delta=0.034, nmax=12):
    er = K0 ** 2 / (2 * mstar)
    rho = np.linspace(8, 26, 3000)
    ec = 2 * er / rho
    fig, axs = fs.new_fig(1, 1)
    ax = axs[0]
    norm = BoundaryNorm(np.arange(-0.5, nmax + 1.5), LL_CMAP.N)
    for N in range(4, 14):
        ax.axvline(2 * N, color=GUIDE, lw=0.8, zorder=0)
    for n in range(nmax + 1):
        E = np.sqrt((ec * (n + 0.5) - er) ** 2 + Delta ** 2) / er
        ax.plot(rho, E, color=LL_CMAP(norm(n)), lw=fs.LW)
        ax.plot(rho, -E, color=LL_CMAP(norm(n)), lw=fs.LW)
    for sgn in (1, -1):                                            # gap edges at +/- Delta
        ax.axhline(sgn * Delta / er, color=fs.NAVY, ls=(0, (5, 2.5)), lw=1.6, zorder=3)
    ax.set_xlim(8, 26)
    ax.set_xticks([8, 12, 16, 20, 24])
    ax.set_ylim(-YMAX_LL, YMAX_LL)
    bold_label(r"$\rho$", ax.set_xlabel)
    bold_label(r"$E_{n,s}/\varepsilon_r$", ax.set_ylabel)
    rotate_y(ax)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=LL_CMAP), ax=ax, orientation="horizontal",
                      pad=0.2, fraction=0.06, aspect=35, ticks=range(0, nmax + 1, 2))
    cb.ax.tick_params(labelsize=fs.FS_TICK, direction="in")
    cb.set_label(r"$n$", fontsize=fs.FS_LABEL)
    cb.ax.xaxis.label.set_path_effects(fs.BOLD)
    return fig


def save(fig, name):
    fs.savefig_small(fig, HERE / name, bbox_inches="tight")
    plt.close(fig)


def main():
    for name, (tag, _) in PARAM.items():
        for comp in ("xx", "yx"):
            stem = "sxx" if comp == "xx" else "sxy"      # file names used by the .tex file
            conductivity_figure(name, comp).save(HERE / f"{stem}-{tag}.png")
    save(ll_figure(), "lls.png")


if __name__ == "__main__":
    main()
