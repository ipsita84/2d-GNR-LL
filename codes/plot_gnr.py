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
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from gnr_model import EB_PER_TESLA

K0 = 200.0                                # eV, as in compute_gnr.py
GUIDE = "#bfe6f3"                         # light cyan guide lines at rho = 2N
# light solid curve underneath, darker dashed and dotted curves on top
STYLES = [(fs.SKY, "-", 4.0), (fs.NAVY, (0, (5, 2)), 2.6), ("#d9620b", (0, (4, 1.5, 1, 1.5)), 2.6)]
FS_LEGEND = fs.FS_LABEL                   # legend labels as large as the axis labels
YMAX_LL = 0.5                             # E/eps_r window of lls.png, so that the gap is visible
LL_CMAP = LinearSegmentedColormap.from_list("blue_cyan_orange", [fs.NAVY, fs.SKY, "#f0a04b", "#c2560a"])

PARAM = {
    "pointlike": ("delta", lambda v: r"$n_{\rm imp}=%d\times10^{%d}$ nm$^{-2}$" % tuple(int(x) for x in f"{v:.0e}".split("e"))),
    "gaussian": ("gauss", lambda v: r"$R=%g$ nm" % v),
    "yukawa": ("yukawa", lambda v: r"$\kappa=%g$ nm$^{-1}$" % v),
}


def bold_label(text, fn, **kw):
    fn(text, fontsize=fs.FS_LABEL, **kw).set_path_effects(fs.BOLD)


def rotate_y(ax):
    ax.tick_params(axis="y", labelrotation=90)
    for lab in ax.get_yticklabels():
        lab.set_va("center")


def tesla_axis(ax):
    f = lambda r: K0 ** 2 / (np.maximum(r, 1e-9) * EB_PER_TESLA)
    sec = ax.secondary_xaxis("top", functions=(f, f))
    sec.set_xticks([15, 20, 30])
    sec.tick_params(direction="in", labelsize=fs.FS_TICK)
    bold_label(r"$B$ (Tesla)", sec.set_xlabel, labelpad=6)


def conductivity_figure(name, comp):
    d = pd.read_csv(HERE / f"sigma_{name}.csv")
    col = "sigma_xx_over_e2" if comp == "xx" else "sigma_yx_over_e2"
    deltas, params = sorted(d.Delta_eV.unique()), sorted(d.param.unique())
    fig, axs = plt.subplots(1, 3, figsize=(5.1 * 3, 4.8))
    for ax, De in zip(axs, deltas):
        for N in range(10, 26):
            ax.axvline(2 * N, color=GUIDE, lw=0.8, zorder=0)
        if comp == "yx":
            ax.axhline(0.0, color=GUIDE, lw=0.8, zorder=0)
        lo = hi = None
        for p, (c, ls, lw) in zip(params, STYLES):
            q = d[(d.Delta_eV == De) & (d.param == p)].sort_values("rho")
            r, v = q.rho.values, q[col].values
            cut = np.where(np.diff(np.floor(r / 2)) != 0)[0] + 1        # break the curve at rho = 2N
            for k, (rs, vs) in enumerate(zip(np.split(r, cut), np.split(v, cut))):
                ax.plot(rs, vs, color=c, ls=ls, lw=lw, label=PARAM[name][1](p) if k == 0 else None)
            lo = v.min() if lo is None else min(lo, v.min())
            hi = v.max() if hi is None else max(hi, v.max())
        if comp == "yx":
            hi = max(abs(lo), abs(hi)); lo = -hi
        ax.set_xlim(20, 50)
        ax.set_xticks([20, 30, 40, 50])
        y0, y1 = lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo)
        ax.set_ylim(y0, y1)
        ticks = MaxNLocator(nbins=4).tick_values(y0, y1)
        ax.set_yticks([t for t in ticks if y0 + 0.08 * (y1 - y0) < t <= y1])   # keeps the corner free of the x labels
        ax.set_title(rf"$\Delta={1000 * De:g}$ meV", fontsize=fs.FS_LABEL, pad=16, y=1.2)
        bold_label(r"$\rho$", ax.set_xlabel)
        if ax is axs[0]:                                           # y label on the first panel only
            bold_label(rf"$\sigma_{{xx}}/e^2$" if comp == "xx" else r"$\sigma_{yx}^{\rm I}/e^2$", ax.set_ylabel)
        rotate_y(ax)
        tesla_axis(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=FS_LEGEND, handlelength=3.0, columnspacing=2.5)
    fig.tight_layout(w_pad=0.8)                                    # narrow gaps between the panels
    return fig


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
    fig.savefig(HERE / name, bbox_inches="tight", dpi=400)
    plt.close(fig)


def main():
    for name, (tag, _) in PARAM.items():
        for comp in ("xx", "yx"):
            stem = "sxx" if comp == "xx" else "sxy"      # file names used by the .tex file
            save(conductivity_figure(name, comp), f"{stem}-{tag}.png")
    save(ll_figure(), "lls.png")


if __name__ == "__main__":
    main()
