"""Figures sxy-total-pointlike.png, sxy-total.png (Gaussian, R = 2 nm), sxy-total-yukawa.png (Yukawa, kappa = 0.25 1/nm):
Fermi-surface, Fermi-sea and total Hall conductivity of the GNR, from total_hall_<model>.csv.  Top row: sigma^I and sigma^II in units of e^2.
Bottom row: the total in units of e^2/(4 pi); the markers at rho = 2N are the degenerate-pair values.  One column per gap Delta, no panel titles.
Layout and curve scheme: condstyle.py.   Run:  python plot_total.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs
import condstyle as cs
from condstyle import GUIDE, REF, SEA, TOTAL, bold_label, rotate_y

K0 = 200.0


def make(model, fname):
    d = pd.read_csv(HERE / f"total_hall_{model}.csv")
    g = cs.Grid(2, 3, top=[0.95, 0.15], below=[cs.XLAB + 0.55, cs.XLAB + 0.55], hgap=0.25)
    axs = g.axs
    for j, De in enumerate(sorted(d.Delta_eV.unique())):
        q = d[d.Delta_eV == De].sort_values("rho")
        one, two = q[q.n_LLL == 1], q[q.n_LLL == 2]
        for i in (0, 1):
            for N in range(10, 16):
                axs[i, j].axvline(2 * N, color=GUIDE, lw=0.8, zorder=0)
        r, v1, v2 = one.rho.values, one.sigmaI_over_e2.values, one.sigmaII_over_e2.values
        cut = np.where(np.diff(np.floor(r / 2)) != 0)[0] + 1
        for k, (rs, a, b2, t) in enumerate(zip(np.split(r, cut), np.split(v1, cut), np.split(v2, cut),
                                                np.split(one.total_over_e2.values, cut))):
            axs[0, j].plot(rs, a, label=r"$\sigma_{yx}^{\rm I}$" if k == 0 else None, **REF)
            axs[0, j].plot(rs, b2, label=r"$\sigma_{yx}^{\rm II}$" if k == 0 else None, **SEA)
            axs[1, j].plot(rs, t * 4 * np.pi, label=r"single LLL" if k == 0 else None, **TOTAL)
        axs[1, j].plot(two.rho, two.total_over_e2 * 4 * np.pi, ls="none", marker="o", ms=7, color=cs.ORANGE,
                       label=r"degenerate LLL pair", clip_on=False, zorder=5)
        hi = max(np.abs(v1).max(), np.abs(v2).max()); axs[0, j].set_ylim(-1.05 * hi, 1.05 * hi)
        tv = np.concatenate([one.total_over_e2.values, two.total_over_e2.values]) * 4 * np.pi
        axs[1, j].set_ylim(min(0.0, tv.min()) - 0.15, max(2.1, tv.max()) + 0.15)
        axs[0, j].axhline(0.0, color=GUIDE, lw=0.8, zorder=0)
        for i in (0, 1):
            ax = axs[i, j]
            ax.set_xlim(20, 30); ax.set_xticks([20, 24, 28])
            cs.clean_yticks(ax, keep=np.arange(-1, 3) if i else None, margin=0.02 if i else 0.08)
            bold_label(r"$\rho$", ax.set_xlabel); rotate_y(ax)
        cs.tesla_axis(axs[0, j], K0, [25, 30])
    bold_label(r"$\sigma_{yx}^{\rm I,II}/e^2$", axs[0, 0].set_ylabel)
    bold_label(r"$\sigma_{yx}/(e^2/4\pi)$", axs[1, 0].set_ylabel)
    for row in (0, 1):
        h, l = axs[row, 0].get_legend_handles_labels()
        g.legend(row, h, l)
    g.save(HERE / fname)


for model, fname in (("pointlike", "sxy-total-pointlike.png"), ("gaussian", "sxy-total.png"), ("yukawa", "sxy-total-yukawa.png")):
    make(model, fname)
