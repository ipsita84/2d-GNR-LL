"""Figures sxy-total-pointlike.png, sxy-total.png (Gaussian, R = 2 nm), sxy-total-yukawa.png (Yukawa, kappa = 0.25 1/nm):
Fermi-surface, Fermi-sea and total Hall conductivity of the GNR, from total_hall_<model>.csv.  Top row: sigma^I and sigma^II in units of e^2.  Bottom row: the total in units of e^2/(4 pi);
the markers at rho = 2N are the degenerate-pair values.
Run:  python plot_total.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs
import matplotlib.pyplot as plt
from plot_gnr import GUIDE, bold_label, rotate_y, tesla_axis, save, FS_LEGEND
from matplotlib.ticker import MaxNLocator

def make(model, fname):
  d = pd.read_csv(HERE / f"total_hall_{model}.csv")
  fig, axs = plt.subplots(2, 3, figsize=(4.9 * 3, 4.6 * 2))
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
          axs[0, j].plot(rs, a, color=fs.SKY, lw=4.0, label=r"$\sigma_{yx}^{\rm I}$" if k == 0 else None)
          axs[0, j].plot(rs, b2, color="#d9620b", ls=(0, (4, 1.5, 1, 1.5)), lw=2.6, label=r"$\sigma_{yx}^{\rm II}$" if k == 0 else None)
          axs[1, j].plot(rs, t * 4 * np.pi, color=fs.NAVY, lw=2.6, label=r"single LLL" if k == 0 else None)
      axs[1, j].plot(two.rho, two.total_over_e2 * 4 * np.pi, ls="none", marker="o", ms=7, color="#d9620b",
                     label=r"degenerate LLL pair")
      hi = max(np.abs(v1).max(), np.abs(v2).max()); axs[0, j].set_ylim(-1.05 * hi, 1.05 * hi)
      tv = np.concatenate([one.total_over_e2.values, two.total_over_e2.values]) * 4 * np.pi
      axs[1, j].set_ylim(min(0.0, tv.min()) - 0.15, max(2.1, tv.max()) + 0.15)
      for i in (0, 1):
          ax = axs[i, j]
          ax.set_xlim(20, 30); ax.set_xticks([20, 24, 28])
          lo, up = ax.get_ylim(); m = 0.04 * (up - lo)
          cand = np.arange(np.ceil(lo), np.floor(up) + 1) if i else MaxNLocator(nbins=4).tick_values(lo, up)
          ax.set_yticks([c for c in cand if lo + m < c < up - m])
          bold_label(r"$\rho$", ax.set_xlabel); rotate_y(ax)
      axs[0, j].set_title(rf"$\Delta={1000 * De:g}$ meV", fontsize=fs.FS_LABEL, pad=52, y=1.0)
      tesla_axis(axs[0, j])
  bold_label(r"$\sigma_{yx}^{\rm I,II}/e^2$", axs[0, 0].set_ylabel)
  bold_label(r"$\sigma_{yx}/(e^2/4\pi)$", axs[1, 0].set_ylabel)
  for row, y in ((0, 0.0), (1, -0.02)):
      h, l = axs[row, 0].get_legend_handles_labels()
      axs[row, 1].legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False,
                         fontsize=FS_LEGEND, handlelength=3.0, columnspacing=2.5)
  fig.subplots_adjust(left=0.07, right=0.995, top=0.80, bottom=0.17, wspace=0.18, hspace=0.58)
  save(fig, fname)


for model, fname in (("pointlike", "sxy-total-pointlike.png"), ("gaussian", "sxy-total.png"), ("yukawa", "sxy-total-yukawa.png")):
    make(model, fname)
