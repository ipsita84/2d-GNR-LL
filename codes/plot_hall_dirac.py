"""Figure sxy-dirac.png: Hall conductivity of the Dirac cone versus mu/Gamma_0 at B = 25 T, in units of e^2/(4 pi), quantum-limit sigma^I of the levels (1,+-) exact in omega_B plus the zero-mode sigma^II (hd.analytic_ql).
Top row (left to right: pointlike, Gaussian R = 2 nm, Yukawa kappa = 0.25 1/nm): sigma^I, sigma^II and the total.
Bottom row: the total for the parameter scan of hall_dirac_scan.py (Gaussian R = 1, 2, 4 nm; Yukawa kappa = 0.1, 0.25, 0.5 1/nm; pointlike for any n_imp),
on top of the total for equal constant linewidths (r = 1, alpha = 0).  Scheme of figstyle.py, as in plot_dirac.py.   Run: python plot_hall_dirac.py"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs
import matplotlib.pyplot as plt
import hall_dirac as hd
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

ORANGE, GREEN = '#d9620b', '#2ca02c'
b = 25.0 * EB_PER_TESLA
import dirac_model as dm
OMEGA = dm.DiracParams().vF * np.sqrt(2 * b)
MU_MAX = 0.4                      # curves are drawn for mu <= MU_MAX * omega_B, where the leading-order treatment of the levels (1,+-) holds
x = np.linspace(0.0, 5.0, 251)
cases = [("pointlike", None, [(None, "pointlike")]),
         ("gaussian", 2.0 / HBARC_EV_NM, [(R / HBARC_EV_NM, rf"$R={R:g}$ nm") for R in (1, 2, 4)]),
         ("yukawa", 0.25 * HBARC_EV_NM, [(k * HBARC_EV_NM, rf"$\kappa={k:g}$ nm$^{{-1}}$") for k in (0.1, 0.25, 0.5)])]
STY = [(fs.NAVY, '--', 3.2), (ORANGE, (0, (4, 1.5, 1, 1.5)), 3.2), (GREEN, ':', 3.6)]
ref = (np.arctan(x) + x / (1 + x ** 2)) * 2 / np.pi             # equal constant linewidths, in units e^2/(4 pi)

def bold_label(text, fn):
    fn(text, fontsize=fs.FS_LABEL).set_path_effects(fs.BOLD)

fig, axs = plt.subplots(2, 3, figsize=(15.3, 9.0))
for j, (kind, par, scan) in enumerate(cases):
    ax = axs[0, j]
    g0 = hd.widths(kind, par, b)[0]
    xm = x <= MU_MAX * OMEGA / g0
    res = np.array([hd.analytic_ql(kind, par, b, xi * g0)[:3] for xi in x[xm]]) * 4 * np.pi
    xs = x[xm]
    ax.plot(xs, res[:, 0], color=fs.SKY, lw=5.0, label=r"$\sigma_{yx}^{\rm I}$")
    ax.plot(xs, res[:, 1], color=ORANGE, ls=(0, (4, 1.5, 1, 1.5)), lw=3.2, label=r"$\sigma_{yx}^{\rm II}$")
    ax.plot(xs, res[:, 2], color=fs.NAVY, ls='--', lw=3.2, label=r"$\sigma_{yx}$")
    bx = axs[1, j]
    ends = []
    ref_line, = bx.plot(x, ref, color=fs.SKY, lw=5.0, label=r"constant $\Gamma$")
    for (p, lab), (col, ls, lw) in zip(scan, STY):
        g = hd.widths(kind, p, b)[0]
        xm = x <= MU_MAX * OMEGA / g
        t = np.array([hd.analytic_ql(kind, p, b, xi * g)[2] for xi in x[xm]]) * 4 * np.pi
        ends.append(x[xm].max())
        bx.plot(x[xm], t, color=col, ls=ls, lw=lw, label=lab)
    for a, xmax in ((ax, xs.max()), (bx, min(ends))):
        a.set_xlim(0, xmax); a.set_ylim(0, 1.15); a.set_xticks(np.arange(0, np.floor(xmax) + 1)); a.set_yticks([0.5, 1.0])
        a.tick_params(axis='y', labelrotation=90)
        for t in a.get_yticklabels():
            t.set_va('center')
        bold_label(r'$\mu/\Gamma_0$', a.set_xlabel)
    bold_label(r'$\sigma_{yx}/(e^2/4\pi)$', ax.set_ylabel) if j == 0 else None
    bold_label(r'$\sigma_{yx}/(e^2/4\pi)$', bx.set_ylabel) if j == 0 else None
    h, l = bx.get_legend_handles_labels()
    bx.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False, fontsize=fs.FS_LABEL, handlelength=1.4, columnspacing=0.5)
h, l = axs[0, 1].get_legend_handles_labels()
axs[0, 1].legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=fs.FS_LABEL, handlelength=1.4, columnspacing=0.5)
fig.subplots_adjust(left=0.065, right=0.995, top=0.98, bottom=0.2, wspace=0.2, hspace=0.85)
fig.savefig(HERE / "sxy-dirac.png", bbox_inches='tight', dpi=400)
plt.close(fig)
