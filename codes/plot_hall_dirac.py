"""Figure sxy-dirac.png: Hall conductivity of the Dirac cone versus mu/Gamma_0 at B = 25 T, in units of e^2/(4 pi), quantum-limit sigma^I of the levels (1,+-) exact in omega_B plus the zero-mode sigma^II (hd.analytic_ql).
Top row (left to right: pointlike, Gaussian R = 2 nm, Yukawa kappa = 0.25 1/nm): sigma^I, sigma^II and the total.
Bottom row: the total for the parameter scan of hall_dirac_scan.py (Gaussian R = 1, 2, 4 nm; Yukawa kappa = 0.1, 0.25, 0.5 1/nm; pointlike for any n_imp),
against the total for equal constant linewidths (r = 1, alpha = 0, bright magenta; the three overlapping curves of the scan: light curve beneath, dashed and dotted bright curves on top).  Scheme of figstyle.py, as in plot_dirac.py.   Run: python plot_hall_dirac.py"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs
import condstyle as cs
import matplotlib.pyplot as plt
import hall_dirac as hd
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

ORANGE = cs.ORANGE
MAGENTA = '#e6179c'                                              # bright colour of the constant-linewidth reference curve (bottom row)
# bottom row: the overlapping curves of the parameter scan are drawn with a thick light curve beneath and bright dark dashed / dotted curves on top
LIGHT_UNDER = dict(color=cs.LIGHT, ls='-', lw=6.0)
DASHED_TOP = dict(color='#0a1c9e', ls=(0, (5, 2)), lw=2.8)
DOTTED_TOP = dict(color=ORANGE, ls=(0, (1, 1.4)), lw=3.2)
REF_CONST = dict(color=MAGENTA, ls='-', lw=2.8)
b = 25.0 * EB_PER_TESLA
import dirac_model as dm
OMEGA = dm.DiracParams().vF * np.sqrt(2 * b)
MU_MAX = 0.4                      # curves are drawn for mu <= MU_MAX * omega_B, where the leading-order treatment of the levels (1,+-) holds
x = np.linspace(0.0, 5.0, 251)
cases = [("pointlike", None, [(None, "pointlike")]),
         ("gaussian", 2.0 / HBARC_EV_NM, [(R / HBARC_EV_NM, rf"$R={R:g}$ nm") for R in (1, 2, 4)]),
         ("yukawa", 0.25 * HBARC_EV_NM, [(k * HBARC_EV_NM, rf"$\kappa={k:g}$ nm$^{{-1}}$") for k in (0.1, 0.25, 0.5)])]
ref = (np.arctan(x) + x / (1 + x ** 2)) * 2 / np.pi             # equal constant linewidths, in units e^2/(4 pi)

# columns: pointlike, Gaussian, Yukawa; top row sigma^I, sigma^II and the total, bottom row the total of the parameter scan
g = cs.Grid(2, 3, top=0.15, below=[cs.XLAB + 0.45, cs.XLAB + 1.2], hgap=0.25)
axs = g.axs
for j, (kind, par, scan) in enumerate(cases):
    ax = axs[0, j]
    g0 = hd.widths(kind, par, b)[0]
    xm = x <= MU_MAX * OMEGA / g0
    res = np.array([hd.analytic_ql(kind, par, b, xi * g0)[:3] for xi in x[xm]]) * 4 * np.pi
    xs = x[xm]
    ax.plot(xs, res[:, 0], label=r"$\sigma_{yx}^{\rm I}$", **cs.REF)
    ax.plot(xs, res[:, 1], label=r"$\sigma_{yx}^{\rm II}$", **cs.SEA)
    ax.plot(xs, res[:, 2], label=r"$\sigma_{yx}$", **cs.TOTAL)
    bx = axs[1, j]
    ends = []
    bx.plot(x, ref, label=r"constant $\Gamma$", **REF_CONST)
    sty = [DASHED_TOP] if len(scan) == 1 else [LIGHT_UNDER, DASHED_TOP, DOTTED_TOP]
    for (p, lab), st in zip(scan, sty):
        gg = hd.widths(kind, p, b)[0]
        xm = x <= MU_MAX * OMEGA / gg
        t = np.array([hd.analytic_ql(kind, p, b, xi * gg)[2] for xi in x[xm]]) * 4 * np.pi
        ends.append(x[xm].max())
        bx.plot(x[xm], t, label=lab, **st)
    for a, xmax in ((ax, xs.max()), (bx, min(ends))):
        a.set_xlim(0, xmax); a.set_ylim(0, 1.15); a.set_xticks(np.arange(0, np.floor(xmax) + 1)); a.set_yticks([0.5, 1.0])
        cs.rotate_y(a)
        cs.bold_label(r'$\mu/\Gamma_0$', a.set_xlabel)
    if j == 0:
        cs.bold_label(r'$\sigma_{yx}/(e^2/4\pi)$', ax.set_ylabel)
        cs.bold_label(r'$\sigma_{yx}/(e^2/4\pi)$', bx.set_ylabel)
    h, l = bx.get_legend_handles_labels()
    g.legend(1, h, l, c=j, ncol=2, handlelength=1.6, columnspacing=0.9)
h, l = axs[0, 0].get_legend_handles_labels()
g.legend(0, h, l, ncol=3)                                    # shared by the three top panels
g.save(HERE / "sxy-dirac.png")
