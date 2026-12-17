"""Dirac cone in the ultraquantum limit (mu = 0): sigma_xx/e^2 versus B for Gaussian and Yukawa impurities.

Corrected truncated SCBA: Gamma_0 = sqrt(theta_0), Gamma_1 = theta_1/Gamma_0 (dirac_model.py).
Impurity parameters are those of the GNR figures (compute_gnr.py): V0 = 3.26 eV nm^2, n_imp = 5e-3 nm^-2,
R = 1, 2, 4 nm (Gaussian), kappa = 0.1, 0.25, 0.5 nm^-1 and eps = 6.9 (Yukawa); v_F = 0.65 eV nm.
For pointlike impurities sigma_xx is field-independent and is not plotted.
The spectral sum is checked against the closed forms of the appendix.
Outputs (next to this script): sigma_dirac.csv, sxx-dirac.png.  Run: python3 plot_dirac.py
"""
import os, csv
import numpy as np
import matplotlib.pyplot as plt
import figstyle as fs
import condstyle as cs
import dirac_model as dm
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

HERE = os.path.dirname(os.path.abspath(__file__))
V0 = 3.26 / HBARC_EV_NM ** 2          # eV nm^2 -> 1/eV
NIMP = 5e-3                             # nm^-2
R_NM = [1.0, 2.0, 4.0]
KAPPA_NM = [0.1, 0.25, 0.5]
EPS = 6.9
B_T = np.linspace(13.5, 33.8, 241)


def params():
    p = dm.DiracParams(v_eVnm=0.65, nimp_nm2=NIMP, eps_r=EPS)
    p.V0sq = V0 ** 2
    return p


def compute():
    p, rows, out = params(), [], {}
    for kind, vals in (("gaussian", R_NM), ("yukawa", KAPPA_NM)):
        for v in vals:
            par = v / HBARC_EV_NM if kind == "gaussian" else v * HBARC_EV_NM
            s = []
            for BT in B_T:
                b = BT * EB_PER_TESLA
                s1 = dm.sigma_xx_spectral(*dm.thetas(kind, p, b, par), p, b)
                assert abs(s1 / dm.sigma_xx_closed(kind, p, b, par) - 1) < 1e-10
                s.append(s1); rows.append((kind, v, BT, s1))
            out[(kind, v)] = np.array(s)
    with open(os.path.join(HERE, "sigma_dirac.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["potential", "param", "B_T", "sigma_xx_over_e2"]); w.writerows(rows)
    return out


def plot(out, legend_gap=None):
    """Two panels of the same size as every other conductivity panel (condstyle.Grid); no panel titles
    (the left panel is the Gaussian and the right one the Yukawa potential, as stated in the caption).
    Each legend (one row, centred below its panel) is as wide as its entries require.  The gap between the panels is chosen such that
    the two legends are separated by legend_gap inches (default: half the horizontal space of one legend entry, i.e. a sixth of a legend width).  Returns the width of the figure as a fraction of a three-column figure."""
    spec = (("gaussian", R_NM, r"$R=%g$ nm"), ("yukawa", KAPPA_NM, r"$\kappa=%g$ nm$^{-1}$"))

    def draw(wgap):
        g = cs.Grid(1, 2, top=0.15, below=cs.XLAB + 0.45, wgap=wgap)
        widths = []
        for i, (ax, (kind, vals, fmt)) in enumerate(zip(g.axs[0], spec)):
            for v, st in zip(vals, cs.STYLES):
                ax.plot(B_T, 1e2 * out[(kind, v)], label=fmt % v, **st)
            ax.set_xlim(B_T[-1], B_T[0])          # B decreases to the right, as on the top axes of the GNR figures
            ax.margins(y=0.04)
            ax.set_xticks([30, 25, 20, 15])
            cs.clean_yticks(ax, nbins=4)
            cs.rotate_y(ax)
            cs.bold_label(r'$B$ (Tesla)', ax.set_xlabel)
            if i == 0:
                cs.bold_label(r'$10^2\,\sigma_{xx}^{\rm ql}/e^2$', ax.set_ylabel)
            h, l = ax.get_legend_handles_labels()
            g.fig.canvas.draw()
            leg = g.fig.legend(h, l, ncol=3, handlelength=1.6, columnspacing=0.9, handletextpad=0.6, labelspacing=0.5,
                               frameon=False, fontsize=fs.FS_LABEL)       # trial legend only to measure the width
            g.fig.canvas.draw()
            widths.append(leg.get_window_extent().width / g.fig.dpi)
            leg.remove()
        return g, widths

    g, widths = draw(cs.PW + 2 * cs.WGAP)
    plt.close(g.fig)
    if legend_gap is None:
        legend_gap = sum(widths) / 2 / 6
    wgap = sum(widths) / 2 + legend_gap - cs.PW               # the centres of the two legends lie PW + wgap apart
    g, _ = draw(wgap)
    y = (g.row_bottom[0] - (cs.XLAB - 0.05)) / g.H
    xm = 0.5 * (g.center_x(0) + g.center_x(1))                # the facing edges of the legends are legend_gap apart, symmetric about xm
    for i, (ax, loc, sgn) in enumerate(zip(g.axs[0], ('upper right', 'upper left'), (-1, 1))):
        h, l = ax.get_legend_handles_labels()
        g.fig.legend(h, l, loc=loc, bbox_to_anchor=(xm + sgn * 0.5 * legend_gap / g.W, y), ncol=3, frameon=False, fontsize=fs.FS_LABEL,
                     handlelength=1.6, columnspacing=0.9, handletextpad=0.6, labelspacing=0.5, borderaxespad=0, borderpad=0)
    g.save(os.path.join(HERE, "sxx-dirac.png"))
    return g.W / (cs.LEFT + 3 * cs.PW + 2 * cs.WGAP + cs.RIGHT)


if __name__ == "__main__":
    print("figure width as a fraction of the three-column width: %.3f" % plot(compute()))
