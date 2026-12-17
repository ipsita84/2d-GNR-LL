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
from matplotlib.ticker import MultipleLocator
import figstyle as fs
import dirac_model as dm
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

HERE = os.path.dirname(os.path.abspath(__file__))
V0 = 3.26 / HBARC_EV_NM ** 2          # eV nm^2 -> 1/eV
NIMP = 5e-3                             # nm^-2
R_NM = [1.0, 2.0, 4.0]
KAPPA_NM = [0.1, 0.25, 0.5]
EPS = 6.9
B_T = np.linspace(13.5, 33.8, 241)
COLS, LSS = [fs.SKY, fs.NAVY, '#d9620b'], ['-', '-', '-']   # curves never overlap: all solid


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


def plot(out):
    # two equal panels; their width fits one-row legends at the axis-label font size
    fig, axs = plt.subplots(1, 2, figsize=(15.6, 4.4))      # equal panels, wide enough for one-row legends
    spec = (("gaussian", R_NM, r"$R=%g$ nm"), ("yukawa", KAPPA_NM, r"$\kappa=%g$ nm$^{-1}$"))
    for i, (ax, (kind, vals, fmt)) in enumerate(zip(axs, spec)):
        for v, c, l in zip(vals, COLS, LSS):
            ax.plot(B_T, 1e2 * out[(kind, v)], color=c, ls=l, lw=3.2, label=fmt % v)
        ax.set_xlim(B_T[-1], B_T[0])          # B decreases to the right, as on the top axes of the GNR figures
        ax.margins(y=0.04)
        ax.set_xticks([30, 25, 20, 15])
        ax.yaxis.set_major_locator(MultipleLocator(0.5))   # few rotated tick labels, no collisions
        ax.tick_params(axis='y', labelrotation=90)
        for t in ax.get_yticklabels():
            t.set_va('center')
        fs.labels(ax, r'$\boldsymbol{B}$ (Tesla)', r'$\boldsymbol{10^2\,\sigma_{xx}^{ql}/e^2}$')
        if i:
            ax.set_ylabel('')
        fs.legend(ax, ncol=3, size=fs.FS_LABEL)   # legend labels as large as the axis labels
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(HERE, "sxx-dirac.png"), bbox_inches='tight', dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    plot(compute())
