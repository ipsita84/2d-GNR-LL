"""Total Hall conductivity of the GNR at the centre of the LLL: sigma_yx = sigma^I + sigma^II, in units of e^2.

sigma^I   : shell-truncated Kubo-Bastin value of gnr_model.sigma (the curves of sxy-*.png).
sigma^II  : Streda formula with the broadened LLL(s) at mu = E_g,
            sigma^II = sum_i [ 1/(4 pi) - b E_i'(b) / (2 pi^2 Gamma_i) ],  b = e B,  E_i' = dE_i/db,
            where the sum runs over the LLL level(s) i (one level, or two at rho = 2N).
The total tends to 1/(4 pi) (one LLL) or 1/(2 pi) (degenerate pair) up to corrections of order Gamma/Delta_pm.
Run:  python total_hall.py     (writes total_hall_<model>.csv and total_hall.txt)
"""
import csv
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnr_model import GNR, Gaussian, sigma, lll_widths, HBARC_EV_NM
import compute_gnr as c

HERE = Path(__file__).resolve().parent


def dE_db(m, n, b):
    return m.a(n, b) * (n + 0.5) / (m.mstar * m.E(n, b))


def total(m, dis, rho):
    b = m.k0 ** 2 / rho
    lll = m.lll(b)
    gam = lll_widths(m, dis, lll, b)
    sI = sigma(m, dis, b)[1]
    sII = sum(1.0 / (4 * np.pi) - b * dE_db(m, n, b) / (2 * np.pi ** 2 * g) for n, g in zip(lll, gam))
    return sI, sII, sI + sII, len(lll)


def disorders():
    """Representative member of each family of compute_gnr.py: pointlike n_imp = 5e-3 nm^-2, Gaussian R = 2 nm, Yukawa kappa = 0.25 nm^-1."""
    from gnr_model import Pointlike, Gaussian, Yukawa
    return {"pointlike": Pointlike(5e-3 * c.NM2, c.V0),
            "gaussian": Gaussian(c.NIMP_LR * c.NM2, c.V0, 2.0 / HBARC_EV_NM),
            "yukawa": Yukawa(c.NIMP_LR * c.NM2, 0.25 * HBARC_EV_NM, c.EPS_R)}


def main():
    out = []
    for name, dis in disorders().items():
        rows = []
        for De in c.DELTAS:
            m = GNR(c.MSTAR, c.K0, De)
            grid = [x for x in np.linspace(20.0, 30.0, 1001) if abs(x / 2 - round(x / 2)) > 1e-3]
            for rho in grid + [2.0 * N for N in range(10, 16)]:
                sI, sII, tot, nl = total(m, dis, rho)
                rows.append((De, rho, sI, sII, tot, nl))
        with open(HERE / f"total_hall_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Delta_eV", "rho", "sigmaI_over_e2", "sigmaII_over_e2", "total_over_e2", "n_LLL"])
            w.writerows(rows)
        for De in c.DELTAS:
            r = np.array([x for x in rows if x[0] == De])
            one, two = r[r[:, 5] == 1], r[r[:, 5] == 2]
            out.append(f"{name}, Delta={De*1000:g} meV: single LLL, total*4pi: median {np.median(one[:,4])*4*np.pi:.3f}, "
                       f"range [{(one[:,4]*4*np.pi).min():.3f}, {(one[:,4]*4*np.pi).max():.3f}]; "
                       f"degenerate pair (rho=2N), total*2pi: " + ", ".join(f"{t*2*np.pi:.3f}" for t in two[:, 4]))
    (HERE / "total_hall.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
