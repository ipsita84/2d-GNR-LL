"""Compute sigma_xx/e^2 and sigma_yx/e^2 of the GNR versus rho for three impurity models.
Writes one CSV per disorder model into this folder: sigma_<model>.csv
Run:  python compute_gnr.py

Parameters (natural units hbar = c = k_B = 1, e retained) and their sources:
  k0 = 200 eV (0.10 1/Angstrom), m* = 2e4 eV (0.039 m_e)  -> eps_r = 1 eV      [SrAs3, Be2C/BeH2 ranges]
  Delta = 5, 15, 34 meV                                                         [MX and Kagome-honeycomb ranges]
  rho in [20, 50]  <->  e B = k0^2/rho = 800 ... 2000 eV^2 = 13.5 ... 33.8 Tesla
  V0 = 3.26 eV nm^2 (8.37e-5 1/eV), n_imp = 2e-3 ... 1e-2 nm^-2                  [Ref. dirac-qtm, Adam et al.]
  Gaussian range R = 1, 2, 4 nm                                                 [Minke et al., Ref. dirac-qtm]
  Yukawa: eps = 6.9, Vt0 = 2 pi alpha/eps; kappa = 0.1, 0.25, 0.5 nm^-1         [Ref. dirac-qtm; Adam et al.; Das Sarma et al.]
"""
import csv
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnr_model import GNR, Pointlike, Gaussian, Yukawa, sigma, EB_PER_TESLA, HBARC_EV_NM

HERE = Path(__file__).resolve().parent
MSTAR, K0 = 2.0e4, 200.0
DELTAS = [0.005, 0.015, 0.034]                       # eV
V0 = 3.26 / HBARC_EV_NM ** 2                         # eV nm^2 -> 1/eV
NM2 = HBARC_EV_NM ** 2                               # 1 nm^-2 in eV^2
NIMP_PT = [2e-3, 5e-3, 1e-2]                         # nm^-2
NIMP_LR = 5e-3                                       # nm^-2, long-ranged models
R_NM = [1.0, 2.0, 4.0]
KAPPA_NM = [0.1, 0.25, 0.5]
EPS_R = 6.9
TRUNCATION = "shell"

RHO = np.linspace(20.0, 50.0, 6001)
RHO = RHO[np.abs(RHO / 2 - np.round(RHO / 2)) > 1e-9]   # the measure-zero points rho = 2N are omitted


def models():
    return {
        "pointlike": [(f"{n:g}", Pointlike(n * NM2, V0)) for n in NIMP_PT],
        "gaussian": [(f"{R:g}", Gaussian(NIMP_LR * NM2, V0, R / HBARC_EV_NM)) for R in R_NM],
        "yukawa": [(f"{k:g}", Yukawa(NIMP_LR * NM2, k * HBARC_EV_NM, EPS_R)) for k in KAPPA_NM],
    }


def main():
    for name, dlist in models().items():
        rows = []
        for D in DELTAS:
            m = GNR(MSTAR, K0, D)
            for tag, dis in dlist:
                for r in RHO:
                    b = K0 ** 2 / r
                    sxx, syx = sigma(m, dis, b, TRUNCATION)
                    rows.append((D, tag, r, b, b / EB_PER_TESLA, sxx, syx))
        with open(HERE / f"sigma_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Delta_eV", "param", "rho", "eB_eV2", "B_T", "sigma_xx_over_e2", "sigma_yx_over_e2"])
            w.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
