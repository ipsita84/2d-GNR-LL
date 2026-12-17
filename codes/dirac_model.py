"""Massless 2D Dirac cone in the ultraquantum limit (mu = 0): SCBA linewidths and sigma_xx.
Units: hbar = c = k_B = 1, e retained explicitly; field through b = e*B (eV^2); sigma returned as sigma/e^2.
The zero mode is treated self-consistently, the levels (1, s) non-self-consistently:
Gamma_0 = sqrt(theta_0), Gamma_1 = theta_1/Gamma_0, theta_0 = K_00, theta_1 = K_01/2."""
import math
import numpy as np
from scipy.special import exp1

ALPHA = 1.0 / 137.035999
HBARC = 197.3269804  # eV nm


class DiracParams:
    """Defaults follow Ref. [dirac-qtm]: v = 0.65 eV nm, n_i = 0.1 nm^-2, eps = 6.9, gamma = 0.1."""
    def __init__(self, v_eVnm=0.65, nimp_nm2=0.1, gamma=0.1, eps_r=6.9):
        self.vF = v_eVnm / HBARC                         # dimensionless (c = 1)
        self.nimp = nimp_nm2 * HBARC ** 2                # eV^2
        self.V0sq = gamma * 8 * np.pi * self.vF ** 2 / self.nimp   # fixes gamma = n V0^2/(8 pi v^2)
        self.Vt0 = 2 * np.pi * ALPHA / eps_r


def thetas(kind, p, b, par=None):
    """kind: 'pointlike', 'gaussian' (par = R in eV^-1), 'yukawa' (par = kappa in eV)."""
    if kind == "pointlike":
        g2 = p.nimp * p.V0sq * b / (2 * np.pi)
        return g2, g2 / 2
    if kind == "gaussian":
        S = 1 + 2 * par ** 2 * b
        g2 = p.nimp * p.V0sq * b / (2 * np.pi)
        return g2 / S, g2 / (2 * S ** 2)
    if kind == "yukawa":
        z = par ** 2 / (2 * b)
        c = p.nimp * p.Vt0 ** 2 / (4 * np.pi)
        x = z * math.exp(z) * exp1(z)
        return c * math.exp(z) * exp1(z), c * (1 - x) / 2
    raise ValueError(kind)


def sigma_xx_spectral(th0, th1, p, b):
    """e^2/(2 pi V) sum_s sum_kx |<0|v_x|1,s>|^2 A_0 A_{1,s} at mu = 0, divided by e^2."""
    G0 = math.sqrt(th0); G1 = th1 / G0
    w2 = 2 * p.vF ** 2 * b
    A0, A1 = 2 / G0, 2 * G1 / (w2 + G1 ** 2)
    return 1 / (2 * np.pi) * (b / (2 * np.pi)) * (p.vF ** 2 / 2) * 2 * A0 * A1


def sigma_xx_closed(kind, p, b, par=None):
    """Closed forms: (1/4 pi^2) x {(1+gamma/2)^-1, S^-1 (1+gamma/2S^3)^-1,
    (1-x)/(g e^K + gamma_y (1-x)^2/4)}."""
    gam = p.nimp * p.V0sq / (8 * np.pi * p.vF ** 2)
    if kind == "pointlike":
        return 1 / (4 * np.pi ** 2) / (1 + gam / 2)
    if kind == "gaussian":
        S = 1 + 2 * par ** 2 * b
        return 1 / (4 * np.pi ** 2) / S / (1 + gam / (2 * S ** 3))
    if kind == "yukawa":
        K = par ** 2 / (2 * b); gE = exp1(K); x = K * gE * math.exp(K)
        gy = p.nimp * p.Vt0 ** 2 / (8 * np.pi * p.vF ** 2 * b)
        return 1 / (4 * np.pi ** 2) * (1 - x) / (gE * math.exp(K) + gy * (1 - x) ** 2 / 4)
    raise ValueError(kind)
