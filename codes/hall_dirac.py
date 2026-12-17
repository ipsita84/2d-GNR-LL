"""Total Hall conductivity of the Dirac cone with the SCBA linewidths of dirac_model.py, as a function of mu near the zero mode.
Units: hbar = c = 1, e retained through b = e B (eV^2), conductivities in units of e^2.

Leading-order (LLL-only) results, with Gamma_0 = sqrt(theta_0), Gamma_1 = theta_1/Gamma_0, r = Gamma_1/Gamma_0, alpha = d ln Gamma_0 / d ln B:
  sigma^I  = (e^2/4 pi^2) * mu (Gamma_0 + Gamma_1)/(mu^2 + Gamma_0^2)
  sigma^II = (e^2/2 pi^2) * [ arctan(mu/Gamma_0) - alpha mu Gamma_0/(mu^2 + Gamma_0^2) ]        (Streda, zero mode only)
  sigma    = (e^2/2 pi^2) * { arctan(mu/Gamma_0) + [ (1 + r)/2 - alpha ] mu Gamma_0/(mu^2 + Gamma_0^2) } .
The analytic forms are compared with a numerical evaluation in the exact LL eigenbasis (truncated oscillator basis), with
Gamma_0, Gamma_1 for the levels n = 0, 1 and Gamma_1 for all levels n >= 2, and with sigma^II = e d(rho_el)/dB at fixed mu
using the broadened density of all levels measured from neutrality.
Run:  python hall_dirac.py > hall_dirac.txt
"""
import math
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dirac_model as dm
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

NO = 120
V0 = 3.26 / HBARC_EV_NM ** 2
NIMP = 5e-3


def params():
    p = dm.DiracParams()
    return p


def thetas(kind, par, b):
    p = dm.DiracParams()
    p.nimp = NIMP * HBARC_EV_NM ** 2
    p.V0sq = V0 ** 2 * 1.0   # V0^2 in eV^-2 ; theta formulas use nimp*V0sq*b/(2 pi)
    if kind == "yukawa":
        pass
    return dm.thetas(kind, p, b, par)


def widths(kind, par, b):
    t0, t1 = thetas(kind, par, b)
    g0 = math.sqrt(t0)
    return g0, t1 / g0


def alpha_of(kind, par, b, h=1e-4):
    g = lambda x: math.log(widths(kind, par, x)[0])
    return (g(b * (1 + h)) - g(b * (1 - h))) / (2 * h)


def analytic(kind, par, b, mu):
    g0, g1 = widths(kind, par, b)
    al = alpha_of(kind, par, b)
    r = g1 / g0
    f = mu * g0 / (mu ** 2 + g0 ** 2)
    sI = mu * (g0 + g1) / (mu ** 2 + g0 ** 2) / (4 * np.pi ** 2)
    sII = (np.arctan(mu / g0) - al * f) / (2 * np.pi ** 2)
    return sI, sII, sI + sII, al, r


def analytic_ql(kind, par, b, mu):
    """Quantum-limit sigma^I of the levels (1,+-) evaluated exactly in omega_B (Lorentzian widths Gamma_0, Gamma_1), plus the zero-mode sigma^II;
    returns (sigma^I, sigma^II, total) in units of e^2.  The closed forms of analytic() are the leading terms in mu/omega_B and Gamma/omega_B."""
    import dirac_model as dmm
    g0, g1 = widths(kind, par, b)
    al = alpha_of(kind, par, b)
    w = dmm.DiracParams().vF * math.sqrt(2 * b)
    A0 = 2 * g0 / (mu ** 2 + g0 ** 2); B0 = 2 * mu / (mu ** 2 + g0 ** 2)
    sI = 0.0
    for s in (1, -1):
        D = mu - s * w
        A1 = 2 * g1 / (D ** 2 + g1 ** 2); B1 = 2 * D / (D ** 2 + g1 ** 2)
        sI += -(w ** 2 / (32 * np.pi ** 2)) * (B1 * A0 - A1 * B0)
    sII = (np.arctan(mu / g0) - al * mu * g0 / (mu ** 2 + g0 ** 2)) / (2 * np.pi ** 2)
    return sI, sII, sI + sII


def exact(kind, par, b, mu):
    vF = 1.0                               # v_F = 1 in the basis; the conductivity does not depend on v_F
    a = np.diag(np.sqrt(np.arange(1, NO)), 1)
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); I = np.eye(NO)
    keep = np.ones(2 * NO, bool); keep[2 * (NO - 1)] = False
    f = lambda M: M[np.ix_(keep, keep)]

    def levels(bb):
        px = (a + a.T) * math.sqrt(bb / 2); py = 1j * (a - a.T) * math.sqrt(bb / 2)
        H = np.kron(px, sx) + np.kron(py, sy)
        E, U = np.linalg.eigh(f(H))
        w = math.sqrt(2 * bb)
        n = np.rint((E / w) ** 2).astype(int)
        return E, U, n, f(np.kron(I, sx)), f(np.kron(I, sy)), w
    E, U, n, vx, vy, w = levels(b)
    ok = np.abs(E) < 0.8 * w * math.sqrt(NO)
    # velocities in the problem are v_F sigma; the widths are in eV and v_F-independent, the energies scale with v_F: use v_F = 1 and
    # rescale the widths into the same units through the ratio of the Landau scale to the physical one
    return E, U, n, vx, vy, w, ok


def sigma_exact(kind, par, b, mu):
    """sigma^I + sigma^II in units of e^2 from the exact eigenbasis. Energies in units where v_F = 1, hence the physical widths are
    multiplied by 1/v_F-scale: all energies E_phys = vF*E; here mu and the widths are given in physical eV and E is rescaled by vF."""
    p = dm.DiracParams(); vF = p.vF
    def at(bb):
        E, U, n, vx, vy, w, ok = exact(kind, par, bb, mu)
        g0, g1 = widths(kind, par, bb)
        Ep = vF * E
        G = np.where(n == 0, g0, g1)
        return Ep, U, n, vx, vy, G, ok
    Ep, U, n, vx, vy, G, ok = at(b)
    Vx = U.conj().T @ vx @ U * vF; Vy = U.conj().T @ vy @ U * vF
    gr = 1 / (mu - Ep + 1j * G); ga = np.conj(gr)
    tr = np.einsum('ab,b,ba,a->', Vy, gr, Vx, ga - gr)
    sI = b / (2 * np.pi) / (2 * np.pi) * tr.real

    def rho(bb):
        Ep2, _, _, _, _, G2, _ = at(bb)
        nu = .5 + np.arctan((mu - Ep2) / G2) / np.pi
        nu0 = (Ep2 < -1e-12).astype(float) + 0.5 * (np.abs(Ep2) <= 1e-12)
        return bb / (2 * np.pi) * (nu - nu0).sum()
    h = 1e-5 * b
    sII = (rho(b + h) - rho(b - h)) / (2 * h)
    return sI, sII


if __name__ == "__main__":
    cases = [("pointlike", None), ("gaussian", 2.0 / HBARC_EV_NM), ("yukawa", 0.25 * HBARC_EV_NM)]
    for B_T in (13.5, 25.0, 33.8):
        b = B_T * EB_PER_TESLA
        for kind, par in cases:
            g0, g1 = widths(kind, par, b)
            print(f"B = {B_T} T  {kind:9s} Gamma_0 = {g0*1e3:.3f} meV  Gamma_1/Gamma_0 = {g1/g0:.3f}  alpha = {alpha_of(kind, par, b):.3f}")
            for x in (0.1, 0.5, 1.0, 2.0, 5.0):
                mu = x * g0
                sI, sII, tot, al, r = analytic(kind, par, b, mu)
                eI, eII = sigma_exact(kind, par, b, mu)
                print(f"    mu/Gamma_0 = {x:4.1f}   4pi*sigma: analytic I {4*np.pi*sI:7.4f} II {4*np.pi*sII:7.4f} total {4*np.pi*tot:7.4f}"
                      f"   exact I {4*np.pi*eI:7.4f} II {4*np.pi*eII:7.4f} total {4*np.pi*(eI+eII):7.4f}")
