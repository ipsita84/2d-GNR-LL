"""Parameter scan of the Dirac-cone Hall conductivity of the zero mode and test of the leading-order evaluation (Appendix of the manuscript).
(i)  Gamma_0, Gamma_1/Gamma_0 = r and alpha = d ln Gamma_0 / d ln B for pointlike, Gaussian (R = 1, 2, 4 nm) and Yukawa (kappa = 0.1, 0.25, 0.5 1/nm)
     impurities at B = 13.5, 25, 33.8 T; the proven identity alpha = r (pointlike, Gaussian) is checked, and for Yukawa it is tested numerically.
(ii) sigma^I of the closed form against the quantum-limit sum over the levels (1,+-) evaluated exactly in omega_B, and sigma^II of the closed form plus the tails
     of the levels n >= 1 against the exact-eigenbasis value of hall_dirac.py (units e^2/(4 pi)).
Run: python hall_dirac_scan.py > hall_dirac_scan.txt"""
import math, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hall_dirac as hd
import dirac_model as dm
from gnr_model import EB_PER_TESLA, HBARC_EV_NM

SCAN = [("pointlike", None, "")] + [("gaussian", R / HBARC_EV_NM, f"R = {R:g} nm") for R in (1, 2, 4)] \
     + [("yukawa", k * HBARC_EV_NM, f"kappa = {k:g} /nm") for k in (0.1, 0.25, 0.5)]
vF = dm.DiracParams().vF

if __name__ == "__main__":
    print("(i) widths and alpha")
    for BT in (13.5, 25.0, 33.8):
        b = BT * EB_PER_TESLA
        for kind, par, tag in SCAN:
            g0, g1 = hd.widths(kind, par, b)
            al = hd.alpha_of(kind, par, b)
            print(f"B = {BT:5.1f} T  {kind:9s} {tag:16s} Gamma_0 = {1e3*g0:6.2f} meV  r = {g1/g0:.4f}  alpha = {al:.4f}  |alpha - r| = {abs(al-g1/g0):.1e}")
    print("\n(ii) B = 25 T, units e^2/(4 pi): closed sigma^I | ql sigma^I (levels (1,+-) exact in omega_B) ; closed sigma^II + tails | exact eigenbasis sigma^II")
    b = 25.0 * EB_PER_TESLA
    w = vF * math.sqrt(2 * b)
    for kind, par, tag in SCAN:
        g0, g1 = hd.widths(kind, par, b)
        print(f"{kind} {tag}: Gamma_0 = {1e3*g0:.2f} meV, omega_B = {1e3*w:.1f} meV")
        for x in (0.5, 1.0, 2.0, 5.0):
            mu = x * g0
            sIa, sIIa, _, al, r = hd.analytic(kind, par, b, mu)
            A0 = 2 * g0 / (mu ** 2 + g0 ** 2); B0 = 2 * mu / (mu ** 2 + g0 ** 2)
            sIql = 0.0
            for s in (1, -1):
                D = mu - s * w; A1 = 2 * g1 / (D ** 2 + g1 ** 2); B1 = 2 * D / (D ** 2 + g1 ** 2)
                sIql += -(w ** 2 / (32 * np.pi ** 2)) * (B1 * A0 - A1 * B0)
            def tail(bb):
                gg0, gg1 = hd.widths(kind, par, bb); ww = vF * math.sqrt(2 * bb)
                t = sum((np.arctan((mu - ww * math.sqrt(n)) / gg1) + np.arctan((mu + ww * math.sqrt(n)) / gg1)) / np.pi for n in range(1, hd.NO - 1))
                return bb / (2 * np.pi) * t
            h = 1e-5 * b
            tl = (tail(b + h) - tail(b - h)) / (2 * h)
            eI, eII = hd.sigma_exact(kind, par, b, mu)
            f = 4 * np.pi
            print(f"   mu/Gamma_0 = {x:3.1f}:  I {f*sIa:.4f} | {f*sIql:.4f} | exact {f*eI:.4f}      II {f*(sIIa+tl):.4f} | exact {f*eII:.4f}   (tails {f*tl:.4f})")
