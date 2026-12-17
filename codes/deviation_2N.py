"""Origin of the deviation of the GNR total Hall conductivity from e^2/(2 pi) at rho = 2N (quantum-limit truncation of the text).
For the degenerate LLL pair i = 1, 2 at mu = E_g, sigma^II = sum_i [1/(4 pi) - b E_i'/(2 pi^2 Gamma_i)] (units e^2, b = e B), and the leading term of
sigma^I is sum_i b E_i'/(2 pi^2 Gamma_i) with E_i' = dE_i/db from the Hellmann-Feynman sum.  The total minus 1/(2 pi) is therefore
sigma^I - sigma^I_lead, the finite-width correction of the denominators 1/(s E_n - E_g) -> (s E_n - E_g)/{(s E_n - E_g)^2 + Gamma_n^2}.
The script (i) confirms that sigma^I_lead equals the sum of the Hellmann-Feynman terms, evaluated independently from dE_n/db, and (ii) prints the deviation (in per cent of 1/(2 pi)) together with Gamma_n/|Delta_n| of the shell levels.
Run: python deviation_2N.py > deviation_2N.txt"""
import math, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import total_hall as th
import compute_gnr as c
from gnr_model import GNR, lll_widths, width

def pieces(m, dis, N):
    b = m.k0 ** 2 / (2.0 * N)
    lll = m.lll(b); assert lll == [N - 1, N]
    gam = lll_widths(m, dis, lll, b)
    mu = m.E(lll[0], b)
    pref = b ** 2 / m.mstar ** 2
    lead = 0.0; sI = 0.0; ratios = []
    for n0, g0 in zip(lll, gam):
        for n in (n0 - 1, n0 + 1):
            if n < 0:
                continue
            for s in (1, -1):
                if s == 1 and n in lll:
                    continue
                gn = width(m, dis, n, s, lll, gam, b)
                dn = mu - s * m.E(n, b)
                an, a0 = m.a(n, b), m.a(n0, b)
                Q = (m.Delta ** 2 - an * a0) / (m.E(n, b) * m.E(n0, b))
                w = max(n0, n) * (1.0 - s * Q)
                sg = np.sign(n - n0)
                sI += -pref / (32 * np.pi ** 2) * sg * w * (2 * dn / (dn ** 2 + gn ** 2)) * (2.0 / g0)
                lead += -pref / (32 * np.pi ** 2) * sg * w * (2.0 / dn) * (2.0 / g0)
                ratios.append(gn / abs(dn))
    hf = sum(b * th.dE_db(m, n, b) / (2 * np.pi ** 2 * g) for n, g in zip(lll, gam))
    return sI, lead, hf, max(ratios)

print("model, Delta(meV), N:  total*2pi-1 (per cent) | (sI-sI_lead)*2pi (per cent) | sI_lead/HF-sum-1 | max Gamma_n/|D_n|")
for name, dis in th.disorders().items():
    for De in (0.005, 0.015, 0.034):
        m = GNR(c.MSTAR, c.K0, De)
        for N in (10, 15):
            sI, lead, hf, rmax = pieces(m, dis, N)
            tot = th.total(m, dis, 2.0 * N)[2]
            print(f"{name:9s} {1000*De:4.0f} {N:3d}   {100*(tot*2*np.pi-1):8.3f} | {100*(sI-lead)*2*np.pi:8.3f} | {lead/hf-1:9.1e} | {rmax:.3f}")
