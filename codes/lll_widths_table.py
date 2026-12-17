"""LLL linewidth Gamma (meV) at rho = 25 for the three representative disorders of total_hall.py and the three gaps Delta of Table I.
Run: python lll_widths_table.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import total_hall as th
import compute_gnr as c
from gnr_model import GNR, lll_widths
print("LLL linewidth Gamma (meV) at rho = 25")
for name, dis in th.disorders().items():
    out = []
    for De in (0.005, 0.015, 0.034):
        m = GNR(c.MSTAR, c.K0, De)
        b = m.k0 ** 2 / 25.0
        lll = m.lll(b)
        out.append(1000 * lll_widths(m, dis, lll, b)[0])
    print(f"{name:10s} Delta = 5, 15, 34 meV: " + ", ".join(f"{g:.1f}" for g in out))
