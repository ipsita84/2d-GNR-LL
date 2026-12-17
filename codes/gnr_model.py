"""Gapped nodal ring (GNR) in the ultraquantum limit: Landau levels, SCBA linewidths,
and the Kubo-Bastin (Fermi-surface) conductivities sigma_xx and sigma_yx = -sigma_xy.

Units: hbar = c = k_B = 1, with the elementary charge e retained explicitly.
The field enters only through b = e*B (eV^2); 1 Tesla corresponds to b = 59.16 eV^2.
Conductivities are returned as sigma/e^2 (dimensionless in two dimensions).
"""
import math
import numpy as np
from scipy.special import eval_jacobi, eval_genlaguerre, roots_laguerre, exp1, gammaln

EB_PER_TESLA = 59.1571405          # eV^2 per Tesla  (e/hbar * (hbar c)^2)
HBARC_EV_NM = 197.3269804          # eV nm
ALPHA = 1.0 / 137.035999           # fine-structure constant; e^2 = alpha in Gaussian natural units


# ----------------------------------------------------------------------------- parameters
class GNR:
    def __init__(self, mstar, k0, Delta):
        self.mstar, self.k0, self.Delta = mstar, k0, Delta
        self.er = k0 ** 2 / (2.0 * mstar)

    def ec(self, b):                 # cyclotron energy e B / m*
        return b / self.mstar

    def rho(self, b):                # rho = 2 eps_r / eps_c = k0^2 / (e B)
        return self.k0 ** 2 / b

    def a(self, n, b):               # a_n = eps_n - eps_r
        return self.ec(b) * (n + 0.5) - self.er

    def E(self, n, b):
        return math.hypot(self.a(n, b), self.Delta)

    def lll(self, b, tol=1e-10):
        """Indices of the lowest Landau level(s); two indices when rho = 2N."""
        r = self.er / self.ec(b)                       # = rho/2
        x = r - 0.5
        f = math.floor(x)
        ng = f if abs(x - f - 0.5) < tol else int(math.floor(x + 0.5))
        ng = max(ng, 0)
        if abs(r - round(r)) < tol and round(r) >= 1:
            return [int(round(r)) - 1, int(round(r))]
        return [ng]

    def F(self, n, s, m, sp, b):
        """Pseudospin overlap |<chi_{n,s}|chi_{m,s'}>|^2."""
        an, am = self.a(n, b), self.a(m, b)
        return 0.5 * (1.0 + s * sp * (self.Delta ** 2 + an * am) / (self.E(n, b) * self.E(m, b)))

    def vx2(self, n, s, m, b):
        """|<n,s|v_x|m,+>|^2 per guiding centre, for |n-m| = 1."""
        an, am = self.a(n, b), self.a(m, b)
        Q = (self.Delta ** 2 - an * am) / (self.E(n, b) * self.E(m, b))
        return self.ec(b) * max(n, m) / (4.0 * self.mstar) * (1.0 - s * Q)


# ----------------------------------------------------------------------------- disorder kernels
_GL_X, _GL_W = roots_laguerre(90)   # exact for polynomials up to degree 179
_GL_X2, _GL_W2 = roots_laguerre(160)


class Pointlike:
    """V = V0 delta(r);  K_{nn'} = n_imp V0^2 / (2 pi l_B^2)."""
    def __init__(self, nimp, V0):
        self.nV2 = nimp * V0 ** 2

    def K(self, n, m, b):
        return self.nV2 * b / (2.0 * np.pi)


class Gaussian:
    """V = V0/(2 pi R^2) exp(-r^2/2R^2);  closed form with Jacobi polynomials."""
    def __init__(self, nimp, V0, R):
        self.nV2, self.R = nimp * V0 ** 2, R

    def K(self, n, m, b):
        lo, hi = min(n, m), max(n, m)
        S = 2.0 * self.R ** 2 * b + 1.0
        c0, c2 = S, S - 2.0
        y = (c0 * c2 + 2.0) / (c0 * c2)
        return self.nV2 * b / (2 * np.pi) * c2 ** lo / c0 ** (1 + hi) * eval_jacobi(lo, hi - lo, 0, y)


class Yukawa:
    """V = (e^2/eps) exp(-kappa r)/r, u(q) = Vt0/sqrt(q^2+kappa^2), Vt0 = 2 pi e^2/eps (e^2 = alpha).
    K_{nn'} = n_imp Vt0^2/(4 pi) n<!/n>! int_0^inf u^k e^-u [L_{n<}^{(k)}(u)]^2/(u+zeta) du,
    zeta = kappa^2/(2 e B).  The pole is removed exactly: p(u)/(u+z) = q(u) + p(-z)/(u+z),
    with int e^-u/(u+z) = e^z E1(z), and q integrated exactly by Gauss-Laguerre."""
    def __init__(self, nimp, kappa, eps_r):
        self.Vt0 = 2.0 * np.pi * ALPHA / eps_r
        self.nV2, self.kappa = nimp * self.Vt0 ** 2, kappa

    def K(self, n, m, b):
        lo, hi = min(n, m), max(n, m)
        k = hi - lo
        z = self.kappa ** 2 / (2.0 * b)
        p = lambda u: u ** k * eval_genlaguerre(lo, k, u) ** 2
        if z >= 0.5:                                 # pole far from the nodes: direct quadrature
            integral = np.dot(_GL_W2, p(_GL_X2) / (_GL_X2 + z))
        else:                                        # pole near u = 0: remove it exactly
            pz = p(-z)
            qx = (p(_GL_X) - pz) / (_GL_X + z)
            integral = np.dot(_GL_W, qx) + pz * math.exp(z) * exp1(z)
        ratio = math.exp(gammaln(lo + 1) - gammaln(hi + 1))
        return self.nV2 / (4.0 * np.pi) * ratio * integral


# ----------------------------------------------------------------------------- SCBA linewidths
def lll_widths(model, dis, lll, b):
    """Self-consistent linewidths of the LLL set (Gamma^2 = sum K F Gamma_n/Gamma_n')."""
    if len(lll) == 1:
        n = lll[0]
        return [math.sqrt(dis.K(n, n, b))]
    n1, n2 = lll
    g11, g22 = dis.K(n1, n1, b), dis.K(n2, n2, b)
    h = dis.K(n1, n2, b) * model.F(n1, 1, n2, 1, b)
    r = math.sqrt(g11 / g22)                       # Gamma_1/Gamma_2 = sqrt(K11/K22)
    G2 = math.sqrt(g22 + h / r)
    return [r * G2, G2]


def width(model, dis, n, s, lll, gam, b):
    """Non-self-consistent linewidth of level (n,s): scattering into the LLL set."""
    return sum(dis.K(n, nj, b) * model.F(n, s, nj, 1, b) / gj for nj, gj in zip(lll, gam))


# ----------------------------------------------------------------------------- conductivities
def sigma(model, dis, b, truncation="shell"):
    """Return (sigma_xx, sigma_yx) / e^2 at mu = E_g, T = 0.

    truncation = "shell":   every level (n0 +/- 1, s = +/-) connected to an LLL by the
                            velocity selection rule is retained, each unordered pair once.
    truncation = "nearest": only the connected level(s) of smallest detuning, as in the
                            case analysis of the selection-rule section.
    """
    lll = model.lll(b)
    gam = lll_widths(model, dis, lll, b)
    mu = model.E(lll[0], b)
    pairs = []                                       # (n0, Gamma_n0, n, s, Gamma_n)
    done = set()
    for n0, g0 in zip(lll, gam):
        for n in (n0 - 1, n0 + 1):
            if n < 0:
                continue
            for s in (1, -1):
                key = frozenset([(n0, 1), (n, s)])
                if key in done:
                    continue
                done.add(key)
                if s == 1 and n in lll:
                    gn = gam[lll.index(n)]
                else:
                    gn = width(model, dis, n, s, lll, gam, b)
                pairs.append((n0, g0, n, s, gn))
    if truncation == "nearest":
        det = [abs(mu - s * model.E(n, b)) for (_, _, n, s, _) in pairs]
        dmin = min(det)
        pairs = [p for p, d in zip(pairs, det) if d <= dmin * (1 + 1e-9) + 1e-15]
    pref = b ** 2 / (model.mstar ** 2)
    sxx = syx = 0.0
    for n0, g0, n, s, gn in pairs:
        A0 = 2.0 / g0                                # D_{n0} = 0 at mu = E_g
        dn = mu - s * model.E(n, b)
        An = 2.0 * gn / (dn ** 2 + gn ** 2)
        Bn = 2.0 * dn / (dn ** 2 + gn ** 2)
        if n in lll and s == 1:                      # LLL-LLL pair: B_{n0} = B_n = 0
            Bn = 0.0
        an, a0 = model.a(n, b), model.a(n0, b)
        Q = (model.Delta ** 2 - an * a0) / (model.E(n, b) * model.E(n0, b))
        w = max(n0, n) * (1.0 - s * Q)
        sxx += pref / (16 * np.pi ** 2) * w * A0 * An
        syx += -pref / (32 * np.pi ** 2) * np.sign(n - n0) * w * Bn * A0
    return sxx, syx
