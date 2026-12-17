"""Verification checks for the Kubo-Bastin Hall sign, the Streda cancellation, and the rho = 2N behaviour.
Corrections relative to the version received: (i) the matrix element squared carried e^2 twice (once in E2 and once inside eB = e B), which made
the Kubo-Bastin value too small by alpha; (ii) the rho = 2N check evaluated a hard-coded sum, and it now compares the Kubo-Bastin sum over both LLL levels
with the sum of the two level-by-level Streda terms.
The linewidths of these checks (about 1e-7 eV) are tiny compared with the level spacings, so they test only the leading 1/Gamma terms."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import eval_genlaguerre, eval_jacobi

ALPHA = 1.0 / 137.035999084
E2 = ALPHA
HBAR_C = 197.33  # eV * nm
EB_PER_TESLA = 59.16  # eV^2 per Tesla


@dataclass(frozen=True)
class ModelParams:
    m_star: float = 2.0e4  # eV
    k0: float = 200.0  # eV
    delta: float = 0.034  # eV
    n_imp: float = 5.0e-3 / (HBAR_C**2)  # eV^2
    V0: float = 3.26 / (HBAR_C**2)  # eV^-1
    R: float = 2.0 / HBAR_C  # eV^-1
    kappa: float = 0.25 * HBAR_C  # eV
    eps_r: float = 6.9

    @property
    def er(self) -> float:
        return (self.k0**2) / (2.0 * self.m_star)

    def ec(self, eB: float) -> float:
        return eB / self.m_star

    def rho(self, eB: float) -> float:
        return 2.0 * self.er / self.ec(eB)


def energy_ns(n: int, s: int, eB: float, p: ModelParams) -> float:
    """E_{n, s} = s * sqrt((eps_c * (n + 1/2) - eps_r)^2 + Delta^2)."""
    a_n = p.ec(eB) * (n + 0.5) - p.er
    return s * np.sqrt(a_n**2 + p.delta**2)


def lll_index(eB: float, p: ModelParams) -> int:
    """Lowest positive LL index n_g = nint((rho - 1) / 2), half-integers rounded down."""
    val = 0.5 * (p.rho(eB) - 1.0)
    return int(np.floor(val + 0.5))


def pseudospin_overlap(n: int, s: int, np_idx: int, sp: int, eB: float, p: ModelParams) -> float:
    """F(n, s; n', s') = 0.5 * (1 + s * s' * (Delta^2 + a_n * a_{n'}) / (E_n * E_{n'}))."""
    ec = p.ec(eB)
    a_n = ec * (n + 0.5) - p.er
    a_np = ec * (np_idx + 0.5) - p.er
    en = np.sqrt(a_n**2 + p.delta**2)
    enp = np.sqrt(a_np**2 + p.delta**2)
    return 0.5 * (1.0 + s * sp * (p.delta**2 + a_n * a_np) / (en * enp))


def q_matrix_factor(n: int, s: int, np_idx: int, sp: int, eB: float, p: ModelParams) -> float:
    """Q_{n, n'}^{s, s'} = 1 - s * s' * (Delta^2 - a_n * a_{n'}) / (E_n * E_{n'})."""
    ec = p.ec(eB)
    a_n = ec * (n + 0.5) - p.er
    a_np = ec * (np_idx + 0.5) - p.er
    en = np.sqrt(a_n**2 + p.delta**2)
    enp = np.sqrt(a_np**2 + p.delta**2)
    return 1.0 - s * sp * (p.delta**2 - a_n * a_np) / (en * enp)


def scattering_kernel(n: int, np_idx: int, disorder: str, eB: float, p: ModelParams) -> float:
    """SCBA kernel K_{n, n'} per unit area for 'pointlike', 'gaussian', or 'yukawa'."""
    ell_b2 = 1.0 / eB
    n_gt = max(n, np_idx)
    n_lt = min(n, np_idx)
    diff = n_gt - n_lt

    if disorder == "pointlike":
        return p.n_imp * (p.V0**2) / (2.0 * np.pi * ell_b2)

    if disorder == "gaussian":
        s_param = 2.0 * (p.R**2) / ell_b2 + 1.0
        c0 = s_param
        c2 = s_param - 2.0
        c1_sq = s_param * (s_param - 2.0) + 2.0
        jac = eval_jacobi(n_lt, diff, 0.0, c1_sq / (c0 * c2))
        return (p.n_imp * (p.V0**2) / (2.0 * np.pi * ell_b2)) * ((c2**n_lt) / (c0 ** (1.0 + n_gt))) * jac

    if disorder == "yukawa":
        v0_tilde = 2.0 * np.pi * ALPHA / p.eps_r
        zeta = 0.5 * (p.kappa**2) * ell_b2
        t = np.linspace(1e-7, 1.0 - 1e-7, 4000)
        dt = t[1] - t[0]
        u = t / (1.0 - t)
        jac_u = 1.0 / ((1.0 - t) ** 2)
        lag = eval_genlaguerre(n_lt, diff, u)
        integral = np.sum(np.exp(-u) * (u**diff) * (lag**2) / (u + zeta) * jac_u) * dt
        fact = np.prod(np.arange(n_lt + 1, n_gt + 1, dtype=float))
        return (p.n_imp * (v0_tilde**2) / (4.0 * np.pi)) * (integral / fact)

    raise ValueError(f"Unsupported disorder model: {disorder}")


def linewidths_nondeg_lll(n_g: int, eB: float, disorder: str, p: ModelParams) -> dict[tuple[int, int], float]:
    """Self-consistent LLL linewidth Gamma_{n_g, +} and non-self-consistent neighbour widths."""
    k_gg = scattering_kernel(n_g, n_g, disorder, eB, p)
    f_gg = pseudospin_overlap(n_g, +1, n_g, +1, eB, p)
    gamma_g = np.sqrt(max(k_gg * f_gg, 1e-30))

    widths = {(n_g, +1): gamma_g}
    for n_nb in (n_g - 1, n_g + 1):
        if n_nb < 0:
            continue
        k_nb_g = scattering_kernel(n_nb, n_g, disorder, eB, p)
        for s_nb in (+1, -1):
            f_nb_g = pseudospin_overlap(n_nb, s_nb, n_g, +1, eB, p)
            widths[(n_nb, s_nb)] = (k_nb_g * f_nb_g) / gamma_g
    return widths


def kernels_A_B(mu: float, e_ns: float, gamma_ns: float) -> tuple[float, float]:
    """
    Spectral & dispersive kernels with G^R = 1/(D + i*Gamma) = 0.5*(B - i*A)
    and G^A - G^R = +i*A, where D = mu - E_{n,s}.
    """
    d_val = mu - e_ns
    denom = d_val**2 + gamma_ns**2
    return (2.0 * gamma_ns / denom), (2.0 * d_val / denom)


def bastin_sigma_yx_I(n_g: int, eB: float, disorder: str, p: ModelParams) -> float:
    """
    Sign-fixed Kubo-Bastin Fermi-surface Hall conductivity sigma_{yx}^I (per unit area)
    at mu = E_{n_g, +} with v_y ordered before v_x:
      <n|v_y|m><m|v_x|n> = +i * sgn(m - n) * |<n|v_x|m>|^2
      Re[<n|v_y|m><m|v_x|n> G_m^R (G_n^A - G_n^R)] = -0.5 * sgn(m - n) * |<n|v_x|m>|^2 * B_m * A_n.
    """
    widths = linewidths_nondeg_lll(n_g, eB, disorder, p)
    mu = energy_ns(n_g, +1, eB, p)
    a_g, b_g = kernels_A_B(mu, mu, widths[(n_g, +1)])

    total = 0.0
    for n_nb in (n_g - 1, n_g + 1):
        if n_nb < 0:
            continue
        sgn_n = 1.0 if n_nb > n_g else -1.0
        n_max = max(n_g, n_nb)
        for s_nb in (+1, -1):
            e_nb = energy_ns(n_nb, s_nb, eB, p)
            a_nb, b_nb = kernels_A_B(mu, e_nb, widths[(n_nb, s_nb)])
            q_val = q_matrix_factor(n_nb, s_nb, n_g, +1, eB, p)
            mat_sq_over_area = ((eB**2) * n_max / (8.0 * np.pi * (p.m_star**2))) * q_val
            tilde_sigma_yx = (E2 / (4.0 * np.pi)) * mat_sq_over_area * (b_nb * a_g - a_nb * b_g)
            total += -sgn_n * tilde_sigma_yx
    return total


def streda_leading_sigma_yx_I(n_g: int, eB: float, disorder: str, p: ModelParams, deB: float = 1e-4) -> float:
    """Leading 1/Gamma_{n_g,+} term of sigma_{yx}^I at mu = E_g."""
    widths = linewidths_nondeg_lll(n_g, eB, disorder, p)
    gamma_g = widths[(n_g, +1)]
    dedb = (energy_ns(n_g, +1, eB + deB, p) - energy_ns(n_g, +1, eB - deB, p)) / (2.0 * deB)
    return (E2 / (2.0 * np.pi)) * (eB / (np.pi * gamma_g)) * dedb


def check_bastin_signs() -> None:
    p = ModelParams()
    rho_test = 25.4
    eB = (2.0 * p.er / rho_test) * p.m_star
    n_g = lll_index(eB, p)

    print(f"[Bastin Sign Check] rho={rho_test:.2f}, eB={eB:.4f} eV^2 ({eB/EB_PER_TESLA:.2f} T), n_g={n_g}")
    for disorder in ("pointlike", "gaussian", "yukawa"):
        kb_val = bastin_sigma_yx_I(n_g, eB, disorder, p)
        st_val = streda_leading_sigma_yx_I(n_g, eB, disorder, p)
        sign_ok = np.sign(kb_val) == np.sign(st_val)
        rel_err = abs(kb_val - st_val) / max(abs(st_val), 1e-30)
        print(
            f"  {disorder:10s}: KB={kb_val:+.6e} | Streda_1/G={st_val:+.6e} | "
            f"sign_match={sign_ok} | rel_diff={rel_err:.2e}"
        )


def check_two_level_at_even_rho(N_even: int = 12) -> None:
    """At rho = 2N: Q^{++}_{n1 n2} = 0, and the sum over both LLL levels of the Kubo-Bastin terms equals the sum of the level-by-level
    Streda terms, so that sigma_yx = 2 * e^2/(4 pi) = e^2/(2 pi) up to terms of order Gamma/Delta."""
    p = ModelParams()
    eB = (2.0 * p.er / (2.0 * N_even)) * p.m_star
    n1, n2 = N_even - 1, N_even
    q_pair = q_matrix_factor(n2, +1, n1, +1, eB, p)
    target = E2 / (2.0 * np.pi)
    print(f"\n[rho = 2*{N_even} Check] Q_{{n2,n1}}^{{++}} = {q_pair:.2e}, E_n1 - E_n2 = {energy_ns(n1, 1, eB, p) - energy_ns(n2, 1, eB, p):.2e} eV")
    for disorder in ("pointlike", "gaussian", "yukawa"):
        kb = sum(bastin_sigma_yx_I(n, eB, disorder, p) for n in (n1, n2))
        st = sum(streda_leading_sigma_yx_I(n, eB, disorder, p) for n in (n1, n2))
        total = 2.0 * E2 / (4.0 * np.pi) + (kb - st)   # sigma^II = sum_i [e^2/(4 pi) - Streda_i], sigma^I = kb
        print(f"  {disorder:10s}: sum KB={kb:+.6e}, sum Streda_1/G={st:+.6e}, rel_diff={abs(kb - st) / abs(st):.1e}, total/target={total / target:.10f}")


if __name__ == "__main__":
    check_bastin_signs()
    check_two_level_at_even_rho()