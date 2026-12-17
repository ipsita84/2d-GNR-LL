# Codes for the ultraquantum-limit magnetoconductivity of 2D Dirac cones and gapped nodal rings

Units: hbar = c = k_B = 1, with the elementary charge e retained explicitly. The field enters as e*B in eV^2
(1 Tesla corresponds to e*B = 59.16 eV^2), and conductivities are given as sigma/e^2.

| File | What it does |
|---|---|
| `gnr_model.py` | GNR Landau levels, pseudospin overlaps, impurity kernels (pointlike, Gaussian, Yukawa), SCBA linewidths of the LLL set and of the connected levels, and the Kubo-Bastin conductivities sigma_xx, sigma_yx at mu = E_g, T = 0. |
| `dirac_model.py` | Dirac cone at mu = 0: kernels theta_0, theta_1, linewidths, and sigma_xx in spectral and closed forms for the three impurity models. |
| `compute_gnr.py` | Computes sigma_xx/e^2 and sigma_yx/e^2 versus rho for the parameter sets of the manuscript and writes `sigma_pointlike.csv`, `sigma_gaussian.csv`, `sigma_yukawa.csv`. Parameters and their literature sources are listed at the top. |
| `figstyle.py` | Common plotting scheme (fonts, line widths, bold axis labels, inward ticks, colours). |
| `condstyle.py` | Layout and curve scheme shared by ALL conductivity figures (`sxx-*`, `sxy-*`, `sxy-total*`, `sxx-dirac`, `sxy-dirac`): every panel is exactly 4.4 x 3.8 in, placed in absolute inches (`Grid`), no panel titles, legends outside the frames below the x labels with text of the axis-label size, one bright colour per curve (thick light-blue solid curve underneath, dashed and dotted bright blue, orange and green curves on top), total Hall conductivity in bright blue. A figure with two columns is included at 0.66 of the line width (`\includegraphics[width=0.66\linewidth]{sxx-dirac}`), a figure with three columns at the full line width, so that all panels have the same size on the page. |
| `plot_gnr.py` | Reads the CSV files and draws `sxx-delta.png`, `sxx-gauss.png`, `sxx-yukawa.png`, `sxy-delta.png`, `sxy-gauss.png`, `sxy-yukawa.png` (which show sigma_yx), and the LL spectrum `lls.png`. |
| `plot_transi.py` | Draws the schematic `fig-transi.png` of the six spectral configurations of the GNR, after checking the spectral condition of each panel (energies in units of eps_r). |
| `sigma_*.csv` | Columns: Delta_eV, param (n_imp in nm^-2, R in nm, or kappa in nm^-1), rho, eB_eV2, B_T, sigma_xx_over_e2, sigma_yx_over_e2. |

Run order:

    python compute_gnr.py   # about 10 s
    python plot_gnr.py
    python plot_transi.py

Requirements: Python 3.9 or later, numpy, scipy, pandas, matplotlib.

Truncation: `sigma(..., truncation="shell")`, the default used for the figures, retains every level (n0 +/- 1, s = +/-)
connected to an LLL by the velocity selection rule, each unordered pair once. `truncation="nearest"` keeps only the
connected level(s) of smallest detuning.

plot_broadening.py: schematic broadening.png of the notes (Kubo-Greenwood vs Kubo-Bastin pictures for the Dirac cone at mu = 0);
left panel clean LLs n = -1, 0, +1 with the two absorption processes, right panel Lorentzian A_n with Gamma_{+-1} = Gamma_0/2
on a log axis, markers at eps = mu. Run: python3 plot_broadening.py

plot_dirac.py: Dirac cone at mu = 0, sigma_xx/e^2 versus B for Gaussian (R = 1, 2, 4 nm) and Yukawa (kappa = 0.1, 0.25, 0.5 nm^-1)
impurities with the GNR impurity parameters and v_F = 0.65 eV nm; checks the spectral sum against the closed forms.
Writes sigma_dirac.csv and sxx-dirac.png (two panels of the common size, spread over the full line width with each legend in one row, B decreasing to the right; include at \linewidth). Run: python3 plot_dirac.py

## Total Hall conductivity (total_hall.py, plot_total.py)
`total_hall.py` adds the Fermi-sea term sigma^II of the Streda formula, evaluated with the SCBA linewidths at mu = E_g, to the Kubo-Bastin sigma^I of `gnr_model.sigma` for pointlike (n_imp = 5e-3 nm^-2), Gaussian (R = 2 nm) and Yukawa (kappa = 0.25 nm^-1) impurities, rho in [20, 30]. It writes `total_hall_<model>.csv` and `total_hall.txt`.
`plot_total.py` writes `sxy-total-pointlike.png`, `sxy-total.png` (Gaussian) and `sxy-total-yukawa.png`. The total is e^2/(4 pi) at the centre of a single LLL and e^2/(2 pi) at rho = 2N, up to corrections of order Gamma/Delta_pm.
`lll_widths_table.py` prints the LLL linewidths at rho = 25 quoted in the text (`lll_widths_table.txt`).

## Crossover near rho = 2N (crossover_gnr.py, crossover_unequal.py)
`crossover_gnr.py` evaluates sigma^I + sigma^II for two levels of equal constant linewidth across rho = 2N and locates the maximum (`crossover_gnr.txt`).
`crossover_unequal.py` repeats this for unequal linewidths Gamma_2/Gamma_1 = 2 and 5, constant or proportional to sqrt(B), and gives T(2N) - 2 versus Gamma (`crossover_unequal.txt`).

## Dirac cone (total_dirac.py, hall_dirac.py, plot_hall_dirac.py)
`total_dirac.py` evaluates sigma^I + sigma^II for constant linewidth versus mu/Gamma (`total_dirac.txt`).
`hall_dirac.py` compares the closed forms with the SCBA widths (Gamma_0, Gamma_1, alpha = d ln Gamma_0/d ln B) with the exact-eigenbasis evaluation for the three potentials at B = 13.5, 25 and 33.8 T (`hall_dirac.txt`).
`plot_hall_dirac.py` writes `sxy-dirac.png` (B = 25 T).

## Origin of the deviation at rho = 2N (deviation_2N.py)
`deviation_2N.py` evaluates the finite-width correction of the denominators of sigma^I at the degenerate points (Eq. of the appendix), checks the level-by-level Hellmann-Feynman identity, and compares the result with the total of `total_hall.py` (`deviation_2N.txt`).

## Dirac parameter scan (hall_dirac_scan.py)
`hall_dirac_scan.py` tabulates Gamma_0, r = Gamma_1/Gamma_0 and alpha for the scan of R and kappa at three fields, and compares the closed forms, the quantum-limit sum over the levels (1,+-) and the zero-mode-plus-tails sigma^II with the exact eigenbasis (`hall_dirac_scan.txt`). `hall_dirac.py` also provides `analytic_ql`, used by `plot_hall_dirac.py`, which now draws the scan (bottom row).

## Checks
`sign_check_kg.py` evaluates the Kubo-Greenwood formula of the notes for the GNR and gives sigma_yx(mu) - sigma_yx(neutral) = +k e^2/(2 pi) in the k-th gap, which fixes the sign of sigma^II and of the total (`sign_check_kg.txt`).
`checks_hall_total.py` compares the Kubo-Bastin sigma^I with the leading Streda term and checks the level-by-level cancellation at rho = 2N for the three impurity potentials (`checks_hall_total.txt`).

## File size of the figures
All PNG figures are written by `figstyle.savefig_small` (250 dpi, adaptive 256-colour palette, optimised compression), which keeps the whole set of figures at about 2.8 MB. The resolution is set by `figstyle.SAVE_DPI`.
