"""Schematic broadening.png of ips-notes.tex: Kubo-Greenwood versus Kubo-Bastin pictures for the Dirac cone at mu = 0.

Left panel: the clean LLs n = -1, 0, +1 (filled, half filled, empty at mu = 0) and the two absorption processes
-1 -> 0 and 0 -> +1, both at omega = E_1.
Right panel: Lorentzian spectral functions A_n = 2 Gamma_n / [(eps - E_n)^2 + Gamma_n^2] on a logarithmic axis,
with Gamma_{+-1} = Gamma_0 / 2 (pointlike disorder) and markers at eps = mu = 0, where the dc weights
A_0(mu) A_{+-1}(mu) are evaluated.  Energies in units of E_1, spectral functions in units of 1/E_1.
"""
import numpy as np
import matplotlib.pyplot as plt
import figstyle as fs

ORANGE, CYAN = '#d9620b', '#0b6e8a'
COL = {-1: fs.SKY, 0: ORANGE, 1: fs.NAVY}
NAME = {-1: r'$n=-1$', 0: r'$n=0$', 1: r'$n=+1$'}
G0 = 0.3                                   # Gamma_0 / E_1 (illustrative)
GAM = {-1: G0 / 2, 0: G0, 1: G0 / 2}       # Gamma_{+-1} = Gamma_0 / 2 for pointlike disorder


def A(n, e):
    return 2 * GAM[n] / ((e - n) ** 2 + GAM[n] ** 2)


fig, (ax1, ax2) = fs.new_fig(1, 2)

# left panel: clean levels and the two absorption processes
x0, x1 = 0.0, 1.0
ax1.plot([x0, x1], [-1, -1], color=COL[-1], lw=3.2, solid_capstyle='butt')                     # filled
ax1.plot([x0, 0.5], [0, 0], color=COL[0], lw=3.2, solid_capstyle='butt')                       # half filled
ax1.plot([0.5, x1], [0, 0], color=COL[0], lw=3.2, ls=(0, (2, 1.2)), dash_capstyle='butt')
ax1.plot([x0, x1], [1, 1], color=COL[1], lw=3.2, ls=(0, (2, 1.2)), dash_capstyle='butt')         # empty
for n in (-1, 0, 1):
    ax1.text(x1 + 0.04, n, NAME[n], color=COL[n], va='center', ha='left', fontsize=fs.FS_LABEL - 2)
for xa, (lo, hi), lab in ((0.25, (-1, 0), r'$-1\to0$'), (0.70, (0, 1), r'$0\to+1$')):
    ax1.annotate('', xy=(xa, hi - 0.04), xytext=(xa, lo + 0.04),
                 arrowprops=dict(arrowstyle='-|>', color=CYAN, lw=2.0, mutation_scale=18))
    ax1.text(xa + 0.04, (lo + hi) / 2, lab, color=CYAN, va='center', ha='left', fontsize=fs.FS_LEG)
ax1.set_xlim(x0 - 0.05, x1 + 0.38)
ax1.set_ylim(-1.25, 1.25)
ax1.set_yticks([-1, 0, 1])
ax1.set_yticklabels([r'$-E_1$', r'$0$', r'$E_1$'])
ax1.set_xticks([])
for s in ('top', 'right', 'bottom'):
    ax1.spines[s].set_visible(False)
ax1.set_ylabel(r'$\boldsymbol{\varepsilon}$', fontsize=fs.FS_LABEL).set_path_effects(fs.BOLD)

# right panel: broadened levels; logarithmic axis shows the tails at mu
e = np.linspace(-1.6, 1.6, 1201)
for n in (0, -1, 1):
    ax2.plot(e, A(n, e), color=COL[n], ls='-' if n == 0 else '--', label=r'$A_{%s}$' % {-1: '-1', 0: '0', 1: '+1'}[n])
ax2.axvline(0.0, color=CYAN, lw=1.4, ls=(0, (1, 1.5)))
ax2.plot([0], [A(0, 0.0)], 'o', ms=9, mfc=COL[0], mec=CYAN, mew=1.4, zorder=5)
ax2.plot([0], [A(1, 0.0)], 'o', ms=9, mfc=COL[1], mec=CYAN, mew=1.4, zorder=5)
ax2.plot([0], [A(-1, 0.0)], 'o', ms=4.5, mfc=COL[-1], mec='none', zorder=6)              # coincides with A_{+1}(mu)
ax2.text(0.06, A(0, 0.0) * 1.15, r'$A_0(\mu)$', color=CYAN, fontsize=fs.FS_LEG, va='bottom')
ax2.annotate(r'$A_{\pm1}(\mu)$', xy=(0.02, A(1, 0.0) * 0.9), xytext=(0.3, 0.058), color=CYAN, fontsize=fs.FS_LEG,
             va='center', arrowprops=dict(arrowstyle='-', color=CYAN, lw=1.0))
for n, (xt, yt) in {-1: (-1.0, 17), 1: (1.0, 17), 0: (-1.42, 0.5)}.items():                  # direct curve labels
    ax2.text(xt, yt, r'$A_{%s}$' % {-1: '-1', 0: '0', 1: '+1'}[n], color=COL[n], fontsize=fs.FS_LABEL - 2,
             ha='center' if n else 'left', va='bottom' if n else 'center')
ax2.set_yscale('log')
ax2.set_xlim(-1.6, 1.6)
ax2.set_ylim(0.04, 40)
ax2.set_xticks([-1, 0, 1])
ax2.set_xticklabels([r'$-E_1$', r'$\mu=0$', r'$E_1$'])
ax2.tick_params(axis='y', labelrotation=90)
for t in ax2.get_yticklabels():
    t.set_va('center')
fs.labels(ax2, r'$\boldsymbol{\varepsilon}$', r'$\boldsymbol{E_1\,A_n(\varepsilon)}$')

fig.tight_layout(w_pad=1.5)
fs.savefig_small(fig, 'broadening.png', bbox_inches='tight')
plt.close(fig)
print('A0(mu) =', A(0, 0.0), ' A1(mu) =', A(1, 0.0), ' A-1(mu) =', A(-1, 0.0))
