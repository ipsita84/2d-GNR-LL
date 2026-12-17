"""Common layout and styling of all conductivity figures (sxx-*, sxy-*, sxy-total*, sxx-dirac, sxy-dirac).

Built on figstyle.py (fonts, bold axis labels, inward ticks, no titles).  Every panel has the SAME physical size
PW x PH inches in every figure, set by absolute geometry instead of tight_layout, so that figures with two or three
columns, or one or two rows, can be included at widths proportional to their number of columns without any panel
being stretched.  A figure with C columns has the width  LEFT + C*PW + (C-1)*WGAP + RIGHT; relative to a three-column
figure this is C_WIDTH[C] of the line width (used in the \\includegraphics options of the manuscript).

Curve scheme (one distinct bright colour per curve; overlapping curves: a thick light solid curve underneath, dashed and dotted
bright curves on top):  STYLES, TOTAL (navy solid), REF (light solid, thick).
All legends lie outside the frames, below the x labels, with text of the axis-label size.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import figstyle as fs
from gnr_model import EB_PER_TESLA

GUIDE = '#bfe6f3'                                   # light cyan guide lines at rho = 2N and at zero response
LIGHT = '#6fd3ff'                                   # light bright blue: the curve drawn beneath
BLUE, ORANGE, GREEN = '#1f3dff', '#ff6a00', '#12b34a'   # bright saturated colours of the dashed / dotted curves on top
BASE = dict(color=LIGHT, ls='-', lw=5.5)            # light, thick solid curve beneath the others
STYLES = [BASE,
          dict(color=BLUE, ls=(0, (5, 2)), lw=2.8),
          dict(color=ORANGE, ls=(0, (1, 1.4)), lw=3.2)]                # overlapping curves of one panel: light solid beneath, dashed and dotted on top
SCAN = [dict(color=BLUE, ls=(0, (5, 2)), lw=2.8),
        dict(color=ORANGE, ls=(0, (1, 1.4)), lw=3.2),
        dict(color=GREEN, ls=(0, (5, 2, 1, 2)), lw=2.8)]               # three curves drawn on top of a light reference curve
REF = BASE                                          # sigma^I, or the reference curve
TOTAL = dict(color=BLUE, ls='-', lw=2.8)            # the total Hall conductivity
SEA = dict(color=ORANGE, ls=(0, (5, 2)), lw=2.8)    # sigma^II

PW, PH = 4.4, 3.8                                   # panel size (inches)
WGAP = 0.60                                         # clear space between neighbouring panels (rotated tick labels fit)
LEFT, RIGHT = 1.05, 0.10
XLAB = 0.80                                         # room under a panel for tick labels and the x label
C_WIDTH = {3: 1.0, 2: round((LEFT + 2 * PW + WGAP + RIGHT) / (LEFT + 3 * PW + 2 * WGAP + RIGHT), 2)}


def bold_label(text, fn, **kw):
    fn(text, fontsize=fs.FS_LABEL, **kw).set_path_effects(fs.BOLD)


def rotate_y(ax):
    ax.tick_params(axis='y', labelrotation=90)
    for lab in ax.get_yticklabels():
        lab.set_va('center')


def tesla_axis(ax, k0, ticks):
    """Top axis B (Tesla) for a plot versus rho (rho = k0^2 / (eB), B in eV^2, one Tesla = EB_PER_TESLA)."""
    f = lambda r: k0 ** 2 / (np.maximum(r, 1e-9) * EB_PER_TESLA)
    sec = ax.secondary_xaxis('top', functions=(f, f))
    sec.set_xticks(ticks)
    sec.tick_params(direction='in', labelsize=fs.FS_TICK)
    bold_label(r'$B$ (Tesla)', sec.set_xlabel, labelpad=6)
    return sec


def clean_yticks(ax, nbins=4, keep=None, margin=0.08):
    """Few y ticks, none within 8 % of the bottom edge (keeps the corner free of the x tick labels)."""
    y0, y1 = ax.get_ylim()
    ticks = keep if keep is not None else MaxNLocator(nbins=nbins).tick_values(y0, y1)
    m = margin * (y1 - y0)
    ax.set_yticks([t for t in ticks if y0 + m < t <= y1 - 0.02 * (y1 - y0)])


class Grid:
    """rows x cols panels of fixed size PW x PH (wgap: clear space between neighbouring panels, WGAP by default).  top[r]: room above row r (e.g. for a B axis);  below[r]: room below row r
    (x label plus legend).  Axes are placed in absolute inches, so panels never change shape from one figure to another."""

    def __init__(self, rows, cols, top=0.15, below=None, hgap=0.0, wgap=WGAP):
        self.rows, self.cols, self.wgap = rows, cols, wgap
        self.top = [top] * rows if np.isscalar(top) else list(top)
        self.below = [XLAB] * rows if below is None else ([below] * rows if np.isscalar(below) else list(below))
        self.W = LEFT + cols * PW + (cols - 1) * wgap + RIGHT
        self.H = sum(self.top) + rows * PH + sum(self.below) + (rows - 1) * hgap
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.axs = np.empty((rows, cols), dtype=object)
        y = self.H
        self.row_bottom = []
        for r in range(rows):
            y -= self.top[r] + PH
            for c in range(cols):
                x = LEFT + c * (PW + wgap)
                self.axs[r, c] = self.fig.add_axes([x / self.W, y / self.H, PW / self.W, PH / self.H])
            self.row_bottom.append(y)
            y -= self.below[r] + hgap

    def center_x(self, c=None):
        """Horizontal centre (figure fraction) of panel c, or of the whole set of panels."""
        if c is None:
            return (LEFT + (self.cols * PW + (self.cols - 1) * self.wgap) / 2) / self.W
        return (LEFT + c * (PW + self.wgap) + PW / 2) / self.W

    def legend(self, r, handles, labels, c=None, ncol=None, drop=XLAB - 0.05, handlelength=2.6, columnspacing=1.8):
        """Legend below row r (below the x labels), centred on panel c or on the full width; entries fill row by row."""
        n = len(handles)
        ncol = ncol or n
        nrow = -(-n // ncol)
        order = [i * ncol + j for j in range(ncol) for i in range(nrow) if i * ncol + j < n]   # column-major order -> row-wise fill
        y = (self.row_bottom[r] - drop) / self.H
        leg = self.fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center',
                              bbox_to_anchor=(self.center_x(c), y), ncol=ncol, frameon=False, fontsize=fs.FS_LABEL,
                              handlelength=handlelength, columnspacing=columnspacing, handletextpad=0.6, labelspacing=0.5)
        if c is not None:                            # a legend under one panel must not reach into the neighbouring legend
            self.fig.canvas.draw()
            w = leg.get_window_extent().width / self.fig.dpi
            assert w < PW + self.wgap - 0.1, 'legend under panel %s is %.2f in wide' % (c, w)
        return leg

    def save(self, path):
        for ax in self.fig.axes:                     # every axis label must carry the bold effect
            for lab in (ax.xaxis.label, ax.yaxis.label):
                assert not lab.get_text() or lab.get_path_effects(), 'axis label not bold in %s' % path
        fs.savefig_small(self.fig, path, bbox_inches='tight', pad_inches=0.04)
        plt.close(self.fig)
