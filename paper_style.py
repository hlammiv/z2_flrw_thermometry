"""Shared matplotlib style for all paper figures: Computer Modern (LaTeX)
fonts throughout -- via matplotlib's bundled CM fonts and mathtext, NOT
text.usetex (the usetex/dviread path on this box silently drops symbol-font
glyphs: minus signs, arrows, angle brackets) -- plus the Okabe-Ito palette
and a uniform verbatim-font device-name helper.

Usage in a figure script (replaces any local rcParams block):

    from paper_style import OI, PALE, MARKERS, dev
    ...
    ax.set_title(dev("kingston"))
"""
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],               # bundled Computer Modern text font
    "mathtext.fontset": "cm",              # Computer Modern math
    "axes.formatter.use_mathtext": True,   # tick labels in CM
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})

# Okabe-Ito, in the paper's order
# Okabe-Ito, in the paper's order, with one deliberate substitution: the fifth
# entry is grey rather than Okabe-Ito's light blue, which sat too close to the
# first entry once printed. Grey also matches the fifth series in Fig. 3, so a
# five-series panel reads the same way in both figures.
OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "0.35", "#CC79A7",
      "#000000"]
PALE = ["#80B9D9", "#EAAF80"]          # 50%-white OI[0], OI[1]
# marker cycle for per-volume series (B/W-distinguishable)
MARKERS = ["o", "s", "D", "^", "v", "P", "X"]


def dev(name: str) -> str:
    """Device name in verbatim font: dev('kingston') -> ibm_kingston in tt."""
    return r"$\mathtt{ibm\_" + name + "}$"
