# -*- coding: utf-8 -*-
"""style_common.py — plotting style shared by the figure scripts.

The original module was lost with the workstation that ran the experiments.
This file reconstructs the small interface the figure scripts call, namely
setup, despine, save and the colour constants. Colours follow the Okabe-Ito
palette. Line widths and font sizes may differ slightly from the original
renderings, so the figures produced here should be treated as a close visual
match rather than a byte-identical reproduction.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1A1A1A"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
GREY = "#8C8C8C"
GREY1 = "#D9D9D9"
GREY3 = "#737373"
PALE_BLUE = "#B3CDE3"


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def save(fig, name, outdir=None):
    outdir = outdir or os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(outdir, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, name + ".png"), bbox_inches="tight")
    return os.path.join(outdir, name + ".pdf")
