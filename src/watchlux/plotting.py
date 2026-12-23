"""One plotting style for every figure in the paper, and a helper to save it."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config as cfg

# Colours for the three exposure groups (high / medium / none), used consistently.
EXPOSURE_COLORS = {"High": "#1f4e79", "Medium": "#5b9bd5", "None": "#bfbfbf"}
LINE_COLORS = ["#1f4e79", "#c0504d", "#4f9a4f", "#8064a2", "#f79646", "#4bacc6",
               "#7f7f7f", "#9b7d3a", "#2c7f7f", "#b05f8a", "#000000"]


def set_style():
    plt.rcParams.update({
        "figure.figsize": (7, 4),
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    })


def save_fig(fig, name: str):
    """Save as PDF (for the LaTeX paper) and PNG (for the video slides)."""
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(cfg.FIG_DIR / f"{name}.png", bbox_inches="tight")


def save_table(df: pd.DataFrame, name: str, float_format: str = "%.3f", **latex_kwargs):
    """Save as CSV and as a LaTeX table that can be \\input{} in the paper."""
    cfg.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.TAB_DIR / f"{name}.csv")
    with open(cfg.TAB_DIR / f"{name}.tex", "w") as f:
        f.write(df.to_latex(float_format=float_format, escape=True, **latex_kwargs))
