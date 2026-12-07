"""Shared matplotlib styling and booktabs LaTeX table helpers for diagnostic plots
and compact summary tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT

REPORT_TAB = ROOT / "report" / "tables"

# Consistent palette matching existing report figures
BLUE = "#4C72B0"
ORANGE = "#DD8452"
GREEN = "#55A868"
RED = "#C44E52"
PURPLE = "#8172B3"
SLATE = "#5F6B7A"


def apply_plot_style() -> None:
    """Apply consistent publication-ready matplotlib rcParams."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
    })


def esc(s: object) -> str:
    """Escape special LaTeX characters."""
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("<", r"$<$")
        .replace(">", r"$>$")
        .replace("#", r"\#")
    )


def write_latex_table(
    df: pd.DataFrame,
    name: str,
    fmt: dict[str, str] | None = None,
    colspec: str | None = None,
    size: str = r"\footnotesize",
    raw_cols: set[str] | None = None,
    out_dir: Path = REPORT_TAB,
) -> Path:
    """Write a booktabs LaTeX tabular fragment matching make_report_tables.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = fmt or {}
    raw_cols = raw_cols or set()
    cols = list(df.columns)
    colspec = colspec or ("l" + "r" * (len(cols) - 1))
    header = " & ".join(c if c in raw_cols else esc(c) for c in cols)
    lines = [
        size,
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in fmt and pd.notna(v) and not isinstance(v, str):
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append("--" if pd.isna(v) else f"{v:.4f}")
            elif c in raw_cols:
                cells.append(str(v))
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out_path = out_dir / f"{name}.tex"
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
