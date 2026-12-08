"""Question 1 diagnostic figures generated strictly from saved data and tables:
- fig_q1_numeric_hist: class-conditional density histograms of numeric predictors.
- fig_q1_leakage: valid in-fold vs. deliberately invalid leakage comparison.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from common import FIG, SEED, TAB, clean_telco, load_telco_raw, save_fig, set_seed
from plot_style import BLUE, GREEN, ORANGE, RED, apply_plot_style


def make_fig_q1_numeric_hist() -> None:
    df = clean_telco(load_telco_raw())
    specs = [
        ("tenure", "Tenure (months)", np.linspace(0, 72, 25)),
        ("MonthlyCharges", "MonthlyCharges (USD)", np.linspace(15, 120, 22)),
        ("TotalCharges", "TotalCharges (USD)", np.linspace(0, 8800, 23)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0), constrained_layout=True)
    no_df = df[df["Churn"] == 0]
    yes_df = df[df["Churn"] == 1]

    for ax, (col, xlabel, bins) in zip(axes, specs):
        s_no = no_df[col].dropna()
        s_yes = yes_df[col].dropna()
        med_no, med_yes = float(s_no.median()), float(s_yes.median())

        ax.hist(
            s_no, bins=bins, density=True, alpha=0.52, color=BLUE,
            edgecolor="white", linewidth=0.4,
            label=f"No churn (med={med_no:,.1f})",
        )
        ax.hist(
            s_yes, bins=bins, density=True, alpha=0.52, color=ORANGE,
            edgecolor="white", linewidth=0.4,
            label=f"Churn (med={med_yes:,.1f})",
        )
        ax.axvline(med_no, color="#264778", linestyle="--", linewidth=1.3)
        ax.axvline(med_yes, color="#B24E18", linestyle="--", linewidth=1.3)
        ax.set_title(col)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.25, linestyle="-")
        ax.set_axisbelow(True)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, loc="upper right")

    axes[0].set_ylabel("Density")
    fig.suptitle(
        "Telco Customer Churn: Numeric Feature Distributions by Class (dashed lines = class medians)",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(FIG / "fig_q1_numeric_hist.pdf", bbox_inches="tight", pad_inches=0.15)
    fig.savefig(FIG / "fig_q1_numeric_hist.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def make_fig_q1_leakage() -> None:
    df = pd.read_csv(TAB / "q1_leakage_demo.csv")
    labels = [
        "Noise only (2k): VALID in-fold",
        "Noise only (2k): INVALID all-rows",
        "Real + 2k noise: VALID in-fold",
        "Real + 2k noise: INVALID all-rows",
        "Real + ID TE: VALID in-fold (memorised)",
        "Real + ID TE: INVALID all-rows",
        "Reference (real only): VALID in-fold",
    ]
    is_invalid = df["procedure"].str.startswith("INVALID").to_numpy()
    y = np.arange(len(df))
    h = 0.36

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.7), sharey=True,
        gridspec_kw={"width_ratios": [1.28, 1.0]},
    )

    cv_colors = [RED if inv else BLUE for inv in is_invalid]
    val_colors = ["#E88B8E" if inv else "#8FB3D9" for inv in is_invalid]

    bars_cv = ax1.barh(
        y - h / 2, df["cv_roc_auc_mean"], height=h, color=cv_colors,
        xerr=df["cv_roc_auc_std"], error_kw={"ecolor": "#333333", "lw": 1.0, "capsize": 2.5},
    )
    bars_val = ax1.barh(
        y + h / 2, df["val_roc_auc_mean"], height=h, color=val_colors,
        hatch="//", edgecolor="white", linewidth=0.4,
    )
    ax1.axvline(0.5, color="#555555", linestyle=":", linewidth=1.1)
    ax1.set_xlim(0.0, 1.15)
    ax1.set_xlabel("ROC-AUC")
    ax1.set_title("CV vs. Validation ROC-AUC")
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_axisbelow(True)

    for b, val, sd in zip(bars_cv, df["cv_roc_auc_mean"], df["cv_roc_auc_std"]):
        x_pos = val + sd + 0.015
        ax1.text(
            x_pos, b.get_y() + b.get_height() * 0.44, f"{val:.3f}",
            va="center", fontsize=7.6,
            bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.78},
        )
    for b, val in zip(bars_val, df["val_roc_auc_mean"]):
        ax1.text(
            val + 0.015, b.get_y() + b.get_height() * 0.56, f"{val:.3f}",
            va="center", fontsize=7.6, color="#333333",
            bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.78},
        )

    leg_handles = [
        Patch(facecolor=BLUE, label="Valid — CV AUC"),
        Patch(facecolor="#8FB3D9", hatch="//", edgecolor="white", label="Valid — Val AUC"),
        Patch(facecolor=RED, label="INVALID — CV AUC"),
        Patch(facecolor="#E88B8E", hatch="//", edgecolor="white", label="INVALID — Val AUC"),
    ]
    ax1.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
        ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95,
    )

    f1_colors = [RED if inv else GREEN for inv in is_invalid]
    bars_f1 = ax2.barh(y, df["val_macro_f1_mean"], height=0.56, color=f1_colors, alpha=0.92)
    ref_f1 = float(df.loc[df["setting"].str.contains("reference"), "val_macro_f1_mean"].iloc[0])
    ax2.axvline(ref_f1, color="#333333", linestyle="--", linewidth=1.0)
    ax2.set_xlim(0.0, 1.15)
    ax2.set_xlabel("Validation Macro-F1")
    ax2.set_title("Validation Macro-F1")
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)

    for b, val in zip(bars_f1, df["val_macro_f1_mean"]):
        ax2.text(val + 0.015, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.0)

    leg_handles2 = [
        Patch(facecolor=GREEN, label="Valid procedure"),
        Patch(facecolor=RED, label="INVALID procedure"),
        plt.Line2D([0], [0], color="#333333", linestyle="--", lw=1.0, label=f"Honest ref. ({ref_f1:.3f})"),
    ]
    ax2.legend(
        handles=leg_handles2, loc="upper center", bbox_to_anchor=(0.5, -0.17),
        ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95,
    )

    for sep in (1.5, 3.5, 5.5):
        ax1.axhline(sep, color="#BBBBBB", linestyle="-", linewidth=0.7)
        ax2.axhline(sep, color="#BBBBBB", linestyle="-", linewidth=0.7)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    for tick, inv in zip(ax1.get_yticklabels(), is_invalid):
        if inv:
            tick.set_color("#A31C24")
            tick.set_fontweight("bold")
    ax1.invert_yaxis()

    fig.suptitle(
        "Controlled Leakage Demonstration: Valid In-Fold vs. Deliberately Invalid Procedures",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, "fig_q1_leakage")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    apply_plot_style()
    make_fig_q1_numeric_hist()
    make_fig_q1_leakage()
    print("Q1 diagnostic figures written.")


if __name__ == "__main__":
    main()
