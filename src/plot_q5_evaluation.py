"""Question 5 evaluation and sensitivity figures generated strictly from saved CSVs/JSONs:
- fig_q5_test: Final untouched test-set comparison of all 7 frozen candidates.
- q5_mcda_sensitivity: OAT weight sensitivity grid and Dirichlet random-weight win shares.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from common import FIG, SEED, TAB, load_json, save_fig, set_seed
from plot_style import BLUE, GREEN, ORANGE, apply_plot_style


def make_fig_q5_test() -> None:
    ft = pd.read_csv(TAB / "q5_final_test.csv")
    meta = load_json("q5_final_test")
    ci_lo, ci_hi = meta["test_macro_f1_ci95"]

    ft = ft.sort_values("macro_f1", ascending=True).reset_index(drop=True)
    y = np.arange(len(ft))
    is_sel = ft["selected"].astype(bool).to_numpy()
    labels = [f"{m} ★" if s else m for m, s in zip(ft["model"], is_sel)]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.4), sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )

    ax1.axvspan(ci_lo, ci_hi, color=ORANGE, alpha=0.14, zorder=0, label=f"LR marginal 95% CI [{ci_lo:.3f}, {ci_hi:.3f}]")
    bar_colors = [ORANGE if s else BLUE for s in is_sel]
    bars = ax1.barh(y, ft["macro_f1"], height=0.58, color=bar_colors, alpha=0.92, zorder=2)

    sel_idx = int(np.flatnonzero(is_sel)[0])
    sel_f1 = float(ft.loc[sel_idx, "macro_f1"])
    ax1.errorbar(
        sel_f1, sel_idx,
        xerr=[[sel_f1 - ci_lo], [ci_hi - sel_f1]],
        fmt="none", ecolor="#7A2E0E", elinewidth=1.8, capsize=4.5, capthick=1.6, zorder=4,
    )

    for idx, (b, val) in enumerate(zip(bars, ft["macro_f1"])):
        x_txt = ci_hi + 0.003 if idx == sel_idx else val + 0.003
        ax1.text(
            x_txt, b.get_y() + b.get_height() / 2, f"{val:.4f}",
            va="center", fontsize=8.0,
            fontweight="bold" if idx == sel_idx else "normal",
            color="#7A2E0E" if idx == sel_idx else "#222222",
        )

    ax1.set_xlim(0.66, 0.775)
    ax1.set_xlabel("Test Macro-F1")
    ax1.set_title("Test Macro-F1 (with LR marginal 95% CI)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_axisbelow(True)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
        fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95,
    )

    h = 0.34
    bars_roc = ax2.barh(y + h / 2, ft["roc_auc"], height=h, color=BLUE, alpha=0.92, label="Test ROC-AUC")
    bars_pr = ax2.barh(y - h / 2, ft["pr_auc"], height=h, color=GREEN, alpha=0.90, label="Test PR-AUC")
    bars_roc[sel_idx].set_edgecolor("#7A2E0E")
    bars_roc[sel_idx].set_linewidth(1.4)
    bars_pr[sel_idx].set_edgecolor("#7A2E0E")
    bars_pr[sel_idx].set_linewidth(1.4)

    for b, val in zip(bars_roc, ft["roc_auc"]):
        ax2.text(val + 0.005, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.6)
    for b, val in zip(bars_pr, ft["pr_auc"]):
        ax2.text(val + 0.005, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.6)

    ax2.set_xlim(0.50, 0.90)
    ax2.set_xlabel("Area Under Curve")
    ax2.set_title("Test ROC-AUC and PR-AUC")
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95,
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    for tick, s in zip(ax1.get_yticklabels(), is_sel):
        if s:
            tick.set_fontweight("bold")
            tick.set_color("#8C320B")

    fig.suptitle(
        "Final Untouched Test Set Evaluation (n = 1,409; ★ = Pre-Test Frozen Selected Model)",
        fontsize=11,
        fontweight="bold",
        y=0.96,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG / "fig_q5_test.pdf", bbox_inches="tight", pad_inches=0.22)
    fig.savefig(FIG / "fig_q5_test.png", dpi=150, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def make_fig_q5_mcda_sensitivity() -> None:
    oat = pd.read_csv(TAB / "q5_sensitivity_oat.csv")
    dirc = pd.read_csv(TAB / "q5_sensitivity_dirichlet.csv")

    criteria = ["performance", "robustness", "interpretability", "stability", "cost", "implementation"]
    factors = [0.0, 0.5, 1.5, 2.0]
    winner_to_code = {"Logistic Regression": 0, "k-NN": 1, "Categorical NB": 2}
    abbr = {"Logistic Regression": "LR", "k-NN": "k-NN", "Categorical NB": "NB"}

    code_mat = np.zeros((len(criteria), len(factors)), dtype=int)
    text_mat = [["" for _ in factors] for _ in criteria]
    for i, crit in enumerate(criteria):
        for j, fac in enumerate(factors):
            row = oat.loc[(oat["criterion"] == crit) & (oat["weight_factor"] == fac)].iloc[0]
            w = row["winner"]
            code_mat[i, j] = winner_to_code[w]
            text_mat[i][j] = f"{abbr[w]}\n(+{row['margin']:.3f})"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    cmap = ListedColormap([BLUE, ORANGE, GREEN])
    ax1.imshow(code_mat, cmap=cmap, aspect="auto", vmin=0, vmax=2, alpha=0.86)
    ax1.set_xticks(range(len(factors)), [f"x{f:g}" for f in factors])
    ax1.set_yticks(range(len(criteria)), [c.capitalize() for c in criteria])
    ax1.set_xlabel("Weight multiplier (others renormalised)")
    ax1.set_title("One-at-a-Time Weight Sensitivity (Winner & Margin)")

    for i in range(len(criteria)):
        for j in range(len(factors)):
            ax1.text(
                j, i, text_mat[i][j], ha="center", va="center",
                color="white", fontsize=8.0, fontweight="bold",
            )
    ax1.set_xticks(np.arange(-0.5, len(factors), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(criteria), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax1.tick_params(which="minor", bottom=False, left=False)

    d_show = dirc.iloc[:4].copy()
    x = np.arange(len(d_show))
    w = 0.36
    b1 = ax2.bar(
        x - w / 2, 100 * d_show["win_share_uniform_dirichlet"], width=w,
        color=BLUE, alpha=0.92, label="Uniform Dirichlet(1)",
    )
    b2 = ax2.bar(
        x + w / 2, 100 * d_show["win_share_perf_weight_ge_0.4"], width=w,
        color=ORANGE, alpha=0.92, label=r"Perf. weight $\geq 0.4$",
    )
    for bars in (b1, b2):
        for b in bars:
            h_val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2, h_val + 1.2, f"{h_val:.1f}%",
                ha="center", va="bottom", fontsize=7.6,
            )
    ax2.set_xticks(x, [m.replace(" ", "\n") for m in d_show["model"]])
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Win share across 5,000 draws (%)")
    ax2.set_title("Dirichlet Random-Weight Win Shares (Ensembles: 0.0%)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    save_fig(fig, "q5_mcda_sensitivity")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    apply_plot_style()
    make_fig_q5_test()
    make_fig_q5_mcda_sensitivity()
    print("Q5 evaluation and MCDA sensitivity figures written.")


if __name__ == "__main__":
    main()
