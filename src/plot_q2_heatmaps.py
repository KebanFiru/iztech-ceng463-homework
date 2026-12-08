"""Question 2 hyperparameter visualisations generated strictly from saved CV grids:
- q2_hyperparameter_curves: 1D CV Macro-F1 curves for LR (both class_weight settings),
  Categorical NB, and k-NN.
- fig_q2_heat_knn: k-NN CV Macro-F1 (n_neighbors vs. weights/p).
- fig_q2_heat_nb: Categorical NB CV Macro-F1 (n_bins vs. alpha).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from common import SEED, TAB, load_json, save_fig, set_seed
from plot_style import apply_plot_style


def make_fig_q2_heat_knn(best_params: dict) -> None:
    knn = pd.read_csv(TAB / "q2_grid_knn.csv")
    ks = sorted(knn["n_neighbors"].unique())
    row_specs = [
        ("uniform", 2, "uniform, L2 (p=2)"),
        ("uniform", 1, "uniform, L1 (p=1)"),
        ("distance", 2, "distance, L2 (p=2)"),
        ("distance", 1, "distance, L1 (p=1)"),
    ]
    mat = np.zeros((len(row_specs), len(ks)))
    for i, (w, p, _) in enumerate(row_specs):
        for j, k in enumerate(ks):
            val = knn.loc[
                (knn["weights"] == w) & (knn["p"] == p) & (knn["n_neighbors"] == k),
                "mean_test_f1_macro",
            ].iloc[0]
            mat[i, j] = float(val)

    best_k = best_params["k-NN"]["clf__n_neighbors"]
    best_w = best_params["k-NN"]["clf__weights"]
    best_p = best_params["k-NN"]["clf__p"]
    bi = [idx for idx, (w, p, _) in enumerate(row_specs) if w == best_w and p == best_p][0]
    bj = ks.index(best_k)

    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=mat.min(), vmax=mat.max())
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_yticks(range(len(row_specs)), [lbl for _, _, lbl in row_specs])
    ax.set_xlabel("Number of neighbours ($k$)")
    ax.set_ylabel("Weighting & metric")
    ax.set_title("k-NN 5-Fold CV Macro-F1 Across Hyperparameter Grid (star = selected optimum)")

    mid = (mat.min() + mat.max()) / 2.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if v > mid else "#111111"
            is_best = (i == bi and j == bj)
            label = f"{v:.4f}\n★" if is_best else f"{v:.4f}"
            ax.text(
                j, i, label, ha="center", va="center",
                fontsize=7.8 if not is_best else 8.2,
                fontweight="bold" if is_best else "normal",
                color=txt_col,
            )

    ax.add_patch(
        Rectangle((bj - 0.48, bi - 0.48), 0.96, 0.96, fill=False, edgecolor="#D62728", linewidth=2.4)
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("CV Macro-F1")
    fig.tight_layout()
    save_fig(fig, "fig_q2_heat_knn")
    plt.close(fig)


def make_fig_q2_heat_nb(best_params: dict) -> None:
    nb = pd.read_csv(TAB / "q2_grid_categorical_nb.csv")
    bins_list = sorted(nb["n_bins"].unique())
    alphas = sorted(nb["alpha"].unique())
    mat_nb = np.zeros((len(bins_list), len(alphas)))
    for i, b in enumerate(bins_list):
        for j, a in enumerate(alphas):
            val = nb.loc[(nb["n_bins"] == b) & (nb["alpha"] == a), "mean_test_f1_macro"].iloc[0]
            mat_nb[i, j] = float(val)

    best_bins = best_params["Categorical NB"]["pre__num__bin__n_bins"]
    best_alpha = best_params["Categorical NB"]["clf__alpha"]
    nb_i = bins_list.index(best_bins)
    nb_j = alphas.index(best_alpha)

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    im = ax.imshow(mat_nb, cmap="YlGnBu", aspect="auto", vmin=mat_nb.min(), vmax=mat_nb.max())
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_yticks(range(len(bins_list)), [f"{b} bins" for b in bins_list])
    ax.set_xlabel(r"Laplace smoothing ($\alpha$)")
    ax.set_ylabel("Numeric quantile discretisation")
    ax.set_title("Categorical NB 5-Fold CV Macro-F1 (star = selected optimum)")

    mid_nb = (mat_nb.min() + mat_nb.max()) / 2.0
    for i in range(mat_nb.shape[0]):
        for j in range(mat_nb.shape[1]):
            v = mat_nb[i, j]
            txt_col = "white" if v > mid_nb else "#111111"
            is_best = (i == nb_i and j == nb_j)
            label = f"{v:.4f}\n★" if is_best else f"{v:.4f}"
            ax.text(
                j, i, label, ha="center", va="center",
                fontsize=8.3 if not is_best else 8.7,
                fontweight="bold" if is_best else "normal",
                color=txt_col,
            )

    ax.add_patch(
        Rectangle((nb_j - 0.48, nb_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#D62728", linewidth=2.4)
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("CV Macro-F1")
    fig.tight_layout()
    save_fig(fig, "fig_q2_heat_nb")
    plt.close(fig)


def make_fig_q2_hyperparameter_curves() -> None:
    """Regenerate q2_hyperparameter_curves strictly from saved Q2 grid CSVs,
    normalising NaN class_weight to 'None' so both LR series are plotted."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))

    r_lr = pd.read_csv(TAB / "q2_grid_logistic_regression.csv")
    r_lr["class_weight"] = r_lr["class_weight"].fillna("None").astype(str)
    for cw in ["None", "balanced"]:
        g = r_lr[r_lr["class_weight"] == cw].sort_values("C")
        axes[0].errorbar(
            g["C"].astype(float),
            g["mean_test_f1_macro"],
            yerr=g["std_test_f1_macro"],
            marker="o",
            capsize=3,
            label=f"class_weight={cw}",
        )
    axes[0].set_xscale("log")
    axes[0].set(xlabel="C (inverse regularisation)", ylabel="CV Macro-F1", title="Logistic Regression")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")

    r_nb = pd.read_csv(TAB / "q2_grid_categorical_nb.csv")
    for nb, g in r_nb.groupby("n_bins"):
        g = g.sort_values("alpha")
        axes[1].plot(g["alpha"].astype(float), g["mean_test_f1_macro"], marker="o", label=f"n_bins={nb}")
    axes[1].set_xscale("log")
    axes[1].set(xlabel="alpha (Laplace smoothing)", title="Categorical NB")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    r_knn = pd.read_csv(TAB / "q2_grid_knn.csv")
    for (w, pp), g in r_knn.groupby(["weights", "p"]):
        g = g.sort_values("n_neighbors")
        axes[2].plot(g["n_neighbors"].astype(int), g["mean_test_f1_macro"], marker="o", label=f"{w}, p={pp}")
        if (w, pp) == ("uniform", 2):
            axes[2].plot(
                g["n_neighbors"].astype(int),
                g["mean_train_f1_macro"],
                ls="--",
                color="grey",
                label="train (uniform, p=2)",
            )
    axes[2].set(xlabel="k (n_neighbors)", title="k-NN")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    save_fig(fig, "q2_hyperparameter_curves")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    apply_plot_style()
    best_params = load_json("q2_summary")["best_params"]
    make_fig_q2_hyperparameter_curves()
    make_fig_q2_heat_knn(best_params)
    make_fig_q2_heat_nb(best_params)
    print("Q2 hyperparameter curves and heatmaps written.")


if __name__ == "__main__":
    main()
