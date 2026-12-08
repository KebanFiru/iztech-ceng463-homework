"""Question 2 extra diagnostics (train/validation only; test set is never loaded):
- D7: Illustrative cost-sensitive threshold analysis on OOF training predictions
  and validation outcomes (Cost(FN) = {3, 5, 10} x Cost(FP)).
- D8: Probability calibration (Brier score, 10-bin uniform ECE, reliability
  diagram) on validation for tuned LR, k-NN, and Categorical NB.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (
    SEED,
    TAB,
    ShiftNonNegative,
    cv_splitter,
    load_json,
    prep_categorical_nb,
    prep_onehot,
    save_fig,
    save_table,
    set_seed,
    telco_split,
)
from plot_style import BLUE, GREEN, ORANGE, apply_plot_style, write_latex_table


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin uniform Expected Calibration Error on [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def run_cost_analysis(X_train, y_train, X_val, y_val, q2_params: dict) -> None:
    lr_p = {k.split("__")[-1]: v for k, v in q2_params["Logistic Regression"].items()}
    lr_pipe = Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=5000, **lr_p))])

    cv = cv_splitter()
    oof_prob = cross_val_predict(lr_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    yt = y_train.to_numpy()
    yv = y_val.to_numpy()

    lr_pipe.fit(X_train, y_train)
    val_prob = lr_pipe.predict_proba(X_val)[:, 1]

    ths = np.linspace(0.05, 0.95, 181)
    ratios = [3, 5, 10]
    rows = []
    curves = {}

    for ratio in ratios:
        oof_costs = []
        for t in ths:
            pred_t = (oof_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, pred_t, labels=[0, 1]).ravel()
            oof_costs.append((ratio * fn + 1.0 * fp) / len(yt))
        oof_costs = np.asarray(oof_costs)
        curves[ratio] = oof_costs
        t_opt = float(ths[int(np.argmin(oof_costs))])

        # Evaluate OOF-optimal threshold vs default t=0.50 on validation
        _, fp_opt, fn_opt, _ = confusion_matrix(yv, (val_prob >= t_opt).astype(int), labels=[0, 1]).ravel()
        _, fp_050, fn_050, _ = confusion_matrix(yv, (val_prob >= 0.50).astype(int), labels=[0, 1]).ravel()
        cost_opt = float((ratio * fn_opt + fp_opt) / len(yv))
        cost_050 = float((ratio * fn_050 + fp_050) / len(yv))
        red_pct = 100.0 * (cost_050 - cost_opt) / cost_050

        rows.append({
            "FN:FP ratio": f"{ratio}:1",
            "t_opt (OOF)": t_opt,
            "Val FN (t_opt)": int(fn_opt),
            "Val FP (t_opt)": int(fp_opt),
            "Val cost (t_opt)": cost_opt,
            "Val FN (t=0.50)": int(fn_050),
            "Val FP (t=0.50)": int(fp_050),
            "Val cost (t=0.50)": cost_050,
            "Cost change (%)": -red_pct,
        })

    df_cost = pd.DataFrame(rows)
    save_table(df_cost, "q2_cost_analysis")
    save_both_tex(
        df_cost,
        "t_q2_cost_analysis",
        fmt={
            "t_opt (OOF)": "{:.3f}",
            "Val FN (t_opt)": "{:.0f}",
            "Val FP (t_opt)": "{:.0f}",
            "Val cost (t_opt)": "{:.3f}",
            "Val FN (t=0.50)": "{:.0f}",
            "Val FP (t=0.50)": "{:.0f}",
            "Val cost (t=0.50)": "{:.3f}",
            "Cost change (%)": "{:+.1f}",
        },
        colspec="lrrrrrrrr",
        size=r"\scriptsize",
    )
    print("D7 Cost analysis:\n", df_cost.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    colors = {3: BLUE, 5: ORANGE, 10: GREEN}
    for ratio, col in colors.items():
        c = curves[ratio]
        t_opt = float(ths[int(np.argmin(c))])
        c_min = float(c.min())
        ax.plot(ths, c, color=col, lw=2.0, label=f"Cost(FN)={ratio}x Cost(FP) (OOF opt t={t_opt:.3f})")
        ax.axvline(t_opt, color=col, ls="--", lw=1.1, alpha=0.85)
        ax.scatter([t_opt], [c_min], color=col, s=36, zorder=5)
    ax.axvline(0.50, color="#333333", ls=":", lw=1.3, label="Default threshold t=0.50")
    ax.set_xlabel("Decision threshold $t$")
    ax.set_ylabel("OOF expected cost per customer (units of Cost(FP))")
    ax.set_title("Illustrative Cost-Sensitive Threshold Analysis (LR, 5-Fold OOF Train)")
    ax.set_xlim(0.05, 0.95)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    fig.tight_layout()
    save_fig(fig, "fig_q2_cost_curve")
    plt.close(fig)


def run_calibration_analysis(X_train, y_train, X_val, y_val, q2_params: dict) -> None:
    lr_p = {k.split("__")[-1]: v for k, v in q2_params["Logistic Regression"].items()}
    knn_p = {k.split("__")[-1]: v for k, v in q2_params["k-NN"].items()}
    nb_bins = q2_params["Categorical NB"]["pre__num__bin__n_bins"]
    nb_alpha = q2_params["Categorical NB"]["clf__alpha"]

    models = {
        "Logistic Regression": Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=5000, **lr_p))]),
        "k-NN": Pipeline([("pre", prep_onehot()), ("clf", KNeighborsClassifier(**knn_p))]),
        "Categorical NB": Pipeline([("pre", prep_categorical_nb(nb_bins)), ("shift", ShiftNonNegative()),
                                    ("clf", CategoricalNB(alpha=nb_alpha))]),
    }

    yv = y_val.to_numpy()
    cal_rows = []
    probs = {}
    for name, est in models.items():
        est.fit(X_train, y_train)
        p = est.predict_proba(X_val)[:, 1]
        probs[name] = p
        brier = float(brier_score_loss(yv, p))
        ece = compute_ece(yv, p, n_bins=10)
        cal_rows.append({
            "Model": name,
            "Brier score": brier,
            "10-bin ECE": ece,
            "Mean pred. prob.": float(p.mean()),
            "Observed churn rate": float(yv.mean()),
        })

    df_cal = pd.DataFrame(cal_rows)
    save_table(df_cal, "q2_calibration")
    save_both_tex(
        df_cal,
        "t_q2_calibration",
        fmt={c: "{:.4f}" for c in df_cal.columns[1:]},
        colspec="lrrrr",
        size=r"\footnotesize",
    )
    print("D8 Calibration:\n", df_cal.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))
    palette = {"Logistic Regression": BLUE, "k-NN": ORANGE, "Categorical NB": GREEN}
    markers = {"Logistic Regression": "o", "k-NN": "s", "Categorical NB": "^"}

    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
    for row in cal_rows:
        name = row["Model"]
        p = probs[name]
        frac_pos, mean_pred = calibration_curve(yv, p, n_bins=10, strategy="uniform")
        ax1.plot(
            mean_pred, frac_pos, marker=markers[name], ms=5.5, lw=1.8, color=palette[name],
            label=f"{name} (Brier={row['Brier score']:.3f}, ECE={row['10-bin ECE']:.3f})",
        )
    ax1.set_xlabel("Mean predicted churn probability")
    ax1.set_ylabel("Observed churn fraction")
    ax1.set_title("10-Bin Reliability Diagram (Validation)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    bins = np.linspace(0.0, 1.0, 21)
    for name in models:
        ax2.hist(
            probs[name], bins=bins, density=True, histtype="step", lw=2.0,
            color=palette[name], label=name,
        )
    ax2.axvline(0.50, color="#444444", ls=":", lw=1.1, label="Threshold t=0.50")
    ax2.set_xlabel("Predicted churn probability")
    ax2.set_ylabel("Density")
    ax2.set_title("Predicted Probability Distribution (Validation)")
    ax2.set_xlim(0.0, 1.0)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    save_fig(fig, "fig_q2_calibration")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    apply_plot_style()
    X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
    del X_test, y_test  # never touched in this diagnostic script
    q2_params = load_json("q2_summary")["best_params"]
    run_cost_analysis(X_train, y_train, X_val, y_val, q2_params)
    run_calibration_analysis(X_train, y_train, X_val, y_val, q2_params)
    print("Q2 extra diagnostic figures and tables written.")


if __name__ == "__main__":
    main()
