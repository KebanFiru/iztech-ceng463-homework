"""Question 5 extra statistical and sensitivity checks (training CV & saved MCDA only):
- D12: Nadeau-Bengio (2003) corrected resampled t-test over 5x3 repeated
  stratified CV folds (J=15, n_val/n_train = 1/4, df=14) with Holm-Bonferroni
  adjusted p-values comparing LR against all 6 remaining candidates.
- D13: Rank-based MCDA normalisation sensitivity check on saved q5_mcda.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

import q5_candidates as qc
from common import N_JOBS, SEED, TAB, load_json, save_table, set_seed, telco_split
from plot_style import write_latex_table


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def holm_adjust(p_vals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = (m - k) * p_vals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def run_nadeau_bengio() -> None:
    X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
    del X_val, X_test, y_val, y_test  # training CV only

    frozen = load_json("frozen_candidates")
    cands = qc.build(frozen)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    cv_saved = pd.read_csv(TAB / "q5_cv_variation.csv").set_index("model")
    fold_scores = {}
    for name, est in cands.items():
        res = cross_validate(est, X_train, y_train, cv=rcv, scoring="f1_macro", n_jobs=N_JOBS)
        fold_scores[name] = res["test_score"]
        assert abs(fold_scores[name].mean() - float(cv_saved.loc[name, "cv_macro_f1_mean"])) < 1e-4, (
            f"5x3 CV mismatch for {name}"
        )

    leader = "Logistic Regression"
    j_folds = len(fold_scores[leader])  # 15
    ratio = 1.0 / 4.0  # 5-fold CV => n_val / n_train = 1/4
    df_t = j_folds - 1

    rows = []
    for name in cands:
        if name == leader:
            continue
        diff = fold_scores[leader] - fold_scores[name]
        mean_d = float(diff.mean())
        s2_d = float(diff.var(ddof=1))
        var_corr = (1.0 / j_folds + ratio) * s2_d
        t_stat = mean_d / np.sqrt(var_corr)
        p_raw = float(2.0 * student_t.sf(abs(t_stat), df=df_t))
        rows.append({
            "Comparison": f"LR - {name}",
            "Mean diff (F1)": mean_d,
            "Fold sd(diff)": float(np.sqrt(s2_d)),
            "Corr. SE": float(np.sqrt(var_corr)),
            "t (df=14)": float(t_stat),
            "p-value": p_raw,
        })

    df_nb = pd.DataFrame(rows)
    df_nb["Holm p-value"] = holm_adjust(df_nb["p-value"].to_numpy())
    df_nb = df_nb.sort_values("p-value").reset_index(drop=True)

    save_table(df_nb, "q5_nadeau_bengio")
    save_both_tex(
        df_nb,
        "t_q5_nadeau_bengio",
        fmt={
            "Mean diff (F1)": "{:+.4f}",
            "Fold sd(diff)": "{:.4f}",
            "Corr. SE": "{:.4f}",
            "t (df=14)": "{:+.3f}",
            "p-value": "{:.4f}",
            "Holm p-value": "{:.4f}",
        },
        colspec="lrrrrrr",
        size=r"\scriptsize",
    )
    print("D12 Nadeau-Bengio corrected t-test:\n", df_nb.to_string(index=False))


def run_rank_mcda_check() -> None:
    crit = pd.read_csv(TAB / "q5_mcda.csv")
    n = len(crit)

    def rank_norm(x: np.ndarray, higher_better: bool = True) -> np.ndarray:
        vals = np.asarray(x, dtype=float)
        if not higher_better:
            vals = -vals
        # average ranks from 1 (worst) to n (best), mapped to [0, 1]
        r = rankdata(vals, method="average")
        return (r - 1.0) / (n - 1.0)

    log_cost = np.log10(crit["train_s"]) + np.log10(crit["infer_ms_per_1k"])
    rn = pd.DataFrame({
        "performance": rank_norm(crit["perf_cv_macro_f1"], True),
        "stability": rank_norm(crit["stability_cv_sd"], False),
        "robustness": rank_norm(crit["robust_mean_f1_noise"], True),
        "interpretability": rank_norm(crit["interpretability_1to5"], True),
        "cost": rank_norm(log_cost, False),
        "implementation": rank_norm(crit["impl_simplicity_1to5"], True),
    })

    weights = {
        "performance": 0.40,
        "stability": 0.10,
        "robustness": 0.20,
        "interpretability": 0.15,
        "cost": 0.10,
        "implementation": 0.05,
    }
    w = pd.Series(weights)

    out = pd.DataFrame({
        "Model": crit["model"],
        "Min-max score": crit["weighted_score"],
        "Min-max rank": crit["weighted_score"].rank(ascending=False, method="min").astype(int),
        "Rank-norm score": (rn * w).sum(axis=1),
    })
    out["Rank-norm rank"] = out["Rank-norm score"].rank(ascending=False, method="min").astype(int)
    out["Score diff"] = out["Rank-norm score"] - out["Min-max score"]
    out = out.sort_values("Rank-norm score", ascending=False).reset_index(drop=True)

    save_table(out, "q5_mcda_rank_norm")
    save_both_tex(
        out,
        "t_q5_mcda_rank_norm",
        fmt={
            "Min-max score": "{:.3f}",
            "Min-max rank": "{:.0f}",
            "Rank-norm score": "{:.3f}",
            "Rank-norm rank": "{:.0f}",
            "Score diff": "{:+.3f}",
        },
        colspec="lrrrrr",
        size=r"\footnotesize",
    )
    print("D13 Rank-based MCDA check:\n", out.to_string(index=False))


def main() -> None:
    set_seed(SEED)
    run_nadeau_bengio()
    run_rank_mcda_check()


if __name__ == "__main__":
    main()
