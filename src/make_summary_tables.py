"""Generate compact summary LaTeX tables strictly from saved results/tables/ and
results/artifacts/ files:
- t_q1_prep_matrix.tex: Model-family preprocessing matrix.
- t_q3_high_corr.tex & t_q3_vif.tex: Q3 multicollinearity diagnostics.
- t_q3_poly.tex: Q3 polynomial complexity (degrees 1-4, OLS vs. Ridge alpha=10).
- t_q4_rank_agreement.tex: Q4 impurity vs. permutation importance rank agreement.
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from common import TAB, load_json
from plot_style import REPORT_TAB, esc, write_latex_table


def make_q1_prep_matrix() -> None:
    prep_rows = [
        {
            "Model family": "Logistic Regression",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "StandardScaler",
            "Categorical encoding": "Most-freq + One-hot (46 cols; unknown=all-zero)",
            "Resampling / notes": "Class weights or train-only oversampling (Q2d)",
        },
        {
            "Model family": "Categorical NB",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "Quantile KBins (8 bins)",
            "Categorical encoding": "Most-freq + Ordinal + shift $+1$ (unknown=0)",
            "Resampling / notes": "None (Laplace $\\alpha=0.01$)",
        },
        {
            "Model family": "Gaussian NB (repr.)",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "StandardScaler",
            "Categorical encoding": "Most-freq + One-hot (46 cols; unknown=all-zero)",
            "Resampling / notes": "Controlled comparison; var\\_smoothing $=3.0$",
        },
        {
            "Model family": "$k$-NN",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "StandardScaler",
            "Categorical encoding": "Most-freq + One-hot (46 cols; unknown=all-zero)",
            "Resampling / notes": "None (Euclidean distance scale-sensitive)",
        },
        {
            "Model family": "Trees \\& Ensembles",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "None (monotone-inv.)",
            "Categorical encoding": "Most-freq + Ordinal (19 cols; unknown=$-1$)",
            "Resampling / notes": "None in Q5; balanced used in Q4 small tree",
        },
        {
            "Model family": "Q3 Regressors",
            "Numeric imputation": "Median (in-fold)",
            "Scaling / binning": "StdScaler (lin.) / None (trees)",
            "Categorical encoding": "One-hot (\\texttt{min\\_freq}=20; ISLAND grouped)",
            "Resampling / notes": "None (continuous target; quintile split)",
        },
    ]
    write_latex_table(
        pd.DataFrame(prep_rows),
        "t_q1_prep_matrix",
        colspec=r">{\raggedright\arraybackslash}p{2.5cm}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{2.5cm}>{\raggedright\arraybackslash}p{4.3cm}>{\raggedright\arraybackslash}p{3.9cm}",
        size=r"\scriptsize",
        raw_cols={"Model family", "Categorical encoding", "Resampling / notes"},
    )


def make_q3_summary_tables() -> None:
    q3 = load_json("q3_summary")
    hc_rows = [
        {"Feature A": a, "Feature B": b, "Pearson r": r}
        for a, b, r in q3["high_corr_pairs"]
    ]
    write_latex_table(
        pd.DataFrame(hc_rows),
        "t_q3_high_corr",
        fmt={"Pearson r": "{:+.3f}"},
        colspec="llr",
        size=r"\scriptsize",
    )

    size_block = {"total_rooms", "total_bedrooms", "population", "households"}
    geo_block = {"longitude", "latitude"}
    vif_rows = []
    for feat, val in sorted(q3["VIF"].items(), key=lambda kv: -kv[1]):
        if feat in size_block:
            grp = "Size block"
        elif feat in geo_block:
            grp = "Geographic"
        else:
            grp = "Other"
        vif_rows.append({"Predictor": feat, "Group": grp, "VIF": val})
    write_latex_table(
        pd.DataFrame(vif_rows),
        "t_q3_vif",
        fmt={"VIF": "{:.2f}"},
        colspec="llr",
        size=r"\scriptsize",
    )

    pc = q3["poly_curve"]
    poly_df = pd.DataFrame({
        "Degree": pc["degree"],
        "Features": pc["n_features"],
        "OLS train RMSE": pc["ols_train"],
        "OLS val RMSE": pc["ols_val"],
        r"Ridge ($\alpha=10$) val RMSE": pc["ridge10_val"],
        r"$\Delta$ val (Ridge $-$ OLS)": [r - o for r, o in zip(pc["ridge10_val"], pc["ols_val"])],
    })
    write_latex_table(
        poly_df,
        "t_q3_poly",
        fmt={
            "Degree": "{:.0f}",
            "Features": "{:.0f}",
            "OLS train RMSE": "{:,.0f}",
            "OLS val RMSE": "{:,.0f}",
            r"Ridge ($\alpha=10$) val RMSE": "{:,.0f}",
            r"$\Delta$ val (Ridge $-$ OLS)": "{:+,.0f}",
        },
        colspec="rrrrrr",
        size=r"\footnotesize",
        raw_cols={r"Ridge ($\alpha=10$) val RMSE", r"$\Delta$ val (Ridge $-$ OLS)"},
    )


def make_q4_rank_agreement() -> None:
    imp = pd.read_csv(TAB / "q4_importance_all.csv")
    q4_sum = load_json("q4_summary")["summary"]
    rank_rows = []
    for model in ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]:
        sub = imp[imp["model"] == model].copy()
        rho_calc = float(spearmanr(sub["impurity"], sub["perm_auc_drop"]).statistic)
        rho_saved = float(q4_sum[f"spearman_impurity_vs_perm_{model}"])
        assert abs(rho_calc - rho_saved) < 1e-6, f"Spearman mismatch for {model}: {rho_calc} vs {rho_saved}"

        sub["rank_imp"] = sub["impurity"].rank(ascending=False, method="min").astype(int)
        sub["rank_perm"] = sub["perm_auc_drop"].rank(ascending=False, method="min").astype(int)
        top1_imp = sub.sort_values("impurity", ascending=False)["feature"].iloc[0]
        top1_perm = sub.sort_values("perm_auc_drop", ascending=False)["feature"].iloc[0]
        top3_imp = set(sub.sort_values("impurity", ascending=False)["feature"].head(3))
        top3_perm = set(sub.sort_values("perm_auc_drop", ascending=False)["feature"].head(3))
        overlap3 = len(top3_imp & top3_perm)

        top5 = sub.sort_values("impurity", ascending=False).head(5).copy()
        top5["shift"] = (top5["rank_imp"] - top5["rank_perm"]).abs()
        worst = top5.sort_values("shift", ascending=False).iloc[0]
        if int(worst["shift"]) == 0:
            shift_note = "None (top-5 identical)"
        else:
            shift_note = rf"{esc(worst['feature'])} ({worst['rank_imp']} $\rightarrow$ {worst['rank_perm']})"

        rank_rows.append({
            "Model": model,
            r"Spearman $\rho$": rho_saved,
            "Top-1 (impurity)": top1_imp,
            "Top-1 (perm.)": top1_perm,
            "Top-3 overlap": f"{overlap3}/3",
            r"Largest top-5 shift (imp $\rightarrow$ perm)": shift_note,
        })
    write_latex_table(
        pd.DataFrame(rank_rows),
        "t_q4_rank_agreement",
        fmt={r"Spearman $\rho$": "{:.3f}"},
        colspec="lrllcl",
        size=r"\scriptsize",
        raw_cols={r"Spearman $\rho$", r"Largest top-5 shift (imp $\rightarrow$ perm)"},
    )


def main() -> None:
    make_q1_prep_matrix()
    make_q3_summary_tables()
    make_q4_rank_agreement()
    print("Summary LaTeX tables written to", REPORT_TAB)


if __name__ == "__main__":
    main()
