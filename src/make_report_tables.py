"""Turns result CSVs/JSONs into compact LaTeX tables for report/main.tex.
Every number in the report tables comes from here (no hand transcription)."""
from __future__ import annotations

import json

import pandas as pd

from common import ART, ROOT, TAB

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s):
    return (str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            .replace("<", r"$<$").replace(">", r"$>$").replace("#", r"\#"))


def tab(df, name, fmt=None, colspec=None, size=r"\footnotesize"):
    fmt = fmt or {}
    cols = list(df.columns)
    colspec = colspec or ("l" + "r" * (len(cols) - 1))
    lines = [size, r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and pd.notna(v) and not isinstance(v, str):
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append("--" if pd.isna(v) else f"{v:.4f}")
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


rd = lambda n: pd.read_csv(TAB / f"{n}.csv")
J = lambda n: json.loads((ART / f"{n}.json").read_text())

# Q1
a = rd("q1_audit_table").fillna("")
tab(a[["column", "role", "dtype_raw", "missing", "unique", "note"]], "t_q1_audit",
    colspec=r"lllrr>{\raggedright\arraybackslash}p{8.2cm}", size=r"\scriptsize")
d = rd("q1_stratified_vs_random")
d.columns = ["setting", "sampling", "mean |dev| (pp)", "95th pct (pp)", "max (pp)"]
tab(d, "t_q1_strat", fmt={c: "{:.3f}" for c in d.columns[2:]})
l = rd("q1_leakage_demo")
l = l[["setting", "procedure", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_macro_f1_mean", "val_roc_auc_mean", "val_macro_f1_mean"]]
l.columns = ["setting", "procedure", "CV AUC", "sd", "CV Macro-F1", "Val AUC", "Val Macro-F1"]
tab(l, "t_q1_leak", fmt={c: "{:.3f}" for c in l.columns[2:]}, colspec=r">{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}p{5.4cm}rrrrr", size=r"\scriptsize")

# Q2
t = rd("q2_tuning_summary")
t = t[["model", "best_params", "cv_macro_f1", "cv_macro_f1_std", "grid_size", "search_seconds"]]
t.columns = ["model", "selected hyperparameters", "CV Macro-F1", "sd", "configs", "search (s)"]
tab(t, "t_q2_tune", fmt={"CV Macro-F1": "{:.4f}", "sd": "{:.4f}", "search (s)": "{:.1f}", "configs": "{:.0f}"},
    colspec=r"l>{\raggedright\arraybackslash}p{5.6cm}rrrr", size=r"\scriptsize")
v = rd("q2_val_metrics")
v.columns = ["model", "Accuracy", "Macro-F1", "ROC-AUC", "PR-AUC", "Recall (Churn)"]
tab(v, "t_q2_val", fmt={c: "{:.3f}" for c in v.columns[1:]})
pc = rd("q2_val_per_class")
pc = pc.pivot_table(index="model", columns="class", values=["precision", "recall", "f1"], sort=False)
pc.columns = [f"{b[:5]} {a[:4]}" for a, b in pc.columns]
pc = pc[[c for c in pc.columns if c.startswith("No")] + [c for c in pc.columns if c.startswith("Churn")]].reset_index()
pc.columns = ["model", "P (No)", "R (No)", "F1 (No)", "P (Churn)", "R (Churn)", "F1 (Churn)"] \
    if list(pc.columns[1:4]) == ["No ch prec", "No ch reca", "No ch f1"] else pc.columns
tab(pc, "t_q2_perclass", fmt={c: "{:.3f}" for c in pc.columns[1:]})
im = rd("q2_imbalance")
im.columns = ["model", "intervention", "Acc", "Macro-F1", "Recall No", "Recall Churn", "FN", "FP", "PR-AUC"]
tab(im, "t_q2_imb", fmt={**{c: "{:.3f}" for c in ["Acc", "Macro-F1", "Recall No", "Recall Churn", "PR-AUC"]},
                         "FN": "{:.0f}", "FP": "{:.0f}"}, colspec="llrrrrrrr", size=r"\scriptsize")
s = rd("q2_error_segments")
s.columns = ["feature", "level", "n", "churn rate", "error rate", "FN", "FP"]
tab(s, "t_q2_seg", fmt={"churn rate": "{:.3f}", "error rate": "{:.3f}", "n": "{:.0f}", "FN": "{:.0f}", "FP": "{:.0f}"},
    colspec="llrrrrr", size=r"\scriptsize")
c = rd("q2_error_cases")
c = c[["group", "customerID", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges",
       "OnlineSecurity", "TechSupport", "y_true", "p_churn"]]
c.columns = ["group", "ID", "ten.", "Contract", "Internet", "Payment", "MonthlyCh.", "OnlSec", "TechSup", "y", "P(churn)"]
tab(c, "t_q2_cases", fmt={"ten.": "{:.0f}", "MonthlyCh.": "{:.2f}", "y": "{:.0f}", "P(churn)": "{:.3f}"},
    colspec="lllllllllrr", size=r"\scriptsize")

# Q3
a = rd("q3_audit")
tab(a.fillna(""), "t_q3_audit", fmt={"min": "{:.2f}", "median": "{:.2f}", "max": "{:.2f}",
                                     "iqr_outliers": "{:.0f}", "missing": "{:.0f}", "unique": "{:.0f}"},
    size=r"\scriptsize")
t = rd("q3_tuning")
t.columns = ["model", "selected hyperparameters", "CV RMSE (USD)", "sd", "search (s)"]
t["selected hyperparameters"] = t["selected hyperparameters"].str.replace(r"np\.float64\((.*?)\)", r"\1", regex=True)
tab(t, "t_q3_tune", fmt={"CV RMSE (USD)": "{:,.0f}", "sd": "{:,.0f}", "search (s)": "{:.1f}"},
    colspec=r"l>{\raggedright\arraybackslash}p{5.5cm}rrr", size=r"\scriptsize")
v = rd("q3_val_metrics")
v.columns = ["model", "train RMSE", "val MAE", "val RMSE", "val R2"]
tab(v, "t_q3_val", fmt={"train RMSE": "{:,.0f}", "val MAE": "{:,.0f}", "val RMSE": "{:,.0f}", "val R2": "{:.3f}"})
co = rd("q3_coefficients")
tab(co, "t_q3_coef", fmt={c: "{:,.0f}" for c in co.columns[1:]}, size=r"\scriptsize")
b = rd("q3_bootstrap_coef")
b.columns = ["model", "feature", "mean coef", "bootstrap sd", "sign flips (%)"]
tab(b, "t_q3_boot", fmt={"mean coef": "{:,.0f}", "bootstrap sd": "{:,.0f}", "sign flips (%)": "{:.1f}"},
    size=r"\scriptsize")
r = rd("q3_top_residuals")
r.columns = ["lon", "lat", "age", "income", "ocean", "hh", "rooms/hh", "pers/hh", "actual", "pred RF", "pred Ridge", "resid RF"]
tab(r, "t_q3_resid", fmt={"lon": "{:.2f}", "lat": "{:.2f}", "age": "{:.0f}", "income": "{:.2f}", "hh": "{:.0f}",
                          "rooms/hh": "{:.2f}", "pers/hh": "{:.2f}", "actual": "{:,.0f}", "pred RF": "{:,.0f}",
                          "pred Ridge": "{:,.0f}", "resid RF": "{:,.0f}"}, size=r"\scriptsize")

# Q4
t = rd("q4_tuning")
t = t[["model", "configs", "best_params", "cv_macro_f1", "cv_macro_f1_std", "cv_train_macro_f1"]]
t.columns = ["model", "configs", "selected hyperparameters", "CV Macro-F1", "sd", "train Macro-F1"]
tab(t, "t_q4_tune", fmt={"configs": "{:.0f}", "CV Macro-F1": "{:.4f}", "sd": "{:.4f}", "train Macro-F1": "{:.4f}"},
    colspec=r"lr>{\raggedright\arraybackslash}p{6.3cm}rrr", size=r"\scriptsize")
cr = rd("q4_dt_criterion")
cr.columns = ["criterion", "best CV Macro-F1", "mean over all 256 configs", "best configuration"]
cr["best configuration"] = cr["best configuration"].str.replace("'criterion': '[a-z_]+', ", "", regex=True)
tab(cr, "t_q4_crit", fmt={"best CV Macro-F1": "{:.4f}", "mean over all 256 configs": "{:.4f}"},
    colspec=r"lrr>{\raggedright\arraybackslash}p{7cm}", size=r"\scriptsize")
lf = rd("q4_small_tree_leaves")
tab(lf, "t_q4_leaves", fmt={"leaf": "{:.0f}", "n_train": "{:.0f}", "n_val": "{:.0f}",
                            "churn_rate": "{:.3f}", "val_churn_rate": "{:.3f}"})
mf = rd("q4_rf_max_features_corr")
mf.columns = ["max_features", "tree corr.", "single-tree val F1", "forest train F1", "forest val F1", "forest val AUC"]
tab(mf, "t_q4_mf", fmt={"max_features": "{:.0f}", **{c: "{:.3f}" for c in mf.columns[1:]}})
cp = rd("q4_comparison")
cp.columns = ["model", "CV Macro-F1", "val Macro-F1", "val Acc", "val AUC", "train (s)", "infer (ms/1k)"]
tab(cp, "t_q4_comp", fmt={"CV Macro-F1": "{:.4f}", "val Macro-F1": "{:.4f}", "val Acc": "{:.4f}", "val AUC": "{:.4f}",
                          "train (s)": "{:.3f}", "infer (ms/1k)": "{:.1f}"})
it = rd("q4_importance_top")
it = it[it.model.isin(["Random Forest", "Gradient Boosting"])].groupby("model", sort=False).head(6)
it.columns = ["model", "feature", "impurity", "perm. AUC drop", "perm. sd", "rank imp.", "rank perm."]
tab(it, "t_q4_imp", fmt={"impurity": "{:.3f}", "perm. AUC drop": "{:.4f}", "perm. sd": "{:.4f}",
                         "rank imp.": "{:.0f}", "rank perm.": "{:.0f}"})
nz = rd("q4_noise_importance")
nz.columns = ["feature", "impurity", "perm. AUC drop", "rank (impurity)", "rank (perm.)"]
tab(nz, "t_q4_noise", fmt={"impurity": "{:.3f}", "perm. AUC drop": "{:.4f}", "rank (impurity)": "{:.0f}",
                           "rank (perm.)": "{:.0f}"})
g = J("q4_summary")["summary"]["grouped_perm_gb"]
gp = pd.DataFrame({"permuted column(s)": list(g), "val AUC drop": list(g.values())})
tab(gp, "t_q4_group", fmt={"val AUC drop": "{:.4f}"})

# Q5
cv = rd("q5_cv_variation")
cv.columns = ["model", "family", "mean", "sd", "min", "max", "AUC mean", "AUC sd"]
tab(cv, "t_q5_cv", fmt={c: "{:.4f}" for c in cv.columns[2:]})
rb = rd("q5_robustness")
noise = rb[rb.scenario.str.startswith("numeric")][["model", "0.0", "0.1", "0.25", "0.5", "1.0"]]
noise.columns = ["model", "s=0", "s=0.1", "s=0.25", "s=0.5", "s=1.0"]
tab(noise, "t_q5_noise", fmt={c: "{:.3f}" for c in noise.columns[1:]})
miss = rb[rb.scenario.str.startswith("missing")][["model", "0.0", "0.1", "0.3", "0.5"]]
miss.columns = ["model", "r=0", "r=0.1", "r=0.3", "r=0.5"]
tab(miss, "t_q5_miss", fmt={c: "{:.3f}" for c in miss.columns[1:]})
pw = rd("q5_pairwise_bootstrap")
pw.columns = ["A", "B", "observed diff.", "95% CI low", "95% CI high"]
tab(pw, "t_q5_pairs", fmt={c: "{:+.4f}" for c in pw.columns[2:]})
md = rd("q5_mcda")
md.columns = ["model", "CV F1", "CV sd", "robust F1", "interp.", "train (s)", "infer (ms/1k)", "impl.", "score"]
tab(md, "t_q5_mcda", fmt={"CV F1": "{:.4f}", "CV sd": "{:.4f}", "robust F1": "{:.4f}", "interp.": "{:.0f}",
                          "train (s)": "{:.3f}", "infer (ms/1k)": "{:.1f}", "impl.": "{:.0f}", "score": "{:.3f}"})
nm = rd("q5_mcda_normalised")
tab(nm, "t_q5_norm", fmt={c: "{:.3f}" for c in nm.columns[1:]})
oat = rd("q5_sensitivity_oat")
oat = oat[oat.weight_factor.isin([0.0, 0.5, 2.0])]
oat.columns = ["criterion", "factor", "new weight", "winner", "runner-up", "margin"]
tab(oat, "t_q5_oat", fmt={"factor": "{:.1f}", "new weight": "{:.3f}", "margin": "{:.3f}"}, size=r"\scriptsize")
dr = rd("q5_sensitivity_dirichlet")
dr.columns = ["model", "win share, Dirichlet(1)", "win share, perf. weight >= 0.4"]
tab(dr, "t_q5_dir", fmt={c: "{:.3f}" for c in dr.columns[1:]})
ft = rd("q5_final_test")
ft["selected"] = ft["selected"].map({True: "yes", False: ""})
ft = ft[["model", "selected", "accuracy", "macro_f1", "roc_auc", "pr_auc", "recall_churn", "precision_churn"]]
ft.columns = ["model", "selected", "Acc", "Macro-F1", "ROC-AUC", "PR-AUC", "Recall Churn", "Prec. Churn"]
tab(ft, "t_q5_test", fmt={c: "{:.4f}" for c in ft.columns[2:]})
print("tables written to", OUT)
