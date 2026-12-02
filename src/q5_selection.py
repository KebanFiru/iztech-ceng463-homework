"""Question 5 (a)-(d) - CV variation, robustness, paired bootstrap, multi-criteria
selection. Ends by FREEZING the candidates and the selection rule.
The test set is NOT loaded here; see q5_final_test.py for the single test run."""
from __future__ import annotations

import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (save_fig, slug, NUMERIC, N_JOBS, SEED, FIG, ShiftNonNegative, Timer,
                    load_json, prep_categorical_nb, prep_onehot, prep_ordinal,
                    save_json, save_table, set_seed, telco_split)

set_seed()
X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
del X_test, y_test  # not used before the freeze
q2, q4 = load_json("q2_summary")["best_params"], load_json("q4_summary")["best_params"]


import q5_candidates as qc  # noqa: E402

CANDIDATES = qc.build({"params_q2": q2, "params_q4": q4})
FAMILY = qc.FAMILY
nb_bins = q2["Categorical NB"]["pre__num__bin__n_bins"]

# ------------------------------------------------------- (a) CV variation
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
rows, fold_scores = [], {}
for name, est in CANDIDATES.items():
    r = cross_validate(est, X_train, y_train, cv=rcv, scoring={"f1": "f1_macro", "auc": "roc_auc"}, n_jobs=N_JOBS)
    fold_scores[name] = r["test_f1"]
    rows.append({"model": name, "family": FAMILY[name],
                 "cv_macro_f1_mean": r["test_f1"].mean(), "cv_macro_f1_std": r["test_f1"].std(ddof=1),
                 "cv_macro_f1_min": r["test_f1"].min(), "cv_macro_f1_max": r["test_f1"].max(),
                 "cv_auc_mean": r["test_auc"].mean(), "cv_auc_std": r["test_auc"].std(ddof=1)})
cvtab = pd.DataFrame(rows)
save_table(cvtab, "q5_cv_variation")
print(cvtab.to_string())
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.boxplot(list(fold_scores.values()), tick_labels=[n.replace(" ", "\n") for n in fold_scores], showmeans=True)
ax.set(ylabel="Macro-F1 per fold", title="5x3 repeated stratified CV on TRAIN (15 folds)")
fig.tight_layout()
save_fig(fig, "q5_cv_boxplot")
plt.close(fig)

# fit all candidates once on TRAIN; measure cost
fitted, cost = {}, {}
for name, est in CANDIDATES.items():
    m = clone(est)
    with Timer() as tt:
        m.fit(X_train, y_train)
    inf = []
    for _ in range(5):
        with Timer() as ti:
            m.predict_proba(X_val)
        inf.append(ti.seconds)
    fitted[name] = m
    cost[name] = {"train_s": tt.seconds, "infer_ms_per_1k": 1e6 * np.median(inf) / len(X_val)}
val_pred = {n: m.predict(X_val) for n, m in fitted.items()}
val_proba = {n: m.predict_proba(X_val)[:, 1] for n, m in fitted.items()}
yv = y_val.to_numpy()

# ----------------------------------------------------- (b) robustness
sd = X_train[NUMERIC].std()
severities = [0.0, 0.1, 0.25, 0.5, 1.0]
miss_rates = [0.0, 0.1, 0.3, 0.5]
N_DRAWS = 5
base_noise = [np.random.default_rng(SEED + 100 + k).normal(size=(len(X_val), len(NUMERIC))) for k in range(N_DRAWS)]
base_mask = [np.random.default_rng(SEED + 200 + k).random(size=X_val.shape) for k in range(N_DRAWS)]


def noisy(sev, k):
    Xp = X_val.copy()
    vals = Xp[NUMERIC].to_numpy(dtype=float) + sev * base_noise[k] * sd.to_numpy()
    Xp[NUMERIC] = np.clip(vals, 0, None)  # charges/tenure cannot be negative
    return Xp


def masked(rate, k):
    Xp = X_val.copy().astype(object)
    cols = [c for c in Xp.columns if c != "customerID"]
    M = base_mask[k][:, :len(cols)] < rate
    for j, c in enumerate(cols):
        Xp.loc[M[:, j], c] = np.nan
    for c in NUMERIC:
        Xp[c] = Xp[c].astype(float)
    return Xp


rob_rows = []
for scen, levels, fn in [("numeric Gaussian noise (x SD)", severities, noisy),
                         ("missing-cell rate (MCAR)", miss_rates, masked)]:
    for lvl in levels:
        perturbed = [fn(lvl, k) for k in range(N_DRAWS)]  # identical inputs for every model
        for name, m in fitted.items():
            f1s = [f1_score(yv, m.predict(Xp), average="macro") for Xp in perturbed]
            rob_rows.append({"scenario": scen, "severity": lvl, "model": name,
                             "macro_f1_mean": np.mean(f1s), "macro_f1_sd": np.std(f1s)})
rob = pd.DataFrame(rob_rows)
rob.to_csv(FIG.parent / "tables" / "q5_robustness_long.csv", index=False)
wide = rob.pivot_table(index=["scenario", "model"], columns="severity", values="macro_f1_mean").reset_index()
wide.columns = [str(c) for c in wide.columns]
save_table(wide, "q5_robustness")
print(wide.to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (scen, d) in zip(axes, rob.groupby("scenario", sort=False)):
    for name, g in d.groupby("model", sort=False):
        ax.errorbar(g.severity, g.macro_f1_mean, yerr=g.macro_f1_sd, marker="o", capsize=2, label=name)
    ax.set(xlabel=scen, ylabel="validation Macro-F1", title=scen)
axes[0].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q5_robustness")
plt.close(fig)

# robustness score: mean Macro-F1 over noise severities > 0, relative to clean
rs = rob[(rob.scenario.str.startswith("numeric")) & (rob.severity > 0)].groupby("model").macro_f1_mean.mean()
clean = rob[(rob.scenario.str.startswith("numeric")) & (rob.severity == 0)].set_index("model").macro_f1_mean
rel_drop = ((clean - rob[(rob.scenario.str.startswith("numeric")) & (rob.severity == 1.0)]
             .set_index("model").macro_f1_mean) / clean)

# ------------------------------------------------ (c) paired bootstrap
ranked = cvtab.sort_values("cv_macro_f1_mean", ascending=False).model.tolist()
A, B = ranked[0], ranked[1]
B_RES = 10000
rng = np.random.default_rng(SEED)
n = len(yv)
d_f1, d_auc, fa, fb = [], [], [], []
for _ in range(B_RES):
    i = rng.integers(0, n, n)  # sampling unit: validation customer (row), paired across models
    a = f1_score(yv[i], val_pred[A][i], average="macro")
    b = f1_score(yv[i], val_pred[B][i], average="macro")
    fa.append(a), fb.append(b), d_f1.append(a - b)
    d_auc.append(roc_auc_score(yv[i], val_proba[A][i]) - roc_auc_score(yv[i], val_proba[B][i]))
d_f1, d_auc = np.array(d_f1), np.array(d_auc)
obs_f1 = f1_score(yv, val_pred[A], average="macro") - f1_score(yv, val_pred[B], average="macro")
obs_auc = roc_auc_score(yv, val_proba[A]) - roc_auc_score(yv, val_proba[B])
boot = {"model_A": A, "model_B": B, "resamples": B_RES, "unit": "validation customer (row), paired",
        "n_val": int(n),
        "obs_diff_macro_f1": obs_f1, "ci95_macro_f1": np.percentile(d_f1, [2.5, 97.5]).tolist(),
        "p_diff_le_0_f1": float((d_f1 <= 0).mean()),
        "obs_diff_auc": obs_auc, "ci95_auc": np.percentile(d_auc, [2.5, 97.5]).tolist(),
        "p_diff_le_0_auc": float((d_auc <= 0).mean()),
        "ci95_A_macro_f1": np.percentile(fa, [2.5, 97.5]).tolist(),
        "ci95_B_macro_f1": np.percentile(fb, [2.5, 97.5]).tolist()}
# all pairwise vs the CV leader (for context)
pair_rows = []
for other in ranked[1:]:
    rng2 = np.random.default_rng(SEED)
    dd = []
    for _ in range(2000):
        i = rng2.integers(0, n, n)
        dd.append(f1_score(yv[i], val_pred[A][i], average="macro") - f1_score(yv[i], val_pred[other][i], average="macro"))
    pair_rows.append({"A": A, "B": other,
                      "obs_diff": f1_score(yv, val_pred[A], average="macro") - f1_score(yv, val_pred[other], average="macro"),
                      "ci_lo": np.percentile(dd, 2.5), "ci_hi": np.percentile(dd, 97.5)})
save_table(pd.DataFrame(pair_rows), "q5_pairwise_bootstrap")
print(boot)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(d_f1, bins=60, color="#8172B2")
ax.axvline(0, color="k")
for q in boot["ci95_macro_f1"]:
    ax.axvline(q, color="r", ls="--")
ax.set(xlabel=f"Macro-F1({A}) - Macro-F1({B})", ylabel="bootstrap count",
       title=f"Paired bootstrap on validation, B={B_RES}")
fig.tight_layout()
save_fig(fig, "q5_bootstrap")
plt.close(fig)

# ---------------------------------------------- (d) multi-criteria selection
# ordinal expert scores (1-5), justified in the report
INTERP = {"Logistic Regression": 5, "Decision Tree": 4, "Categorical NB": 4, "k-NN": 2,
          "AdaBoost": 2, "Random Forest": 2, "Gradient Boosting": 2}
IMPL = {"Logistic Regression": 5, "Categorical NB": 3, "k-NN": 4, "Decision Tree": 5,
        "Random Forest": 4, "AdaBoost": 4, "Gradient Boosting": 3}
crit = pd.DataFrame({
    "model": list(CANDIDATES),
    "perf_cv_macro_f1": cvtab.set_index("model").cv_macro_f1_mean.reindex(list(CANDIDATES)).to_numpy(),
    "stability_cv_sd": cvtab.set_index("model").cv_macro_f1_std.reindex(list(CANDIDATES)).to_numpy(),
    "robust_mean_f1_noise": rs.reindex(list(CANDIDATES)).to_numpy(),
    "interpretability_1to5": [INTERP[m] for m in CANDIDATES],
    "train_s": [cost[m]["train_s"] for m in CANDIDATES],
    "infer_ms_per_1k": [cost[m]["infer_ms_per_1k"] for m in CANDIDATES],
    "impl_simplicity_1to5": [IMPL[m] for m in CANDIDATES],
})


def mm(x, higher_better=True):
    x = np.asarray(x, float)
    z = (x - x.min()) / (x.max() - x.min() + 1e-12)
    return z if higher_better else 1 - z


norm = pd.DataFrame({
    "performance": mm(crit.perf_cv_macro_f1),
    "stability": mm(crit.stability_cv_sd, False),
    "robustness": mm(crit.robust_mean_f1_noise),
    "interpretability": mm(crit.interpretability_1to5),
    "cost": mm(np.log10(crit.train_s) + np.log10(crit.infer_ms_per_1k), False),
    "implementation": mm(crit.impl_simplicity_1to5),
}, index=crit.model)
W = {"performance": 0.40, "stability": 0.10, "robustness": 0.20, "interpretability": 0.15,
     "cost": 0.10, "implementation": 0.05}
w = pd.Series(W)
crit["weighted_score"] = (norm * w).sum(1).to_numpy()
crit = crit.sort_values("weighted_score", ascending=False)
save_table(crit, "q5_mcda")
save_table(norm.reset_index(), "q5_mcda_normalised", float_fmt="%.3f")
winner = crit.iloc[0].model
print(crit.to_string())

sens_rows = []
for k in W:
    for factor in [0.0, 0.5, 1.5, 2.0]:
        w2 = w.copy()
        w2[k] *= factor
        w2 /= w2.sum()
        sc = (norm * w2).sum(1).sort_values(ascending=False)
        sens_rows.append({"criterion": k, "weight_factor": factor, "new_weight": w2[k],
                          "winner": sc.index[0], "runner_up": sc.index[1], "margin": sc.iloc[0] - sc.iloc[1]})
sens = pd.DataFrame(sens_rows)
save_table(sens, "q5_sensitivity_oat", float_fmt="%.3f")
rngd = np.random.default_rng(SEED)
wins = pd.Series(0, index=norm.index)
for _ in range(5000):
    wd = rngd.dirichlet(np.ones(len(W)))
    wins.loc[(norm * wd).sum(1).idxmax()] += 1
perf_led = pd.Series(0, index=norm.index)
for _ in range(5000):
    wd = rngd.dirichlet(np.ones(len(W)))
    wd = 0.4 * np.eye(len(W))[0] + 0.6 * wd  # performance weight >= 0.40
    perf_led.loc[(norm * wd).sum(1).idxmax()] += 1
dir_tab = pd.DataFrame({"model": wins.index, "win_share_uniform_dirichlet": wins.values / 5000,
                        "win_share_perf_weight_ge_0.4": perf_led.values / 5000})
save_table(dir_tab, "q5_sensitivity_dirichlet", float_fmt="%.3f")
print(sens.to_string())
print(dir_tab.to_string())

# --------------------------------------------------------------- FREEZE
frozen = {
    "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "seed": SEED,
    "fit_data": "TRAIN partition only (4,225 rows); identical pipelines to Q2/Q4",
    "candidates": {n: {"pipeline": str(p)} for n, p in CANDIDATES.items()},
    "params_q2": q2, "params_q4": q4, "nb_bins": nb_bins,
    "selection_rule": ("highest weighted MCDA score with base weights "
                       f"{W}; ties broken by CV Macro-F1 mean"),
    "selected_model": winner,
    "test_metrics_to_report": ["accuracy", "macro_f1", "roc_auc", "pr_auc", "per-class P/R/F1"],
}
save_json(frozen, "frozen_candidates")
save_json({"cost": cost, "bootstrap": boot, "rel_drop_noise_1sd": rel_drop.to_dict(),
           "robust_mean": rs.to_dict(), "winner": winner, "weights": W,
           "val_macro_f1": {n: f1_score(yv, p, average="macro") for n, p in val_pred.items()}},
          "q5_summary")
print("FROZEN. selected:", winner)
