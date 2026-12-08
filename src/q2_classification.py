"""Question 2 - fundamental classifiers, tuning, metrics, imbalance study and
validation error analysis on the Telco churn split."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (save_fig, slug, CLASS_NAMES, FIG, N_JOBS, SEED, ShiftNonNegative,
                    Timer, TrainOnlyOversampler, cv_splitter, prep_categorical_nb,
                    prep_onehot, save_json, save_table, set_seed, telco_split)

set_seed()
X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
del X_test, y_test  # never touched in this script
cv = cv_splitter()

models = {
    "Dummy (majority)": (
        Pipeline([("pre", prep_onehot()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        {}),
    "Logistic Regression": (
        Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=5000))]),
        {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
         "clf__class_weight": [None, "balanced"]}),
    "Categorical NB": (
        Pipeline([("pre", prep_categorical_nb()), ("shift", ShiftNonNegative()),
                  ("clf", CategoricalNB())]),
        {"pre__num__bin__n_bins": [3, 5, 8, 12],
         "clf__alpha": [0.01, 0.1, 0.5, 1.0, 3.0]}),
    "Gaussian NB (one-hot repr.)": (
        Pipeline([("pre", prep_onehot()), ("clf", GaussianNB())]),
        {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]}),
    "k-NN": (
        Pipeline([("pre", prep_onehot()), ("clf", KNeighborsClassifier())]),
        {"clf__n_neighbors": [1, 3, 5, 11, 21, 31, 51, 75, 101],
         "clf__weights": ["uniform", "distance"],
         "clf__p": [1, 2]}),
}

fitted, cv_tables, rows, best_params = {}, {}, [], {}
for name, (pipe, grid) in models.items():
    gs = GridSearchCV(pipe, grid or {"clf__strategy": ["most_frequent"]},
                      scoring={"f1_macro": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc"},
                      refit="f1_macro", cv=cv, n_jobs=N_JOBS, return_train_score=True)
    with Timer() as t:
        gs.fit(X_train, y_train)
    res = pd.DataFrame(gs.cv_results_)
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_train_f1_macro", "mean_test_f1_macro", "std_test_f1_macro",
        "mean_test_accuracy", "mean_test_roc_auc", "rank_test_f1_macro"]
    res = res[keep].sort_values("rank_test_f1_macro")
    res.columns = [c.replace("param_", "").replace("clf__", "").replace("pre__num__bin__", "") for c in res.columns]
    res.to_csv(FIG.parent / "tables" / f"q2_grid_{slug(name)}.csv", index=False)
    cv_tables[name] = res
    fitted[name] = gs.best_estimator_
    best_params[name] = {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in gs.best_params_.items()}
    rows.append({"model": name, "best_params": str(best_params[name]).replace("clf__", "").replace("pre__num__bin__", ""),
                 "cv_macro_f1": gs.best_score_,
                 "cv_macro_f1_std": gs.cv_results_["std_test_f1_macro"][gs.best_index_],
                 "grid_size": len(res), "search_seconds": t.seconds})

tune = pd.DataFrame(rows)
save_table(tune, "q2_tuning_summary")
print(tune.to_string())

# -------------------------------------------------- (c) validation metrics
metric_rows, per_class_rows, probas = [], [], {}
for name, est in fitted.items():
    pred = est.predict(X_val)
    proba = est.predict_proba(X_val)[:, 1]
    probas[name] = proba
    rep = classification_report(y_val, pred, output_dict=True, zero_division=0)
    metric_rows.append({
        "model": name,
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": f1_score(y_val, pred, average="macro"),
        "roc_auc": roc_auc_score(y_val, proba),
        "pr_auc": average_precision_score(y_val, proba),
        "churn_recall": rep["1"]["recall"],
    })
    for k, cname in enumerate(CLASS_NAMES):
        r = rep[str(k)]
        per_class_rows.append({"model": name, "class": cname, "precision": r["precision"],
                               "recall": r["recall"], "f1": r["f1-score"], "support": int(r["support"])})
val_metrics = pd.DataFrame(metric_rows)
per_class = pd.DataFrame(per_class_rows)
save_table(val_metrics, "q2_val_metrics")
save_table(per_class, "q2_val_per_class")
print(val_metrics.to_string())

fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
for ax, (name, est) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_val, est.predict(X_val))
    ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=9)
fig.tight_layout()
save_fig(fig, "q2_confusion_matrices")
plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
for name, pr in probas.items():
    fpr, tpr, _ = roc_curve(y_val, pr)
    a1.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_val, pr):.3f})")
    p, r, _ = precision_recall_curve(y_val, pr)
    a2.plot(r, p, label=f"{name} ({average_precision_score(y_val, pr):.3f})")
a1.plot([0, 1], [0, 1], "k:", lw=.8)
a2.axhline(y_val.mean(), color="k", ls=":", lw=.8)
a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (validation)")
a2.set(xlabel="Recall (Churn)", ylabel="Precision (Churn)", title="Precision-Recall (validation)")
a1.legend(fontsize=7)
a2.legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q2_roc_pr")
plt.close(fig)

# hyperparameter sensitivity plots
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
r = cv_tables["Logistic Regression"].copy()
r["class_weight"] = r["class_weight"].fillna("None").astype(str)
for cw in ["None", "balanced"]:
    g = r[r["class_weight"] == cw].sort_values("C")
    axes[0].errorbar(g["C"].astype(float), g["mean_test_f1_macro"], yerr=g["std_test_f1_macro"],
                     marker="o", capsize=3, label=f"class_weight={cw}")
axes[0].set_xscale("log")
axes[0].set(xlabel="C (inverse regularisation)", ylabel="CV Macro-F1", title="Logistic Regression")
axes[0].legend(fontsize=8)
r = cv_tables["Categorical NB"].copy()
for nb, g in r.groupby("n_bins"):
    g = g.sort_values("alpha")
    axes[1].plot(g["alpha"].astype(float), g["mean_test_f1_macro"], marker="o", label=f"n_bins={nb}")
axes[1].set_xscale("log")
axes[1].set(xlabel="alpha (Laplace smoothing)", title="Categorical NB")
axes[1].legend(fontsize=8)
r = cv_tables["k-NN"].copy()
for (w, pp), g in r.groupby(["weights", "p"]):
    g = g.sort_values("n_neighbors")
    axes[2].plot(g["n_neighbors"].astype(int), g["mean_test_f1_macro"], marker="o", label=f"{w}, p={pp}")
    if (w, pp) == ("uniform", 2):
        axes[2].plot(g["n_neighbors"].astype(int), g["mean_train_f1_macro"], ls="--", color="grey",
                     label="train (uniform, p=2)")
axes[2].set(xlabel="k (n_neighbors)", title="k-NN")
axes[2].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q2_hyperparameter_curves")
plt.close(fig)

# ------------------------------------------------- (d) class imbalance study
imb_rows = []


def eval_variant(model_name, variant, est):
    with Timer() as t:
        est.fit(X_train, y_train)
    pred = est.predict(X_val)
    proba = est.predict_proba(X_val)[:, 1]
    cm = confusion_matrix(y_val, pred)
    imb_rows.append({"model": model_name, "variant": variant,
                     "accuracy": accuracy_score(y_val, pred),
                     "macro_f1": f1_score(y_val, pred, average="macro"),
                     "recall_no": cm[0, 0] / cm[0].sum(), "recall_churn": cm[1, 1] / cm[1].sum(),
                     "FN (missed churners)": int(cm[1, 0]), "FP": int(cm[0, 1]),
                     "pr_auc": average_precision_score(y_val, proba)})


lr_best = fitted["Logistic Regression"]
C = lr_best.named_steps["clf"].C
base_lr = Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(C=C, max_iter=5000))])
eval_variant("Logistic Regression", "none", clone(base_lr))
eval_variant("Logistic Regression", "class_weight=balanced",
             clone(base_lr).set_params(clf__class_weight="balanced"))
eval_variant("Logistic Regression", "train-only random oversampling",
             Pipeline([("pre", prep_onehot()),
                       ("clf", TrainOnlyOversampler(LogisticRegression(C=C, max_iter=5000)))]))
# threshold moving chosen on out-of-fold TRAIN probabilities (no validation labels used)
oof = cross_val_predict(clone(base_lr), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
ths = np.linspace(0.05, 0.95, 91)
oof_f1 = [f1_score(y_train, (oof >= t).astype(int), average="macro") for t in ths]
t_star = float(ths[int(np.argmax(oof_f1))])
m = clone(base_lr).fit(X_train, y_train)
proba = m.predict_proba(X_val)[:, 1]
pred = (proba >= t_star).astype(int)
cm = confusion_matrix(y_val, pred)
imb_rows.append({"model": "Logistic Regression", "variant": f"threshold moving (t={t_star:.2f}, from OOF)",
                 "accuracy": accuracy_score(y_val, pred), "macro_f1": f1_score(y_val, pred, average="macro"),
                 "recall_no": cm[0, 0] / cm[0].sum(), "recall_churn": cm[1, 1] / cm[1].sum(),
                 "FN (missed churners)": int(cm[1, 0]), "FP": int(cm[0, 1]),
                 "pr_auc": average_precision_score(y_val, proba)})

knn_best = fitted["k-NN"]
kp = {k: v for k, v in knn_best.named_steps["clf"].get_params().items()
      if k in ("n_neighbors", "weights", "p")}
eval_variant("k-NN", "none", Pipeline([("pre", prep_onehot()), ("clf", KNeighborsClassifier(**kp))]))
eval_variant("k-NN", "train-only random oversampling",
             Pipeline([("pre", prep_onehot()), ("clf", TrainOnlyOversampler(KNeighborsClassifier(**kp)))]))
nbp = fitted["Categorical NB"]
eval_variant("Categorical NB", "none", clone(nbp))
eval_variant("Categorical NB", "train-only random oversampling",
             Pipeline([("pre", clone(nbp.named_steps["pre"])), ("shift", ShiftNonNegative()),
                       ("clf", TrainOnlyOversampler(clone(nbp.named_steps["clf"])))]))
eval_variant("Dummy (majority)", "none", clone(fitted["Dummy (majority)"]))
imb = pd.DataFrame(imb_rows)
save_table(imb, "q2_imbalance")
print(imb.to_string())

fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.plot(ths, oof_f1, label="OOF Macro-F1 (train)")
val_curve = [f1_score(y_val, (proba >= t).astype(int), average="macro") for t in ths]
ax.plot(ths, val_curve, label="Validation Macro-F1 (diagnostic only)", ls="--")
ax.axvline(t_star, color="k", ls=":", lw=.8)
ax.set(xlabel="decision threshold on P(churn)", ylabel="Macro-F1", title="LR (unweighted): threshold effect")
ax.legend(fontsize=8)
fig.tight_layout()
save_fig(fig, "q2_threshold_curve")
plt.close(fig)

# -------------------------------------------- (e) validation error analysis
finalist = tune.loc[tune.model.isin(["Logistic Regression", "Categorical NB", "k-NN"])] \
    .sort_values("cv_macro_f1", ascending=False).iloc[0]["model"]
est = fitted[finalist]
pv = est.predict_proba(X_val)[:, 1]
pred = est.predict(X_val)
ev = X_val.copy()
ev["y_true"], ev["y_pred"], ev["p_churn"] = y_val.to_numpy(), pred, pv
ev["error"] = np.where(ev.y_true == ev.y_pred, "correct",
                       np.where(ev.y_true == 1, "FN", "FP"))
ev["tenure_bin"] = pd.cut(ev.tenure, [-1, 6, 12, 24, 48, 72],
                          labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
seg_rows = []
for col in ["Contract", "InternetService", "tenure_bin", "PaymentMethod"]:
    for lvl, g in ev.groupby(col, observed=True):
        seg_rows.append({"feature": col, "level": str(lvl), "n": len(g),
                         "churn_rate": g.y_true.mean(), "error_rate": (g.error != "correct").mean(),
                         "FN": int((g.error == "FN").sum()), "FP": int((g.error == "FP").sum())})
seg = pd.DataFrame(seg_rows)
save_table(seg, "q2_error_segments")

show_cols = ["customerID", "tenure", "Contract", "InternetService", "PaymentMethod",
             "MonthlyCharges", "TechSupport", "OnlineSecurity", "y_true", "p_churn", "error"]
fn = ev[ev.error == "FN"].sort_values("p_churn").head(7)
fp = ev[ev.error == "FP"].sort_values("p_churn", ascending=False).head(7)
borderline = ev[(ev.error != "correct")].assign(d=lambda d: (d.p_churn - .5).abs()).sort_values("d").head(3)
cases = pd.concat([fn.assign(group="confident FN"), fp.assign(group="confident FP"),
                   borderline.assign(group="borderline")])[["group"] + show_cols]
save_table(cases, "q2_error_cases", float_fmt="%.3f")
err_summary = {
    "finalist": finalist,
    "n_val_errors": int((ev.error != "correct").sum()),
    "n_FN": int((ev.error == "FN").sum()), "n_FP": int((ev.error == "FP").sum()),
    "FN_contract_share": ev[ev.error == "FN"].Contract.value_counts(normalize=True).round(3).to_dict(),
    "FP_contract_share": ev[ev.error == "FP"].Contract.value_counts(normalize=True).round(3).to_dict(),
    "FN_median_tenure": float(ev[ev.error == "FN"].tenure.median()),
    "FP_median_tenure": float(ev[ev.error == "FP"].tenure.median()),
    "FP_fiber_share": float((ev[ev.error == "FP"].InternetService == "Fiber optic").mean()),
    "FN_no_internet_or_dsl_share": float((ev[ev.error == "FN"].InternetService != "Fiber optic").mean()),
    "FP_echeck_share": float((ev[ev.error == "FP"].PaymentMethod == "Electronic check").mean()),
    "pchurn_FN_median": float(ev[ev.error == "FN"].p_churn.median()),
    "pchurn_FP_median": float(ev[ev.error == "FP"].p_churn.median()),
}
print(err_summary)
fig, ax = plt.subplots(figsize=(6, 3.4))
for lbl, g in ev.groupby("y_true"):
    ax.hist(g.p_churn, bins=30, alpha=.6, label=CLASS_NAMES[lbl])
ax.axvline(.5, color="k", ls=":")
ax.set(xlabel=f"{finalist}: P(churn) on validation", ylabel="count")
ax.legend()
fig.tight_layout()
save_fig(fig, "q2_score_distribution")
plt.close(fig)

save_json({"best_params": best_params, "finalist": finalist, "oof_threshold": t_star,
           "error_summary": err_summary}, "q2_summary")
