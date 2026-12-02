"""Question 4 - decision trees, bagging and boosting on the Telco churn split."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from common import (save_fig, slug, CATEGORICAL, FIG, N_JOBS, NUMERIC, SEED, Timer, cv_splitter,
                    load_json, prep_onehot, prep_ordinal, save_json, save_table,
                    set_seed, telco_split)

set_seed()
X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
del X_test, y_test
cv = cv_splitter()
S = {}
FEATS = NUMERIC + CATEGORICAL  # order produced by prep_ordinal

# ------------------------------------------------------------ (a)+(b) tuning
specs = {
    "Decision Tree": (
        Pipeline([("pre", prep_ordinal()), ("clf", DecisionTreeClassifier(random_state=SEED))]),
        {"clf__criterion": ["gini", "entropy", "log_loss"],
         "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
         "clf__min_samples_leaf": [1, 5, 20, 50],
         "clf__ccp_alpha": [0.0, 0.001, 0.003, 0.01],
         "clf__class_weight": [None, "balanced"]}),
    "Random Forest": (
        Pipeline([("pre", prep_ordinal()), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
        {"clf__n_estimators": [100, 300],
         "clf__max_depth": [6, 10, None],
         "clf__max_features": ["sqrt", 0.5, None],
         "clf__min_samples_leaf": [1, 5],
         "clf__class_weight": [None, "balanced"]}),
    "AdaBoost": (
        Pipeline([("pre", prep_ordinal()), ("clf", AdaBoostClassifier(random_state=SEED))]),
        {"clf__n_estimators": [50, 100, 200, 400],
         "clf__learning_rate": [0.05, 0.1, 0.5, 1.0]}),
    "Gradient Boosting": (
        Pipeline([("pre", prep_ordinal()), ("clf", GradientBoostingClassifier(random_state=SEED))]),
        {"clf__n_estimators": [50, 100, 200, 400],
         "clf__learning_rate": [0.01, 0.05, 0.1, 0.3],
         "clf__max_depth": [2, 3]}),
}
q2 = load_json("q2_summary")
lr_params = {k.replace("clf__", ""): v for k, v in q2["best_params"]["Logistic Regression"].items()}
specs["Logistic Regression (Q2 ref.)"] = (
    Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=5000))]),
    {f"clf__{k}": [v] for k, v in lr_params.items()})

fitted, grids, best_params, tune_rows = {}, {}, {}, []
for name, (pipe, grid) in specs.items():
    gs = GridSearchCV(pipe, grid, scoring={"f1_macro": "f1_macro", "roc_auc": "roc_auc"},
                      refit="f1_macro", cv=cv, n_jobs=N_JOBS, return_train_score=True)
    with Timer() as t:
        gs.fit(X_train, y_train)
    grids[name] = pd.DataFrame(gs.cv_results_)
    fitted[name] = gs.best_estimator_
    best_params[name] = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in gs.best_params_.items()}
    tune_rows.append({"model": name, "configs": len(grids[name]),
                      "best_params": str({k.replace("clf__", ""): v for k, v in best_params[name].items()}),
                      "cv_macro_f1": gs.best_score_,
                      "cv_macro_f1_std": grids[name]["std_test_f1_macro"][gs.best_index_],
                      "cv_train_macro_f1": grids[name]["mean_train_f1_macro"][gs.best_index_],
                      "search_s": t.seconds})
    g = grids[name]
    g[[c for c in g.columns if c.startswith("param_")] +
      ["mean_train_f1_macro", "mean_test_f1_macro", "std_test_f1_macro", "mean_test_roc_auc"]] \
        .to_csv(FIG.parent / "tables" / f"q4_grid_{slug(name)}.csv", index=False)
tune = pd.DataFrame(tune_rows)
save_table(tune, "q4_tuning")
print(tune.to_string())

# Gini vs entropy / log_loss
g = grids["Decision Tree"]
crit = (g.groupby("param_clf__criterion")
        .apply(lambda d: pd.Series({"best_cv_macro_f1": d.mean_test_f1_macro.max(),
                                    "mean_cv_macro_f1_all_configs": d.mean_test_f1_macro.mean(),
                                    "best_config": str(d.loc[d.mean_test_f1_macro.idxmax(), "params"])
                                    .replace("clf__", "")}), include_groups=False)
        .reset_index().rename(columns={"param_clf__criterion": "criterion"}))
save_table(crit, "q4_dt_criterion")
print(crit.to_string())
# effect of depth/leaf for the best criterion
bc = best_params["Decision Tree"]["clf__criterion"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
sub = g[(g.param_clf__criterion == bc) & (g.param_clf__ccp_alpha == 0.0) &
        (g.param_clf__class_weight.fillna("None").astype(str) == str(best_params["Decision Tree"]["clf__class_weight"]))]
for leaf, d in sub.groupby("param_clf__min_samples_leaf"):
    d = d.assign(depth=d.param_clf__max_depth.fillna(30).astype(float)).sort_values("depth")
    axes[0].plot(d.depth, d.mean_test_f1_macro, "o-", label=f"min_samples_leaf={leaf} (CV)")
    if leaf == 1:
        axes[0].plot(d.depth, d.mean_train_f1_macro, "k--", lw=.9, label="train, leaf=1")
axes[0].set(xlabel="max_depth (30 = unlimited)", ylabel="Macro-F1", title=f"Decision tree ({bc}, ccp_alpha=0)")
axes[0].legend(fontsize=7)
sub2 = g[(g.param_clf__criterion == bc) & (g.param_clf__max_depth.isna()) &
         (g.param_clf__class_weight.fillna("None").astype(str) == str(best_params["Decision Tree"]["clf__class_weight"]))]
for leaf, d in sub2.groupby("param_clf__min_samples_leaf"):
    d = d.sort_values("param_clf__ccp_alpha")
    axes[1].plot(d.param_clf__ccp_alpha.astype(float) + 1e-4, d.mean_test_f1_macro, "o-", label=f"leaf={leaf}")
axes[1].set_xscale("log")
axes[1].set(xlabel="ccp_alpha (+1e-4)", ylabel="CV Macro-F1", title="Cost-complexity pruning, unlimited depth")
axes[1].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q4_dt_complexity")
plt.close(fig)

# small interpretable tree (depth 3) for visualisation
small = Pipeline([("pre", prep_ordinal()),
                  ("clf", DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, criterion=bc,
                                                 class_weight="balanced", random_state=SEED))]).fit(X_train, y_train)
cat_maps = dict(zip(CATEGORICAL, small.named_steps["pre"].named_transformers_["cat"]
                    .named_steps["ord"].categories_))
S["small_tree_text"] = export_text(small.named_steps["clf"], feature_names=FEATS, show_weights=True)
S["category_codes"] = {k: list(map(str, v)) for k, v in cat_maps.items()}
S["small_tree_val_macro_f1"] = f1_score(y_val, small.predict(X_val), average="macro")
# raw (unweighted) counts per leaf on TRAIN for interpretation
leaf_id = small.named_steps["clf"].apply(small.named_steps["pre"].transform(X_train))
leaf_stats = (pd.DataFrame({"leaf": leaf_id, "y": y_train.to_numpy()})
              .groupby("leaf").y.agg(["size", "mean"]).rename(columns={"size": "n_train", "mean": "churn_rate"}))
leaf_val = small.named_steps["clf"].apply(small.named_steps["pre"].transform(X_val))
leaf_stats["n_val"] = pd.Series(leaf_val).value_counts()
leaf_stats["val_churn_rate"] = pd.DataFrame({"leaf": leaf_val, "y": y_val.to_numpy()}).groupby("leaf").y.mean()
leaf_stats = leaf_stats.reset_index()
save_table(leaf_stats, "q4_small_tree_leaves", float_fmt="%.3f")
fig, ax = plt.subplots(figsize=(16, 6.5))
plot_tree(small.named_steps["clf"], feature_names=FEATS, class_names=["No", "Churn"], filled=True,
          rounded=True, fontsize=8, ax=ax, impurity=True, proportion=False, node_ids=True)
fig.tight_layout()
save_fig(fig, "q4_small_tree")
plt.close(fig)
print(S["small_tree_text"])
print(leaf_stats)

# --------------------------------------------------------- (c) RF behaviour
pre_o = prep_ordinal().fit(X_train)
Xtr_o, Xva_o = pre_o.transform(X_train), pre_o.transform(X_val)
ytr, yva = y_train.to_numpy(), y_val.to_numpy()
rfp = {k.replace("clf__", ""): v for k, v in best_params["Random Forest"].items()}


def mf1(m, X, y):
    return f1_score(y, m.predict(X), average="macro")


fig, axes = plt.subplots(1, 3, figsize=(15, 3.7))
rf_curves = {}
# number of trees (OOB + validation) with best other params
ns = [1, 5, 10, 25, 50, 100, 200, 400, 800]
tr, va, oob = [], [], []
for n in ns:
    m = RandomForestClassifier(**{**rfp, "n_estimators": n}, oob_score=n >= 25, random_state=SEED,
                               n_jobs=N_JOBS).fit(Xtr_o, ytr)
    tr.append(mf1(m, Xtr_o, ytr))
    va.append(mf1(m, Xva_o, yva))
    oob.append(roc_auc_score(ytr, m.oob_decision_function_[:, 1]) if n >= 25 else np.nan)
rf_curves["n_estimators"] = {"n": ns, "train": tr, "val": va, "oob_auc": oob}
axes[0].plot(ns, tr, "o-", label="train")
axes[0].plot(ns, va, "s-", label="validation")
axes[0].set_xscale("log")
axes[0].set(xlabel="n_estimators", ylabel="Macro-F1", title="RF: number of trees")
axes[0].legend(fontsize=8)
depths = [2, 3, 4, 6, 8, 10, 12, 16, 20, None]
tr, va = [], []
for d in depths:
    m = RandomForestClassifier(**{**rfp, "max_depth": d}, random_state=SEED, n_jobs=N_JOBS).fit(Xtr_o, ytr)
    tr.append(mf1(m, Xtr_o, ytr))
    va.append(mf1(m, Xva_o, yva))
rf_curves["max_depth"] = {"d": [d if d else 40 for d in depths], "train": tr, "val": va}
axes[1].plot([d if d else 40 for d in depths], tr, "o-", label="train")
axes[1].plot([d if d else 40 for d in depths], va, "s-", label="validation")
axes[1].set(xlabel="max_depth (40 = unlimited)", title="RF: tree depth")
axes[1].legend(fontsize=8)

# max_features: accuracy and inter-tree correlation (variance reduction argument)
mfs = [1, 2, 4, 6, 10, 19]
corr_rows = []
for mfeat in mfs:
    m = RandomForestClassifier(**{**rfp, "max_features": mfeat, "n_estimators": 200}, random_state=SEED,
                               n_jobs=N_JOBS).fit(Xtr_o, ytr)
    P = np.array([t.predict_proba(Xva_o)[:, 1] for t in m.estimators_[:60]])
    C = np.corrcoef(P)
    rho = C[np.triu_indices_from(C, 1)].mean()
    single = np.mean([f1_score(yva, (p > .5).astype(int), average="macro") for p in P])
    corr_rows.append({"max_features": mfeat, "mean_pairwise_tree_corr": rho,
                      "mean_single_tree_val_macro_f1": single,
                      "forest_train_macro_f1": mf1(m, Xtr_o, ytr),
                      "forest_val_macro_f1": mf1(m, Xva_o, yva),
                      "forest_val_auc": roc_auc_score(yva, m.predict_proba(Xva_o)[:, 1])})
corr_tab = pd.DataFrame(corr_rows)
save_table(corr_tab, "q4_rf_max_features_corr")
print(corr_tab.to_string())
ax = axes[2]
ax.plot(corr_tab.max_features, corr_tab.forest_val_macro_f1, "s-", label="forest val Macro-F1")
ax.plot(corr_tab.max_features, corr_tab.mean_single_tree_val_macro_f1, "^--", label="avg single tree val Macro-F1")
ax.plot(corr_tab.max_features, corr_tab.forest_train_macro_f1, "o:", label="forest train Macro-F1")
ax.set(xlabel="max_features (of 19)", ylabel="Macro-F1", title="RF: feature subsampling")
ax2 = ax.twinx()
ax2.plot(corr_tab.max_features, corr_tab.mean_pairwise_tree_corr, "k*-", label="tree correlation")
ax2.set_ylabel("mean pairwise tree correlation")
ax.legend(fontsize=7, loc="lower right")
ax2.legend(fontsize=7, loc="upper left")
fig.tight_layout()
save_fig(fig, "q4_rf_study")
plt.close(fig)
S["rf_curves"] = rf_curves

# -------------------------------------------------------- (d) boosting curves
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
boost_curves = {}
gbd = best_params["Gradient Boosting"]["clf__max_depth"]
for lr_ in [0.01, 0.05, 0.1, 0.3]:
    m = GradientBoostingClassifier(n_estimators=800, learning_rate=lr_, max_depth=gbd,
                                   random_state=SEED).fit(Xtr_o, ytr)
    va = [f1_score(yva, p, average="macro") for p in m.staged_predict(Xva_o)]
    trc = [f1_score(ytr, p, average="macro") for p in m.staged_predict(Xtr_o)]
    axes[0].plot(range(1, 801), va, label=f"lr={lr_} val")
    axes[0].plot(range(1, 801), trc, ls=":", lw=.9, color=axes[0].lines[-1].get_color())
    boost_curves[f"GB lr={lr_}"] = {"best_val_iter": int(np.argmax(va) + 1), "best_val": float(max(va)),
                                    "val_at_800": float(va[-1]), "train_at_800": float(trc[-1])}
axes[0].set(xlabel="boosting iterations", ylabel="Macro-F1", ylim=(0.4, 0.95),
            title=f"Gradient Boosting (max_depth={gbd}); dotted = train")
axes[0].legend(fontsize=7)
for lr_ in [0.05, 0.1, 0.5, 1.0]:
    m = AdaBoostClassifier(n_estimators=800, learning_rate=lr_, random_state=SEED).fit(Xtr_o, ytr)
    va = [f1_score(yva, p, average="macro") for p in m.staged_predict(Xva_o)]
    trc = [f1_score(ytr, p, average="macro") for p in m.staged_predict(Xtr_o)]
    axes[1].plot(range(1, len(va) + 1), va, label=f"lr={lr_} val")
    axes[1].plot(range(1, len(trc) + 1), trc, ls=":", lw=.9, color=axes[1].lines[-1].get_color())
    boost_curves[f"Ada lr={lr_}"] = {"best_val_iter": int(np.argmax(va) + 1), "best_val": float(max(va)),
                                     "val_at_800": float(va[-1]), "train_at_800": float(trc[-1])}
axes[1].set(xlabel="boosting iterations", ylabel="Macro-F1", ylim=(0.4, 0.95),
            title="AdaBoost (decision stumps); dotted = train")
axes[1].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q4_boosting_curves")
plt.close(fig)
S["boost_curves"] = boost_curves
print(boost_curves)

# -------------------------------------------- (e) comparison incl. timings
rows = []
for name, est in fitted.items():
    m = clone(est)
    with Timer() as tt:
        m.fit(X_train, y_train)
    reps = []
    for _ in range(5):
        with Timer() as ti:
            pred = m.predict(X_val)
        reps.append(ti.seconds)
    proba = m.predict_proba(X_val)[:, 1]
    rows.append({"model": name,
                 "cv_macro_f1": tune.set_index("model").loc[name, "cv_macro_f1"],
                 "val_macro_f1": f1_score(y_val, pred, average="macro"),
                 "val_accuracy": accuracy_score(y_val, pred),
                 "val_roc_auc": roc_auc_score(y_val, proba),
                 "train_time_s": tt.seconds,
                 "infer_ms_per_1k": 1000 * np.median(reps) / len(X_val) * 1000})
comp = pd.DataFrame(rows)
save_table(comp, "q4_comparison")
print(comp.to_string())

# importance: built-in impurity vs permutation on validation (raw columns)
imp_rows = []
for name in ["Decision Tree", "Random Forest", "Gradient Boosting", "AdaBoost"]:
    est = fitted[name]
    builtin = est.named_steps["clf"].feature_importances_
    perm = permutation_importance(est, X_val, y_val, scoring="roc_auc", n_repeats=20,
                                  random_state=SEED, n_jobs=N_JOBS)
    cols = list(X_val.columns)
    for f, b in zip(FEATS, builtin):
        j = cols.index(f)
        imp_rows.append({"model": name, "feature": f, "impurity": b,
                         "perm_auc_drop": perm.importances_mean[j], "perm_sd": perm.importances_std[j]})
imp = pd.DataFrame(imp_rows)
imp.to_csv(FIG.parent / "tables" / "q4_importance_all.csv", index=False)
top = []
for name, d in imp.groupby("model", sort=False):
    d = d.assign(rank_impurity=d.impurity.rank(ascending=False), rank_perm=d.perm_auc_drop.rank(ascending=False))
    S[f"spearman_impurity_vs_perm_{name}"] = float(d[["impurity", "perm_auc_drop"]].corr("spearman").iloc[0, 1])
    top.append(d.sort_values("perm_auc_drop", ascending=False).head(8))
save_table(pd.concat(top)[["model", "feature", "impurity", "perm_auc_drop", "perm_sd", "rank_impurity", "rank_perm"]],
           "q4_importance_top")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, name in zip(axes, ["Random Forest", "Gradient Boosting"]):
    d = imp[imp.model == name].sort_values("perm_auc_drop")
    yy = np.arange(len(d))
    ax.barh(yy - .2, d.impurity / d.impurity.max(), .4, label="impurity (scaled to max=1)")
    ax.barh(yy + .2, d.perm_auc_drop / d.perm_auc_drop.max(), .4, xerr=d.perm_sd / d.perm_auc_drop.max(),
            label="permutation on val (scaled)")
    ax.set_yticks(yy, d.feature, fontsize=7)
    ax.set_title(name)
    ax.legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q4_importance")
plt.close(fig)

# misleading-importance demonstrations
# (1) high-cardinality pure-noise feature inflates impurity importance
rng = np.random.default_rng(SEED)
Xtr_n = np.hstack([Xtr_o, rng.normal(size=(len(ytr), 1)), rng.integers(0, 2, (len(ytr), 1))])
Xva_n = np.hstack([Xva_o, rng.normal(size=(len(yva), 1)), rng.integers(0, 2, (len(yva), 1))])
names_n = FEATS + ["NOISE_continuous", "NOISE_binary"]
rf_full = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, max_depth=None,
                                 random_state=SEED, n_jobs=N_JOBS).fit(Xtr_n, ytr)
pi = permutation_importance(rf_full, Xva_n, yva, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=N_JOBS)
ni = pd.DataFrame({"feature": names_n, "impurity": rf_full.feature_importances_,
                   "perm_auc_drop": pi.importances_mean})
ni["impurity_rank"] = ni.impurity.rank(ascending=False).astype(int)
ni["perm_rank"] = ni.perm_auc_drop.rank(ascending=False).astype(int)
S["noise_demo"] = ni[ni.feature.str.startswith("NOISE") | ni.feature.isin(["tenure", "Contract", "TotalCharges", "MonthlyCharges"])] \
    .round(4).to_dict(orient="records")
save_table(ni.sort_values("impurity", ascending=False).head(10), "q4_noise_importance")

# (2) correlated features share/hide importance: individual vs grouped permutation
gb = fitted["Gradient Boosting"]


def grouped_perm(est, cols, n_rep=20):
    base = roc_auc_score(y_val, est.predict_proba(X_val)[:, 1])
    drops = []
    r = np.random.default_rng(SEED)
    for _ in range(n_rep):
        Xp = X_val.copy()
        perm = r.permutation(len(Xp))
        for c in cols:  # same permutation keeps the joint distribution of the group
            Xp[c] = Xp[c].to_numpy()[perm]
        drops.append(base - roc_auc_score(y_val, est.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops))


S["grouped_perm_gb"] = {
    "tenure": grouped_perm(gb, ["tenure"]),
    "TotalCharges": grouped_perm(gb, ["TotalCharges"]),
    "tenure+TotalCharges (joint)": grouped_perm(gb, ["tenure", "TotalCharges"]),
    "MonthlyCharges": grouped_perm(gb, ["MonthlyCharges"]),
    "InternetService": grouped_perm(gb, ["InternetService"]),
    "MonthlyCharges+InternetService (joint)": grouped_perm(gb, ["MonthlyCharges", "InternetService"]),
}
print(S["grouped_perm_gb"])
S["corr_tenure_totalcharges_train"] = float(X_train[["tenure", "TotalCharges"]].corr().iloc[0, 1])

save_json({"best_params": best_params, "summary": S}, "q4_summary")
