"""Question 3 - numerical regression, regularisation and generalisation on
California housing (1990 census block groups; target = median_house_value, USD)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, cross_validate,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import (save_fig, slug, DATA, FIG, N_JOBS, SEED, Timer, save_json, save_table,
                    set_seed)

set_seed()
df = pd.read_csv(DATA / "housing.csv")
TARGET = "median_house_value"
NUM = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
       "population", "households", "median_income"]
CAT = ["ocean_proximity"]
S = {}

# ----------------------------------------------------------------- (a) audit
S["shape"] = df.shape
S["missing"] = df.isna().sum()[lambda s: s > 0].to_dict()
S["duplicates"] = int(df.duplicated().sum())
S["target_describe"] = df[TARGET].describe().round(1).to_dict()
S["target_skew"] = float(df[TARGET].skew())
S["target_capped_500001"] = int((df[TARGET] == 500001).sum())
S["age_capped_52"] = int((df.housing_median_age == 52).sum())
S["income_capped_15.0001"] = int((df.median_income >= 15.0001).sum())
S["ocean_levels"] = df.ocean_proximity.value_counts().to_dict()
corr = df[NUM + [TARGET]].corr()
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:]
         if abs(corr.loc[a, b]) > 0.8]
S["high_corr_pairs"] = [(a, b, round(float(r), 3)) for a, b, r in pairs]
S["corr_with_target"] = corr[TARGET].drop(TARGET).round(3).to_dict()
pph = df.population / df.households
rph = df.total_rooms / df.households
S["persons_per_household_max"] = float(pph.max())
S["n_persons_per_household_gt_10"] = int((pph > 10).sum())
S["rooms_per_household_max"] = float(rph.max())
S["n_rooms_per_household_gt_20"] = int((rph > 20).sum())
audit_rows = []
for c in NUM + CAT + [TARGET]:
    s = df[c]
    row = {"column": c, "type": "categorical" if c in CAT else "numeric",
           "missing": int(s.isna().sum()), "unique": int(s.nunique())}
    if c not in CAT:
        q1, q3 = s.quantile([.25, .75])
        row.update(min=float(s.min()), median=float(s.median()), max=float(s.max()),
                   iqr_outliers=int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum()))
    audit_rows.append(row)
save_table(pd.DataFrame(audit_rows), "q3_audit", float_fmt="%.2f")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(df[TARGET] / 1000, bins=60, color="#4C72B0")
axes[0].set(xlabel="median_house_value (k USD)", ylabel="block groups",
            title=f"Target (skew={S['target_skew']:.2f}; {S['target_capped_500001']} capped)")
axes[1].hist(np.log(df[TARGET]), bins=60, color="#55A868")
axes[1].set(xlabel="log(median_house_value)", title="Log target")
im = axes[2].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
axes[2].set_xticks(range(len(corr)), corr.columns, rotation=75, fontsize=7)
axes[2].set_yticks(range(len(corr)), corr.columns, fontsize=7)
for i in range(len(corr)):
    for j in range(len(corr)):
        axes[2].text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
fig.colorbar(im, ax=axes[2], fraction=.046)
axes[2].set_title("Pearson correlation")
fig.tight_layout()
save_fig(fig, "q3_target_and_corr")
plt.close(fig)

# --------------------------------------------- partitions (stratified on target bins)
X, y = df[NUM + CAT], df[TARGET].to_numpy()
ybin = pd.qcut(y, 5, labels=False, duplicates="drop")
X_tmp, X_test, y_tmp, y_test, b_tmp, _ = train_test_split(X, y, ybin, test_size=.2,
                                                          stratify=ybin, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=.25, stratify=b_tmp,
                                                  random_state=SEED)
del X_test, y_test  # held out; not used for any decision in this study
S["split_sizes"] = {"train": len(X_train), "val": len(X_val), "test": int(len(X) - len(X_train) - len(X_val))}
S["island_in_train/val"] = [int((X_train.ocean_proximity == "ISLAND").sum()),
                            int((X_val.ocean_proximity == "ISLAND").sum())]
cv = KFold(5, shuffle=True, random_state=SEED)


def prep(scale=True, poly=None):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if poly:
        num_steps.append(("poly", PolynomialFeatures(poly, include_bias=False)))
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=20), CAT),  # ISLAND (5 rows) -> infrequent bucket
    ], verbose_feature_names_out=False)


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


scoring = "neg_root_mean_squared_error"
alphas_ridge = np.logspace(-3, 4, 29)
alphas_lasso = np.logspace(-2, 5, 29)
specs = {
    "Dummy (mean)": (Pipeline([("pre", prep()), ("m", DummyRegressor())]), {}),
    "OLS": (Pipeline([("pre", prep()), ("m", LinearRegression())]), {}),
    "Ridge": (Pipeline([("pre", prep()), ("m", Ridge())]), {"m__alpha": alphas_ridge}),
    "Lasso": (Pipeline([("pre", prep()), ("m", Lasso(max_iter=50000))]), {"m__alpha": alphas_lasso}),
    "Decision Tree": (Pipeline([("pre", prep(scale=False)), ("m", DecisionTreeRegressor(random_state=SEED))]),
                      {"m__max_depth": [4, 6, 8, 10, 12, 15, None], "m__min_samples_leaf": [1, 5, 20, 50]}),
    "Random Forest": (Pipeline([("pre", prep(scale=False)),
                                ("m", RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=N_JOBS))]),
                      {"m__max_features": [0.33, 0.6, 1.0], "m__min_samples_leaf": [1, 5]}),
}
fitted, tune_rows, grids = {}, [], {}
for name, (pipe, grid) in specs.items():
    gs = GridSearchCV(pipe, grid or {}, scoring=scoring, cv=cv,
                      n_jobs=1 if name == "Random Forest" else N_JOBS, return_train_score=True)
    with Timer() as t:
        gs.fit(X_train, y_train)
    fitted[name] = gs.best_estimator_
    grids[name] = pd.DataFrame(gs.cv_results_)
    tune_rows.append({"model": name,
                      "best_params": str({k.replace("m__", ""): (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in gs.best_params_.items()}),
                      "cv_rmse": -gs.best_score_,
                      "cv_rmse_std": grids[name]["std_test_score"][gs.best_index_],
                      "seconds": t.seconds})
tune = pd.DataFrame(tune_rows)
save_table(tune, "q3_tuning", float_fmt="%.1f")
for _n in ["Ridge", "Lasso", "Decision Tree", "Random Forest"]:
    _g = grids[_n]
    _g[[c for c in _g.columns if c.startswith("param_")] + ["mean_train_score", "mean_test_score", "std_test_score"]] \
        .to_csv(FIG.parent / "tables" / f"q3_grid_{slug(_n)}.csv", index=False)
print(tune.to_string())

# ---------------------------------------------------------- (e) val metrics
rows = []
for name, est in fitted.items():
    ptr, pva = est.predict(X_train), est.predict(X_val)
    rows.append({"model": name, "train_RMSE": rmse(y_train, ptr), "val_MAE": mean_absolute_error(y_val, pva),
                 "val_RMSE": rmse(y_val, pva), "val_R2": r2_score(y_val, pva)})
valm = pd.DataFrame(rows)
save_table(valm, "q3_val_metrics", float_fmt="%.3f")
print(valm.to_string())

# ------------------------------------------- (c) complexity / learning curves
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
depths = list(range(1, 21))
tr_d, va_d, cv_d = [], [], []
for d in depths:
    m = Pipeline([("pre", prep(scale=False)), ("m", DecisionTreeRegressor(max_depth=d, random_state=SEED))])
    r = cross_validate(m, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True, n_jobs=N_JOBS)
    tr_d.append(-r["train_score"].mean())
    cv_d.append(-r["test_score"].mean())
    m.fit(X_train, y_train)
    va_d.append(rmse(y_val, m.predict(X_val)))
axes[0].plot(depths, np.array(tr_d) / 1e3, "o-", label="train (CV mean)")
axes[0].plot(depths, np.array(cv_d) / 1e3, "s-", label="CV validation")
axes[0].plot(depths, np.array(va_d) / 1e3, "^--", label="held-out validation")
axes[0].set(xlabel="max_depth", ylabel="RMSE (k USD)", title="Decision tree complexity")
axes[0].legend(fontsize=8)
S["tree_depth_curve"] = {"depth": depths, "train": tr_d, "cv": cv_d, "val": va_d}
S["tree_best_cv_depth"] = int(depths[int(np.argmin(cv_d))])

degs = [1, 2, 3, 4]
tr_p, va_p, nfeat = [], [], []
for d in degs:
    m = Pipeline([("pre", prep(poly=d)), ("m", LinearRegression())])
    m.fit(X_train, y_train)
    nfeat.append(m.named_steps["pre"].transform(X_train.head(2)).shape[1])
    tr_p.append(rmse(y_train, m.predict(X_train)))
    va_p.append(rmse(y_val, m.predict(X_val)))
mr = []
for d in degs:
    m = Pipeline([("pre", prep(poly=d)), ("m", Ridge(alpha=10.0))]).fit(X_train, y_train)
    mr.append(rmse(y_val, m.predict(X_val)))
axes[1].plot(degs, np.array(tr_p) / 1e3, "o-", label="OLS train")
axes[1].plot(degs, np.clip(np.array(va_p) / 1e3, None, 300), "s-", label="OLS validation (clipped at 300)")
axes[1].plot(degs, np.array(mr) / 1e3, "^--", label="Ridge(alpha=10) validation")
axes[1].set_xticks(degs, [f"{d}\n({n} feats)" for d, n in zip(degs, nfeat)])
axes[1].set(xlabel="polynomial degree", ylabel="RMSE (k USD)", title="Polynomial complexity")
axes[1].legend(fontsize=7)
S["poly_curve"] = {"degree": degs, "n_features": nfeat, "ols_train": tr_p, "ols_val": va_p, "ridge10_val": mr}

sizes = np.linspace(0.05, 1.0, 8)
for name, color in [("OLS", "#4C72B0"), ("Random Forest", "#C44E52")]:
    ts, trs, tes = learning_curve(fitted[name], X_train, y_train, train_sizes=sizes, cv=cv,
                                  scoring=scoring, n_jobs=1 if name == "Random Forest" else N_JOBS,
                                  shuffle=True, random_state=SEED)
    axes[2].plot(ts, -trs.mean(1) / 1e3, "o-", color=color, label=f"{name} train")
    axes[2].plot(ts, -tes.mean(1) / 1e3, "s--", color=color, label=f"{name} CV")
    S[f"learning_curve_{name}"] = {"n": ts.tolist(), "train": (-trs.mean(1)).tolist(), "cv": (-tes.mean(1)).tolist()}
axes[2].set(xlabel="training examples", ylabel="RMSE (k USD)", title="Learning curves")
axes[2].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "q3_complexity_curves")
plt.close(fig)

# ------------------------------------------------ (d) regularisation analysis
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for name, alphas in [("Ridge", alphas_ridge), ("Lasso", alphas_lasso)]:
    g = grids[name]
    axes[0].errorbar(alphas, -g["mean_test_score"] / 1e3, yerr=g["std_test_score"] / 1e3,
                     marker="o", ms=3, capsize=2, label=f"{name} (CV)")
axes[0].set_xscale("log")
axes[0].set(xlabel="alpha", ylabel="CV RMSE (k USD)", title="CV error vs regularisation")
axes[0].legend(fontsize=8)

pre = prep().fit(X_train)
Xt = pre.transform(X_train)
fn = pre.get_feature_names_out()
paths = {}
for ax, (name, Est, alphas) in zip(axes[1:], [("Ridge", Ridge, np.logspace(-3, 5, 40)),
                                             ("Lasso", Lasso, np.logspace(0, 5.3, 40))]):
    coefs = np.array([Est(alpha=a, **({"max_iter": 50000} if name == "Lasso" else {})).fit(Xt, y_train).coef_
                      for a in alphas])
    paths[name] = coefs
    for j, f in enumerate(fn):
        lw = 2 if f in ("total_rooms", "total_bedrooms", "households", "population") else .8
        ax.plot(alphas, coefs[:, j] / 1e3, lw=lw, label=f if lw == 2 or f == "median_income" else None)
    ax.axvline(fitted[name].named_steps["m"].alpha, color="k", ls=":", lw=.8)
    ax.set_xscale("log")
    ax.set(xlabel="alpha", ylabel="coefficient (k USD per SD)", title=f"{name} coefficient path")
    ax.legend(fontsize=6.5)
fig.tight_layout()
save_fig(fig, "q3_regularisation")
plt.close(fig)

coef_tab = pd.DataFrame({"feature": fn})
for name in ["OLS", "Ridge", "Lasso"]:
    coef_tab[name] = fitted[name].named_steps["m"].coef_
lasso_strong = Lasso(alpha=3000, max_iter=50000).fit(Xt, y_train)
coef_tab["Lasso (alpha=3000)"] = lasso_strong.coef_
save_table(coef_tab, "q3_coefficients", float_fmt="%.0f")
S["lasso_best_nonzero"] = int((np.abs(fitted["Lasso"].named_steps["m"].coef_) > 1e-8).sum())
S["lasso_3000_nonzero"] = int((np.abs(lasso_strong.coef_) > 1e-8).sum())
S["n_coef"] = len(fn)

# VIF and bootstrap stability of coefficients for the correlated block
from numpy.linalg import inv
Xn = pd.DataFrame(Xt[:, :len(NUM)], columns=NUM)
vif = np.diag(inv(np.corrcoef(Xn.values, rowvar=False)))
S["VIF"] = dict(zip(NUM, np.round(vif, 2).tolist()))
rng = np.random.default_rng(SEED)
block = ["total_rooms", "total_bedrooms", "population", "households"]
bidx = [list(fn).index(b) for b in block]
boot = {k: [] for k in ["OLS", "Ridge(alpha=1000)", "Lasso(best)"]}
for _ in range(200):
    i = rng.integers(0, len(y_train), len(y_train))
    boot["OLS"].append(LinearRegression().fit(Xt[i], y_train[i]).coef_[bidx])
    boot["Ridge(alpha=1000)"].append(Ridge(alpha=1000).fit(Xt[i], y_train[i]).coef_[bidx])
    boot["Lasso(best)"].append(Lasso(alpha=fitted["Lasso"].named_steps["m"].alpha, max_iter=50000)
                               .fit(Xt[i], y_train[i]).coef_[bidx])
brow = []
for k, v in boot.items():
    v = np.array(v)
    for j, b in enumerate(block):
        brow.append({"model": k, "feature": b, "coef_mean": v[:, j].mean(), "coef_sd": v[:, j].std(),
                     "sign_flips_%": 100 * min((v[:, j] > 0).mean(), (v[:, j] < 0).mean())})
boot_tab = pd.DataFrame(brow)
save_table(boot_tab, "q3_bootstrap_coef", float_fmt="%.1f")
print(boot_tab.to_string())

# ----------------------------------------------- (e) residual diagnostics
best_lin = "Ridge"
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for row, name in enumerate([best_lin, "Random Forest"]):
    p = fitted[name].predict(X_val)
    res = y_val - p
    ax = axes[row, 0]
    ax.scatter(y_val / 1e3, p / 1e3, s=4, alpha=.35)
    ax.plot([0, 520], [0, 520], "k--", lw=.8)
    ax.set(xlabel="actual (k USD)", ylabel="predicted (k USD)",
           title=f"{name}: predicted vs actual (val R2={r2_score(y_val, p):.3f})")
    ax = axes[row, 1]
    ax.scatter(p / 1e3, res / 1e3, s=4, alpha=.35, c=(y_val == 500001), cmap="coolwarm")
    ax.axhline(0, color="k", lw=.8)
    ax.set(xlabel="predicted (k USD)", ylabel="residual = actual - predicted (k USD)",
           title=f"{name}: residuals (red = capped target)")
fig.tight_layout()
save_fig(fig, "q3_residuals")
plt.close(fig)

rf = fitted["Random Forest"]
p_rf = rf.predict(X_val)
p_lin = fitted[best_lin].predict(X_val)
ev = X_val.copy()
ev["actual"], ev["pred_RF"], ev["pred_Ridge"] = y_val, p_rf, p_lin
ev["resid_RF"] = y_val - p_rf
ev["rooms_per_hh"] = ev.total_rooms / ev.households
ev["persons_per_hh"] = ev.population / ev.households
top = ev.reindex(ev.resid_RF.abs().sort_values(ascending=False).index).head(8)
save_table(top[["longitude", "latitude", "housing_median_age", "median_income", "ocean_proximity",
                "households", "rooms_per_hh", "persons_per_hh", "actual", "pred_RF", "pred_Ridge",
                "resid_RF"]], "q3_top_residuals", float_fmt="%.2f")
capped = y_val == 500001
S["val_capped_n"] = int(capped.sum())
S["rf_mean_resid_capped"] = float((y_val - p_rf)[capped].mean())
S["rf_mean_resid_uncapped"] = float((y_val - p_rf)[~capped].mean())
S["ridge_mean_resid_capped"] = float((y_val - p_lin)[capped].mean())
S["ridge_negative_predictions"] = int((p_lin < 0).sum())
S["ridge_pred_range"] = [float(p_lin.min()), float(p_lin.max())]
q = pd.qcut(p_lin, 10, labels=False)
S["ridge_resid_by_pred_decile"] = pd.Series(y_val - p_lin).groupby(q).mean().round(0).tolist()
S["ridge_resid_sd_by_pred_decile"] = pd.Series(y_val - p_lin).groupby(q).std().round(0).tolist()
S["rf_val_rmse_excl_capped"] = rmse(y_val[~capped], p_rf[~capped])
save_json(S, "q3_summary")
print({k: v for k, v in S.items() if "curve" not in k})
