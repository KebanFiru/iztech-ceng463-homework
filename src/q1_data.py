"""Question 1 - data audit, partitioning, leakage-safe preprocessing,
controlled leakage demonstration, audit table and protocol diagram."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (save_fig, slug, CATEGORICAL, FIG, NUMERIC, SEED, TARGET, clean_telco,
                    cv_splitter, load_telco_raw, prep_onehot, save_json,
                    save_table, set_seed, telco_split)

set_seed()
raw = load_telco_raw()
df = clean_telco(raw)
summary = {}

# ------------------------------------------------------------------ (a) audit
summary["n_rows"], summary["n_cols"] = raw.shape
summary["class_counts"] = df[TARGET].value_counts().sort_index().to_dict()
summary["churn_rate"] = float(df[TARGET].mean())
summary["blank_totalcharges"] = int(df["TotalCharges"].isna().sum())
summary["blank_rows_tenure"] = df.loc[df.TotalCharges.isna(), "tenure"].unique().tolist()
summary["tenure0_rows"] = int((df.tenure == 0).sum())
summary["duplicate_ids"] = int(raw.customerID.duplicated().sum())
feat = df.drop(columns=["customerID"])
dups = feat[feat.duplicated(keep=False)]
summary["duplicate_rows_excl_id"] = int(feat.duplicated().sum())
summary["rows_in_duplicate_groups"] = len(dups)
grp_cols = [c for c in feat.columns if c != TARGET]
conflict = dups.groupby(grp_cols, dropna=False)[TARGET].nunique()
summary["duplicate_groups_conflicting_labels"] = int((conflict > 1).sum())
summary["duplicate_tenure_values"] = sorted(dups.tenure.unique().tolist())

# consistency of TotalCharges with tenure * MonthlyCharges
ok = df.TotalCharges.notna() & (df.tenure > 0)
ratio = df.loc[ok, "TotalCharges"] / (df.loc[ok, "tenure"] * df.loc[ok, "MonthlyCharges"])
summary["totalcharges_ratio_quantiles"] = ratio.quantile([0, .01, .5, .99, 1]).round(3).to_dict()
summary["corr_numeric"] = df[NUMERIC].corr().round(3).to_dict()
# IQR outlier screen on numerics
iqr_out = {}
for c in NUMERIC:
    q1, q3 = df[c].quantile([.25, .75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    iqr_out[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
summary["iqr_outliers"] = iqr_out
# structural redundancy: "No internet service" appears in 6 columns at once
inet_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
             "TechSupport", "StreamingTV", "StreamingMovies"]
no_inet = df.InternetService == "No"
summary["no_internet_rows"] = int(no_inet.sum())
summary["no_internet_consistent"] = bool(
    (df.loc[no_inet, inet_cols] == "No internet service").all().all())
summary["no_phone_consistent"] = bool(
    (df.loc[df.PhoneService == "No", "MultipleLines"] == "No phone service").all())

rows = []
for c in raw.columns:
    s = df[c]
    if c == "customerID":
        role, note = "identifier", "Unique per row; excluded (pure ID, leakage risk if encoded)."
    elif c == TARGET:
        role, note = "target", f"Binary; {summary['churn_rate']*100:.1f}% positive (Churn=Yes)."
    elif c in NUMERIC:
        role = "numeric"
        note = {"tenure": f"Months, 0-72; {summary['tenure0_rows']} rows with tenure 0 (new customers).",
                "MonthlyCharges": "USD, 18.25-118.75; no IQR outliers.",
                "TotalCharges": (f"Stored as text; {summary['blank_totalcharges']} blanks (all tenure 0); "
                                 f"~tenure x MonthlyCharges (r={summary['corr_numeric']['TotalCharges']['tenure']:.2f} with tenure)."),
                }[c]
    else:
        role = "categorical"
        note = ""
        if c in inet_cols:
            note = "Level 'No internet service' duplicates InternetService=No."
        if c == "MultipleLines":
            note = "Level 'No phone service' duplicates PhoneService=No."
        if c == "SeniorCitizen":
            note = "0/1 int recoded to No/Yes."
        if c == "Contract":
            note = "Strongest single predictor (month-to-month)."
    rows.append({"column": c, "role": role,
                 "dtype_raw": str(raw[c].dtype),
                 "missing": int(s.isna().sum()),
                 "unique": int(s.nunique(dropna=True)),
                 "note": note})
audit = pd.DataFrame(rows)
save_table(audit, "q1_audit_table")

# class distribution of categoricals vs churn (for report narrative)
churn_by = {c: df.groupby(c)[TARGET].mean().round(3).to_dict()
            for c in ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen"]}
summary["churn_rate_by"] = churn_by

# ---------------------------------------------------------------- (b) splits
X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
summary["split_sizes"] = {"train": len(X_train), "val": len(X_val), "test": len(X_test)}
summary["split_churn_rates"] = {k: float(v.mean()) for k, v in
                                {"train": y_train, "val": y_val, "test": y_test}.items()}
# duplicates crossing partitions (same feature vector in train and test)
key = lambda X: X.drop(columns="customerID").apply(lambda r: "|".join(map(str, r)), axis=1)
summary["dup_vectors_train_test_overlap"] = int(key(X_test).isin(set(key(X_train))).sum())
summary["dup_vectors_train_val_overlap"] = int(key(X_val).isin(set(key(X_train))).sum())

# stratified vs ordinary random sampling: deviation of churn proportion
X_all, y_all = df.drop(columns=[TARGET]), df[TARGET]
p = y_all.mean()


def deviations(n_sub: int | None, n_rep: int = 1000):
    out = {"random": [], "stratified": []}
    rng = np.random.default_rng(SEED)
    for r in range(n_rep):
        if n_sub is None:
            Xs, ys = X_all, y_all
        else:
            idx = rng.choice(len(y_all), n_sub, replace=False)
            Xs, ys = X_all.iloc[idx], y_all.iloc[idx]
        for kind in out:
            strat = ys if kind == "stratified" else None
            _, _, ytr, yte = train_test_split(Xs, ys, test_size=0.2,
                                              stratify=strat, random_state=r)
            out[kind].append(abs(yte.mean() - ys.mean()) * 100)
    return {k: np.array(v) for k, v in out.items()}


rows = []
dev_store = {}
for label, n_sub in [("full (n=7043)", None), ("subsample n=200", 200), ("subsample n=60", 60)]:
    d = deviations(n_sub)
    dev_store[label] = d
    for kind, v in d.items():
        rows.append({"setting": label, "sampling": kind,
                     "mean_abs_dev_pp": v.mean(), "p95_abs_dev_pp": np.quantile(v, .95),
                     "max_abs_dev_pp": v.max()})
dev_tab = pd.DataFrame(rows)
save_table(dev_tab, "q1_stratified_vs_random", float_fmt="%.3f")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=False)
for ax, (label, d) in zip(axes, dev_store.items()):
    bins = np.linspace(0, max(d["random"].max(), 0.5), 30)
    ax.hist(d["random"], bins=bins, alpha=.65, label="random", color="#4C72B0")
    ax.hist(d["stratified"], bins=bins, alpha=.75, label="stratified", color="#DD8452")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("|test churn rate - population| (pp)")
axes[0].set_ylabel("count over 1000 splits")
axes[0].legend()
fig.tight_layout()
save_fig(fig, "q1_stratified_vs_random")
plt.close(fig)

# stratification failure: a class with a single member cannot be stratified
try:
    yy = np.array([0] * 20 + [1])
    train_test_split(np.arange(21), yy, test_size=.2, stratify=yy, random_state=0)
    summary["stratify_singleton_error"] = "no error"
except ValueError as e:
    summary["stratify_singleton_error"] = str(e)

# ------------------------------------------------------ (c) pipeline summary
pre = prep_onehot().fit(X_train)
summary["onehot_n_features"] = len(pre.get_feature_names_out())
# unknown-category check: a fabricated unseen level must not crash
probe = X_val.head(3).copy()
probe.loc[probe.index[0], "PaymentMethod"] = "Crypto (unseen)"
probe.loc[probe.index[1], "TotalCharges"] = np.nan
summary["unknown_category_rowsum_onehot_payment"] = float(
    pd.DataFrame(pre.transform(probe), columns=pre.get_feature_names_out())
    .filter(like="PaymentMethod").iloc[0].sum())
summary["train_medians_used_for_imputation"] = dict(zip(
    NUMERIC, pre.named_transformers_["num"].named_steps["impute"].statistics_.tolist()))

# ------------------------------------------------- (d) leakage demonstration
cv = cv_splitter()
Xtr_num = prep_onehot().fit_transform(X_train)  # fitted on TRAIN only (valid base matrix)
Xva_num = prep_onehot().fit(X_train).transform(X_val)
ytr, yva = y_train.to_numpy(), y_val.to_numpy()
scoring = {"roc_auc": "roc_auc", "f1_macro": "f1_macro"}
rows = []


def add_noise(Xa, Xb, n_noise, seed):
    r = np.random.default_rng(seed)
    return (np.hstack([Xa, r.normal(size=(len(Xa), n_noise))]),
            np.hstack([Xb, r.normal(size=(len(Xb), n_noise))]))


lr = LogisticRegression(max_iter=2000)
for setting, use_real in [("noise only (2000 features)", False), ("real + 2000 noise", True)]:
    for rep in range(5):
        seed = SEED + rep
        r = np.random.default_rng(seed)
        if use_real:
            A, B = add_noise(Xtr_num, Xva_num, 2000, seed)
        else:
            A = r.normal(size=(len(ytr), 2000))
            B = r.normal(size=(len(yva), 2000))
        k = 20
        # VALID: scaler + selection inside the pipeline -> refit per training fold
        valid = Pipeline([("scale", StandardScaler()),
                          ("select", SelectKBest(f_classif, k=k)), ("clf", lr)])
        cvv = cross_validate(valid, A, ytr, cv=cv, scoring=scoring, n_jobs=2)
        valid.fit(A, ytr)
        pv = valid.predict_proba(B)[:, 1]
        # INVALID (deliberate, for demonstration only): scaler + selection fitted
        # on ALL rows (train AND validation labels) before CV / evaluation.
        AB = np.vstack([A, B])
        yAB = np.concatenate([ytr, yva])
        sc = StandardScaler().fit(AB)
        sel = SelectKBest(f_classif, k=k).fit(sc.transform(AB), yAB)
        A_leak = sel.transform(sc.transform(A))
        B_leak = sel.transform(sc.transform(B))
        cvi = cross_validate(lr, A_leak, ytr, cv=cv, scoring=scoring, n_jobs=2)
        pi = lr.fit(A_leak, ytr).predict_proba(B_leak)[:, 1]
        for proc, cvres, pval in [("VALID: in-fold scale+select", cvv, pv),
                                  ("INVALID: scale+select on all rows", cvi, pi)]:
            rows.append({"setting": setting, "procedure": proc, "rep": rep,
                         "cv_roc_auc": cvres["test_roc_auc"].mean(),
                         "cv_macro_f1": cvres["test_f1_macro"].mean(),
                         "val_roc_auc": roc_auc_score(yva, pval),
                         "val_macro_f1": f1_score(yva, (pval > .5).astype(int), average="macro")})

# target-derived feature: target encoding of customerID
cv_rows = []
ids_tr = X_train.customerID.to_numpy()


def te_fit(ids, y):
    return pd.Series(y, index=ids).groupby(level=0).mean().to_dict()


for proc in ["VALID split, in-fold target encoding of customerID (ID memorised)",
             "INVALID: target encoding of customerID on all rows"]:
    aucs, f1s = [], []
    if proc.startswith("INVALID"):
        enc = te_fit(np.concatenate([ids_tr, X_val.customerID.to_numpy()]), np.concatenate([ytr, yva]))
    for tr, te in cv.split(Xtr_num, ytr):
        if proc.startswith("VALID"):
            enc = te_fit(ids_tr[tr], ytr[tr])
        prior = ytr[tr].mean()
        f_tr = np.array([enc.get(i, prior) for i in ids_tr[tr]])[:, None]
        f_te = np.array([enc.get(i, prior) for i in ids_tr[te]])[:, None]
        m = LogisticRegression(max_iter=2000).fit(np.hstack([Xtr_num[tr], f_tr]), ytr[tr])
        pp = m.predict_proba(np.hstack([Xtr_num[te], f_te]))[:, 1]
        aucs.append(roc_auc_score(ytr[te], pp))
        f1s.append(f1_score(ytr[te], (pp > .5).astype(int), average="macro"))
    if proc.startswith("VALID"):
        enc = te_fit(ids_tr, ytr)
    prior = ytr.mean()
    f_tr = np.array([enc.get(i, prior) for i in ids_tr])[:, None]
    f_va = np.array([enc.get(i, prior) for i in X_val.customerID])[:, None]
    m = LogisticRegression(max_iter=2000).fit(np.hstack([Xtr_num, f_tr]), ytr)
    pp = m.predict_proba(np.hstack([Xva_num, f_va]))[:, 1]
    rows.append({"setting": "real features + customerID target encoding", "procedure": proc, "rep": 0,
                 "cv_roc_auc": np.mean(aucs), "cv_macro_f1": np.mean(f1s),
                 "val_roc_auc": roc_auc_score(yva, pp),
                 "val_macro_f1": f1_score(yva, (pp > .5).astype(int), average="macro")})

# baseline: real features only, valid
base = cross_validate(Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=2000))]),
                      X_train, y_train, cv=cv, scoring=scoring)
bm = Pipeline([("pre", prep_onehot()), ("clf", LogisticRegression(max_iter=2000))]).fit(X_train, y_train)
pb = bm.predict_proba(X_val)[:, 1]
rows.append({"setting": "real features only (reference)", "procedure": "VALID: full pipeline in-fold", "rep": 0,
             "cv_roc_auc": base["test_roc_auc"].mean(), "cv_macro_f1": base["test_f1_macro"].mean(),
             "val_roc_auc": roc_auc_score(yva, pb),
             "val_macro_f1": f1_score(yva, (pb > .5).astype(int), average="macro")})

leak = pd.DataFrame(rows)
leak.to_csv(FIG.parent / "tables" / "q1_leakage_raw.csv", index=False)
agg = (leak.groupby(["setting", "procedure"], sort=False)
       [["cv_roc_auc", "cv_macro_f1", "val_roc_auc", "val_macro_f1"]]
       .agg(["mean", "std"]))
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index().fillna(0.0)
save_table(agg, "q1_leakage_demo")

# --------------------------------------------- (e) protocol diagram (drawn in code)
fig, ax = plt.subplots(figsize=(11, 5.4))
ax.set_xlim(0, 11.6)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(x0, y0, x1, y1, color="#333333", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, ls=ls))


box(0.1, 4.3, 2.0, 1.0, "Raw Telco CSV\n7,043 x 21\n(label-free row\ncleaning only)", "#E8EEF7", bold=False)
box(2.6, 4.3, 2.4, 1.0, "Stratified split\nseed = 463", "#E8EEF7", bold=True)
box(5.6, 4.6, 1.6, 0.7, "Train 4,225 (60%)", "#D9EAD3", bold=True)
box(7.5, 4.6, 1.6, 0.7, "Validation 1,409 (20%)", "#FFF2CC", bold=True)
box(9.35, 4.6, 1.55, 0.7, "Test 1,409 (20%)\nLOCKED", "#F4CCCC", bold=True)
arrow(2.1, 4.8, 2.6, 4.8)
arrow(5.0, 4.95, 5.6, 4.95)
ax.plot([5.3, 5.3, 8.3], [4.95, 5.45, 5.45], color="#333", lw=1.2)
arrow(8.3, 5.45, 8.3, 5.3)
ax.plot([8.3, 10.1], [5.45, 5.45], color="#333", lw=1.2)
arrow(10.1, 5.45, 10.1, 5.3)

box(4.3, 2.55, 3.4, 1.55,
    "5-fold stratified CV on TRAIN\nPipeline fitted per training fold:\nimpute -> scale -> encode\n(-> bin / oversample)\n-> classifier", "#D9EAD3")
arrow(6.4, 4.6, 6.0, 4.1)
box(0.1, 2.55, 3.7, 1.55,
    "Hyperparameter grids\n(Q2 / Q4)\nselection metric: Macro-F1\nrefit best config on full TRAIN", "#EFEFEF")
arrow(3.8, 3.3, 4.3, 3.3)
box(8.1, 2.55, 2.8, 1.55,
    "VALIDATION use only:\nerror analysis, robustness,\npaired bootstrap,\nimportance, MCDA", "#FFF2CC")
arrow(8.3, 4.6, 9.1, 4.1)
arrow(7.7, 3.3, 8.1, 3.3)
box(2.6, 0.55, 4.2, 1.45,
    "FREEZE: hyperparameters + selection rule\nwritten to frozen_candidates.json\n(before any test access)", "#CFE2F3", bold=False)
arrow(9.5, 2.55, 6.8, 1.3)
arrow(6.0, 2.55, 5.4, 2.0)
box(7.4, 0.55, 3.5, 1.45,
    "ONE final evaluation of all frozen\ncandidates on TEST\n(refit on TRAIN; no further changes)", "#F4CCCC")
arrow(6.8, 1.25, 7.4, 1.25)
ax.plot([10.9, 11.3, 11.3], [4.95, 4.95, 1.25], color="#CC0000", lw=1.3, ls="--")
arrow(11.3, 1.25, 10.9, 1.25, color="#CC0000", ls="--")
ax.text(11.42, 3.1, "no access until freeze", color="#CC0000", fontsize=7.5, rotation=90, va="center")
ax.text(0.1, 0.15, "Q3 uses the same protocol on California housing (12,384 / 4,128 / 4,128; KFold CV).",
        fontsize=8, style="italic")
fig.tight_layout()
save_fig(fig, "q1_protocol_diagram")
plt.close(fig)

save_json(summary, "q1_summary")
print(pd.Series({k: v for k, v in summary.items() if not isinstance(v, dict)}))
print(agg.to_string())
print(dev_tab.to_string())
