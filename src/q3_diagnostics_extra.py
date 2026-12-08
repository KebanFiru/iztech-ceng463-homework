"""Question 3 diagnostic follow-up on California Housing TRAINING partition only:
- D9: 5-fold CV ablation testing log1p(target), domain ratio features, and both
  for tuned Ridge and Random Forest.
- D10: Spatial Block 5-fold CV (20 KMeans spatial regions + GroupKFold) vs.
  Random 5-fold KFold CV to quantify spatial autocorrelation optimism.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import DATA, N_JOBS, SEED, TAB, save_table, set_seed
from plot_style import write_latex_table

TARGET = "median_house_value"
NUM = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
CAT = ["ocean_proximity"]

# Exact tuned hyperparameters from results/tables/q3_tuning.csv
RIDGE_ALPHA = 0.1778279410038923
RF_PARAMS = {"n_estimators": 150, "max_features": 0.6, "min_samples_leaf": 1, "random_state": SEED, "n_jobs": N_JOBS}


class RatioFeatureAdder(BaseEstimator, TransformerMixin):
    """Appends rooms_per_household, bedrooms_per_room, and population_per_household
    inside the pipeline after median imputation (order matches NUM)."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        # NUM indices: 3=total_rooms, 4=total_bedrooms, 5=population, 6=households
        rooms = arr[:, 3]
        bedrooms = arr[:, 4]
        pop = arr[:, 5]
        hh = np.maximum(arr[:, 6], 1e-6)
        rph = rooms / hh
        bpr = bedrooms / np.maximum(rooms, 1e-6)
        pph = pop / hh
        return np.column_stack([arr, rph, bpr, pph])


def make_prep(scale: bool, ratios: bool) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if ratios:
        steps.append(("ratios", RatioFeatureAdder()))
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(steps), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20), CAT),
        ],
        verbose_feature_names_out=False,
    )


def make_estimator(model_name: str, ratios: bool, log_target: bool):
    if model_name == "Ridge":
        pipe = Pipeline([("pre", make_prep(scale=True, ratios=ratios)), ("m", Ridge(alpha=RIDGE_ALPHA))])
    else:
        pipe = Pipeline([("pre", make_prep(scale=False, ratios=ratios)), ("m", RandomForestRegressor(**RF_PARAMS))])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def load_q3_train():
    df = pd.read_csv(DATA / "housing.csv")
    X, y = df[NUM + CAT], df[TARGET].to_numpy()
    ybin = pd.qcut(y, 5, labels=False, duplicates="drop")
    X_tmp, X_test, y_tmp, y_test, b_tmp, _ = train_test_split(
        X, y, ybin, test_size=0.2, stratify=ybin, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=b_tmp, random_state=SEED
    )
    del X_val, y_val, X_test, y_test  # training partition only
    return X_train, y_train


def main() -> None:
    set_seed(SEED)
    X_train, y_train = load_q3_train()
    cv_rand = KFold(5, shuffle=True, random_state=SEED)
    scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

    # --- D9: Feature / Target Transform Ablation on Train 5-fold CV ---
    settings = [
        ("Baseline (raw target, 8 num)", False, False),
        ("log1p(y) target (expm1 RMSE)", False, True),
        ("Ratio features (+3 domain ratios)", True, False),
        ("Combined (log1p(y) + ratios)", True, True),
    ]
    abl_rows = []
    base_scores = {}
    for label, use_ratios, use_log in settings:
        res_r = cross_validate(
            make_estimator("Ridge", use_ratios, use_log), X_train, y_train,
            cv=cv_rand, scoring=scoring, n_jobs=N_JOBS,
        )
        res_f = cross_validate(
            make_estimator("Random Forest", use_ratios, use_log), X_train, y_train,
            cv=cv_rand, scoring=scoring, n_jobs=1,
        )
        r_rmse = -res_r["test_rmse"]
        f_rmse = -res_f["test_rmse"]
        if not use_ratios and not use_log:
            base_scores["Ridge"] = (float(r_rmse.mean()), float(r_rmse.std(ddof=0)), float(res_r["test_r2"].mean()), float(res_r["test_r2"].std(ddof=0)))
            base_scores["RF"] = (float(f_rmse.mean()), float(f_rmse.std(ddof=0)), float(res_f["test_r2"].mean()), float(res_f["test_r2"].std(ddof=0)))
            # Verify against saved q3_tuning.csv
            q3_tune = pd.read_csv(TAB / "q3_tuning.csv")
            saved_r = float(q3_tune.loc[q3_tune["model"] == "Ridge", "cv_rmse"].iloc[0])
            saved_f = float(q3_tune.loc[q3_tune["model"] == "Random Forest", "cv_rmse"].iloc[0])
            assert abs(r_rmse.mean() - saved_r) < 1.0, f"Ridge CV RMSE mismatch: {r_rmse.mean()} vs {saved_r}"
            assert abs(f_rmse.mean() - saved_f) < 1.0, f"RF CV RMSE mismatch: {f_rmse.mean()} vs {saved_f}"

        rf_delta = float(f_rmse.mean()) - base_scores["RF"][0]
        abl_rows.append({
            "Setting": label,
            "Ridge RMSE": float(r_rmse.mean()),
            "Ridge sd": float(r_rmse.std(ddof=0)),
            "RF RMSE": float(f_rmse.mean()),
            "RF sd": float(f_rmse.std(ddof=0)),
            "RF delta vs base": rf_delta,
        })

    df_abl = pd.DataFrame(abl_rows)
    save_table(df_abl, "q3_ablation")
    save_both_tex(
        df_abl,
        "t_q3_ablation",
        fmt={
            "Ridge RMSE": "{:,.0f}",
            "Ridge sd": "{:,.0f}",
            "RF RMSE": "{:,.0f}",
            "RF sd": "{:,.0f}",
            "RF delta vs base": "{:+,.0f}",
        },
        colspec="lrrrrr",
        size=r"\scriptsize",
    )
    print("D9 Ablation:\n", df_abl.to_string(index=False))

    # --- D10: Spatial Block CV (20 KMeans regions + GroupKFold) ---
    kmeans = KMeans(n_clusters=20, random_state=SEED, n_init=10)
    groups = kmeans.fit_predict(X_train[["latitude", "longitude"]])
    gkf = GroupKFold(n_splits=5)

    sp_rows = []
    for name, key in [("Ridge", "Ridge"), ("Random Forest", "RF")]:
        b_rmse, b_rmse_sd, b_r2, b_r2_sd = base_scores[key]
        sp_rows.append({
            "Model": name,
            "CV scheme": "Random 5-fold KFold",
            "RMSE mean": b_rmse,
            "RMSE sd": b_rmse_sd,
            "R2 mean": b_r2,
            "R2 sd": b_r2_sd,
        })
        res_sp = cross_validate(
            make_estimator(name, False, False), X_train, y_train,
            cv=gkf, groups=groups, scoring=scoring,
            n_jobs=1 if name == "Random Forest" else N_JOBS,
        )
        sp_rmse = -res_sp["test_rmse"]
        sp_r2 = res_sp["test_r2"]
        sp_rows.append({
            "Model": name,
            "CV scheme": "Spatial block 5-fold (20 regions)",
            "RMSE mean": float(sp_rmse.mean()),
            "RMSE sd": float(sp_rmse.std(ddof=0)),
            "R2 mean": float(sp_r2.mean()),
            "R2 sd": float(sp_r2.std(ddof=0)),
        })

    df_sp = pd.DataFrame(sp_rows)
    save_table(df_sp, "q3_spatial_cv")
    save_both_tex(
        df_sp,
        "t_q3_spatial_cv",
        fmt={
            "RMSE mean": "{:,.0f}",
            "RMSE sd": "{:,.0f}",
            "R2 mean": "{:.3f}",
            "R2 sd": "{:.3f}",
        },
        colspec="llrrrr",
        size=r"\scriptsize",
    )
    print("D10 Spatial Block CV:\n", df_sp.to_string(index=False))


if __name__ == "__main__":
    main()
