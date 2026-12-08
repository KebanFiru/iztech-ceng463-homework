"""Question 3 single untouched final evaluation (D15) on the California Housing
test partition (n=4,128). Refits the exact CV-selected Q3 pipelines from
src/q3_regression.py without modifying any hyperparameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import DATA, N_JOBS, SEED, TAB, save_table, set_seed
from plot_style import write_latex_table

TARGET = "median_house_value"
NUM = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
CAT = ["ocean_proximity"]


def prep(scale: bool = True) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(steps), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20), CAT),
        ],
        verbose_feature_names_out=False,
    )


def rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def main() -> None:
    set_seed(SEED)
    df = pd.read_csv(DATA / "housing.csv")
    X, y = df[NUM + CAT], df[TARGET].to_numpy()
    ybin = pd.qcut(y, 5, labels=False, duplicates="drop")
    X_tmp, X_test, y_tmp, y_test, b_tmp, _ = train_test_split(
        X, y, ybin, test_size=0.2, stratify=ybin, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=b_tmp, random_state=SEED
    )
    assert len(X_test) == 4128

    saved_val = pd.read_csv(TAB / "q3_val_metrics.csv").set_index("model")

    # Exact CV-selected Q3 configurations from results/tables/q3_tuning.csv
    specs = {
        "Dummy (mean)": Pipeline([("pre", prep(True)), ("m", DummyRegressor())]),
        "OLS": Pipeline([("pre", prep(True)), ("m", LinearRegression())]),
        "Ridge": Pipeline([("pre", prep(True)), ("m", Ridge(alpha=0.1778279410038923))]),
        "Lasso": Pipeline([("pre", prep(True)), ("m", Lasso(alpha=1.0, max_iter=50000))]),
        "Decision Tree": Pipeline([("pre", prep(False)), ("m", DecisionTreeRegressor(max_depth=None, min_samples_leaf=20, random_state=SEED))]),
        "Random Forest": Pipeline([("pre", prep(False)), ("m", RandomForestRegressor(n_estimators=150, max_features=0.6, min_samples_leaf=1, random_state=SEED, n_jobs=1))]),
    }

    rows = []
    for name, est in specs.items():
        est.fit(X_train, y_train)
        val_rmse = rmse(y_val, est.predict(X_val))
        assert abs(val_rmse - float(saved_val.loc[name, "val_RMSE"])) < 1.0, (
            f"Val RMSE mismatch for {name}: {val_rmse} vs {saved_val.loc[name, 'val_RMSE']}"
        )
        p_test = est.predict(X_test)
        rows.append({
            "Model": name,
            "Val RMSE": val_rmse,
            "Test MAE": float(mean_absolute_error(y_test, p_test)),
            "Test RMSE": rmse(y_test, p_test),
            "Test R2": float(r2_score(y_test, p_test)),
        })

    df_test = pd.DataFrame(rows)
    save_table(df_test, "q3_final_test")
    save_both_tex(
        df_test,
        "t_q3_test",
        fmt={
            "Val RMSE": "{:,.0f}",
            "Test MAE": "{:,.0f}",
            "Test RMSE": "{:,.0f}",
            "Test R2": "{:.3f}",
        },
        colspec="lrrrr",
        size=r"\footnotesize",
    )
    print("D15 California Housing untouched test results (n=4,128):\n", df_test.to_string(index=False))


if __name__ == "__main__":
    main()
