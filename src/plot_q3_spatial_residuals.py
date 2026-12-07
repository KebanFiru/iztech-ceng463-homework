"""Question 3 geographic price and Random Forest residual map on California Housing
validation split (refits only the already-tuned RF pipeline with seed 463 and
verifies exact agreement with saved results/tables/q3_val_metrics.csv)."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from common import DATA, N_JOBS, SEED, TAB, save_fig, set_seed
from plot_style import apply_plot_style


def make_fig_q3_residual_map() -> None:
    set_seed(SEED)
    df = pd.read_csv(DATA / "housing.csv")
    target = "median_house_value"
    num_cols = [
        "longitude", "latitude", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income",
    ]
    cat_cols = ["ocean_proximity"]

    # Exact Q3 stratified quintile split from src/q3_regression.py
    X, y = df[num_cols + cat_cols], df[target].to_numpy()
    ybin = pd.qcut(y, 5, labels=False, duplicates="drop")
    X_tmp, _, y_tmp, _, b_tmp, _ = train_test_split(
        X, y, ybin, test_size=0.2, stratify=ybin, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=b_tmp, random_state=SEED
    )

    # Exact already-tuned RF pipeline (max_features=0.6, min_samples_leaf=1)
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    rf_pipe = Pipeline([
        ("pre", pre),
        ("m", RandomForestRegressor(
            n_estimators=150, max_features=0.6, min_samples_leaf=1,
            random_state=SEED, n_jobs=N_JOBS,
        )),
    ])
    rf_pipe.fit(X_train, y_train)
    y_pred = rf_pipe.predict(X_val)
    resid = y_val - y_pred

    saved_val = pd.read_csv(TAB / "q3_val_metrics.csv")
    saved_rf = saved_val.loc[saved_val["model"] == "Random Forest"].iloc[0]
    got_rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
    got_r2 = float(r2_score(y_val, y_pred))
    assert abs(got_rmse - float(saved_rf["val_RMSE"])) < 1.0, (
        f"RF val RMSE mismatch: got {got_rmse}, saved {saved_rf['val_RMSE']}"
    )
    print(f"Q3 RF spatial map verified: val RMSE={got_rmse:,.2f}, R2={got_r2:.4f}")

    lon = X_val["longitude"].to_numpy()
    lat = X_val["latitude"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), sharex=True, sharey=True)

    ord_val = np.argsort(y_val)
    sc1 = ax1.scatter(
        lon[ord_val], lat[ord_val], c=y_val[ord_val] / 1e3,
        cmap="viridis", s=10, alpha=0.72, linewidths=0, rasterized=True,
    )
    ax1.set_title("Validation Actual median_house_value")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.grid(alpha=0.22)
    ax1.set_aspect(1.0 / np.cos(np.deg2rad(37.0)))
    cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.044, pad=0.03)
    cb1.set_label("Actual house value (k USD)")

    ord_res = np.argsort(np.abs(resid))
    norm = TwoSlopeNorm(vmin=-200.0, vcenter=0.0, vmax=200.0)
    sc2 = ax2.scatter(
        lon[ord_res], lat[ord_res], c=resid[ord_res] / 1e3,
        cmap="RdBu_r", norm=norm, s=10, alpha=0.78, linewidths=0, rasterized=True,
    )
    ax2.set_title("Random Forest Validation Residuals (Actual − Predicted)")
    ax2.set_xlabel("Longitude")
    ax2.grid(alpha=0.22)
    ax2.set_aspect(1.0 / np.cos(np.deg2rad(37.0)))
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.044, pad=0.03, extend="both")
    cb2.set_label("Residual (k USD; red = under-predicted)")

    cities = [
        ("San Francisco", -122.42, 37.77, (-38, 10)),
        ("Los Angeles", -118.24, 34.05, (-52, -14)),
        ("San Diego", -117.16, 32.72, (-46, -12)),
        ("Sacramento", -121.49, 38.58, (8, 8)),
    ]
    for ax in (ax1, ax2):
        for cname, clon, clat, (dx, dy) in cities:
            ax.plot(clon, clat, marker="o", ms=3.5, color="black", mec="white", mew=0.6)
            ax.annotate(
                cname, (clon, clat), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.3, fontweight="bold", color="#1A1A1A",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.72},
            )

    fig.suptitle(
        f"California Housing Validation Split (n = {len(y_val):,}): Spatial Price Distribution and RF Residuals",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    save_fig(fig, "fig_q3_residual_map")
    plt.close(fig)


def main() -> None:
    apply_plot_style()
    make_fig_q3_residual_map()


if __name__ == "__main__":
    main()
