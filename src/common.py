"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be identical across Questions 1, 2, 4 and 5
(data loading, cleaning, the fixed split, preprocessing builders)
lives here so that every script sees exactly the same partitions.
"""
from __future__ import annotations

import json
import os
import re
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

SEED = 463
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
ART = ROOT / "results" / "artifacts"
for _d in (FIG, TAB, ART):
    _d.mkdir(parents=True, exist_ok=True)

N_JOBS = 2


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------- Telco data
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUM = ["SeniorCitizen"]  # 0/1 integer, treated as categorical
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"
CLASS_NAMES = ["No churn", "Churn"]


def load_telco_raw() -> pd.DataFrame:
    return pd.read_csv(DATA / "telco_churn.csv")


def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, label-free cleaning only (safe before splitting).

    * TotalCharges is stored as text; 11 blank strings become NaN
      (imputation happens later, inside the pipeline, on training data).
    * SeniorCitizen 0/1 is recoded to "No"/"Yes" so that it is handled as a
      categorical variable like the other yes/no columns.
    * customerID is kept (for traceability and the leakage demo) but is
      never used as a predictor.
    No rows are dropped here; duplicates are analysed in q1.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", np.nan))
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def telco_split(seed: int = SEED):
    """Fixed stratified 60/20/20 train/validation/test split.

    Returns X_train, X_val, X_test, y_train, y_val, y_test (pandas objects;
    X still contains customerID which the pipelines drop).
    """
    df = clean_telco(load_telco_raw())
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def cv_splitter(seed: int = SEED, n_splits: int = 5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# ------------------------------------------------------ preprocessing builders
def numeric_pipe(scale: bool = True) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def prep_onehot(scale: bool = True) -> ColumnTransformer:
    """For distance/linear models: median-impute + standardise numerics,
    most-frequent impute + one-hot categoricals (unknown -> all zeros)."""
    return ColumnTransformer([
        ("num", numeric_pipe(scale), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)


def prep_ordinal() -> ColumnTransformer:
    """For tree models: no scaling (split thresholds are scale invariant),
    ordinal codes for categoricals, unknown categories -> -1."""
    return ColumnTransformer([
        ("num", numeric_pipe(scale=False), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
        ]), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)


def prep_categorical_nb(n_bins: int = 5) -> ColumnTransformer:
    """For CategoricalNB: numerics are discretised into quantile bins
    (bin edges learned on training data only); categoricals ordinal-coded.
    Unknown categories map to an extra code handled via min_categories."""
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                     strategy="quantile", quantile_method="averaged_inverted_cdf")),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
        ]), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)


class ShiftNonNegative(BaseEstimator):
    """CategoricalNB needs non-negative integer codes; unknown (-1) -> 0 is
    avoided by shifting every code by +1 so that 0 is the 'unknown' code."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X) + 1

    def fit_transform(self, X, y=None):
        return self.transform(X)


class TrainOnlyOversampler(BaseEstimator, ClassifierMixin):
    """Random oversampling of the minority class applied ONLY inside fit().

    Wrapping the final estimator guarantees that resampling happens after
    preprocessing, on the training fold only; validation folds and
    prediction are never resampled.
    """

    def __init__(self, estimator=None, random_state: int = SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        n_max = counts.max()
        idx = []
        for c, n in zip(classes, counts):
            c_idx = np.flatnonzero(y == c)
            idx.append(c_idx)
            if n < n_max:
                idx.append(rng.choice(c_idx, n_max - n, replace=True))
        idx = np.concatenate(idx)
        self.estimator_ = clone(self.estimator).fit(X[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


# ------------------------------------------------------------------ helpers
def slug(name: str) -> str:
    """'k-NN' -> 'knn', 'Dummy (majority)' -> 'dummy_majority'."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower().replace("-", ""))).strip("_")


def save_table(df: pd.DataFrame, name: str, float_fmt: str = "%.4f",
               index: bool = False, caption: str | None = None) -> None:
    """Writes a result table as CSV to results/tables/."""
    df.to_csv(TAB / f"{name}.csv", index=index)


def save_fig(fig, name: str) -> None:
    """Writes a figure as vector PDF and as PNG (PNG renders directly on GitHub)."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)


def save_json(obj, name: str) -> None:
    (ART / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def load_json(name: str):
    return json.loads((ART / f"{name}.json").read_text())


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
