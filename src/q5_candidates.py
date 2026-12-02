"""Builds the finalized candidate pipelines from the tuned (CV-selected)
hyperparameters of Q2 and Q4. Shared by q5_selection.py and q5_final_test.py
so that the frozen candidates are byte-for-byte the same pipelines."""
from __future__ import annotations

from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (SEED, ShiftNonNegative, prep_categorical_nb, prep_onehot,
                    prep_ordinal)

FAMILY = {"Logistic Regression": "linear", "Categorical NB": "probabilistic", "k-NN": "instance-based",
          "Decision Tree": "single tree", "Random Forest": "bagging ensemble",
          "AdaBoost": "boosting ensemble", "Gradient Boosting": "boosting ensemble"}


def _strip(d):
    return {k.split("__")[-1]: v for k, v in d.items() if k.startswith("clf__")}


def build(params: dict) -> dict:
    """params must contain 'params_q2' and 'params_q4' (best_params dicts)."""
    q2, q4 = params["params_q2"], params["params_q4"]
    nb_bins = q2["Categorical NB"]["pre__num__bin__n_bins"]
    return {
        "Logistic Regression": Pipeline([("pre", prep_onehot()),
                                         ("clf", LogisticRegression(max_iter=5000, **_strip(q2["Logistic Regression"])))]),
        "Categorical NB": Pipeline([("pre", prep_categorical_nb(nb_bins)), ("shift", ShiftNonNegative()),
                                    ("clf", CategoricalNB(**_strip(q2["Categorical NB"])))]),
        "k-NN": Pipeline([("pre", prep_onehot()), ("clf", KNeighborsClassifier(**_strip(q2["k-NN"])))]),
        "Decision Tree": Pipeline([("pre", prep_ordinal()),
                                   ("clf", DecisionTreeClassifier(random_state=SEED, **_strip(q4["Decision Tree"])))]),
        "Random Forest": Pipeline([("pre", prep_ordinal()),
                                   ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1,
                                                                  **_strip(q4["Random Forest"])))]),
        "AdaBoost": Pipeline([("pre", prep_ordinal()),
                              ("clf", AdaBoostClassifier(random_state=SEED, **_strip(q4["AdaBoost"])))]),
        "Gradient Boosting": Pipeline([("pre", prep_ordinal()),
                                       ("clf", GradientBoostingClassifier(random_state=SEED,
                                                                          **_strip(q4["Gradient Boosting"])))]),
    }
