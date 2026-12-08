"""Question 4 encoding ablation (D11) on Telco TRAINING 5-fold stratified CV:
compares ordinal vs. one-hot categorical encoding for tuned Decision Tree and
Random Forest using identical hyperparameters and folds (seed 463).
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (
    N_JOBS,
    SEED,
    TAB,
    cv_splitter,
    load_json,
    prep_onehot,
    prep_ordinal,
    save_table,
    set_seed,
    telco_split,
)
from plot_style import write_latex_table


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def main() -> None:
    set_seed(SEED)
    X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
    del X_val, X_test, y_val, y_test  # training CV only

    q4_params = load_json("q4_summary")["best_params"]
    q4_tune = pd.read_csv(TAB / "q4_tuning.csv")
    cv = cv_splitter()

    dt_p = {k.split("__")[-1]: v for k, v in q4_params["Decision Tree"].items()}
    rf_p = {k.split("__")[-1]: v for k, v in q4_params["Random Forest"].items()}

    specs = [
        ("Decision Tree", lambda: DecisionTreeClassifier(random_state=SEED, **dt_p), N_JOBS),
        ("Random Forest", lambda: RandomForestClassifier(random_state=SEED, n_jobs=1, **rf_p), N_JOBS),
    ]

    rows = []
    for name, mk_clf, jobs in specs:
        pipe_ord = Pipeline([("pre", prep_ordinal()), ("clf", mk_clf())])
        pipe_ohe = Pipeline([("pre", prep_onehot(scale=False)), ("clf", mk_clf())])

        res_ord = cross_validate(pipe_ord, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=jobs)
        res_ohe = cross_validate(pipe_ohe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=jobs)

        ord_mean = float(res_ord["test_score"].mean())
        ord_std = float(res_ord["test_score"].std(ddof=0))
        ohe_mean = float(res_ohe["test_score"].mean())
        ohe_std = float(res_ohe["test_score"].std(ddof=0))

        saved_mean = float(q4_tune.loc[q4_tune["model"] == name, "cv_macro_f1"].iloc[0])
        assert abs(ord_mean - saved_mean) < 1e-4, f"{name} ordinal CV mismatch: {ord_mean} vs {saved_mean}"

        rows.append({
            "Model": name,
            "Ordinal CV F1": ord_mean,
            "Ordinal sd": ord_std,
            "One-hot CV F1": ohe_mean,
            "One-hot sd": ohe_std,
            "Delta (One-hot - Ord.)": ohe_mean - ord_mean,
        })

    df_enc = pd.DataFrame(rows)
    save_table(df_enc, "q4_encoding_ablation")
    save_both_tex(
        df_enc,
        "t_q4_encoding_ablation",
        fmt={
            "Ordinal CV F1": "{:.4f}",
            "Ordinal sd": "{:.4f}",
            "One-hot CV F1": "{:.4f}",
            "One-hot sd": "{:.4f}",
            "Delta (One-hot - Ord.)": "{:+.4f}",
        },
        colspec="lrrrrr",
        size=r"\footnotesize",
    )
    print("D11 Encoding ablation:\n", df_enc.to_string(index=False))


if __name__ == "__main__":
    main()
