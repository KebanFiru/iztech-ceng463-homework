"""Question 5 post-hoc test-set paired bootstrap (D14):
Post-hoc, computed after the freeze; does NOT modify frozen_candidates.json or
the selected model. Evaluates paired bootstrap (B=10,000, seed 463) of LR vs.
each of the 6 other frozen candidates on Test Macro-F1 with Holm-Bonferroni
adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import q5_candidates as qc
from common import SEED, TAB, load_json, save_table, set_seed, telco_split
from plot_style import write_latex_table
from q5_diagnostics_extra import holm_adjust


def save_both_tex(df: pd.DataFrame, name: str, **kwargs) -> None:
    write_latex_table(df, name, **kwargs)
    write_latex_table(df, name, out_dir=TAB, **kwargs)


def main() -> None:
    set_seed(SEED)
    frozen = load_json("frozen_candidates")
    saved_test = pd.read_csv(TAB / "q5_final_test.csv").set_index("model")

    X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
    del X_val, y_val

    cands = qc.build(frozen)
    yt = y_test.to_numpy()
    preds = {}
    for name, est in cands.items():
        est.fit(X_train, y_train)
        p = est.predict(X_test)
        preds[name] = p
        got_f1 = float(f1_score(yt, p, average="macro"))
        assert abs(got_f1 - float(saved_test.loc[name, "macro_f1"])) < 1e-6, (
            f"Test Macro-F1 mismatch for {name}: {got_f1} vs {saved_test.loc[name, 'macro_f1']}"
        )

    leader = frozen["selected_model"]  # Logistic Regression
    n = len(yt)
    b_res = 10000
    rng = np.random.default_rng(SEED)
    idx_mat = rng.integers(0, n, size=(b_res, n))

    # Compute per-resample binary Macro-F1 via vectorised confusion counts on shared indices
    boot_f1 = {name: np.empty(b_res, dtype=float) for name in cands}
    for b in range(b_res):
        ii = idx_mat[b]
        yb = yt[ii]
        for name, p in preds.items():
            pb = p[ii]
            tp = float(((yb == 1) & (pb == 1)).sum())
            fp = float(((yb == 0) & (pb == 1)).sum())
            fn = float(((yb == 1) & (pb == 0)).sum())
            tn = float(((yb == 0) & (pb == 0)).sum())
            f1_0 = (2.0 * tn) / (2.0 * tn + fp + fn) if (2.0 * tn + fp + fn) > 0 else 0.0
            f1_1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
            boot_f1[name][b] = 0.5 * (f1_0 + f1_1)

    rows = []
    f1_lr_obs = float(f1_score(yt, preds[leader], average="macro"))
    for name in cands:
        if name == leader:
            continue
        obs_diff = f1_lr_obs - float(f1_score(yt, preds[name], average="macro"))
        dd = boot_f1[leader] - boot_f1[name]
        ci_lo, ci_hi = np.percentile(dd, [2.5, 97.5])
        p_two = min(1.0, 2.0 * min(float((dd <= 0).mean()), float((dd >= 0).mean())))
        rows.append({
            "Comparison": f"LR - {name}",
            "Obs. diff": obs_diff,
            "95% CI low": float(ci_lo),
            "95% CI high": float(ci_hi),
            "p-value": p_two,
        })

    df_post = pd.DataFrame(rows)
    df_post["Holm p-value"] = holm_adjust(df_post["p-value"].to_numpy())
    df_post = df_post.sort_values("Obs. diff", ascending=False).reset_index(drop=True)

    save_table(df_post, "q5_posthoc_test_bootstrap")
    save_both_tex(
        df_post,
        "t_q5_posthoc_test_bootstrap",
        fmt={
            "Obs. diff": "{:+.4f}",
            "95% CI low": "{:+.4f}",
            "95% CI high": "{:+.4f}",
            "p-value": "{:.4f}",
            "Holm p-value": "{:.4f}",
        },
        colspec="lrrrrr",
        size=r"\scriptsize",
    )
    print("D14 Post-hoc test paired bootstrap (B=10,000):\n", df_post.to_string(index=False))


if __name__ == "__main__":
    main()
