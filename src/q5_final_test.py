"""Question 5 (e) - the single, final evaluation of all FROZEN candidates on the
untouched test set. Run exactly once, after q5_selection.py wrote
results/artifacts/frozen_candidates.json. Nothing here feeds back into tuning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, f1_score, roc_auc_score)

from common import ART, load_json, save_json, save_table, set_seed, telco_split, SEED

assert (ART / "frozen_candidates.json").exists(), "Run q5_selection.py (freeze) first."
frozen = load_json("frozen_candidates")
set_seed()
# importing q5_selection's candidate builder would re-run the study, so rebuild here
import q5_candidates as qc  # noqa: E402

X_train, X_val, X_test, y_train, y_val, y_test = telco_split()
cands = qc.build(frozen)
rows, per_class = [], []
yt = y_test.to_numpy()
preds = {}
for name, est in cands.items():
    est.fit(X_train, y_train)
    p = est.predict(X_test)
    pr = est.predict_proba(X_test)[:, 1]
    preds[name] = p
    rep = classification_report(yt, p, output_dict=True, zero_division=0)
    rows.append({"model": name, "selected": name == frozen["selected_model"],
                 "accuracy": accuracy_score(yt, p), "macro_f1": f1_score(yt, p, average="macro"),
                 "roc_auc": roc_auc_score(yt, pr), "pr_auc": average_precision_score(yt, pr),
                 "recall_churn": rep["1"]["recall"], "precision_churn": rep["1"]["precision"],
                 "f1_no": rep["0"]["f1-score"], "f1_churn": rep["1"]["f1-score"]})
test = pd.DataFrame(rows)
save_table(test, "q5_final_test")
sel = frozen["selected_model"]
rng = np.random.default_rng(SEED)
bs = []
for _ in range(10000):
    i = rng.integers(0, len(yt), len(yt))
    bs.append(f1_score(yt[i], preds[sel][i], average="macro"))
save_json({"selected": sel, "test_macro_f1_ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
           "n_test": int(len(yt)), "test_churn_rate": float(yt.mean())}, "q5_final_test")
print(test.to_string())
print("selected:", sel, np.percentile(bs, [2.5, 97.5]))
