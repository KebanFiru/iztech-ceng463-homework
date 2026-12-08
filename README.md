# CENG 463 – Machine Learning Take-Home Midterm (Code & Results)

Code, configuration and generated results for a reproducible machine-learning study covering the full
workflow of the course: data preparation and leakage control, classification, regression, tree ensembles,
and robust model selection with a single final test evaluation.

| Question | Topic | Dataset |
|---|---|---|
| Q1 | Data audit, partitioning, leakage-safe preprocessing, controlled leakage demonstration | Telco Customer Churn |
| Q2 | Logistic Regression, Naive Bayes, k-NN, class imbalance, error analysis | Telco Customer Churn |
| Q3 | OLS, Ridge, Lasso, tree/forest regression, bias–variance, residual analysis | California Housing |
| Q4 | Decision Tree, Random Forest, AdaBoost, Gradient Boosting, feature importance | Telco Customer Churn |
| Q5 | CV variation, robustness, paired bootstrap, multi-criteria selection, one final test evaluation | Telco Customer Churn |

---

## Table of contents
1. [Key results](#1-key-results)
2. [Datasets](#2-datasets)
3. [Experimental protocol](#3-experimental-protocol)
4. [Repository layout](#4-repository-layout)
5. [Setup](#5-setup)
6. [Reproducing the results](#6-reproducing-the-results)
7. [What each script produces](#7-what-each-script-produces)
8. [Output files](#8-output-files)
9. [Computing environment](#9-computing-environment)
10. [Documented deviations and known limitations](#10-documented-deviations-and-known-limitations)
11. [LLM usage disclosure](#11-llm-usage-disclosure)
12. [References](#12-references)

---

## 1. Key results

All numbers below are produced by the scripts in this repository (seed 463) and can be checked against the
files in `results/`. A full index of every table and figure, grouped by question, is in
[`results/README.md`](results/README.md).

**Classification (Telco churn, 26.5 % positive class)**

| Finding | Value | Source file |
|---|---|---|
| Majority-class dummy | accuracy 0.735, Macro-F1 0.424, churn recall 0.000 | `tables/q2_val_metrics.csv` |
| Best CV Macro-F1 in Q2 (Logistic Regression) | 0.745 | `tables/q2_tuning_summary.csv` |
| Tree ensembles (Q4) | CV Macro-F1 0.730–0.736 | `tables/q4_tuning.csv` |
| Leakage demo: feature selection on all rows, pure-noise features | CV ROC-AUC 0.498 (valid) vs 0.592 (invalid) | `tables/q1_leakage_demo.csv` |
| Leakage demo: target-encoded `customerID` on all rows | Macro-F1 1.000 (invalid) | `tables/q1_leakage_demo.csv` |
| Paired bootstrap, LR vs k-NN (validation, 10,000 resamples) | ΔMacro-F1 = +0.007, 95 % CI [−0.009, +0.023] | `artifacts/q5_summary.json` |
| Macro-F1 under 1-SD numeric noise | k-NN 0.700, LR 0.622 | `tables/q5_robustness.csv` |
| Selected model (frozen before testing) | Logistic Regression | `artifacts/frozen_candidates.json` |
| Final test result (single evaluation) | Macro-F1 0.722 (95 % CI [0.693, 0.749]), ROC-AUC 0.839, PR-AUC 0.652 | `tables/q5_final_test.csv` |

**Regression (California Housing, target in USD)** — `results/tables/q3_val_metrics.csv`

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---|---|---|
| Dummy (mean) | 91,214 | 114,998 | 0.000 |
| OLS / Ridge / Lasso | ≈ 49,500 | ≈ 68,300 | 0.647 |
| Decision Tree | 40,402 | 59,960 | 0.728 |
| Random Forest | 32,582 | 49,200 | 0.817 |

**Selected figures**

| Robustness under input corruption (Q5) | Paired bootstrap, LR vs k-NN (Q5) |
|---|---|
| ![Robustness](results/figures/q5_robustness.png) | ![Bootstrap](results/figures/q5_bootstrap.png) |

![Complexity and learning curves (Q3)](results/figures/q3_complexity_curves.png)

---

## 2. Datasets

The datasets are **not stored in this repository**. Both are public; `src/download_data.py` downloads them into
`data/` and verifies their SHA-256 checksums, so every run uses exactly the files the stored results were
produced with:

```bash
python src/download_data.py
```
`run_all.sh` calls this step automatically. Files already present with the correct checksum are not downloaded
again; if an upstream file ever changes, the script prints a checksum mismatch.

### 2.1 Telco Customer Churn (Q1, Q2, Q4, Q5)
- **Source:** IBM sample data — <https://github.com/IBM/telco-customer-churn-on-icp4d>, file `data/Telco-Customer-Churn.csv`
- **Local file (after download):** `data/telco_churn.csv`
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (Yes = 1,869 / 26.5 %, No = 5,174 / 73.5 %)
- **Features:** 3 numeric (`tenure`, `MonthlyCharges`, `TotalCharges`), 16 categorical, 1 identifier (`customerID`, never used as a predictor)
- **Data-quality issues:** 11 blank `TotalCharges` values (all `tenure = 0`), 22 duplicate rows after dropping the ID, collinear "No internet service" / "No phone service" levels

### 2.2 California Housing (Q3)
- **Source:** 1990 U.S. census (Pace & Barry, 1997); copy from <https://github.com/ageron/handson-ml2>, file `datasets/housing/housing.csv`
- **Local file (after download):** `data/housing.csv`
- **Size:** 20,640 block groups × 10 columns
- **Target:** `median_house_value` (USD, censored at 500,001)
- **Features:** 8 numeric, 1 categorical (`ocean_proximity`; the level `ISLAND` has only 5 rows)
- **Data-quality issues:** 207 missing `total_bedrooms`, censored target and `housing_median_age` (capped at 52), extreme persons-per-household outliers

### 2.3 Checksums (SHA-256)
```
telco_churn.csv  16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
housing.csv      8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e
```

---

## 3. Experimental protocol

```
Raw CSV ──► label-free row cleaning ──► ONE stratified split (seed 463)
                                            │
             ┌──────────────────────────────┼──────────────────────────┐
             ▼                              ▼                          ▼
     TRAIN (60 %, 4,225)          VALIDATION (20 %, 1,409)     TEST (20 %, 1,409)
     5-fold stratified CV         error analysis, robustness,   LOCKED until the
     → hyperparameter tuning      bootstrap, importance, MCDA   freeze file exists
             │                              │                          │
             └──────────► FREEZE (frozen_candidates.json) ◄────────────┘
                                   │
                                   ▼
                  ONE final evaluation of all frozen candidates on TEST
```
![Protocol diagram](results/figures/q1_protocol_diagram.png)

Leakage controls:
- The split is made **before** any transformation is fitted.
- Imputation, scaling, one-hot/ordinal encoding, binning and oversampling all live inside scikit-learn
  `Pipeline` / `ColumnTransformer` objects, so they are re-fitted on each training fold only.
- Unknown categories are handled explicitly (`handle_unknown="ignore"` or `unknown_value=-1`).
- Oversampling (`TrainOnlyOversampler` in `src/common.py`) runs inside `fit()` only; validation folds are never resampled.
- Decision thresholds are chosen on out-of-fold **training** predictions, not on validation labels.
- `q5_final_test.py` refuses to run unless `results/artifacts/frozen_candidates.json` exists.
- The deliberately invalid procedures in Q1 are labelled `INVALID` and used only in the leakage demonstration.

Regression (Q3) follows the same protocol with a 12,384 / 4,128 / 4,128 split (stratified on target quintiles)
and shuffled 5-fold KFold CV.

---

## 4. Repository layout

```
CENG463/
├── README.md                  this file
├── requirements.txt           pinned Python dependencies
├── run_all.sh                 captures the environment, downloads the data, runs every experiment in order, records times
├── run_docker.sh              collects host details, builds the Docker image and runs run_all.sh in it
├── Dockerfile                 python:3.13-slim + pinned requirements
├── docker-compose.yml         service definition, volume mounts for data/ and results/
├── .dockerignore
├── .gitignore
├── data/                      empty in Git; filled by src/download_data.py
│   └── .gitkeep
├── src/
│   ├── capture_environment.py writes results/environment.txt (container + host + packages + thread pools)
│   ├── download_data.py       downloads both CSVs and verifies SHA-256 checksums
│   ├── common.py              seed, data loading, fixed split, CV splitter, preprocessing builders, oversampler, helpers
│   ├── q1_data.py             audit, stratified vs random sampling, pipelines, leakage demo, protocol diagram
│   ├── q2_classification.py   Dummy / Logistic Regression / Categorical NB / Gaussian NB / k-NN, imbalance, error analysis
│   ├── q3_regression.py       Dummy / OLS / Ridge / Lasso / Decision Tree / Random Forest regression
│   ├── q4_trees.py            Decision Tree / Random Forest / AdaBoost / Gradient Boosting, importance
│   ├── q5_candidates.py       builds the finalised candidate pipelines (shared by the two Q5 scripts)
│   ├── q5_selection.py        repeated CV, robustness, paired bootstrap, MCDA + sensitivity, FREEZE
│   └── q5_final_test.py       the single final test evaluation
└── results/
    ├── README.md              index of every table and figure, grouped by question
    ├── tables/                every result table as CSV, including full CV grids
    ├── figures/               every figure as PNG and PDF
    ├── artifacts/             JSON summaries, tuned hyperparameters, frozen candidates, final test summary
    ├── environment.txt        hardware/software summary of the run
    └── timings.csv            wall-clock time per script
```

---

## 5. Setup

### Option A – Docker (recommended; used for the stored results)
Requirements: Docker with the Compose plugin. Nothing else needs to be installed on the host.

```bash
git clone <repository-url>
cd CENG463
./run_docker.sh
```
`run_docker.sh` records the host details the container cannot see (host OS, kernel, machine, GPU, Docker
version, base-image digest), builds the image from `Dockerfile` (`python:3.13-slim` + pinned
`requirements.txt`) and runs the full pipeline (`run_all.sh`) inside the container. The container writes
directly into the host folders `data/` and `results/` (mounted as volumes), so the outputs appear on the host
when the run finishes and files are owned by the host user.

Without the helper script (e.g. on Windows/macOS), the same run is:
```bash
docker compose build
docker compose run --rm midterm
```
In that case the host fields in `results/environment.txt` read "not provided".

**Getting the results out of the container:** nothing to copy — after the run, open `results/` on the host:
`results/tables/*.csv`, `results/figures/*.png|pdf`, `results/artifacts/*.json`, `results/environment.txt`
and the console logs `results/logs_*.txt`. To re-run a single step after a full run (the data and earlier
outputs it depends on are then already in the mounted folders):
```bash
docker compose run --rm midterm python src/q2_classification.py
```

### Option B – Local Python environment
Requirements: Python ≥ 3.11 (tested with 3.13.18) and internet access to `raw.githubusercontent.com` for the data download.

```bash
git clone <repository-url>
cd CENG463
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
```

Pinned versions (`requirements.txt`): numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2.
Other versions will probably work, but the stored results were produced with these.

---

## 6. Reproducing the results

### Everything at once (~15 minutes in Docker on the machine in Section 9)
```bash
./run_docker.sh      # Docker (Option A)
# or
bash run_all.sh      # local environment (Option B)
```
Both run the same `run_all.sh`: environment capture, data download, Q1–Q5, followed by the supplementary diagnostic, Q3 test, and report-builder scripts in order. Console output of each modelling step is also written to `results/logs_*.txt` (not tracked in Git).

### Step by step
The order matters because later scripts read the tuned hyperparameters of earlier ones.

| Step | Command (run inside `src/`) | Reads | Approx. time* |
|---|---|---|---|
| 0a | `python capture_environment.py` | – | < 1 s |
| 0b | `python download_data.py` | GitHub (raw URLs) | 6 s |
| 1 | `python q1_data.py` | `data/telco_churn.csv` | 29 s |
| 2 | `python q2_classification.py` | – | 42 s |
| 3 | `python q3_regression.py` | `data/housing.csv` | 207 s |
| 4 | `python q4_trees.py` | `q2_summary.json` | 478 s |
| 5 | `python q5_selection.py` | `q2_summary.json`, `q4_summary.json` | 123 s |
| 6 | `python q5_final_test.py` | `frozen_candidates.json` | 17 s |
| | **total** | | **903 s (≈ 15 min)** |

\* Measured inside Docker on the machine described in Section 9 (`n_jobs=2`) for the core pipeline
(`download_data.py`–`q5_final_test.py`) in `results/timings.csv`. Image pull/build time is not included. Times
depend on the hardware. The supplementary scripts in Section 7 (`q2_diagnostics_extra.py`,
`q3_diagnostics_extra.py`, `q4_encoding_ablation.py`, `q5_diagnostics_extra.py`, `q5_posthoc_test.py`,
`q3_final_test.py`, and the table/figure generators) were executed individually in the same Docker environment
after the 903 s core run so that frozen artifacts remain untouched; their outputs reside in `results/tables/`,
`results/figures/`, and `report/tables/` without separate entries in `timings.csv` or `logs_*.txt`.

> **Important — test-set rule.** `q5_final_test.py` is the *only* script that loads the test labels, and it
> was run once, after the freeze. Re-running it reproduces the same deterministic numbers, but it must never
> be used to compare or change models. All other scripts delete the test partition right after the split.

### Determinism
A single global seed (`SEED = 463` in `src/common.py`) controls Python/NumPy randomness, the data split,
CV shuffles, estimators, noise injection and bootstrap resampling. On the same hardware and thread configuration
the outputs are identical between runs. Across machines, small differences can appear: the pipeline was first run
outside Docker on a 2-core Intel Xeon and then reproduced in Docker on the machine in Section 9. Both runs
selected the same hyperparameters and the same final model (Logistic Regression) with identical test metrics.
The differences were limited to timing-based values (including the cost criterion of the multi-criteria
selection), k-NN scores that differ by at most 0.0008 (near-tied neighbour distances with another CPU/thread
count), and floating-point noise in the last digits of some regression coefficients.

---

## 7. What each script produces

| Script | Main outputs |
|---|---|
| `q1_data.py` | `q1_audit_table`, `q1_stratified_vs_random`, `q1_leakage_demo` tables; `q1_stratified_vs_random.pdf`, `q1_protocol_diagram.pdf/png`; `q1_summary.json` |
| `q2_classification.py` | tuning summary + full grids, validation metrics, per-class metrics, imbalance study, error segments, 17 inspected error cases; confusion matrices, ROC/PR, hyperparameter, threshold and score-distribution figures; `q2_summary.json` |
| `q3_regression.py` | audit, tuning, validation metrics, coefficients, bootstrap coefficient stability, top residuals; target/correlation, complexity/learning curves, regularisation paths, residual plots; `q3_summary.json` |
| `q4_trees.py` | tuning + grids, Gini vs entropy, small-tree leaves, RF max_features vs tree correlation, comparison with timings, impurity vs permutation importance, noise-feature and grouped-permutation demos; tree, RF, boosting and importance figures; `q4_summary.json` |
| `q5_selection.py` | repeated-CV variation, robustness (noise and missing cells), pairwise bootstrap, MCDA raw/normalised scores, one-at-a-time and Dirichlet sensitivity; CV boxplot, robustness and bootstrap figures; `frozen_candidates.json`, `q5_summary.json` |
| `q5_final_test.py` | `q5_final_test.csv`, `q5_final_test.json` (selected model and its test Macro-F1 CI) |
| `q2_diagnostics_extra.py` | `q2_cost_analysis.csv` (`t_q2_cost_analysis.tex`), `q2_calibration.csv` (`t_q2_calibration.tex`), `fig_q2_cost_curve.pdf/png`, `fig_q2_calibration.pdf/png` (train/val only) |
| `q3_diagnostics_extra.py` | `q3_ablation.csv` (`t_q3_ablation.tex`), `q3_spatial_cv.csv` (`t_q3_spatial_cv.tex`) (5-fold train CV only) |
| `q4_encoding_ablation.py` | `q4_encoding_ablation.csv` (`t_q4_encoding_ablation.tex`) (5-fold train CV only) |
| `q5_diagnostics_extra.py` | `q5_nadeau_bengio.csv` (`t_q5_nadeau_bengio.tex`), `q5_mcda_rank_norm.csv` (`t_q5_mcda_rank_norm.tex`) |
| `q5_posthoc_test.py` | `q5_posthoc_test_bootstrap.csv` (`t_q5_posthoc_test_bootstrap.tex`) (post-hoc after freeze) |
| `q3_final_test.py` | `q3_final_test.csv` (`t_q3_test.tex`) (single untouched California Housing test evaluation) |
| `make_q1_audit_tables.py`, `make_report_tables.py`, `make_summary_tables.py` | Deterministically convert `data/` and `results/` into `booktabs` LaTeX tables (`report/tables/` and `results/tables/`) and Q1 overview figures |
| `plot_style.py`, `plot_q1_diagnostics.py`, `plot_q2_heatmaps.py`, `plot_q3_spatial_residuals.py`, `plot_q5_evaluation.py` | Diagnostic/comparison figures (`fig_q1_*`, `fig_q2_heat_*`, `fig_q3_residual_map.*`, `fig_q5_test.*`, `q5_mcda_sensitivity.*`) |

---

## 8. Output files

See [`results/README.md`](results/README.md) for a file-by-file index with all figures.

- `results/tables/*.csv` – machine-readable results; `*_grid_*.csv` hold every evaluated hyperparameter configuration.
- `results/figures/*.png` / `*.pdf` – every figure (PNG for viewing on GitHub, PDF as vector graphics).
- `results/artifacts/*.json` – summaries consumed by later scripts:
  - `q2_summary.json`, `q4_summary.json` – CV-selected hyperparameters
  - `frozen_candidates.json` – timestamped freeze: pipelines, hyperparameters, selection rule, selected model
  - `q5_final_test.json` – final selected model and its test confidence interval

---

## 9. Computing environment

The stored results were produced by `./run_docker.sh` (full pipeline inside Docker). Recorded automatically in
[`results/environment.txt`](results/environment.txt) by `src/capture_environment.py`:

| Item | Value |
|---|---|
| Host machine | ASUS TUF Gaming F15 FX507VU (laptop) |
| CPU | 13th Gen Intel Core i7-13620H, 10 physical / 16 logical cores |
| RAM | 15.2 GiB |
| Host OS | Fedora Linux 43, kernel 7.3.6 |
| Docker | Engine 29.10.1, Compose 5.8.1; no CPU/RAM limits on the container |
| Base image | `python:3.13-slim` (`python@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7`) |
| Container | Debian GNU/Linux 13 (trixie), Python 3.13.18 |
| Packages | numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 |
| GPU | Host has an NVIDIA RTX 4050 (Mobile); not exposed to the container and not used by any script |
| Parallelism | `n_jobs = 2` (scikit-learn); BLAS/OpenMP thread pools at their default of 16 threads |
| Seed | 463 |
| Run time | 903 s (≈ 15 min) for the core Q1–Q5 pipeline (`results/timings.csv`); supplementary scripts run individually afterward |

No dataset reduction was needed; all required comparisons were run on the full data.

---

## 10. Documented deviations and known limitations

- The Gaussian NB grid initially ended at var_smoothing = 1, where the optimum sat on the grid boundary, so it was
  widened to 10 during development. The stored results come from a complete re-run with the widened grid, so the
  freeze file and all results are consistent with the code in this repository.
- The validation partition is reused by several analyses (error analysis, robustness, importance, MCDA), so after
  the selection step only the test result is an unbiased estimate.
- Macro-F1 at a fixed 0.5 threshold is a proxy for business value; a deployed churn model should use a cost-based threshold.
- Interpretability and implementation-complexity scores in the MCDA are expert judgements on a 1–5 scale; the
  sensitivity analysis (`q5_sensitivity_*.csv`) shows that the LR vs k-NN decision depends on these weights.
- Both datasets are snapshots (a fictional company sample and 1990 census data); results do not transfer directly
  to other populations or time periods.

---

## 11. LLM usage disclosure

I used Claude (Anthropic) to assist with coding, debugging, and environment setup for this repository. This assistance included writing and debugging code; preparing `requirements.txt`, `run_all.sh`, `.gitignore`, and the data-download script; and, with Claude Code, setting up Docker and the environment-capture script. I also used Claude to prepare the README's technical setup and reproducibility instructions. I independently selected the datasets and designed the experiments, and I wrote the report and its scientific interpretation. I did not fabricate or manually edit any results; I generated every number, table, and figure in `results/` by executing the code in this repository.

---

## 12. References

1. IBM, *Telco Customer Churn* sample dataset. <https://github.com/IBM/telco-customer-churn-on-icp4d>
2. R. K. Pace and R. Barry, "Sparse spatial autoregressions", *Statistics & Probability Letters*, 33(3):291–297, 1997.
3. A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*, 2nd ed., O'Reilly, 2019. <https://github.com/ageron/handson-ml2>
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12:2825–2830, 2011.
5. T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009.
6. L. Breiman, "Random Forests", *Machine Learning* 45:5–32, 2001.
7. C. Strobl et al., "Bias in random forest variable importance measures", *BMC Bioinformatics* 8:25, 2007.
8. B. Efron and R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
