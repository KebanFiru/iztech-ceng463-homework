"""Generate all Q1 Telco audit LaTeX tables and overview figures deterministically
from data/telco_churn.csv (matching common.py clean_telco and telco_split, seed 463):
- t_telco_audit.tex
- t_cls_raw_distribution.tex
- t_cls_train_validation_distribution.tex
- t_telco_numeric_summary.tex
- t_telco_categorical_summary.tex
- fig_telco_class_distribution.pdf/.png
- fig_telco_missingness.pdf/.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from common import (
    CATEGORICAL,
    NUMERIC,
    SEED,
    TAB,
    TARGET,
    clean_telco,
    load_telco_raw,
    save_fig,
    set_seed,
    telco_split,
)
from plot_style import BLUE, ORANGE, RED, REPORT_TAB, apply_plot_style, esc, write_latex_table


def _write_both_raw(lines: list[str], name: str) -> None:
    text = "\n".join(lines) + "\n"
    REPORT_TAB.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    (REPORT_TAB / f"{name}.tex").write_text(text)
    (TAB / f"{name}.tex").write_text(text)


def _fmt_num_edge(val: float) -> str:
    if float(val).is_integer():
        return str(int(val))
    return f"{val:g}"


def make_raw_and_split_tables(df_clean: pd.DataFrame) -> None:
    n_tot = len(df_clean)
    n_no = int((df_clean[TARGET] == 0).sum())
    n_yes = int((df_clean[TARGET] == 1).sum())
    assert n_tot == 7043 and n_no == 5174 and n_yes == 1869

    _write_both_raw(
        [
            r"\scriptsize",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"class & count & share (\%) \\",
            r"\midrule",
            f"No churn & {n_no} & {100 * n_no / n_tot:.2f} \\\\",
            f"Churn & {n_yes} & {100 * n_yes / n_tot:.2f} \\\\",
            r"\midrule",
            f"Total & {n_tot} & 100.00 \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ],
        "t_cls_raw_distribution",
    )

    X_train, X_val, X_test, y_train, y_val, y_test = telco_split(SEED)
    del X_train, X_val, X_test, y_test  # test labels never touched
    tr_n = len(y_train)
    va_n = len(y_val)
    tr_no, tr_yes = int((y_train == 0).sum()), int((y_train == 1).sum())
    va_no, va_yes = int((y_val == 0).sum()), int((y_val == 1).sum())

    _write_both_raw(
        [
            r"\scriptsize",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"class & train count & train share (\%) & validation count & validation share (\%) \\",
            r"\midrule",
            f"No churn & {tr_no} & {100 * tr_no / tr_n:.2f} & {va_no} & {100 * va_no / va_n:.2f} \\\\",
            f"Churn & {tr_yes} & {100 * tr_yes / tr_n:.2f} & {va_yes} & {100 * va_yes / va_n:.2f} \\\\",
            r"\midrule",
            f"Total & {tr_n} & 100.00 & {va_n} & 100.00 \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ],
        "t_cls_train_validation_distribution",
    )


def make_numeric_summary_table(df_clean: pd.DataFrame) -> None:
    rows = []
    for col in NUMERIC:
        s_all = df_clean[col]
        miss = int(s_all.isna().sum())
        s = s_all.dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        iqr_out = int(((s < lo) | (s > hi)).sum())
        zero_pct = 100.0 * float((s == 0).sum()) / len(s_all)
        rows.append({
            "feature": col,
            "mean": f"{s.mean():.4f}",
            "sd": f"{s.std(ddof=1):.4f}",
            "min": _fmt_num_edge(float(s.min())),
            "median": f"{s.median():.4f}",
            "max": _fmt_num_edge(float(s.max())),
            "skewness": f"{s.skew():.4f}",
            "zero (%)": f"{zero_pct:.2f}",
            "IQR outliers": iqr_out,
            "missing": miss,
        })
    df_num = pd.DataFrame(rows)
    write_latex_table(df_num, "t_telco_numeric_summary", colspec="lrrrrrrrrr", size=r"\scriptsize")
    write_latex_table(df_num, "t_telco_numeric_summary", colspec="lrrrrrrrrr", size=r"\scriptsize", out_dir=TAB)


def make_categorical_summary_table(raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    rows = []
    y = raw[TARGET]
    for col in CATEGORICAL:
        s = raw[col]  # keeps 0/1 for SeniorCitizen as in the raw file
        vc = s.value_counts(dropna=True)
        rarest_lvl = str(vc.index[-1])
        rarest_cnt = int(vc.iloc[-1])
        rare_lt20 = int((vc < 20).sum())
        miss = int(df_clean[col].isna().sum())
        ct = pd.crosstab(s, y)
        chi2 = float(chi2_contingency(ct, correction=False)[0])
        k = min(ct.shape) - 1
        cramer_v = float(np.sqrt(chi2 / (len(raw) * k))) if k > 0 else 0.0
        rows.append({
            "feature": col,
            "levels": int(s.nunique(dropna=True)),
            "levels <20 rows": rare_lt20,
            "rarest level (count)": f"{rarest_lvl} ({rarest_cnt})",
            "missing": miss,
            "Cramer's V with Churn": cramer_v,
        })
    df_cat = pd.DataFrame(rows)
    assert abs(float(df_cat.loc[df_cat["feature"] == "Contract", "Cramer's V with Churn"].iloc[0]) - 0.4101) < 1e-3
    colspec = r"lrr>{\raggedright\arraybackslash}p{4.2cm}rr"
    fmt = {"Cramer's V with Churn": "{:.4f}"}
    write_latex_table(df_cat, "t_telco_categorical_summary", fmt=fmt, colspec=colspec, size=r"\scriptsize")
    write_latex_table(df_cat, "t_telco_categorical_summary", fmt=fmt, colspec=colspec, size=r"\scriptsize", out_dir=TAB)


def make_full_audit_table(raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    notes = {
        "customerID": "Unique customer identifier; exclude from predictors.",
        "SeniorCitizen": "Binary 0/1 attribute; treat as categorical.",
        "tenure": "11 customers have tenure 0.",
        "MultipleLines": "``No phone service'' overlaps PhoneService = No.",
        "OnlineSecurity": "``No internet service'' overlaps InternetService = No.",
        "OnlineBackup": "``No internet service'' overlaps InternetService = No.",
        "DeviceProtection": "``No internet service'' overlaps InternetService = No.",
        "TechSupport": "``No internet service'' overlaps InternetService = No.",
        "StreamingTV": "``No internet service'' overlaps InternetService = No.",
        "StreamingMovies": "``No internet service'' overlaps InternetService = No.",
        "Contract": "Strong churn predictor; retained as nominal.",
        "TotalCharges": "11 blank values; all correspond to tenure = 0.",
        "Churn": "Binary target; Yes means customer churned.",
    }
    n = len(raw)
    rows = []
    for col in raw.columns:
        if col == "customerID":
            ftype = "identifier"
            uniq = int(raw[col].nunique())
            miss = int(raw[col].isna().sum())
            rng_mode = "unique per customer"
        elif col == TARGET:
            ftype = "target"
            vc = raw[col].value_counts()
            uniq = int(vc.shape[0])
            miss = int(raw[col].isna().sum())
            mode_val, mode_cnt = str(vc.index[0]), int(vc.iloc[0])
            rng_mode = f"{mode_val} ({mode_cnt}; {100 * mode_cnt / n:.1f}%)"
        elif col in NUMERIC:
            ftype = "numeric"
            s = df_clean[col]
            uniq = int(s.nunique(dropna=True))
            miss = int(s.isna().sum())
            rng_mode = f"[{_fmt_num_edge(float(s.min()))}, {_fmt_num_edge(float(s.max()))}]"
        else:
            ftype = "categorical"
            vc = raw[col].value_counts()
            uniq = int(vc.shape[0])
            miss = int(df_clean[col].isna().sum())
            mode_val, mode_cnt = str(vc.index[0]), int(vc.iloc[0])
            rng_mode = f"{mode_val} ({mode_cnt}; {100 * mode_cnt / n:.1f}%)"

        rows.append({
            "column": col,
            "type": ftype,
            "unique": uniq,
            "missing": miss,
            "missing (%)": f"{100 * miss / n:.2f}",
            "range / mode": rng_mode,
            "audit note": notes.get(col, ""),
        })

    df_audit = pd.DataFrame(rows)
    assert int(df_audit.loc[df_audit["column"] == "TotalCharges", "missing"].iloc[0]) == 11
    colspec = r">{\raggedright\arraybackslash}p{2.1cm}lrrr>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{4.7cm}"
    write_latex_table(df_audit, "t_telco_audit", colspec=colspec, size=r"\scriptsize", raw_cols={"audit note"})
    write_latex_table(df_audit, "t_telco_audit", colspec=colspec, size=r"\scriptsize", raw_cols={"audit note"}, out_dir=TAB)


def make_q1_overview_figures(df_clean: pd.DataFrame) -> None:
    # 1. Class distribution
    n_tot = len(df_clean)
    counts = [int((df_clean[TARGET] == 0).sum()), int((df_clean[TARGET] == 1).sum())]
    labels = ["No churn", "Churn"]

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    bars = ax.bar(labels, counts, width=0.56, color=[BLUE, ORANGE], edgecolor="none")
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 110,
            f"{cnt:,}\n({100 * cnt / n_tot:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
        )
    ax.set_ylim(0, max(counts) * 1.19)
    ax.set_ylabel("Customers")
    ax.set_title("Telco Customer Churn: raw class distribution", fontweight="normal", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "fig_telco_class_distribution")
    plt.close(fig)

    # 2. Missingness bar chart
    miss_cols = df_clean.isna().sum()[lambda s: s > 0]
    pct = 100.0 * miss_cols / len(df_clean)
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    y = np.arange(len(miss_cols))
    ax.barh(y, pct.values, height=0.52, color=RED)
    for yi, (cnt, p) in enumerate(zip(miss_cols.values, pct.values)):
        ax.text(p + 0.004, yi, f"{int(cnt)} ({p:.2f}%)", va="center", fontsize=9.0)
    ax.set_yticks(y, list(miss_cols.index))
    ax.set_xlim(0.0, max(pct.values) * 1.65)
    ax.set_xlabel("% missing")
    ax.set_title("Missing values per column", fontweight="normal", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "fig_telco_missingness")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    apply_plot_style()
    raw = load_telco_raw()
    df_clean = clean_telco(raw)
    make_raw_and_split_tables(df_clean)
    make_numeric_summary_table(df_clean)
    make_categorical_summary_table(raw, df_clean)
    make_full_audit_table(raw, df_clean)
    make_q1_overview_figures(df_clean)
    print("Q1 audit tables and overview figures generated deterministically.")


if __name__ == "__main__":
    main()
