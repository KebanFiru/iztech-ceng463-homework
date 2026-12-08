#!/usr/bin/env bash
# Runs the complete pipeline: environment capture, data download, Q1-Q5 (about 15 minutes in Docker on
# the machine documented in README.md; per-script times are written to results/timings.csv).
# Used directly or as the default command of the Docker image (see run_docker.sh).
# The order matters: Q4 reads the Q2 tuned parameters, Q5 reads Q2 + Q4,
# and q5_final_test.py refuses to run before q5_selection.py has written
# results/artifacts/frozen_candidates.json.
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p ../results
python capture_environment.py                                # writes results/environment.txt

TIMES=../results/timings.csv
echo "step,seconds" > "$TIMES"
now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.1f", b - a }'; }
# step <script> [log file]: runs one script and records its wall-clock time
step() {
    local t0
    t0=$(now)
    if [ -n "${2:-}" ]; then python "$1" | tee "../results/$2"; else python "$1"; fi
    echo "$1,$(elapsed "$t0")" >> "$TIMES"
}
T0=$(now)

step download_data.py                                  # fetch + verify the two CSVs
step q1_data.py           logs_q1.txt
step q2_classification.py logs_q2.txt
step q3_regression.py     logs_q3.txt
step q4_trees.py          logs_q4.txt
step q5_selection.py      logs_q5_selection.txt        # ends with the FREEZE
step q5_final_test.py     logs_q5_test.txt             # the one and only test evaluation

# Post-freeze / supplementary diagnostics, ablations, Q3 test evaluation, and report visuals
step q2_diagnostics_extra.py      logs_q2_extra.txt
step q3_diagnostics_extra.py      logs_q3_extra.txt
step q4_encoding_ablation.py      logs_q4_encoding.txt
step q5_diagnostics_extra.py      logs_q5_extra.txt
step q5_posthoc_test.py           logs_q5_posthoc.txt
step q3_final_test.py             logs_q3_test.txt
step make_q1_audit_tables.py
step make_report_tables.py
step make_summary_tables.py
step plot_q1_diagnostics.py
step plot_q2_heatmaps.py
step plot_q3_spatial_residuals.py
step plot_q5_evaluation.py

echo "total,$(elapsed "$T0")" >> "$TIMES"
cat "$TIMES"
