#!/usr/bin/env bash
# Full reproduction of the report results. Usage: bash scripts/reproduce_all.sh [JOBS]
# Settings are the defaults of the code, exported to configs/. Output goes to data/ and results/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
JOBS="${1:-4}"
PY="${PYTHON:-python}"
"$PY" -m scripts.export_configs
"$PY" -m experiments.study --stage simulate --jobs "$JOBS"            # (a) 90 logs; finished logs are skipped
"$PY" -m experiments.study --stage evaluate --jobs "$JOBS"            # (b) DR, Drupt, stage 1-2 (batch)
"$PY" -m experiments.study --stage report
"$PY" -m experiments.study_extras --stage causal --jobs "$JOBS"       # (b) causal mode
"$PY" -m experiments.study_extras --stage constraints --jobs "$JOBS"  # (c) SOC constraints and multipliers
"$PY" -m experiments.study_extras --stage report
"$PY" -m experiments.convergence --cvxpy                              # (d) KKT, duality gap, ADMM vs CVXPY
"$PY" -m figures.make_paper_figures                                   # (e) figures
"$PY" -m figures.render_scene
"$PY" -m scripts.compare_reference
