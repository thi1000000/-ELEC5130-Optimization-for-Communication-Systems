#!/usr/bin/env bash
# Short reproduction: tests, two simulations, evaluation, solver validation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY="${PYTHON:-python}"
"$PY" -m pytest -q
"$PY" -m scripts.quick_check
"$PY" -m experiments.convergence --cond lawn_u0.1 --cvxpy
