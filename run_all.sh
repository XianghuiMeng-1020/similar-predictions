#!/usr/bin/env bash
# End-to-end reproduction: download data, fit, analyze, verify.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

"$PY" scripts/00_download_data.py
"$PY" scripts/01_fit_primary.py
"$PY" scripts/smoke_test.py
"$PY" scripts/02_analyze_primary.py
"$PY" scripts/03_secondary_analyses.py
"$PY" scripts/04_fit_matched.py
"$PY" scripts/05_compare_matched.py
"$PY" scripts/06_sensitivity_regularization_registration.py
"$PY" scripts/07_supplementary_tables.py
"$PY" scripts/08_make_figures.py
"$PY" scripts/09_verify.py
