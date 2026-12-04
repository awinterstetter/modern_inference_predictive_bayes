#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."              # repo root, so uv finds pyproject.toml

# Figure 2 (Nagler & Ruegamer): coverage and width vs n for (d, J) = (1, 1) and (20, 20).
# Finished runs are cached in $OUTDIR/runs, so rerunning resumes / only re-plots.
OUTDIR=${OUTDIR:-output/figure2}
REPS=${REPS:-20}                     # simulated datasets per (d, J, n), paper: 20
N_LIST=${N_LIST:-"50 100 200 400 800"}
SETTINGS=${SETTINGS:-"1,1 20,20"}    # d,J pairs

args=(--outdir "$OUTDIR" --reps "$REPS" --n $N_LIST --settings $SETTINGS)
[[ -n "${B:-}" ]] && args+=(--B "$B")       # default: DEFAULT_B_POSTSAMPLES in martingale.py
[[ -n "${T:-}" ]] && args+=(--T "$T")       # default: DEFAULT_T_FWDSAMPLES in martingale.py

uv run python code/figure2.py "${args[@]}"
