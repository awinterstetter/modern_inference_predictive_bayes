#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."              # repo root, so uv finds pyproject.toml

export N=${N:-200}                   # training size (used by all scripts)
N_TEST=${N_TEST:-25}                 # test points
RANDOM_X=${RANDOM_X:-0}              # 1: test points drawn uniformly from the x range, 0: even grid
export SEED=${SEED:-1}
export OUTDIR=${OUTDIR:-output}      # everything from this run goes here

# start from an empty output folder on every run
rm -rf -- "${OUTDIR:?}"
mkdir -p "$OUTDIR"

ppd_args=(--n "$N" --n-test "$N_TEST" --seed "$SEED" --out "$OUTDIR/ppd_tabicl.npz")
[[ "$RANDOM_X" == 1 ]] && ppd_args+=(--random-x)
uv run python code/make_ppd.py "${ppd_args[@]}"
uv run python code/plot_ppd.py --npz "$OUTDIR/ppd_tabicl.npz"   # saves ppd_across_x.png
uv run python code/simulation.py     # saves $OUTDIR/figure1_optimal.png

echo "Outputs in $OUTDIR/:"
ls "$OUTDIR"
