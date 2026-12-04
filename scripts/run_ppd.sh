#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."              # repo root, so uv finds pyproject.toml

export N=${N:-200}                   # training size (used by all scripts)
N_TEST=${N_TEST:-100}                # test points
export SEED=${SEED:-1}
export OUTDIR=${OUTDIR:-output}      # everything from this run goes here

# start from an empty output folder on every run
rm -rf -- "${OUTDIR:?}"
mkdir -p "$OUTDIR"

uv run python code/make_ppd.py --n "$N" --n-test "$N_TEST" --seed "$SEED" --out "$OUTDIR/ppd_tabicl.npz"
uv run python code/plot_ppd.py --npz "$OUTDIR/ppd_tabicl.npz"   # saves ppd_across_x.png
uv run python code/simulation.py     # saves $OUTDIR/figure1_optimal.png

echo "Outputs in $OUTDIR/:"
ls "$OUTDIR"
