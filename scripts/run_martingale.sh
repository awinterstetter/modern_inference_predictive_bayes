#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."              # repo root, so uv finds pyproject.toml

OUTDIR=${OUTDIR:-output}
PPD=${PPD:-$OUTDIR/ppd_tabicl.npz}   # produced by scripts/run_ppd.sh
B=${B:-50}                           # posterior chains
T=${T:-200}                           # forward samples per chain
RHO=${RHO:-0.99}
SEED=${SEED:-1}
BIAS_INFLATION=${BIAS_INFLATION:-1.1}

if [[ ! -f "$PPD" ]]; then
    echo "missing $PPD - run scripts/run_ppd.sh first" >&2
    exit 1
fi

uv run python code/run_martingale.py \
    --npz "$PPD" \
    --out "$OUTDIR/martingale.npz" \
    --B "$B" --T "$T" --rho "$RHO" --seed "$SEED" \
    --bias-inflation "$BIAS_INFLATION"
