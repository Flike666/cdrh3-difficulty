#!/usr/bin/env bash
# Energy-free evaluation: rmsd + AAR(seqid) for every generated sample. No Ray, no PyRosetta.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$HERE/baseline_diffab/results/codesign_single}"
conda run -n diffab python "$HERE/repro/03b_eval_finite.py" \
  --diffab "$HERE/baseline_diffab" \
  --root "$ROOT" \
  --out "$ROOT/summary.csv"
echo "Wrote $ROOT/summary.csv"
