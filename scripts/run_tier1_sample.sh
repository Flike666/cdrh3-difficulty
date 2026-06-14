#!/usr/bin/env bash
set -uo pipefail
B=${REPO_ROOT:-$(pwd)}; D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"
N=100
echo "[tier1] $(date +%H:%M:%S) sampling $N temporal structures (H3-only, 100 samples, seed 2022)"
for i in $(seq 0 $((N-1))); do
  echo "[tier1] === idx $i/$((N-1)) $(date +%H:%M:%S) ==="
  python design_testset.py "$i" -c configs/test/tier1_temporal.yml -s 2022 -d cuda 2>&1 | grep -vE "it/s\]|INFO\]" | tail -1
done
echo "[tier1] $(date +%H:%M:%S) eval (energy-free)"
python "$B/03b_eval_finite.py" --diffab "$D" --root results/tier1_temporal --out results/tier1_temporal/summary_tier1.csv 2>&1 | tail -2
echo "TIER1_SAMPLE_DONE_$(date +%H:%M:%S)"
