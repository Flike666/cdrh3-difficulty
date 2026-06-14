#!/usr/bin/env bash
set -uo pipefail
B=${REPO_ROOT:-$(pwd)}; D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"
export H2_TEMPLATES=$B/h2_templates.pkl
for PT in 30 15; do
  export H2_PARTIAL_T=$PT
  echo "[h2full] $(date +%H:%M:%S) ===== partial_t=$PT ====="
  for i in $(seq 0 99); do
    python design_testset.py "$i" -c configs/test/tier1_temporal.yml -s 2022 -d cuda -o results/h2_full_pt$PT 2>&1 | grep -vE "it/s\]|INFO" | tail -1
  done
  python "$B/03b_eval_finite.py" --diffab "$D" --root results/h2_full_pt$PT --out results/h2_full_pt$PT/summ.csv 2>&1 | tail -1
  echo "[h2full] $(date +%H:%M:%S) partial_t=$PT DONE"
done
echo "H2_FULL_DONE_$(date +%H:%M:%S)"
