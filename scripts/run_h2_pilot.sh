#!/usr/bin/env bash
set -uo pipefail
B=${REPO_ROOT:-$(pwd)}; D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"
export H2_TEMPLATES=$B/h2_templates.pkl
for PT in 60 30 15; do
  export H2_PARTIAL_T=$PT
  echo "[pilot] $(date +%H:%M:%S) partial_t=$PT"
  for i in 0 1 2 3 4 5; do
    python design_testset.py "$i" -c configs/test/h2_pilot.yml -s 2022 -d cuda -o results/h2_pilot_pt$PT 2>&1 | grep -vE "it/s\]|INFO" | tail -1
  done
  python "$B/03b_eval_finite.py" --diffab "$D" --root results/h2_pilot_pt$PT --out results/h2_pilot_pt$PT/summ.csv 2>&1 | tail -1
done
echo "H2_PILOT_DONE_$(date +%H:%M:%S)"
