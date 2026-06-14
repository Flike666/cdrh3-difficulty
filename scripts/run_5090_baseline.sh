#!/usr/bin/env bash
set -uo pipefail
B=${REPO_ROOT:-$(pwd)}; D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"
N=$(python - <<'PY'
from diffab.utils.misc import load_config
from diffab.datasets import get_dataset
cfg,_=load_config('configs/test/h3only_baseline.yml')
print('NVAL', len(get_dataset(cfg.dataset.test)))
PY
)
N=$(echo "$N" | grep NVAL | awk '{print $2}')
echo "[5090base] $(date +%H:%M:%S) N=$N (H3-only, 100 samples each)"
for i in $(seq 0 $((N-1))); do
  echo "[5090base] === idx $i/$((N-1)) $(date +%H:%M:%S) ==="
  python design_testset.py "$i" -c configs/test/h3only_baseline.yml -s 2022 -d cuda 2>&1 | grep -vE "it/s\]|INFO\]" | tail -1
done
echo "[5090base] $(date +%H:%M:%S) eval"
python "$B/03b_eval_finite.py" --diffab "$D" --root results/codesign_single --out results/codesign_single/summary_5090.csv 2>&1 | tail -2
echo "[5090base] aggregate"
python "$B/04_aggregate.py" --summary results/codesign_single/summary_5090.csv
echo "BASE5090_DONE_$(date +%H:%M:%S)"
