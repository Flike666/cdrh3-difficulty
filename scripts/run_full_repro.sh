#!/usr/bin/env bash
set -uo pipefail
B=${REPO_ROOT:-$(pwd)}
D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"
# 1) wait for data extraction
echo "[repro] waiting for POSTDL_DONE..."
for i in $(seq 1 240); do
  grep -q POSTDL_DONE "$B/postdl.log" 2>/dev/null && { echo "[repro] data ready"; break; }
  grep -qE "CORRUPT|FAILED" "$B/postdl.log" 2>/dev/null && { echo "[repro] DATA FAILED"; exit 1; }
  sleep 10
done
echo "[repro] chothia pdbs: $(ls data/all_structures/chothia 2>/dev/null | wc -l)"
# 2) build dataset cache + resolve test N (preprocessing — the long CPU step)
echo "[repro] $(date +%H:%M:%S) building dataset cache + resolving N (preprocess all filtered structures)..."
python - > /tmp/nval.txt 2>> "$B/repro.log" <<PY
from diffab.utils.misc import load_config
from diffab.datasets import get_dataset
cfg,_ = load_config('configs/test/codesign_single.yml')
ds = get_dataset(cfg.dataset.test)
print('NVAL', len(ds))
PY
cat /tmp/nval.txt
N=$(grep NVAL /tmp/nval.txt | awk '{print $2}')
if [ -z "$N" ]; then echo "[repro] FAILED to resolve N"; exit 2; fi
echo "[repro] $(date +%H:%M:%S) test set N=$N structures; starting sampling (all 6 CDRs, 100 samples each)"
# 3) sample every test structure (faithful: full config). Per-index failure is non-fatal.
for i in $(seq 0 $((N-1))); do
  echo "[repro] === idx $i/$((N-1)) $(date +%H:%M:%S) ==="
  python design_testset.py "$i" -c configs/test/codesign_single.yml -s 2022 -d cuda 2>&1 | grep -vE "it/s\]|INFO\]" | tail -2 || echo "[repro] WARN idx $i failed"
done
echo "[repro] $(date +%H:%M:%S) sampling done; evaluating (energy-free)..."
# 4) energy-free eval (reuses DiffAb's own rmsd/seqid)
python "$B/03b_eval_finite.py" --diffab "$D" --root results/codesign_single --out results/codesign_single/summary.csv 2>&1 | tail -3
# 5) aggregate vs g*
echo "[repro] aggregating..."
python "$B/04_aggregate.py" --summary results/codesign_single/summary.csv
echo "REPRO_DONE_$(date +%H:%M:%S)"
