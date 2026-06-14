#!/usr/bin/env bash
# Sample CDR co-designs for every structure in DiffAb's test split, using the released checkpoint.
# GPU step. First index triggers one-time preprocessing (mmseqs clustering + LMDB cache).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIFFAB="$HERE/baseline_diffab"
cd "$DIFFAB"

CONFIG="./configs/test/codesign_single.yml"
SEED="${SEED:-2022}"
DEVICE="${DEVICE:-cuda}"

# Determine the number of test structures (also builds the processed cache on first call).
echo "Resolving test-split size (this also builds the processed dataset on first run)..."
N=$(conda run -n diffab python - <<'PY'
from diffab.utils.misc import load_config
from diffab.datasets import get_dataset
cfg, _ = load_config('./configs/test/codesign_single.yml')
ds = get_dataset(cfg.dataset.test)
print(len(ds))
PY
)
N=$(echo "$N" | tail -1 | tr -d ' ')
echo "Test split has $N structures. Sampling indices 0..$((N-1)) with seed=$SEED on $DEVICE."

# Override INDICES="0 1 2" to run a subset (e.g. a smoke test).
INDICES="${INDICES:-$(seq 0 $((N-1)))}"
for i in $INDICES; do
  echo "=== sampling test index $i / $((N-1)) ==="
  conda run -n diffab python design_testset.py "$i" -c "$CONFIG" -s "$SEED" -d "$DEVICE"
done
echo "Sampling done. Generated PDBs under results/codesign_single/"
