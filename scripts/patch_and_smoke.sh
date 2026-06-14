#!/usr/bin/env bash
# Apply torch>=2.6 weights_only=False compat patch to DiffAb's torch.load sites,
# then smoke-test sampling on the 5090 (Blackwell) with the released checkpoint.
set -e
B=${REPO_ROOT:-$(pwd)}; D=$B/baseline_diffab
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh; conda activate diffab
cd "$D"

echo "[patch] torch.load weights_only=False (idempotent)"
python - <<'PY'
import re
files = ['diffab/tools/runner/design_for_pdb.py',
         'diffab/tools/runner/design_for_testset.py',
         'train.py']
for f in files:
    s = open(f).read()
    if 'weights_only' in s:
        print(f'  {f}: already patched'); continue
    s2 = re.sub(r'(torch\.load\([^\n]*?map_location=[^)\n]+?)\)',
                r'\1, weights_only=False)', s)
    if s2 != s:
        open(f,'w').write(s2); print(f'  {f}: patched')
    else:
        print(f'  {f}: NO torch.load match (check manually)')
PY
echo "[patch] verify:"; grep -n 'torch.load(' diffab/tools/runner/design_for_testset.py train.py

echo "[smoke] writing _smoke.yml (H_CDR3 only, 4 samples)"
cat > configs/test/_smoke.yml <<YML
mode: single_cdr
model:
  checkpoint: ./trained_models/codesign_single.pt
sampling:
  seed: 2022
  sample_structure: true
  sample_sequence: true
  cdrs: [H_CDR3]
  num_samples: 4
dataset:
  test:
    type: sabdab
    summary_path: ./data/sabdab_summary_all.tsv
    chothia_dir: ./data/all_structures/chothia
    processed_dir: ./data/processed
    split: test
YML

echo "[smoke] $(date +%H:%M:%S) sampling 4 H_CDR3 designs on example 7DK2_AB_C (Blackwell torch test)"
python design_pdb.py data/examples/7DK2_AB_C.pdb --config configs/test/_smoke.yml 2>&1 | grep -vE "it/s\]" | tail -6
echo "[smoke] output pdbs: $(find results/_smoke -name '*.pdb' 2>/dev/null | wc -l)"
echo "SMOKE5090_DONE_$(date +%H:%M:%S)"
