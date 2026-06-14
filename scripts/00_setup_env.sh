#!/usr/bin/env bash
# Create the pinned DiffAb conda environment and snapshot the lock.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE/baseline_diffab"

# env.yaml pins: python3.8, pytorch1.12.1, torchvision0.13.1, cudatoolkit11.3.1,
# biopython1.78, abnumber0.3.0, mmseqs2, pdbfixer, lmdb, easydict, pyyaml, tensorboard.
conda env create -f env.yaml -n diffab || echo "env 'diffab' may already exist; continuing."

# Ray is needed by the eval scanner (parallel). PyRosetta/HDOCK are NOT needed for headline AAR/RMSD.
conda run -n diffab pip install -U ray

# Snapshot the exact resolved versions for the reproducibility appendix.
conda run -n diffab pip list  > "$HERE/repro/env_lock_pip.txt" 2>/dev/null || true
conda list -n diffab          > "$HERE/repro/env_lock_conda.txt" 2>/dev/null || true
echo "Environment ready. Lock snapshots written to repro/env_lock_*.txt"
