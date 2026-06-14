#!/usr/bin/env bash
# Download SAbDab structures + the released DiffAb checkpoint. Records a data manifest.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIFFAB="$HERE/baseline_diffab"
cd "$DIFFAB"

# --- 1. SAbDab all_structures (Chothia) → data/all_structures/chothia ---
# The repo already ships data/sabdab_summary_all.tsv (the split index — DO NOT replace it,
# replacing it changes the split membership and breaks bit-reproducibility of g*).
mkdir -p data
if [ ! -d data/all_structures/chothia ]; then
  echo "Downloading SAbDab all_structures.zip (this is several GB)..."
  curl -L -o data/all_structures.zip \
    "https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/archive/all/"
  ( cd data && unzip -q all_structures.zip )
  echo "Extracted to data/all_structures/"
else
  echo "data/all_structures/chothia already present; skipping."
fi

# --- 2. Released checkpoint codesign_single.pt (Apache-2.0) → trained_models/ ---
mkdir -p trained_models
if [ ! -f trained_models/codesign_single.pt ]; then
  echo "Downloading codesign_single.pt from HuggingFace..."
  curl -L -o trained_models/codesign_single.pt \
    "https://huggingface.co/luost26/DiffAb/resolve/main/codesign_single.pt"
fi

# --- 3. Manifest for reproducibility (download date + hashes) ---
{
  echo "# DiffAb data manifest — generated $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "summary_tsv_sha256: $(shasum -a 256 data/sabdab_summary_all.tsv | awk '{print $1}')"
  echo "checkpoint_sha256:  $(shasum -a 256 trained_models/codesign_single.pt | awk '{print $1}')"
  echo "n_chothia_pdbs:     $(ls data/all_structures/chothia 2>/dev/null | wc -l | tr -d ' ')"
} > "$HERE/repro/data_manifest.txt"
cat "$HERE/repro/data_manifest.txt"
echo "Data ready."
