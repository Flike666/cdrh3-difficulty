#!/usr/bin/env bash
# SAbDab structures (OPIG, direct) + DiffAb checkpoint (HF, needs turbo). Data lives under the working dir.
set -e
D=${REPO_ROOT:-$(pwd)}/baseline_diffab
cd "$D"
mkdir -p trained_models
# 1) checkpoint from HF (turbo on)
if [ ! -s trained_models/codesign_single.pt ]; then
  echo "[data] downloading codesign_single.pt (HF, turbo)"
  ( source /etc/network_turbo 2>/dev/null
    curl -L --retry 3 -o trained_models/codesign_single.pt \
      https://huggingface.co/luost26/DiffAb/resolve/main/codesign_single.pt )
fi
ls -la trained_models/codesign_single.pt
# 2) SAbDab all_structures (OPIG, no turbo). 7.5 GB zip.
if [ ! -d data/all_structures/chothia ]; then
  echo "[data] downloading SAbDab all_structures.zip (~7.5 GB)"
  curl -L --retry 3 -o data/all_structures.zip \
    https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/archive/all/
  echo "[data] unzipping"
  ( cd data && unzip -q all_structures.zip && rm -f all_structures.zip )
fi
echo "[data] chothia PDBs: $(ls data/all_structures/chothia 2>/dev/null | wc -l)"
df -h ${REPO_ROOT:-$(pwd)} | tail -1
echo "[data] DONE"
