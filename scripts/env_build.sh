#!/usr/bin/env bash
# 4090-adapted DiffAb env: torch cu118 (sm_89), biopython<1.80 (eval needs three_to_one), mmseqs2, abnumber.
set -e
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh
echo "[env] creating conda env diffab (no turbo: faster conda channels)"
conda create -n diffab -c conda-forge -c bioconda -y \
  python=3.9 biopython=1.79 easydict python-lmdb pyyaml tqdm joblib tensorboard pdbfixer mmseqs2 abnumber
echo "[env] installing torch 2.0.1 + cu118 (Ada sm_89 support) via pip wheel"
conda run -n diffab pip install --no-cache-dir torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
echo "[env] verifying torch sees the 4090"
conda run -n diffab python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO-GPU')"
conda run -n diffab python -c "import Bio;from Bio.PDB.Polypeptide import three_to_one;print('biopython',Bio.__version__,'three_to_one OK')"
conda run -n diffab python -c "import lmdb,easydict,yaml,Bio;print('core imports OK')"
echo "[env] DONE"
