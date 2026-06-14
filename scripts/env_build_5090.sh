#!/usr/bin/env bash
# Blackwell (sm_120 / RTX 5090) DiffAb env: torch cu128 (>=2.7), biopython 1.79,
# mmseqs2 + foldseek (both needed for the OOD-split clustering in BUILD).
set -e
source ${CONDA_PREFIX_1:-$HOME/miniconda3}/etc/profile.d/conda.sh
echo "[env] $(date +%H:%M:%S) creating conda env diffab (py3.10, biopython1.79, mmseqs2, foldseek)"
conda create -n diffab -c conda-forge -c bioconda -y \
  python=3.10 biopython=1.79 easydict python-lmdb pyyaml tqdm joblib tensorboard pdbfixer mmseqs2 foldseek
echo "[env] $(date +%H:%M:%S) installing torch cu128 (Blackwell sm_120)"
conda run -n diffab pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
echo "[env] verifying torch sees the 5090 + sm_120 in arch list"
conda run -n diffab python -c "import torch; print('torch', torch.__version__); print('cuda_avail', torch.cuda.is_available()); print('dev', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOGPU'); print('arch_list', torch.cuda.get_arch_list() if torch.cuda.is_available() else '-')"
conda run -n diffab python -c "from Bio.PDB.Polypeptide import three_to_one; import lmdb,easydict,yaml; print('biopython three_to_one + core imports OK')"
conda run -n diffab python -c "import subprocess; print('mmseqs', subprocess.run(['mmseqs','version'],capture_output=True,text=True).stdout.strip()); print('foldseek', subprocess.run(['foldseek','version'],capture_output=True,text=True).stdout.strip())"
echo "[env] DONE_5090 $(date +%H:%M:%S)"
