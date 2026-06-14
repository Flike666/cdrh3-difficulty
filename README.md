# cdrh3-difficulty

Code for dissecting **what governs the difficulty of generative CDR-H3
reconstruction** in a diffusion antibody-design model. The pipeline reproduces a
frozen baseline, builds a **temporal holdout** of genuinely-unseen structures,
quantifies each loop's **training proximity** (sequence and structural), and runs a
train-free **structural-template prior** as a mechanistic probe — then analyses how
per-loop CDR-H3 reconstruction error relates to loop length and training proximity.

> Quantitative results and conclusions are reported in the associated manuscript
> (in preparation). This repository contains the analysis code only; the per-loop
> data tables and the manuscript are released separately on publication.

## What this builds on
The work **forks and extends DiffAb** ([github.com/luost26/diffab](https://github.com/luost26/diffab),
Apache-2.0; Luo et al., *NeurIPS* 2022) at commit `c3e2966`. All modifications are
isolated, attributable changes (see `diffab_patches/`). You need a DiffAb checkout and
its released `codesign_single.pt` checkpoint to run the pipeline.

## Layout
```
diffab_patches/   Modifications to DiffAb (apply on a clean c3e2966 checkout)
  sabdab.py             dataset with an added `split_mode='idlist'` (temporal holdout)
  dpm_full.py           diffusion sampler with the optional template partial-diffusion prior
  design_for_testset.py runner threading the template prior (env-gated; OFF == baseline)
  patch_*.py            idempotent scripts that produce the three files above from upstream
configs/          Inference configs (baseline, temporal holdout, template-prior pilot)
scripts/          The pipeline (see below)
```

### Pipeline (run order)
| stage | scripts |
|---|---|
| environment + data | `env_build*.sh`, `download_data.sh` |
| reproduce baseline | `run_5090_baseline.sh` → `03b_eval_finite.py` → `04_aggregate.py` |
| build temporal holdout | `tier1_build.py` → `tier1_construct_gate.py` (data-adequacy gate) → `run_tier1_sample.sh` → `tier1_analyze.py` |
| intrinsic-geometry / power re-analyses | `geom_extract.py`, `m0_power_sim.py` |
| structural-template prior | `h2_retrieve.py` → `run_h2_full.sh` → `h2_analyze.py` |
| independent verification | `verify_A.py`, `_verify_*.py` |

## Usage
1. `git clone https://github.com/luost26/diffab && cd diffab && git checkout c3e2966`
2. Apply the patches: copy `diffab_patches/{sabdab.py,dpm_full.py,design_for_testset.py}`
   over the upstream files, or run the `patch_*.py` scripts on the clean checkout.
3. Set `REPO_ROOT` to your working directory (the scripts default to the current dir):
   `export REPO_ROOT=/path/to/your/workdir`. Build the environment with
   `scripts/env_build_5090.sh` (adapt the torch wheel to your GPU architecture; the
   pinned stack is torch 2.x + cu128 for Blackwell, biopython 1.79, mmseqs2).
4. Download SAbDab + the released DiffAb checkpoint, then run the pipeline scripts in
   the order above. All sampling uses seed 2022; ensemble-median metrics reproduce
   within structure-level noise across GPUs.

Paths in the scripts use `${REPO_ROOT}` (shell) or a relative `.` (Python); set
`REPO_ROOT` or run from your working directory. These are research scripts, not a
packaged tool — read the top of each before running.

## Data
Not included here. The frozen per-loop data tables and intermediate results are
released on Zenodo with the manuscript (DOI to be added). Everything is regenerable
from this code + the DiffAb checkpoint + SAbDab.

## License & attribution
This code: **MIT** (see `LICENSE`). The underlying DiffAb model and weights are
Apache-2.0; retain and comply with that license, and cite Luo et al. (NeurIPS 2022),
when redistributing DiffAb-derived components.

## Citation
> Zhang, Z. *What governs the difficulty of generative CDR-H3 reconstruction?* (2026). [DOI to be added]

## Disclosure
An AI assistant was used for code implementation, analysis, and documentation under
the author's direction; the author verified all results.
</content>
