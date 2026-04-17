# Deployment — iric (trinsrv2.iric.ca)

Directory setup for the iric deployment. Run once after cloning the repo.

## Scratch (heavy data, reproducible)

Already created. Paths:
- `/export/home/scratch/pellouxp/gec_morphology/wsi/`
- `/export/home/scratch/pellouxp/gec_morphology/features/`
- `/export/home/scratch/pellouxp/gec_morphology/features_corrected/`
- `/export/home/scratch/pellouxp/gec_morphology/cache/`

Create the missing `expression/` dir once:

```bash
mkdir -p /export/home/scratch/pellouxp/gec_morphology/expression
```

## Durable (metadata + results)

Already in place. Paths:
- `/u/trinhvq/Documents/maxencepelloux/SIROCCO/data/gec_morphology/`
- `/u/trinhvq/Documents/maxencepelloux/SIROCCO/results/{checkpoints,figures,metrics}/`

## Trident environment setup

Tile discovery + UNI2-h feature extraction run through
[Trident](https://github.com/mahmoodlab/TRIDENT) in a dedicated conda env,
kept separate from `sirocco` to avoid timm version conflicts (Trident pins
`timm==0.9.16`; the sirocco env has `timm>=1.0`).

One-time setup:

```bash
# 1) Create the dedicated env (Python 3.11).
conda env create -f environment-trident.yml

# 2) Clone Trident into external/ (gitignored).
mkdir -p external
git clone https://github.com/mahmoodlab/TRIDENT.git external/trident
cd external/trident
git rev-parse HEAD   # note the SHA; pin in TECH_DEBT.md on upgrade

# 3) Install Trident (as editable).
conda run -n sirocco-trident pip install -e .

# 4) Force-install torch 2.5.1 + torchvision 0.20.1 with the cu124 index.
# Trident's default torch pull brings 2.11+cu130 which needs a newer driver
# than iric currently ships.
conda run -n sirocco-trident pip install --force-reinstall \
    torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124

# 5) Sanity checks.
conda run -n sirocco-trident trident-doctor
conda run -n sirocco-trident python -c "import torch; print(torch.cuda.is_available())"
```

`requirements-trident.txt` pins the full set of pip-resolved versions
observed on iric after the four commands above, so reproducing the env on
another host starts with `pip install -r requirements-trident.txt`
inside a fresh Python 3.11 env instead of the four-step sequence.

## Running the pipeline on iric

All scripts accept `--config config/iric.yaml` to use iric-specific paths.

Example:

```bash
python scripts/00_setup_manifest.py --config config/iric.yaml
```

Smoke test (10-slide end-to-end validation, CLAM baseline, 1 fold, 5 epochs):

```bash
make smoke CONFIG=config/iric.yaml
```

To clean smoke outputs before a re-run:

```bash
make smoke-clean
```
