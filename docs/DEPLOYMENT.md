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
