# CLAUDE.md

Project-specific instructions and context for Claude Code sessions on the `gec_morphology` repo. Read this before making changes.

## Project overview

This pipeline predicts the **GEC ectopic-expression signature** (ERFE, HOXC6, LAMP5, ULBP2) in colon cancer from H&E whole-slide images. It is a **computational pathology research project** — every implementation choice must be defensible in a peer-review context (Modern Pathology, Lab Investigation, or similar target venues).

**Users are pathologists and pathology-ML researchers.** Correctness and reproducibility outrank cleverness. When in doubt, default to the conservative publication-standard choice.

## Scientific context you should internalize

- The GEC signature comes from [Spinelli (2024), DUMAS-04738592](https://dumas.ccsd.cnrs.fr/dumas-04738592). Four genes, binarized ON/OFF per tumor sample via the `ectopy` m2sd rule (mean + 2·SD of non-tumor expression as threshold).
- The prediction target is primarily binary **GEC+** (≥1 gene ON) vs **GEC−**. Secondary: ordinal score 0–4; tertiary: multi-task prediction of each gene.
- Training cohort: **TCGA-COAD diagnostic slides (FFPE, "DX" files)**, ~350–400 cases after filtering.
- External validation: **CHUGA retrospective cohort** with RT-qPCR-derived labels (SIROCCO project, future).

## Architecture principles — do not violate

1. **Modular**: each pipeline stage is a standalone script (`scripts/NN_*.py`), reads from disk, writes to disk, communicates via Parquet/HDF5. Never couple stages in memory.
2. **Configurable**: every parameter that could plausibly change lives in a YAML under `config/`. Use `omegaconf` with dot-notation overrides.
3. **QC-gated**: every stage emits a `*.qc.json` report. Hard gates (data corruption, NaN embeddings, patient leakage) raise; soft gates (prevalence, throughput) warn.
4. **Patient-level splits, always**. TCGA patients have multiple slides. Splitting at slide level leaks patient identity — this invalidates every metric. Use `StratifiedGroupKFold` with `groups=patient_id`.
5. **Deterministic given seed**. All randomness flows through `cfg.project.seed`. Mock labels, splits, dropout, batch sampling — all seeded.
6. **Compute-agnostic**. Scripts run unchanged on A6000, H100, or CPU-only (with degraded performance). The user handles infrastructure; you handle correctness.

## Data on disk — the canonical layout

Paths are controlled by `config/default.yaml` under `paths:`. By default:

```
{paths.root}/
├── raw/
│   ├── wsi/                  # TCGA-COAD *.svs files (user-provided)
│   ├── expression/           # FPKM TSVs from GDC
│   ├── clinical/             # clinical.tsv, biospecimen.tsv
│   └── labels/               # external label tables (gitignored — contain TCGA barcodes)
│       ├── 2026_04_16_GEC_TCGA-COAD_398_samples.xlsx   # original from IAB (not committed)
│       └── gec_labels_iab_normalized.tsv                # converted via scripts/utils/convert_iab_xlsx.py
└── processed/
    ├── slide_manifest.parquet   # Module 00 output
    ├── labels.parquet            # Module 01 output
    ├── wsi_zarr/                 # Module 02 output (one .zarr per slide)
    ├── tile_manifest.parquet     # Module 02 output
    ├── features/                 # Module 03 output (one .h5 per slide)
    ├── features_corrected/       # Module 03.5 output (post-ComBat)
    └── splits.parquet            # Module 04 output
```

Never read from `raw/` except through module 00 / 01 / 02. Downstream scripts read only from `processed/`.

## Module contracts — required I/O schemas

### Module 00 (`00_setup_manifest.py`) — `slide_manifest.parquet`
Required columns: `slide_id`, `patient_id`, `slide_path`, `slide_type` (DX/TS/BS), `sample_type` (tumor/normal/control), `tissue_source_site` (the 2-char code from the TCGA barcode — needed for batch correction), `stage_uicc`, `grade`, `mmr_status`, `kras_status`, `braf_status` (last four may be NaN).

### Module 01 (`01_derive_labels.py`) — `labels.parquet`
Required columns: `patient_id`, `ERFE_on`, `HOXC6_on`, `LAMP5_on`, `ULBP2_on` (all bool), `gec_score` (int 0–4), `gec_positive` (bool), `label_source` (str).
Optional columns (present when `labels.source == 'iab_xlsx'`, NaN/absent otherwise): `os_months` (float), `os_censor` (Int64 nullable, {0, 1}).
Invariant: `gec_score == ERFE_on + HOXC6_on + LAMP5_on + ULBP2_on`. If you touch this file, preserve the invariant.

### Module 02 (`02_preprocess_wsi.py`) — `tile_manifest.parquet` + per-slide `.zarr`
Tile manifest columns: `slide_id`, `tile_idx`, `x`, `y`, `tile_size_px`, `mpp`, `tissue_fraction`, `blur_score`, `keep` (bool).

### Module 03 (`03_extract_features.py`) — `features/{slide_id}.h5`
Datasets: `embeddings` (N×1536 float32), `coords` (N×2 int32), `tile_idx` (N, int32).
Attributes: `slide_id`, `model_name`, `embedding_dim`, `mpp`, `tile_size_px`, `extracted_at`, `first_embedding_md5` (determinism probe).

### Module 03.5 (`03_5_batch_correction.py`) — `features_corrected/{slide_id}.h5` + audit report
Same schema as module 03 outputs, plus audit JSON at `{paths.logs}/03_5_batch_audit.json` reporting pre/post TSS-prediction AUC.

### Module 04 (`04_make_splits.py`) — `splits.parquet`
Columns: `patient_id`, `fold_0_split`, ..., `fold_4_split` (values: `train`/`val`).

### Module 05 (`05_train.py`) — per-run artifacts
Writes to `{paths.models}/{model_name}_fold{fold}/`:
- `best.ckpt` — best-val-AUC checkpoint
- `training_log.jsonl` — per-epoch JSON records
- `val_predictions.parquet` — columns: `slide_id`, `prob`, `label`, `fold`, `model`

## Conventions

- **Imports**: absolute (`from gec_morphology.models.clam import CLAM`), never relative.
- **Logging**: Python `logging` module, NOT `print`. Format: `"%(asctime)s %(levelname)s %(name)s: %(message)s"`.
- **CLI**: `argparse`, always expose `--config` (required) and `--override` (OmegaConf dotlist).
- **Paths**: `pathlib.Path`, never raw strings. Never hardcode `/data/...`.
- **Randomness**: seed at script entry via `set_seed(cfg.project.seed + optional_offset)`.
- **Error handling**: fail loudly on data corruption, NaN, missing files. Do not silently skip.
- **Type hints**: encouraged but not mandatory. When present, prefer `from __future__ import annotations` + PEP 604 unions.

## Testing expectations

- **Unit tests** in `tests/test_*.py`, runnable via `pytest tests/ -v`.
- **Every new I/O-producing function** gets at least one test checking the output schema.
- **Every QC gate** gets a test that feeds it data designed to trigger it.
- **Determinism tests**: seeded functions must produce identical outputs across runs.
- **Do NOT** add tests that require network access, real TCGA data, or a GPU. Use synthetic fixtures.

## Known gotchas

1. **LazySlide API may shift across versions.** Pin `lazyslide>=0.8,<1.0` in `pyproject.toml`. If a LazySlide call fails with an attribute error, check the migration guide — the WSIData structure has historically evolved.
2. **UNI2-h requires HuggingFace access.** User must accept the license at `https://huggingface.co/MahmoodLab/UNI2-h` and set `HF_TOKEN`. Surface a clear error message if this is missing, not a cryptic 401.
3. **TCGA slide filenames**: only `DX*` files are FFPE diagnostic. `TS*` and `BS*` are frozen sections — different morphology, must be excluded from the main pipeline.
4. **Patient ID extraction**: `slide_id[:12]` is the TCGA convention (`TCGA-XX-XXXX`). Do not use regex unless parsing arbitrary barcodes.
5. **MIL batching**: variable tile counts per slide mean `batch_size=1` in the DataLoader, with gradient accumulation if effective batch size matters. Do not attempt to pad or truncate to a fixed tile count in training (biases the attention distribution).
6. **2DMamba fallbacks**: the upstream package has custom CUDA kernels. If unavailable, the code falls back to transformer encoder. Results from fallback are NOT equivalent and must be reported as such.

## Batch effect correction — critical methodological point

TCGA-COAD slides come from ~30 tissue source sites (TSS). Site-specific staining and scanning differences produce features that deep models can learn instead of the biological signal. This is well-documented (Howard et al. 2020; Murchan et al. 2024) and is a **first-pass reviewer concern for any TCGA-based paper**.

Our mitigation stack (module 03.5):
1. **Macenko stain normalization** during preprocessing (module 02).
2. **ComBat harmonization** on embeddings, stratified by `tissue_source_site` (module 03.5).
3. **Audit**: predict TSS from embeddings before and after correction. Pre-correction AUC should be high (~0.9+); post-correction AUC should drop to ~0.5 (random). Report both in supplementary.
4. **External validation** on CHUGA is the ultimate anti-batch test — a model that only learned site artifacts will collapse on new data.

When adding new features or models, verify they do not reintroduce TSS predictability. This check belongs in evaluation reports.

## When making changes

1. **Read the existing script fully** before editing. Modules are small and internally consistent; blind edits break the I/O contract.
2. **Run the tests** after any non-trivial change: `pytest tests/ -v`.
3. **Update `QC_AND_COMPUTE.md`** if you add a QC gate or change the compute profile.
4. **Update the relevant module contract in this file** if you change an I/O schema.
5. **Never commit**: raw data, model checkpoints, feature HDF5s, patient-identifying label tables, HuggingFace or GDC tokens. The `.gitignore` catches the common cases but you are the last line of defense.

## When adding a new module

Follow the template of existing scripts:

```python
"""
scripts/NN_description.py

One-paragraph description of what the module does.

Usage:
    python scripts/NN_description.py --config config/tcga_coad.yaml

Contract:
    Input:  ...
    Output: ...

QC gates:
    1. ...
"""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

def core_function(cfg):
    ...
    return output_df, qc_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    output, qc = core_function(cfg)
    # Write output + qc.json

if __name__ == "__main__":
    main()
```

Then:
1. Add the module's target to the `Makefile`.
2. Add contract + QC gates to `QC_AND_COMPUTE.md`.
3. Add unit tests in `tests/test_pipeline.py`.
4. Update the module contracts section of this file.

## Preferences for tone and response style

- Be concise. Pathology + ML is already verbose enough.
- Cite the file + line when referring to existing code.
- When proposing a change, explain **why** it matters for the scientific claim, not just what.
- If a request seems to violate a principle above (e.g. splitting at slide level, skipping QC), push back and explain. The user appreciates this.
- Comments in code should be in English.
- User-facing messages in `README.md` should be in English; the project targets international collaborators.
