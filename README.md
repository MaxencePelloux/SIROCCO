# GEC-Morphology

**Predicting the GEC ectopic-expression signature in colon cancer from H&E whole-slide images**

A computational pathology pipeline that benchmarks two deep-learning aggregators (CLAM, 2DMamba) for predicting the GEC prognostic signature — a four-gene panel (ERFE, HOXC6, LAMP5, ULBP2) whose ectopic activation stratifies colon cancer survival — directly from H&E morphology, without requiring transcriptomic assays.

## Motivation

The GEC signature, identified by applying the `ectopy` machine-learning pipeline to 1,141 colon cancer samples across three public cohorts, is an independent prognostic factor (HR 1.6–3.4) that refines risk stratification for stage II and stage IV colon cancer where treatment decisions are most uncertain. Validating this signature currently requires RT-qPCR or immunohistochemistry. If the underlying biology (EMT, MSI-associated patterns, aberrant methylation, immune infiltrate) leaves reproducible morphological fingerprints on H&E, a trained vision model could make the signature accessible from routine diagnostic slides.

This project tests that hypothesis.

## Approach

```
H&E WSI → tissue detection → tiling → UNI2-h embeddings →
  ComBat batch correction → CV-stratified training → GEC+/− prediction
```

The pipeline is deliberately modular. Each of the seven stages has a single script, a typed I/O contract, explicit QC gates, and runs independently of the others through an intermediate Parquet/HDF5 representation. This makes it straightforward to swap feature extractors, retarget cohorts, or substitute aggregator architectures.

### Aggregator benchmark

Two architectures are compared on the same tile embeddings:

- **CLAM** — gated attention multiple-instance learning. Established baseline.
- **2DMamba** — state-space model preserving 2D spatial structure across WSI patches (Zhang et al., CVPR 2025).

A graph-attention aggregator (GAT) was also implemented (`src/gec_morphology/models/_legacy_gat.py`) but deprecated in this iteration — its tile-level spatial-edge design diverged from the cluster-level pattern targeted by C3PRO. See `docs/TECH_DEBT.md` (B26, B27).

### Key design decisions

- **Foundation model**: UNI2-h (MahmoodLab). 1536-dim embeddings, pathology-pretrained.
- **Preprocessing & feature extraction**: [Trident](https://github.com/mahmoodlab/TRIDENT) (Mahmood Lab) — single dispatcher running tissue segmentation, fixed-MPP tiling, and UNI2-h embedding extraction in one pass. Pinned to a reproducible upstream SHA in a dedicated conda env (see `docs/DEPLOYMENT.md` and `docs/TECH_DEBT.md` B20).
- **Batch-effect mitigation**: Macenko stain normalization + ComBat harmonization on embeddings, with explicit tissue-source-site audit (before/after TSS-prediction AUC).
- **Cross-validation**: patient-level stratified 5-fold, stratified on GEC status × stage UICC.
- **External validation**: CHUGA retrospective cohort (RT-qPCR labels, independent scanner) as held-out test set.

## Repository layout

```
gec_morphology/
├── config/                  # OmegaConf YAML configs
│   └── default.yaml
├── src/gec_morphology/
│   └── models/
│       ├── dataset.py       # SlideFeaturesDataset (shared across aggregators)
│       ├── clam.py          # CLAM / ABMIL baseline
│       ├── mamba_2d.py      # 2DMamba wrapper (with 1D fallback)
│       └── _legacy_gat.py   # GAT with spatial edges (deprecated; see TECH_DEBT B26)
├── scripts/                 # CLI entry points, one per pipeline stage
│   ├── 00_setup_manifest.py
│   ├── 01_derive_labels.py
│   ├── 02_preprocess_wsi.py
│   ├── 03_extract_features.py
│   ├── 03_5_batch_correction.py
│   ├── 04_make_splits.py
│   ├── 05_train.py
│   ├── 06_evaluate.py
│   └── 07_external_inference.py
├── tests/
├── Makefile                 # End-to-end orchestration
├── pyproject.toml
├── QC_AND_COMPUTE.md        # QC gates reference + compute budget
├── CLAUDE.md                # Instructions for Claude Code sessions
└── README.md                # This file
```

## Quick start

```bash
# 1. Install
git clone https://github.com/<your-org>/gec_morphology.git
cd gec_morphology
pip install -e ".[dev]"

# 2. Configure (edit config/default.yaml or provide your own)
cp config/default.yaml config/tcga_coad.yaml
# Set paths.root, features.model, labels.source, etc.

# 2.5. If using iab_xlsx labels (default for TCGA-COAD), convert the
#      IAB-provided xlsx to the normalized TSV that 01_derive_labels reads.
#      Skip this step if labels.source is set to 'mock' or 'm2sd_from_expression'.
python scripts/utils/convert_iab_xlsx.py \
    --input  <paths.root>/raw/labels/<iab_filename>.xlsx \
    --output <paths.root>/raw/labels/gec_labels_iab_normalized.tsv

# 3. Run the full pipeline (validates infrastructure end-to-end)
make pipeline CONFIG=config/tcga_coad.yaml

# Or step by step:
make manifest CONFIG=config/tcga_coad.yaml
make labels CONFIG=config/tcga_coad.yaml
make preprocess CONFIG=config/tcga_coad.yaml
make features CONFIG=config/tcga_coad.yaml
make splits CONFIG=config/tcga_coad.yaml
make train-all CONFIG=config/tcga_coad.yaml
make evaluate CONFIG=config/tcga_coad.yaml
```

For full install and run instructions (dual conda envs, Trident setup, HuggingFace auth, smoke + full run), see `docs/DEPLOYMENT.md`.

See `QC_AND_COMPUTE.md` for compute budgeting and `CLAUDE.md` for development workflow guidance.

## Data

### TCGA-COAD (training and internal validation)

- H&E diagnostic slides (SVS): [GDC Data Portal](https://portal.gdc.cancer.gov/projects/TCGA-COAD), filter by `Experimental Strategy = Diagnostic Slide`.
- Expression (FPKM, RNA-seq): GDC, HTSeq-FPKM workflow.
- Clinical & biospecimen TSVs: GDC, via the standard clinical download flow.

Authorized users can download via the `gdc-client` using a manifest exported from the portal, or directly from the open-access Google Cloud Storage bucket (`gs://gdc-tcga-phs000178-open/`).

### GEC labels

The GEC signature thresholds are derived via the `ectopy` m2sd rule (mean + 2·SD of non-tumor expression, per gene) as described in [Spinelli (2024)](https://dumas.ccsd.cnrs.fr/dumas-04738592). Four label sources are supported in `scripts/01_derive_labels.py`:

- `iab_xlsx` *(default for TCGA-COAD)* — load the externally-derived labels from the IAB Grenoble bioinformatics team (sample-level xlsx → patient-level via per-gene `max` aggregation). Requires running `scripts/utils/convert_iab_xlsx.py` once to produce the normalized TSV.
- `mock` — deterministic synthetic labels (for pipeline development).
- `m2sd_from_expression` — compute thresholds from FPKM non-tumor samples, binarize tumor samples in-pipeline.
- `prebuilt_table` — load a pre-computed patient-level label table.

## Requirements

- Python ≥ 3.10
- CUDA-capable GPU (tested on RTX A6000 and H100)
- HuggingFace account with access to `MahmoodLab/UNI2-h` (set `HF_TOKEN`)
- ~500 GB disk for TCGA-COAD WSIs + feature cache

Two conda envs are used: `sirocco` (main pipeline) and `sirocco-trident` (Trident dispatcher). Key pins: `torch == 2.5.1+cu124`, `timm == 0.9.16` (Trident env) / `timm ≥ 1.0` (main env), plus `h5py`, `omegaconf`, `scikit-learn`, `scipy`. Full setup in `docs/DEPLOYMENT.md`.

## Methodology references

- Spinelli A. *Signature pronostique dans le cancer du côlon par l'étude de l'expression ectopique de gènes spécifiques de tissus.* Thèse de médecine, Université Grenoble Alpes, 2024. [DUMAS-04738592](https://dumas.ccsd.cnrs.fr/dumas-04738592)
- Rousseaux S et al. *Ectopic activation of germline and placental genes identifies aggressive metastasis-prone lung cancers.* Sci Transl Med 2013.
- Lu MY et al. *Data-efficient and weakly supervised computational pathology on whole-slide images.* Nat Biomed Eng 2021. (CLAM)
- Zhang J, Nguyen AT, Han X, Trinh VQH et al. *2DMamba: Efficient State Space Model for Image Representation with Applications on Giga-Pixel Whole Slide Image Classification.* CVPR 2025.
- Zhang A, Jaume G, Vaidya A, Ding T, Mahmood F. *Accelerating Data Processing and Benchmarking of AI Models for Pathology.* arXiv:2502.06750 (2025). (Trident)
- Chen RJ et al. *UNI: Towards a general-purpose foundation model for computational pathology.* Nat Med 2024.
- Johnson WE, Li C, Rabinovic A. *Adjusting batch effects in microarray expression data using empirical Bayes methods.* Biostatistics 2007;8(1):118-127. doi:10.1093/biostatistics/kxj037 (ComBat).
- Howard FM et al. *The impact of digital histopathology batch effect on deep learning model accuracy and bias.* 2020 (batch effect evidence).
- Murchan P et al. *Deep feature batch correction using ComBat for machine learning applications in computational pathology.* J Pathol Inform 2024.

## License

Code: MIT. Data remain governed by their original sources (TCGA Data Use Certification, institutional DUAs for CHUGA). See `LICENSE`.

## Citation

If you use this pipeline, please cite the methodology paper (forthcoming) and the upstream tools it builds on (Trident, UNI2-h, 2DMamba, CLAM).

## Contact

Issues and pull requests welcome. For scientific collaboration, contact the authors directly.
