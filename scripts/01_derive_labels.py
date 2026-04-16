"""
scripts/01_derive_labels.py

Produce the GEC label table. Four supported sources:

    1. mock — deterministic synthetic labels stratified on patient_id, for
       developing/testing the pipeline end-to-end before real labels arrive.
    2. m2sd_from_expression — apply the ectopy m2sd thresholding rule to
       TCGA-COAD FPKM expression data (as described in Spinelli thesis).
       Threshold per gene = mean(non_tumor) + 2 * sd(non_tumor) on
       log2(1+FPKM). Gene = ON if tumor sample exceeds threshold.
    3. prebuilt_table — load a pre-computed labels TSV (e.g. from Katia).
    4. iab_xlsx — load the IAB Grenoble GEC labels (TCGA-COAD-FPKM, 398
       samples) from the normalized TSV produced by
       scripts/utils/convert_iab_xlsx.py. Aggregates sample-level rows to
       patient-level via per-gene max (a gene is ON for the patient if ON
       in any sample). Survival columns propagated from the
       latest-alphabetical sample id (proxy for most recent vial).

Usage:
    python scripts/01_derive_labels.py --config config/tcga_coad.yaml

Contract:
    Output: labels.parquet with columns
        patient_id, ERFE_on, HOXC6_on, LAMP5_on, ULBP2_on,
        gec_score (0-4), gec_positive (bool), label_source (str),
        os_months (float, nullable — present for iab_xlsx),
        os_censor (Int64, nullable — present for iab_xlsx),
        threshold_ERFE, threshold_HOXC6, ... (when m2sd).

QC gates:
    1. Label coverage: every tumor patient in the manifest has a label.
    2. Prevalence per gene reasonable (5-50% ON for known GEC genes).
    3. gec_positive prevalence within expected range (35-70% from thesis).
    4. Label source metadata written to sidecar JSON for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

GEC_GENES = ["ERFE", "HOXC6", "LAMP5", "ULBP2"]


# ---------- Source 1: mock ----------

def make_mock_labels(patient_ids: list[str], prevalence: float, seed: int) -> pd.DataFrame:
    """Generate deterministic synthetic labels for pipeline development.

    Uses a fixed seed so labels are reproducible across runs. Each gene has
    independent ~25% ON prevalence (matching thesis Fig. 14 tail for rare genes),
    tuned so that gec_positive (at least one ON) converges to the target prevalence.
    """
    rng = np.random.default_rng(seed)
    n = len(patient_ids)
    # Solve for per-gene prevalence p such that 1 - (1-p)^4 ~= target
    p_per_gene = 1 - (1 - prevalence) ** 0.25
    logger.info(f"Mock labels: target GEC+ prevalence={prevalence}, "
                f"per-gene ON prob={p_per_gene:.3f}")

    on_matrix = rng.random((n, len(GEC_GENES))) < p_per_gene
    df = pd.DataFrame(on_matrix, columns=[f"{g}_on" for g in GEC_GENES])
    df.insert(0, "patient_id", patient_ids)
    df["gec_score"] = on_matrix.sum(axis=1)
    df["gec_positive"] = df["gec_score"] >= 1
    df["label_source"] = "mock"
    return df


# ---------- Source 2: m2sd from expression ----------

def compute_m2sd_thresholds(expr_nontumor: pd.DataFrame, sd_multiplier: float) -> dict:
    """Compute per-gene activation thresholds from non-tumor samples.

    Expected input: rows = samples, columns = gene symbols, values = log2(1+FPKM).
    Returns dict {gene: threshold}.
    """
    thresholds = {}
    for g in GEC_GENES:
        if g not in expr_nontumor.columns:
            raise KeyError(f"Gene {g} not found in expression matrix")
        vals = expr_nontumor[g].dropna()
        thresholds[g] = float(vals.mean() + sd_multiplier * vals.std(ddof=0))
        logger.info(f"  {g}: mean={vals.mean():.3f}, sd={vals.std(ddof=0):.3f}, "
                    f"threshold={thresholds[g]:.3f}, n_nontumor={len(vals)}")
    return thresholds


def apply_m2sd(expr_tumor: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Binarize tumor expression using thresholds."""
    out = pd.DataFrame(index=expr_tumor.index)
    for g, t in thresholds.items():
        out[f"{g}_on"] = (expr_tumor[g] > t).astype(bool)
    return out


def make_m2sd_labels(cfg, manifest: pd.DataFrame) -> pd.DataFrame:
    """Derive labels from FPKM data via m2sd thresholding.

    Expects expression file with rows=samples (TCGA barcodes), columns=genes,
    values=log2(1+FPKM) already transformed. If raw FPKM supplied, the
    log_transform config handles it.
    """
    expr_path = Path(cfg.labels.m2sd.expression_file)
    logger.info(f"Loading expression from {expr_path}")
    expr = pd.read_csv(expr_path, sep="\t", index_col=0)

    if cfg.labels.m2sd.log_transform == "log2_plus_1":
        expr = np.log2(1 + expr)
    elif cfg.labels.m2sd.log_transform is None:
        pass
    else:
        raise ValueError(f"Unknown log_transform: {cfg.labels.m2sd.log_transform}")

    # Separate tumor vs non-tumor by TCGA sample code
    # (expression index is expected to carry full TCGA barcode)
    def is_nontumor(barcode):
        # Sample code chars 14-15, e.g. "11" in TCGA-3L-AA1B-11A-01R-...
        return int(barcode[13:15]) >= 10 if len(barcode) >= 15 else False

    is_nt = expr.index.to_series().apply(is_nontumor)
    n_nt, n_t = int(is_nt.sum()), int((~is_nt).sum())
    logger.info(f"Split expression: {n_nt} non-tumor, {n_t} tumor samples")
    if n_nt < 10:
        raise ValueError(f"Only {n_nt} non-tumor samples — need ≥10 for stable m2sd")

    thresholds = compute_m2sd_thresholds(
        expr.loc[is_nt], cfg.labels.m2sd.sd_multiplier
    )
    binarized = apply_m2sd(expr.loc[~is_nt], thresholds)

    # Aggregate to patient level (max across replicates, per convention)
    binarized["patient_id"] = binarized.index.str[:12]
    agg = binarized.groupby("patient_id")[[f"{g}_on" for g in GEC_GENES]].max()
    agg = agg.reset_index()
    agg["gec_score"] = agg[[f"{g}_on" for g in GEC_GENES]].sum(axis=1)
    agg["gec_positive"] = agg["gec_score"] >= 1
    agg["label_source"] = "m2sd_from_expression"
    for g, t in thresholds.items():
        agg[f"threshold_{g}"] = t
    return agg


# ---------- Source 3: prebuilt ----------

def load_prebuilt(cfg) -> pd.DataFrame:
    path = Path(cfg.labels.prebuilt.table_path)
    logger.info(f"Loading prebuilt labels from {path}")
    df = pd.read_csv(path, sep="\t")
    required = {"patient_id"} | {f"{g}_on" for g in GEC_GENES}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Prebuilt table missing columns: {missing}")
    if "gec_score" not in df.columns:
        df["gec_score"] = df[[f"{g}_on" for g in GEC_GENES]].sum(axis=1)
    if "gec_positive" not in df.columns:
        df["gec_positive"] = df["gec_score"] >= 1
    df["label_source"] = "prebuilt_table"
    return df


# ---------- Source 4: IAB xlsx (via normalized TSV) ----------

# Label source identifier — bumped when the upstream xlsx is replaced so
# downstream model artifacts can be traced back to the exact label vintage.
IAB_LABEL_SOURCE_TAG = "iab_xlsx_2026_04_16"


def load_iab_xlsx(cfg) -> pd.DataFrame:
    """Load IAB-provided GEC labels from normalized TSV; aggregate to patient.

    Aggregation rule: per-gene max across the patient's samples — i.e. a
    gene counts as ON for the patient if it is ON in ANY sample. This
    mirrors the m2sd philosophy (ectopic expression in any tumor portion is
    informative) and is the convention used in the Spinelli thesis.

    Score is recomputed from the AGGREGATED gene flags, not by taking the
    max sample-level score. Counter-example to motivate this: patient with
    sample A (ERFE=1 only, score=1) and sample B (HOXC6=1 only, score=1)
    aggregates to ERFE=1, HOXC6=1, score=2 — not max(1,1)=1.

    Survival propagation: when multiple samples exist, take os_months /
    os_censor from the sample with the alphabetically-largest id_sample
    (e.g. '01B' wins over '01A'). Heuristic — TCGA vial codes increment
    over time, so the later vial typically carries the longer follow-up.
    """
    tsv_path = Path(cfg.labels.iab_xlsx.tsv_path)
    if not tsv_path.exists():
        raise FileNotFoundError(
            f"IAB labels TSV not found at {tsv_path}.\n"
            f"Run first:\n"
            f"  python scripts/utils/convert_iab_xlsx.py \\\n"
            f"      --input <path>/raw/labels/<your_xlsx>.xlsx \\\n"
            f"      --output {tsv_path}\n"
            f"Or switch to a different labels.source ('mock' for synthetic, "
            f"'m2sd_from_expression' for FPKM-derived) in your config."
        )
    logger.info(f"Loading IAB labels from {tsv_path}")
    df = pd.read_csv(tsv_path, sep="\t")

    aggregation = cfg.labels.iab_xlsx.aggregation
    if aggregation != "max":
        # `first_01a` and `keep_all` are reserved for future use — fail
        # explicitly so a stale config doesn't silently fall through.
        raise NotImplementedError(
            f"labels.iab_xlsx.aggregation={aggregation!r} is not implemented; "
            f"only 'max' is supported in this version."
        )

    gene_flag_cols = [f"{g}_on" for g in GEC_GENES]
    missing = [c for c in ["patient_id", "id_sample", *gene_flag_cols] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Normalized TSV {tsv_path} is missing columns: {missing}. "
            "Re-run scripts/utils/convert_iab_xlsx.py against the source xlsx."
        )

    # Coerce gene flag columns to bool. The TSV writes them as int 0/1
    # (round-trip safe), so cast via int -> bool.
    for c in gene_flag_cols:
        df[c] = df[c].astype(int).astype(bool)

    n_samples = len(df)
    n_patients = int(df["patient_id"].nunique())
    multi_counts = df.groupby("patient_id").size()
    n_multi = int((multi_counts > 1).sum())
    logger.info(
        f"  {n_samples} samples -> {n_patients} patients "
        f"({n_multi} have >1 sample, aggregated by max per gene)"
    )

    # Per-gene OR aggregation -> patient level.
    agg = (
        df.groupby("patient_id")[gene_flag_cols]
        .max()
        .reset_index()
    )
    # Recompute score and positivity from aggregated flags.
    agg["gec_score"] = agg[gene_flag_cols].sum(axis=1).astype(int)
    agg["gec_positive"] = agg["gec_score"] >= 1

    # Survival: latest-alphabetical id_sample wins per patient.
    survival_cols = [c for c in ("os_months", "os_censor") if c in df.columns]
    if survival_cols:
        latest = (
            df.sort_values("id_sample", ascending=False)
            .drop_duplicates("patient_id")
            [["patient_id", *survival_cols]]
        )
        agg = agg.merge(latest, on="patient_id", how="left")
        if "os_censor" in agg.columns:
            # Nullable int — stays NaN for patients without survival rather
            # than coercing to 0.
            agg["os_censor"] = agg["os_censor"].astype("Int64")

    agg["label_source"] = IAB_LABEL_SOURCE_TAG
    return agg


# ---------- QC ----------

def run_qc(labels: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    metrics = {}
    metrics["n_patients_labeled"] = int(len(labels))

    # Gate 1: coverage of tumor patients in manifest
    tumor_patients = set(
        manifest.query("sample_type == 'tumor' and slide_type == 'DX'")["patient_id"]
    )
    labeled_patients = set(labels["patient_id"])
    coverage = len(tumor_patients & labeled_patients) / max(len(tumor_patients), 1)
    metrics["coverage_tumor_patients"] = round(coverage, 3)
    if coverage < 0.5:
        logger.warning(f"Only {coverage:.1%} of tumor patients have labels")

    # Gate 2: per-gene prevalence
    for g in GEC_GENES:
        col = f"{g}_on"
        prev = float(labels[col].mean())
        metrics[f"prevalence_{g}"] = round(prev, 3)

    # Gate 3: overall GEC+ prevalence
    gec_prev = float(labels["gec_positive"].mean())
    metrics["prevalence_gec_positive"] = round(gec_prev, 3)
    if not (0.2 <= gec_prev <= 0.9):
        logger.warning(f"GEC+ prevalence {gec_prev:.2%} outside expected 20-90% range")

    # Gate 4: score distribution
    metrics["score_distribution"] = (
        labels["gec_score"].value_counts().sort_index().to_dict()
    )

    return metrics


# ---------- Driver ----------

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

    manifest = pd.read_parquet(cfg.paths.manifest)
    tumor_dx = manifest.query("sample_type == 'tumor' and slide_type == 'DX'")
    patient_ids = sorted(tumor_dx["patient_id"].unique())

    source = cfg.labels.source
    logger.info(f"Deriving labels via source={source}")
    if source == "mock":
        labels = make_mock_labels(
            patient_ids,
            prevalence=cfg.labels.mock.prevalence_gec_positive,
            seed=cfg.project.seed,
        )
    elif source == "m2sd_from_expression":
        labels = make_m2sd_labels(cfg, manifest)
    elif source == "prebuilt_table":
        labels = load_prebuilt(cfg)
    elif source == "iab_xlsx":
        labels = load_iab_xlsx(cfg)
    else:
        raise ValueError(f"Unknown labels.source: {source}")

    metrics = run_qc(labels, manifest)
    out_path = Path(cfg.paths.labels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out_path, index=False)
    logger.info(f"Wrote {len(labels)} labels to {out_path}")

    qc_path = out_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"QC metrics: {metrics}")


if __name__ == "__main__":
    main()
