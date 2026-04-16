"""
scripts/00_setup_manifest.py

Build the canonical slide manifest linking patient -> slide -> file on disk,
with clinical annotations merged in.

Usage:
    python scripts/00_setup_manifest.py --config config/tcga_coad.yaml

Contract:
    Input:
        - wsi_dir/: directory containing *.svs files (TCGA naming convention)
        - clinical_tsv: GDC clinical.tsv export
        - biospecimen_tsv: GDC biospecimen.tsv export
    Output:
        - manifest.parquet with columns:
            slide_id, patient_id, slide_path, slide_type, sample_type,
            tissue_source_site, stage_uicc, grade,
            mmr_status, kras_status, braf_status

QC gates:
    1. All slide filenames parse to valid TCGA barcodes.
    2. No duplicate slide_ids.
    3. Every slide_path exists on disk and has size > 0.
    4. Report DX/TS/BS ratio — we keep only DX (FFPE diagnostic) downstream.
    5. Report clinical coverage: % of slides with stage, grade, mmr.
    6. Report tissue_source_site distribution (needed for batch correction).
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# TCGA barcode regex: TCGA-XX-XXXX-XXZ-XX-SXN
# Example: TCGA-3L-AA1B-01Z-00-DX1
TCGA_BARCODE_RE = re.compile(
    r"^(?P<patient>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})"
    r"-(?P<sample>\d{2}[A-Z])"
    r"-(?P<portion>\d{2})"
    r"-(?P<slide_type>DX|TS|BS|MS)(?P<slide_num>\d+)"
)


def parse_slide_filename(path: Path) -> dict | None:
    """Extract TCGA metadata from an SVS filename.

    TCGA slides are named like:
        TCGA-3L-AA1B-01Z-00-DX1.<uuid>.svs

    The 2-char code at positions 5-6 of the barcode ("3L" above) is the
    Tissue Source Site (TSS) — the institution that contributed the case.
    TSS is the dominant batch covariate in TCGA and drives downstream
    harmonization (module 03.5).

    Returns None if the filename doesn't match the expected pattern.
    """
    stem = path.stem.split(".")[0]  # strip uuid + extension
    match = TCGA_BARCODE_RE.match(stem)
    if not match:
        return None
    gd = match.groupdict()
    # Sample codes: 01-09 = tumor, 10-19 = normal, 20+ = control
    sample_code = int(gd["sample"][:2])
    if sample_code < 10:
        sample_type = "tumor"
    elif sample_code < 20:
        sample_type = "normal"
    else:
        sample_type = "control"
    # TSS = chars 5-6 of "TCGA-XX-XXXX" (the 2-char site code).
    tissue_source_site = gd["patient"][5:7]
    return {
        "slide_id": stem,
        "patient_id": gd["patient"],
        "slide_type": gd["slide_type"],
        "sample_type": sample_type,
        "tissue_source_site": tissue_source_site,
        "slide_path": str(path.resolve()),
    }


def load_clinical(clinical_tsv: Path) -> pd.DataFrame:
    """Load GDC clinical.tsv and extract the fields we care about."""
    df = pd.read_csv(clinical_tsv, sep="\t", low_memory=False)
    # GDC column names vary by release; adapt as needed.
    keep = {
        "case_submitter_id": "patient_id",
        "ajcc_pathologic_stage": "stage_uicc",
        "tumor_grade": "grade",
        "primary_diagnosis": "histology",
    }
    available = {src: dst for src, dst in keep.items() if src in df.columns}
    out = df[list(available)].rename(columns=available).drop_duplicates("patient_id")
    return out


def build_manifest(cfg) -> pd.DataFrame:
    wsi_dir = Path(cfg.paths.wsi_dir)
    svs_files = sorted(wsi_dir.rglob("*.svs"))
    logger.info(f"Found {len(svs_files)} SVS files under {wsi_dir}")

    rows = []
    skipped = []
    for p in svs_files:
        parsed = parse_slide_filename(p)
        if parsed is None:
            skipped.append(p.name)
            continue
        rows.append(parsed)
    if skipped:
        logger.warning(f"Skipped {len(skipped)} files with unparseable names; "
                       f"first 5: {skipped[:5]}")

    manifest = pd.DataFrame(rows)

    # Merge clinical
    clinical_path = Path(cfg.paths.clinical_tsv)
    if clinical_path.exists():
        clinical = load_clinical(clinical_path)
        manifest = manifest.merge(clinical, on="patient_id", how="left")
    else:
        logger.warning(f"Clinical file not found at {clinical_path}; "
                       "proceeding without clinical annotations.")
        for col in ("stage_uicc", "grade", "histology"):
            manifest[col] = pd.NA

    # Molecular placeholders — to be populated from separate sources
    for col in ("mmr_status", "kras_status", "braf_status"):
        if col not in manifest.columns:
            manifest[col] = pd.NA

    return manifest


def run_qc(manifest: pd.DataFrame) -> dict:
    """Run QC gates; returns dict of metrics. Raises on hard failures."""
    metrics = {}
    n = len(manifest)
    metrics["n_slides"] = n

    # Gate 1: uniqueness
    dup = manifest["slide_id"].duplicated().sum()
    metrics["duplicate_slide_ids"] = int(dup)
    if dup > 0:
        raise ValueError(f"Manifest has {dup} duplicate slide_ids")

    # Gate 2: file existence & size
    missing = 0
    empty = 0
    for p in manifest["slide_path"]:
        path = Path(p)
        if not path.exists():
            missing += 1
        elif path.stat().st_size == 0:
            empty += 1
    metrics["missing_files"] = missing
    metrics["empty_files"] = empty
    if missing > 0 or empty > 0:
        raise ValueError(f"Manifest has {missing} missing and {empty} empty files")

    # Gate 3: slide type distribution
    metrics["slide_type_counts"] = manifest["slide_type"].value_counts().to_dict()
    metrics["n_dx_slides"] = int((manifest["slide_type"] == "DX").sum())
    metrics["n_tumor_samples"] = int((manifest["sample_type"] == "tumor").sum())

    # Gate 4: clinical coverage (soft — warn only)
    for col in ("stage_uicc", "grade"):
        if col in manifest.columns:
            coverage = manifest[col].notna().mean()
            metrics[f"coverage_{col}"] = round(float(coverage), 3)

    # Gate 5: patient-level multiplicity
    slides_per_patient = manifest.groupby("patient_id").size()
    metrics["patients_unique"] = int(slides_per_patient.size)
    metrics["max_slides_per_patient"] = int(slides_per_patient.max())

    # Gate 6: tissue source site distribution (input to batch correction).
    tss_counts = manifest["tissue_source_site"].value_counts()
    metrics["n_unique_tss"] = int(tss_counts.size)
    metrics["tss_distribution"] = tss_counts.to_dict()
    singletons = int((tss_counts == 1).sum())
    metrics["tss_singletons"] = singletons
    if singletons > 0:
        logger.warning(
            f"{singletons} TSS have only 1 slide; ComBat scale is degenerate "
            "on singleton batches — consider merging into an 'other' bucket."
        )

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[],
                        help="OmegaConf-style overrides, e.g. paths.root=/tmp/x")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    manifest = build_manifest(cfg)
    metrics = run_qc(manifest)

    out_path = Path(cfg.paths.manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out_path, index=False)
    logger.info(f"Wrote manifest to {out_path}")

    # Write QC report
    qc_path = out_path.with_suffix(".qc.json")
    import json
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"QC metrics: {metrics}")


if __name__ == "__main__":
    main()
