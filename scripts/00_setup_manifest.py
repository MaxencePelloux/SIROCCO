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
import json
import logging
import re
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def _slide_has_valid_mpp(svs_path: Path) -> bool:
    """Return True iff openslide exposes a positive MPP for the SVS."""
    import openslide
    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception:
        return False
    try:
        props = slide.properties
        mpp_raw = props.get("aperio.MPP") or props.get("openslide.mpp-x")
        if mpp_raw is None:
            return False
        try:
            return float(mpp_raw) > 0
        except (TypeError, ValueError):
            return False
    finally:
        slide.close()


def _dx_tumor_scope(manifest: pd.DataFrame) -> pd.Series:
    """Predicate used by the production one-slide-per-patient rule.

    A slide is in scope iff it is a DX (FFPE diagnostic) tumor slide.
    Frozen sections (TS/BS) and non-tumor samples are out of scope — they
    are kept in the auditable 'all' manifest but cannot be selected as
    the representative slide for a patient.
    """
    return (manifest["slide_type"] == "DX") & (manifest["sample_type"] == "tumor")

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
    """Load GDC clinical.tsv (2026 prefixed-column format) and extract the
    fields we care about.

    GDC exports one row per (case × diagnosis × treatment) tuple, so the raw
    file has several rows per patient. Columns are prefixed by category
    (cases./diagnoses./demographic./treatments.). Missing values are encoded
    as the literal string ``'--`` (leading apostrophe) rather than NaN.
    """
    df = pd.read_csv(clinical_tsv, sep="\t", low_memory=False)
    keep = {
        "cases.submitter_id": "patient_id",
        "diagnoses.ajcc_pathologic_stage": "stage_uicc",
        "diagnoses.tumor_grade": "grade",
        "diagnoses.primary_diagnosis": "histology",
        "demographic.vital_status": "vital_status",
        "diagnoses.days_to_death": "days_to_death",
        "diagnoses.days_to_last_follow_up": "days_to_last_follow_up",
    }
    available = {src: dst for src, dst in keep.items() if src in df.columns}
    out = df[list(available)].rename(columns=available)
    # Normalize the GDC missing-value sentinel "'--" → pandas NA.
    out = out.replace("'--", pd.NA)

    # Audit: some columns may be systematically empty in this GDC export.
    # Warn explicitly so downstream QC and manuscript methods are aware.
    for col in ["grade", "stage_uicc", "vital_status"]:
        if col in out.columns and out[col].isna().all():
            logger.warning(
                "Clinical column '%s' is 100%% NaN in this export — "
                "downstream analysis cannot rely on it.", col,
            )

    # Before deduplicating, warn about patients with divergent stage values
    # across their multiple GDC rows. Should not happen for TCGA-COAD (one
    # diagnosis per case) but worth surfacing if it ever does — the dedup
    # keep='first' silently picks one otherwise.
    if "stage_uicc" in out.columns:
        stage_divergence = (
            out.dropna(subset=["stage_uicc"])
            .groupby("patient_id")["stage_uicc"]
            .nunique()
        )
        divergent = stage_divergence[stage_divergence > 1]
        if len(divergent) > 0:
            logger.warning(
                "%d patients have divergent stage_uicc across clinical.tsv "
                "rows. Keeping first row silently. Patients (first 5): %s",
                len(divergent), divergent.index.tolist()[:5],
            )

    return out.drop_duplicates("patient_id")


def build_manifest(cfg) -> tuple[pd.DataFrame, dict]:
    wsi_dir = Path(cfg.paths.wsi_dir)
    svs_files = sorted(wsi_dir.rglob("*.svs"))
    extra: dict = {
        "n_svs_scanned": len(svs_files),
        "n_mpp_excluded": 0,
        "mpp_excluded_slide_ids": [],
    }
    logger.info(f"Found {len(svs_files)} SVS files under {wsi_dir}")

    # Optional: filter the scan to a GDC-manifest allowlist. Used by the smoke
    # run to constrain downstream modules to the stratified 10-slide subset
    # produced by scripts/utils/sample_smoke_manifest.py.
    allowlist_path = cfg.preprocessing.get("slide_allowlist", None)
    if allowlist_path:
        allow_df = pd.read_csv(allowlist_path, sep="\t")
        if "filename" not in allow_df.columns:
            raise ValueError(
                f"slide_allowlist {allowlist_path} must contain a 'filename' "
                f"column (GDC manifest TSV format)."
            )
        allowed = set(allow_df["filename"].dropna().astype(str))
        before = len(svs_files)
        svs_files = [p for p in svs_files if p.name in allowed]
        logger.info(
            "slide_allowlist applied: %d slides kept from %d total in wsi_dir "
            "(allowlist: %s)",
            len(svs_files), before, allowlist_path,
        )
        if not svs_files:
            raise ValueError(
                f"slide_allowlist {allowlist_path} yields zero intersection "
                f"with {wsi_dir}; no SVS matching the allowed filenames."
            )

    # Defensive MPP filter — belt and braces against slides that the sampler
    # or an upstream step may have let through despite missing metadata.
    require_valid_mpp = bool(cfg.preprocessing.get("require_valid_mpp", True))
    if require_valid_mpp:
        kept: list[Path] = []
        excluded: list[str] = []
        for p in svs_files:
            if _slide_has_valid_mpp(p):
                kept.append(p)
            else:
                excluded.append(p.stem.split(".")[0])
        if excluded:
            logger.warning(
                "MPP filter: %d slides excluded (no aperio.MPP / "
                "openslide.mpp-x); %d kept. Excluded slide_ids: %s",
                len(excluded), len(kept),
                excluded[:10] + (["..."] if len(excluded) > 10 else []),
            )
        svs_files = kept
        extra["n_mpp_excluded"] = len(excluded)
        extra["mpp_excluded_slide_ids"] = excluded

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

    return manifest, extra


def select_one_slide_per_patient(
    manifest: pd.DataFrame,
    scope_filter: Callable[[pd.DataFrame], pd.Series],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Enforce one slide per patient (option A, max slide_id tie-break).

    The tie-break is applied only to rows satisfying scope_filter, so an
    out-of-scope slide (e.g. a frozen section) cannot be selected even if
    its slide_id sorts higher than an in-scope slide for the same patient.

    Args:
        manifest: the full slide manifest produced by build_manifest.
        scope_filter: callable receiving the manifest and returning a
            boolean Series marking rows eligible for selection. Typical
            production value is `_dx_tumor_scope`.

    Returns:
        filtered: one row per in-scope patient; the selected row has the
            max slide_id alphabetically among the patient's in-scope rows.
        dropped: every manifest row not present in `filtered`, with an
            added 'drop_reason' column:
              - 'not_selected_in_tie_break': row is in scope but another
                in-scope row of the same patient had a larger slide_id.
              - 'out_of_scope': row fails scope_filter.
    """
    scope_mask = scope_filter(manifest)
    in_scope = manifest[scope_mask]
    sorted_in_scope = in_scope.sort_values(["patient_id", "slide_id"])
    filtered = sorted_in_scope.drop_duplicates(
        subset="patient_id", keep="last"
    ).reset_index(drop=True)

    kept_ids = set(filtered["slide_id"])
    dropped = manifest[~manifest["slide_id"].isin(kept_ids)].copy()
    dropped["drop_reason"] = scope_filter(dropped).map(
        {True: "not_selected_in_tie_break", False: "out_of_scope"}
    )
    return filtered, dropped.reset_index(drop=True)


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

    manifest_full, build_extra = build_manifest(cfg)
    filtered, dropped = select_one_slide_per_patient(
        manifest_full, scope_filter=_dx_tumor_scope
    )

    # Audit block for the one-slide-per-patient filter.
    in_scope_mask = _dx_tumor_scope(manifest_full)
    in_scope_slide_counts = manifest_full[in_scope_mask].groupby("patient_id").size()
    filter_audit = {
        "scope": "dx_tumor_only",
        "tie_break": "slide_id_max_alphabetical",
        "n_patients_total": int(manifest_full["patient_id"].nunique()),
        "n_patients_multi_slide_in_scope": int((in_scope_slide_counts > 1).sum()),
        "n_slides_total_before": int(len(manifest_full)),
        "n_slides_in_scope_before_filter": int(in_scope_mask.sum()),
        "n_slides_after_filter": int(len(filtered)),
        "n_slides_dropped": int(len(dropped)),
    }
    logger.info(
        "one-slide-per-patient filter (scope=dx_tumor_only): "
        f"{filter_audit['n_patients_total']} patients total, "
        f"{filter_audit['n_patients_multi_slide_in_scope']} with multi-slide in scope, "
        f"{filter_audit['n_slides_dropped']} slides dropped "
        f"(from {filter_audit['n_slides_total_before']} total slides; "
        f"{filter_audit['n_slides_in_scope_before_filter']} were in scope)"
    )

    # QC runs on the filtered manifest (what downstream consumes).
    metrics = run_qc(filtered)
    metrics["filter_one_slide_per_patient"] = filter_audit
    metrics["filter_mpp"] = {
        "require_valid_mpp": bool(cfg.preprocessing.get("require_valid_mpp", True)),
        "n_svs_scanned": int(build_extra["n_svs_scanned"]),
        "n_mpp_excluded": int(build_extra["n_mpp_excluded"]),
        "excluded_slide_ids": build_extra["mpp_excluded_slide_ids"],
    }

    # Write three outputs next to each other:
    #   slide_manifest.parquet       — filtered, canonical input for downstream.
    #   slide_manifest_all.parquet   — full manifest for traceability.
    #   manifest_dropped_slides.csv  — audit list with drop_reason.
    main_path = Path(cfg.paths.manifest)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(main_path, index=False)
    logger.info(f"Wrote filtered manifest to {main_path}")

    full_path = main_path.with_name("slide_manifest_all.parquet")
    manifest_full.to_parquet(full_path, index=False)
    logger.info(f"Wrote full manifest to {full_path}")

    dropped_path = main_path.with_name("manifest_dropped_slides.csv")
    dropped_cols = ["slide_id", "patient_id", "slide_type", "sample_type", "drop_reason"]
    dropped[dropped_cols].to_csv(dropped_path, index=False)
    logger.info(f"Wrote dropped-slide audit to {dropped_path}")

    # Write QC report
    qc_path = main_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"QC metrics: {metrics}")


if __name__ == "__main__":
    main()
