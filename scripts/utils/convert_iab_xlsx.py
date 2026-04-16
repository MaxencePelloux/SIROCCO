"""
scripts/utils/convert_iab_xlsx.py

One-shot converter: external IAB GEC labels xlsx -> normalized TSV.

The IAB Grenoble bioinformatics team produces GEC labels on TCGA-COAD-FPKM
via the Spinelli ectopy pipeline (m2sd rule on 4-gene signature). This
utility loads their xlsx, validates the schema and key invariants, then
emits a tab-separated file that 01_derive_labels.py reads when
``labels.source == 'iab_xlsx'``.

Why a separate converter (rather than reading xlsx directly in module 01):
    - The xlsx filename carries a date stamp and the format is vendor-specific;
      a stable TSV in the same raw/labels/ directory is the artifact downstream
      tooling reads.
    - Schema validation runs once at conversion time, not on every pipeline run.
    - TSV is diff-friendly for review and code review even though the file
      itself is gitignored (contains TCGA barcodes).

Bool flag columns are written as integer 0/1 in the TSV so they round-trip
cleanly through ``pd.read_csv`` (a bare ``True``/``False`` string column is
read back as ``object``, not ``bool``).

Usage
-----
    python scripts/utils/convert_iab_xlsx.py \
        --input /path/to/2026_04_16_GEC_TCGA-COAD_398_samples.xlsx \
        --output /path/to/raw/labels/gec_labels_iab_normalized.tsv

Hard gates (raise on failure)
-----------------------------
    1. All required columns present.
    2. Gene flags strictly in {0, 1}.
    3. ``GEC == ERFE + HOXC6 + LAMP5 + ULBP2`` for every row.
    4. ``prognosis_group == 'GEC1-4'`` iff ``GEC >= 1``, else ``'GEC0'``.
    5. ``os_censor`` strictly in {0, 1}.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GEC_GENES = ("ERFE", "HOXC6", "LAMP5", "ULBP2")
REQUIRED_COLUMNS = (
    "id_sample", "dataset",
    "ERFE", "HOXC6", "LAMP5", "ULBP2",
    "GEC", "prognosis_group",
    "os_months", "os_censor",
)


def validate_iab_dataframe(df: pd.DataFrame) -> None:
    """Validate strict schema and invariants for IAB xlsx data.

    Raises ``ValueError`` on any failure with a message identifying the
    first offending row(s) — the IAB team can then patch the xlsx and
    re-run the converter.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Gate 1: gene values strictly in {0, 1}.
    for g in GEC_GENES:
        bad = ~df[g].isin([0, 1])
        if bad.any():
            n_bad = int(bad.sum())
            first = df.index[bad][0]
            raise ValueError(
                f"{g} has {n_bad} values outside {{0, 1}}; "
                f"first bad row index={first}, value={df.loc[first, g]!r}"
            )

    # Gate 2: GEC score == sum of gene flags.
    expected_score = df[list(GEC_GENES)].sum(axis=1).astype(int)
    bad = df["GEC"].astype(int) != expected_score
    if bad.any():
        n_bad = int(bad.sum())
        first = df.index[bad][0]
        raise ValueError(
            f"GEC score mismatch in {n_bad} rows; "
            f"first bad row index={first}: "
            f"GEC={df.loc[first, 'GEC']}, expected={int(expected_score.loc[first])}"
        )

    # Gate 3: prognosis_group == 'GEC1-4' iff GEC >= 1, else 'GEC0'.
    expected_group = np.where(df["GEC"] >= 1, "GEC1-4", "GEC0")
    bad_mask = df["prognosis_group"].to_numpy() != expected_group
    if bad_mask.any():
        n_bad = int(bad_mask.sum())
        first = df.index[bad_mask][0]
        raise ValueError(
            f"prognosis_group inconsistent with GEC score in {n_bad} rows; "
            f"first bad row index={first}: "
            f"prognosis_group={df.loc[first, 'prognosis_group']!r}, "
            f"GEC={df.loc[first, 'GEC']}"
        )

    # Gate 4: os_censor in {0, 1}.
    bad = ~df["os_censor"].isin([0, 1])
    if bad.any():
        n_bad = int(bad.sum())
        first = df.index[bad][0]
        raise ValueError(
            f"os_censor has {n_bad} values outside {{0, 1}}; "
            f"first bad row index={first}, value={df.loc[first, 'os_censor']!r}"
        )


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Project the IAB schema onto the normalized TSV schema.

    Output columns (in order):
        id_sample, patient_id,
        ERFE_on, HOXC6_on, LAMP5_on, ULBP2_on,  (int 0/1 — round-trip safe)
        gec_score,
        os_months, os_censor.
    """
    out = pd.DataFrame({
        "id_sample": df["id_sample"].astype(str),
        "patient_id": df["id_sample"].astype(str).str[:12],
        **{f"{g}_on": df[g].astype(int) for g in GEC_GENES},
        "gec_score": df["GEC"].astype(int),
        "os_months": df["os_months"].astype(float),
        "os_censor": df["os_censor"].astype(int),
    })
    return out


def compute_qc(df: pd.DataFrame) -> dict:
    """Compute QC metrics for stdout reporting (called on the validated input)."""
    n_samples = int(len(df))
    patients = df["id_sample"].astype(str).str[:12]
    multi_counts = patients.value_counts()
    multi_counts = multi_counts[multi_counts > 1]

    return {
        "n_samples": n_samples,
        "n_patients": int(patients.nunique()),
        "n_multi_sample_patients": int(len(multi_counts)),
        "multi_sample_patient_ids": sorted(multi_counts.index.tolist()),
        "prevalence_per_gene": {
            g: round(float(df[g].mean()), 3) for g in GEC_GENES
        },
        "prevalence_gec_positive": round(float((df["GEC"] >= 1).mean()), 3),
        "score_distribution": {
            int(k): int(v)
            for k, v in df["GEC"].value_counts().sort_index().to_dict().items()
        },
        # Sample type code is chars 13:16 of TCGA barcode (e.g. "01A", "02 ").
        "sample_code_distribution": {
            str(k): int(v) for k, v in
            df["id_sample"].astype(str).str[13:16].value_counts().to_dict().items()
        },
        "dataset_distribution": {
            str(k): int(v) for k, v in df["dataset"].value_counts().to_dict().items()
        },
    }


def convert(input_path: Path, output_path: Path) -> dict:
    """Read xlsx -> validate -> normalize -> write TSV. Returns QC metrics."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input xlsx not found: {input_path}")

    logger.info(f"Reading {input_path}")
    df = pd.read_excel(input_path)
    logger.info(f"  loaded {len(df)} rows x {len(df.columns)} columns")

    validate_iab_dataframe(df)
    logger.info("  schema + invariants OK")

    qc = compute_qc(df)

    out = normalize(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, sep="\t", index=False)
    logger.info(f"Wrote {len(out)} rows to {output_path}")
    return qc


def main():
    parser = argparse.ArgumentParser(
        description="Convert IAB GEC labels xlsx to normalized TSV."
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="Path to the IAB xlsx.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path to write the normalized TSV.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        metrics = convert(args.input, args.output)
    except (ValueError, FileNotFoundError) as e:
        logger.error(str(e))
        sys.exit(1)

    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
